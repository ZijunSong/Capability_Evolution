"""Joint RL/OPD update orchestration (task book §9.2/§9.3; guide §7.2 gates).

Method switches:

======================  ===  ===  ============  ============  ====
method                  RL   OPD  explicit_map  native_anchor gate
======================  ===  ===  ============  ============  ====
harness_opd_rl          on   on   on            on            on
harness_opd_adv_rl      on   adv  on            on            on
rl_only                 on   off  --            --            --
opd_only                off  on   on            on            on
no_project              on   on   off           on            on
no_gate                 on   on   on            on            const-1
aligned_teacher_sft     off  CE   (sft data)    (sft data)    n/a
======================  ===  ===  ============  ============  ====

``no_project`` is not "no alignment at all"; ``no_gate`` keeps legality,
provenance and isolation checks with gate constant 1 (``beta=0`` yields 0.5 and
must NOT be reported as no_gate).

Guide §7.2 collective-safety semantics (this revision):

- the no-signal gate uses GLOBAL counts (``GlobalNormalizers`` already carries
  all-reduced totals when the distributed caller passes them) — a rank with
  empty local rows must still reach the same decision as its peers and enter
  the SAME collectives (all_reduce_grads zero-fills missing grads), or the job
  deadlocks/hangs in the NCCL watchdog.
- the gate counts *advantage* signal, not merely token counts: rows whose
  advantages and supervised OPD weights are all zero carry no gradient, and
  stepping the optimizer on them lets stale AdamW moments decay the weights
  (guide §2 P0 "有 token 被当成有学习信号").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rsi.contracts.errors import NotImplementedCapability, ProtocolViolation
from rsi.opd.records import OPDRow, RLRow
from rsi.training.backend import GlobalNormalizers, TrainingBackend

METHODS = (
    "harness_opd_rl",
    "harness_opd_adv_rl",
    "rl_only",
    "opd_only",
    "no_project",
    "no_gate",
    "aligned_teacher_sft",
)


@dataclass(frozen=True)
class MethodSpec:
    method: str
    use_rl: bool
    use_opd: bool
    explicit_map: bool
    native_anchor: bool
    gate_mode: str  # sigmoid | none | n/a
    # guide §3/§4: the OPD-as-advantage channel is a DIFFERENT supervision
    # path (teacher scores the student's OWN sampled tokens; signed advantage
    # inside CISPO).  ``use_opd`` stays False so the legacy aligned-target CE
    # pipeline is never invoked for this method — no double-counting of the
    # same teacher signal.
    opd_as_advantage: bool = False

    @staticmethod
    def resolve(method: str) -> "MethodSpec":
        table = {
            "harness_opd_rl": MethodSpec(method, True, True, True, True, "sigmoid"),
            "harness_opd_adv_rl": MethodSpec(method, True, False, True, True, "sigmoid", opd_as_advantage=True),
            "rl_only": MethodSpec(method, True, False, False, False, "n/a"),
            "opd_only": MethodSpec(method, False, True, True, True, "sigmoid"),
            "no_project": MethodSpec(method, True, True, False, True, "sigmoid"),
            "no_gate": MethodSpec(method, True, True, True, True, "none"),
            "aligned_teacher_sft": MethodSpec(method, False, True, True, True, "n/a"),
        }
        if method not in table:
            raise ProtocolViolation(f"unknown training method {method!r}; known: {METHODS}")
        return table[method]

    @property
    def routes_enabled(self) -> tuple[str, ...]:
        routes = []
        if self.explicit_map:
            routes.append("explicit_map")
        if self.native_anchor:
            routes.append("native_anchor")
        return tuple(routes)


@dataclass
class JointStepReport:
    n_rl_rows: int
    n_opd_rows: int
    n_optimizer_steps: int
    rl_metrics: Mapping[str, float]
    opd_metrics: Mapping[str, float]
    step_metrics: Mapping[str, float]
    # guide §10: when the batch was skipped, WHY — "no_training_signal" vs a
    # real update.  Consumers (progress.json, stop gates) read this instead of
    # inferring from n_optimizer_steps.
    skip_reason: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "n_rl_rows": self.n_rl_rows,
            "n_opd_rows": self.n_opd_rows,
            "n_optimizer_steps": self.n_optimizer_steps,
            "rl_metrics": dict(self.rl_metrics),
            "opd_metrics": dict(self.opd_metrics),
            "step_metrics": dict(self.step_metrics),
            "skip_reason": self.skip_reason,
        }


def _local_abs_signal(
    rl_rows: Sequence[RLRow], opd_rows: Sequence[OPDRow], spec: MethodSpec
) -> float:
    """Local |advantage|-weighted token sum — single-process fallback.

    On distributed runs the caller MUST all-reduce this quantity (plus token
    totals) and pass it via ``GlobalNormalizers.global_abs_advantage_sum`` so
    every rank sees the same number and takes the same branch (guide §7.2).
    """
    signal = 0.0
    from rsi.opd.records import PolicyGradientRowV2 as _V2

    for r in rl_rows:
        if isinstance(r, _V2):
            # v2 rows: |outcome| weight per token + the PAIRED aux signal
            # (P2 §5.2: only a validated (guided, plain) pair carries bank
            # gradient — unpaired rows contribute outcome signal only)
            m = sum(r.action_mask or ())
            signal += abs(float(r.outcome_advantage)) * m
            if r.has_valid_pair():
                tm = r.teacher_valid_mask or ()
                signal += sum(1.0 for t in tm if t)
        else:
            signal += abs(float(r.advantage)) * sum(r.action_mask or ())
    if spec.use_opd:
        for r in opd_rows:
            weights = r.token_weight or [1.0] * len(r.target_mask or ())
            signal += sum(abs(float(w)) * float(m) for w, m in zip(weights, r.target_mask or ()))
    return signal


def joint_update(
    backend: TrainingBackend,
    *,
    rl_rows: Sequence[RLRow],
    opd_rows: Sequence[OPDRow],
    spec: MethodSpec,
    lambda_opd: float = 0.01,
    world_size: int = 1,
    normalizers: GlobalNormalizers | None = None,
) -> JointStepReport:
    """One joint optimizer step over one batch.

    Both gradients accumulate before a single ``optimizer_step``
    (``test_joint_step_count``).  Empty OPD is a zero contribution plus a
    recorded reason, never a dummy target.  ``normalizers`` may be pre-computed
    globally (distributed runs all-reduce them once per batch).

    Guide §7.2: when the GLOBAL batch carries no learning signal every rank
    skips the optimizer together; when a rank is locally empty but the global
    batch has signal, the rank still enters ``all_reduce_grads`` (the backend's
    grad_sync_hook zero-fills its missing grads) — no rank ever diverges in its
    collective sequence.
    """
    if spec.method == "aligned_teacher_sft":
        raise NotImplementedCapability(
            "aligned_teacher_sft is a separate SFT pipeline (CE on aligned targets), "
            "not a rename of HarnessOPD; invoke the SFT entry explicitly"
        )
    if spec.use_opd and not getattr(backend, "consumes_opd", False):
        raise NotImplementedCapability(
            f"backend {getattr(backend, 'name', '?')!r} does not consume OPD; "
            "refusing to silently degrade to RL-only"
        )
    if normalizers is None:
        normalizers = GlobalNormalizers.from_rows(rl_rows, opd_rows, world_size=world_size)
    # guide §7.2 rank-uniform gates: the caller passes ALL-REDUCED normalizers
    # on distributed runs, so the GLOBAL token/weight totals decide the branch
    # for EVERY rank.  Using LOCAL row counts here (the pre-fix code) made a
    # rank with no rows early-return and skip the collectives its peers entered
    # — deadlock / NCCL-watchdog gang kill.  ``no_training_signal`` = the
    # GLOBAL batch is empty (uniform); ``zero_net_signal`` = global batch has
    # tokens but every coefficient is zero (uniform via the all-reduced
    # abs-advantage sum, passed through normalizers when the caller computes it).
    effective_rl_tokens = int(normalizers.global_action_tokens)
    effective_opd_weight = float(normalizers.global_opd_weight)
    # the abs-advantage signal (guide §7.2) — from the caller's global stat
    # when provided (distributed), else from local rows (single-process)
    abs_adv = float(getattr(normalizers, "global_abs_advantage_sum", 0.0) or 0.0)
    if abs_adv <= 0.0:
        abs_adv = _local_abs_signal(rl_rows, opd_rows, spec)
    if effective_rl_tokens == 0 and effective_opd_weight == 0:
        return JointStepReport(
            n_rl_rows=len(rl_rows),
            n_opd_rows=len(opd_rows) if spec.use_opd else 0,
            n_optimizer_steps=0,
            rl_metrics={"no_training_signal": 1.0},
            opd_metrics={"no_training_signal": 1.0},
            step_metrics={"optimizer_steps": 0.0},
            skip_reason="no_training_signal",
        )
    # guide §7.2: token counts can be positive while every coefficient is zero
    # (all advantages exactly 0.0, no OPD weight).  Stepping then only lets
    # stale momentum/decay move weights.  The abs-signal is a GLOBAL stat on
    # distributed runs (all-reduced ahead of joint_update); local rows only
    # back-fill it in single-process mode, so every rank branches identically.
    if abs_adv <= 0.0:
        return JointStepReport(
            n_rl_rows=len(rl_rows),
            n_opd_rows=len(opd_rows) if spec.use_opd else 0,
            n_optimizer_steps=0,
            rl_metrics={"zero_net_signal": 1.0},
            opd_metrics={"zero_net_signal": 1.0},
            step_metrics={"optimizer_steps": 0.0},
            skip_reason="zero_net_signal",
        )
    backend.zero_grad()
    rl_metrics: dict[str, float] = {}
    opd_metrics: dict[str, float] = {}
    if spec.opd_as_advantage:
        # guide §4.3/§6.2: ONE signed-advantage loss, ONE optimizer step.  The
        # legacy aligned-target OPD backward is NOT invoked (default
        # legacy_projected_gap_weight=0 — no double counting of the teacher
        # signal).  ``opd_rows`` must be v2 PolicyGradientRowV2 objects here.
        from rsi.opd.records import PolicyGradientRowV2 as _V2

        v2_rows = [r for r in rl_rows if isinstance(r, _V2)]
        legacy_rows = [r for r in rl_rows if not isinstance(r, _V2)]
        if legacy_rows:
            raise ProtocolViolation(
                f"harness_opd_adv_rl received {len(legacy_rows)} legacy RLRow objects — "
                "the v2 method consumes PolicyGradientRowV2 rows only (guide §6.1)"
            )
        if not getattr(backend, "consumes_token_advantage", False):
            raise NotImplementedCapability(
                f"backend {getattr(backend, 'name', '?')!r} lacks token-advantage support; "
                "guide §6.3 requires fail-fast, not silent RL-only degradation"
            )
        if v2_rows:
            rl_metrics = backend.backward_token_adv(v2_rows, normalizers)
    elif spec.use_rl and rl_rows:
        rl_metrics = backend.backward_rl(rl_rows, normalizers)
    if spec.use_opd:
        if opd_rows:
            opd_metrics = backend.backward_opd(opd_rows, normalizers, lambda_opd=lambda_opd)
        else:
            opd_metrics = {"opd_skipped": 1.0, "reason_code": 0.0}  # 0 = no supervised rows
    step_metrics = backend.optimizer_step()
    # guide §7.2: post-sync the gradient can be EXACTLY zero (gaps/outcomes
    # cancel); the backend skipped the optimizer — report it as zero_net_gradient
    # so progress counters and stop gates do not count a phantom update.
    if float(step_metrics.get("skipped_zero_grad", 0.0)) > 0.0:
        return JointStepReport(
            n_rl_rows=len(rl_rows),
            n_opd_rows=len(opd_rows) if spec.use_opd else 0,
            n_optimizer_steps=0,
            rl_metrics=rl_metrics,
            opd_metrics=opd_metrics,
            step_metrics=step_metrics,
            skip_reason="zero_net_gradient",
        )
    return JointStepReport(
        n_rl_rows=len(rl_rows),
        n_opd_rows=len(opd_rows) if spec.use_opd else 0,
        n_optimizer_steps=1,
        rl_metrics=rl_metrics,
        opd_metrics=opd_metrics,
        step_metrics=step_metrics,
    )
