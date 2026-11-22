"""OPD collection pipeline: Teacher fork -> alignment -> scoring -> rows.

Used by both the real distillability probe and the training collector
(``align_teacher_forks`` in the joint-update flow).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from rsi.contracts.errors import EnvironmentError_
from rsi.contracts.events import Event
from rsi.contracts.observation import SnapshotRef
from rsi.contracts.task import PublicTask
from rsi.contracts.trace import DecisionRecord, EpisodeTrace
from rsi.harness.loader import LoadedBank
from rsi.opd.alignment import AlignmentContext, align_decision
from rsi.opd.provenance import collect_fact_refs_by_visibility
from rsi.opd.records import OPDRow, build_opd_row
from rsi.opd.recipes import Recipe
from rsi.opd.scoring import TargetScore, score_aligned_target
from rsi.opd.teacher import TeacherBranch, TeacherForkRunner


def classify_teacher_failure(exc: BaseException) -> str:
    """Coarse bucket for teacher-fork exceptions (guide §2 P1 telemetry).

    ``systemic`` buckets (import/serve/env-adapter failure) are the ones the
    training loop must stop on; per-decision buckets (budget, snapshot) are
    expected operational noise.
    """
    _text = repr(exc).lower()
    if any(k in _text for k in ("import", "modulenotfound", "attributeerror")):
        return "systemic_component_code"
    if "budget" in _text:
        return "budget_exceeded"
    if "snapshot" in _text:
        return "snapshot_unresolvable"
    if any(k in _text for k in ("cuda", "out of memory", "oom")):
        return "systemic_gpu"
    if any(k in _text for k in ("connection", "serve", "infra")):
        return "systemic_serve"
    return "unclassified"


@dataclass
class DecisionAlignmentRecord:
    decision: DecisionRecord
    alignment_route: str
    target_kind: str
    opd_row: OPDRow | None
    teacher_branch_ok: bool
    reject_reason: str | None = None


@dataclass
class OPDCollectionStats:
    total_decisions: int = 0
    triggered_decisions: int = 0
    teacher_fork_success: int = 0
    explicit_maps: int = 0
    native_anchors: int = 0
    skips: int = 0
    runtime_only: int = 0
    legal_targets: int = 0
    teacher_scored_targets: int = 0
    effective_weight_tokens: int = 0
    task_clusters: set[str] = field(default_factory=set)
    supported_clusters: set[str] = field(default_factory=set)
    extra_cost_ms: float = 0.0
    # guide §10: teacher-signal health — where the signal is being lost.
    teacher_fork_failures: int = 0
    reject_reasons: dict[str, int] = field(default_factory=dict)

    def coverage(self) -> dict[str, float]:
        return {
            "legal_targets/all_student_decisions": self.legal_targets / max(1, self.total_decisions),
            "legal_targets/triggered_decisions": self.legal_targets / max(1, self.triggered_decisions),
            "supported_task_clusters/all_task_clusters": (
                len(self.supported_clusters) / max(1, len(self.task_clusters))
            ),
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "total_decisions": self.total_decisions,
            "triggered_decisions": self.triggered_decisions,
            "teacher_fork_success": self.teacher_fork_success,
            "explicit_maps": self.explicit_maps,
            "native_anchors": self.native_anchors,
            "skips": self.skips,
            "runtime_only": self.runtime_only,
            "legal_targets": self.legal_targets,
            "teacher_scored_targets": self.teacher_scored_targets,
            "effective_weight_tokens": self.effective_weight_tokens,
            "task_clusters": len(self.task_clusters),
            "supported_task_clusters": len(self.supported_clusters),
            "extra_cost_ms": self.extra_cost_ms,
            "teacher_fork_failures": self.teacher_fork_failures,
            "reject_reasons": dict(self.reject_reasons),
            "coverage": self.coverage(),
        }


def _resolve_decision_snapshot(env: Any, decision: DecisionRecord) -> Any:
    """Resolve the decision's recorded snapshot ref against the live env.

    Two ref families exist:

    - ``replay:<n>`` (AppWorld/ALFWorld/WebShop): the position is encoded in
      the ref; rebuild the ref at the recorded position and let the adapter's
      fork re-verify the digest against the replay log.
    - content-store refs (toy adapters: ``toy_file:<digest16>``): the ref is
      self-addressed — the digest IS the ref suffix.  Rebuild the ref with
      the FULL digest so the fork's store lookup and digest check both work
      (the pre-fix code zeroed the digest and made every toy teacher fork
      fail closed).

    Legacy empty refs (no snapshot was recorded at all) are a hard error
    (guide §6.3 fail-closed), never a silent fork-at-future-state.
    """
    ref = str(decision.environment_snapshot_ref or "")
    if not ref:
        raise EnvironmentError_(
            f"decision {decision.decision_index} has NO snapshot ref recorded — "
            "cannot verify the teacher fork's starting state (fail-closed)"
        )
    if ref.startswith("replay:"):
        try:
            n = int(ref.split(":", 1)[1])
        except ValueError as e:
            raise EnvironmentError_(
                f"decision {decision.decision_index} snapshot ref unresolvable: {ref!r}"
            ) from e
        return SnapshotRef(ref_id=f"replay:{n}", digest="", kind="replay_prefix")
    # content-store ref: "<kind>:<digest[:16]>" — the digest IS self-carried.
    # The recorded digest in DecisionRecord-era refs is the FULL digest only
    # if the adapter stored it; the ref suffix is the first 16 hex chars of
    # the full digest, and the toy store keys by ref_id (which contains the
    # suffix), so pass ref_id verbatim.  For the digest check, resolve the
    # full digest from the adapter's store when it exposes one.
    full_digest = ""
    store = getattr(env, "_store", None)
    if store is not None and hasattr(store, "_snaps"):
        snapped = store._snaps.get(ref)
        if snapped is not None:
            from rsi.contracts.common import digest_of

            full_digest = digest_of(snapped)
    return SnapshotRef(ref_id=ref, digest=full_digest, kind="replay_prefix")


def collect_opd_rows(
    *,
    policy: Any,
    teacher_policy: Any,
    env: Any,
    bank: LoadedBank,
    task: PublicTask,
    trace: EpisodeTrace,
    recipes: Sequence[Recipe] = (),
    uncertain_realizability: str = "skip",
    max_targets_per_decision: int = 1,
    max_shadow_events: int = 8,
    teacher_runner: TeacherForkRunner | None = None,
    sample_decisions: Sequence[int] | None = None,
    context_policy: Any | None = None,
) -> tuple[list[DecisionAlignmentRecord], OPDCollectionStats]:
    """Align Teacher branches for the decisions of one Student trace.

    ``context_policy`` (guide §2 P0, collector.py) must be the STUDENT's real
    runtime context policy: a teacher branch rendering under a DEFAULT
    ContextPolicy silently diverges from the confirmed-H0 profile the student
    actually saw, so every gap it produces is measured against the wrong
    prefix.  Caller omission is a hard error, not a silent default.
    """
    runner = teacher_runner or TeacherForkRunner(
        env_factory=type(env),
        policy=policy,
        bank=bank,
        max_shadow_events=max_shadow_events,
        context_policy=context_policy,
        sampling=getattr(teacher_runner, "sampling", None) if teacher_runner else None,
        budgets=getattr(teacher_runner, "budgets", None) if teacher_runner else None,
    )
    stats = OPDCollectionStats()
    out: list[DecisionAlignmentRecord] = []
    catalog = env.tool_catalog()
    ctx = AlignmentContext(
        catalog=catalog,
        state_view={},
        uncertain_realizability=uncertain_realizability,
        max_targets_per_decision=max_targets_per_decision,
    )
    decisions = list(trace.decisions)
    wanted = set(sample_decisions) if sample_decisions is not None else None

    for i, decision in enumerate(decisions):
        stats.total_decisions += 1
        if wanted is not None and i not in wanted:
            continue
        stats.triggered_decisions += 1
        stats.task_clusters.add(task.group_id)
        # PR-06 (guide §6.2/6.3): the teacher branch must start from the
        # decision's OWN snapshot and its OWN public prefix.  The pre-fix
        # code called ``env.snapshot()`` AFTER the rollout finished (the
        # future state) and passed ``trace.events`` in full (the future
        # history) — both leaks the future into the teacher's starting
        # context and invalidate the same-state supervision claim.
        if decision.public_event_end is None or int(decision.public_event_end) < 0:
            # legacy record without the boundary: unverifiable prefix → skip
            stats.skips += 1
            out.append(
                DecisionAlignmentRecord(
                    decision=decision,
                    alignment_route="skip",
                    target_kind="none",
                    opd_row=None,
                    teacher_branch_ok=False,
                    reject_reason="no_public_event_end_recorded",
                )
            )
            continue
        public_end = int(decision.public_event_end)
        student_prefix_events = tuple(trace.events[:public_end])
        # Teacher fork at this decision's snapshot.
        try:
            snapshot = _resolve_decision_snapshot(env, decision)
            branch = runner.run_branch(
                base_env=env,
                snapshot_ref=snapshot,
                task=task,
                student_events=student_prefix_events,
                decision_index=i,
            )
        except Exception as fork_exc:  # noqa: BLE001 - recorded per decision...
            # guide §2 P1: "teacher fork failed" used to be a catch-all that
            # let a SYSTEMICALLY dead teacher (import broken, env adapter
            # crash, model serve down) keep silently burning full training
            # steps with zero OPD.  Classify + count; the training entry
            # reads teacher_systemic_failure_rate and stops when the guide's
            # §11.4 threshold (stop_on_systemic_failure) is exceeded.
            stats.skips += 1
            stats.teacher_fork_failures += 1
            _reason = classify_teacher_failure(fork_exc)
            out.append(
                DecisionAlignmentRecord(
                    decision=decision,
                    alignment_route="skip",
                    target_kind="none",
                    opd_row=None,
                    teacher_branch_ok=False,
                    reject_reason=f"teacher_fork_failed:{_reason}",
                )
            )
            continue
        stats.teacher_fork_success += 1
        stats.extra_cost_ms += branch.cost.wall_ms

        student_events = student_prefix_events  # exact public prefix at decision i
        student_refs, _ = collect_fact_refs_by_visibility(student_events)
        facts = {r: r for r in student_refs}
        alignment = align_decision(
            teacher_events=branch.events,
            student_events=student_events,
            student_pre_state_digest=decision.public_view_digest,
            ctx=ctx,
            recipes=recipes,
            recipe_step_index=0,
            visible_facts=facts,
        )
        if alignment.route == "explicit_map":
            stats.explicit_maps += 1
        elif alignment.route == "native_anchor":
            stats.native_anchors += 1
        elif alignment.route == "runtime_only":
            stats.runtime_only += 1
        else:
            stats.skips += 1

        if alignment.target_action is None:
            out.append(
                DecisionAlignmentRecord(
                    decision=decision,
                    alignment_route=alignment.route,
                    target_kind=alignment.target_kind,
                    opd_row=None,
                    teacher_branch_ok=True,
                    reject_reason=alignment.reject_reason,
                )
            )
            continue

        score = score_aligned_target(
            policy=policy,
            teacher_policy=teacher_policy,
            task=task,
            catalog=catalog,
            # PR-09 (guide §8.1): score under the teacher's TARGET-CAUSAL
            # prefix only.  The full branch.events includes the target action's
            # own execution feedback — scoring against it let the teacher
            # "see the answer" and inflated the gap gate.
            teacher_prefix_events=branch.pre_target_events,
            student_prompt_text="",  # exact ids from the record are used below
            alignment=alignment,
            student_prompt_token_ids=decision.student_prompt_token_ids,
            # guide §5.2 item 6: score under the branch's REAL decision-time
            # prompt (H0 base + bank guidance) instead of the synthetic view.
            teacher_decision_prompt_token_ids=branch.decision_prompt_token_ids or None,
        )
        if score is None:
            stats.skips += 1
            out.append(
                DecisionAlignmentRecord(
                    decision=decision,
                    alignment_route=alignment.route,
                    target_kind=alignment.target_kind,
                    opd_row=None,
                    teacher_branch_ok=True,
                    reject_reason="no_legal_teacher_scoring_view",
                )
            )
            continue

        stats.legal_targets += 1
        stats.teacher_scored_targets += 1
        stats.effective_weight_tokens += len(score.target_token_ids)
        stats.supported_clusters.add(task.group_id)
        row = build_opd_row(decision, score, alignment)
        out.append(
            DecisionAlignmentRecord(
                decision=decision,
                alignment_route=alignment.route,
                target_kind=score.target_kind,
                opd_row=row,
                teacher_branch_ok=True,
            )
        )
    return out, stats
