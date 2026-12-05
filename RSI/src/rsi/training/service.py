"""CLI service for HarnessOPD internalization (`rsi.cli train`).

All-teacher / zero-student wiring: Student rollouts run **H0 only** (empty
bank); Teacher branches run **H0 + the champion bank** inside the collector.

Three execution modes:

- **distributed** (torchrun, WORLD_SIZE>1): every rank collects its shard of
  the on-policy batch on its own GPU, all_reduces global normalizers / mean
  reward / SUM gradients, and takes one identical optimizer step (LoRA-only).
- **pool** (single node, RSI_PANEL_WORKERS>=2): one trainer process +
  pinned-GPU rollout workers (batch-snapshot LoRA state exported per batch).
- **serial**: in-process collection (tests / smoke).

Main path trains a **cumulative LoRA adapter** (base frozen) — full-parameter
AdamW on a 9B model does not fit one 80GB device.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

from rsi.config import CampaignConfig
from rsi.contracts.common import digest_of
from rsi.contracts.errors import ProtocolViolation
from rsi.harness.loader import load_bank_ref, load_empty_bank
from rsi.providers.factory import build_policy
from rsi.training.backend import GlobalNormalizers
from rsi.training.checkpoint import CheckpointIdentity, save_checkpoint
from rsi.training.export import export_adapter
from rsi.training.joint import JointStepReport, MethodSpec, joint_update


# Round plan §5.3: fixed probe text for the startup/teardown identity
# preflights — an ALFWorld-shaped instruction so the probe lands on
# in-distribution tokens where a parent adapter has real effect.
_ROUND_PROBE_TEXT = (
    "Round-start identity probe: you must find a clean cup, "
    "heat it in the microwave, and put it on the desk."
)


def _build_backend(cfg: CampaignConfig, policy: Any, device: str | None = None):
    training = cfg.section("training")
    backend_name = str(training.get("backend", "hf_reference"))
    opd_cfg = cfg.section("opd")
    lambda_opd = float(opd_cfg.get("lambda", 0.01))
    gate_beta = float(opd_cfg.get("gate_beta", 5.0))
    lr = float(training.get("learning_rate", 1e-4))
    # guide §9.1: explicit optimizer/regularization identity (the implicit
    # AdamW weight_decay=0.01 was an undeclared regularizer).
    weight_decay = float(training.get("weight_decay", 0.0))
    max_grad_norm = float(training.get("max_grad_norm", 1.0))
    # guide §4.2: OPD-as-advantage coefficients (alpha first 0.05; legacy CE
    # lambda is NOT reused — no double counting of the teacher signal).
    alpha_adv = float(training.get("alpha_adv", opd_cfg.get("alpha_adv", 0.05)))
    # guide §11.2: the first-pass arms run WITHOUT the reference term —
    # reference_beta defaults to 0.0 and the collector doesn't score a
    # reference policy.  A declared beta>0 run must score reference logprobs
    # (opt-in), otherwise build_advantage blocks the batch.
    reference_beta = float(training.get("reference_beta", 0.0))
    gap_clip = float(training.get("gap_clip", opd_cfg.get("gap_clip", 2.0)))
    advantage_center = bool(training.get("advantage_center", opd_cfg.get("advantage_center", False)))
    advantage_whiten = bool(training.get("advantage_whiten", opd_cfg.get("advantage_whiten", False)))
    # collapse postmortem knob (T2/T3 all collapsed at step 4 under token_sum)
    opd_normalize = str(training.get("opd_normalize", opd_cfg.get("opd_normalize", "token_sum")))
    # P2 §5.2: λ of the paired bank term L_H (0 = outcome-only, the Only-RL
    # math; the old alpha_adv-folded single-term form is retired).
    aux_weight = float(training.get("aux_weight", 0.0))
    # M2: family-conditional aux (empty/unset = uniform, legacy behavior)
    aux_task_id_prefixes = tuple(
        str(x) for x in (training.get("aux_task_id_prefixes") or [])
    )
    decision_dump_dir = str(training.get("decision_dump_dir", ""))
    # Round plan §5.2: capability-prefix gating on the aux numerator (g_i).
    # Off = legacy ungated runs (rows must carry capability_applies == -1/0/1
    # and 0/1 rows are rejected as a contract violation — see hf_reference).
    aux_capability_gated = bool(training.get("aux_capability_gated", False))
    # Plan v2 §5.2: auxiliary mode + train arm (validated again in the backend
    # __post_init__ — construction is the enforcement point).
    auxiliary_mode = str(training.get("auxiliary_mode", "paired_differential") or "paired_differential")
    _hp_cfg = training.get("harness_plan") or {}
    train_arm = str(_hp_cfg.get("train_arm", "") or "") if _hp_cfg else ""
    if backend_name == "hf_reference":
        from rsi.training.hf_reference import HFReferenceBackend

        model = getattr(policy, "model", None)
        if model is None:
            raise ProtocolViolation("hf_reference backend requires a policy with a torch model")
        kwargs = dict(
            lambda_opd=lambda_opd,
            gate_beta=gate_beta,
            lr=lr,
            source_policy=policy,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            alpha_adv=alpha_adv,
            reference_beta=reference_beta,
            gap_clip=gap_clip,
            advantage_center=advantage_center,
            advantage_whiten=advantage_whiten,
            opd_normalize=opd_normalize,
            aux_weight=aux_weight,
            aux_task_id_prefixes=aux_task_id_prefixes,
            decision_dump_dir=decision_dump_dir,
            aux_capability_gated=aux_capability_gated,
            auxiliary_mode=auxiliary_mode,
            train_arm=train_arm,
        )
        if device:
            kwargs["device"] = device
        return HFReferenceBackend(model=model, **kwargs)
    if backend_name == "torch_fsdp2":
        from rsi.training.fsdp2_backend import FSDP2Backend

        model = getattr(policy, "model", None)
        if model is None:
            raise ProtocolViolation("torch_fsdp2 backend requires a policy with a torch model")
        return FSDP2Backend(model=model, lambda_opd=lambda_opd, gate_beta=gate_beta, lr=lr)
    raise ProtocolViolation(f"unknown training backend {backend_name!r}")


def _apply_lora_if_configured(cfg: CampaignConfig, policy: Any) -> dict[str, Any]:
    """Cumulative-adapter main path: attach LoRA and freeze the base model.

    P1 §4: the init RNG is seeded from cfg.seed BEFORE apply_lora so every
    arm with the same training seed starts from IDENTICAL adapter coordinates
    (broadcast after this only guards rank-local drift).  The init digest is
    recorded and must match across arms — it is the init-identity evidence."""
    training = cfg.section("training")
    if str(training.get("adapter_mode", "cumulative")) != "cumulative":
        return {"lora": False}
    import torch as _torch

    from rsi.training.lora import (
        LoRAConfig,
        apply_lora,
        freeze_non_lora_,
        lora_init_digest,
        lora_param_count,
    )

    _init_seed = int(cfg.seed) * 7919 + 13
    _torch.manual_seed(_init_seed)
    lora_cfg = dict(training.get("lora") or {})
    cfg_lora = LoRAConfig(
        rank=int(lora_cfg.get("rank", 32)),
        alpha=float(lora_cfg.get("alpha", 64)),
        target_suffixes=tuple(lora_cfg.get("target_suffixes") or LoRAConfig().target_suffixes),
    )
    replaced = apply_lora(policy.model, cfg_lora)
    if not replaced:
        raise ProtocolViolation("LoRA found no matching Linear modules — check target_suffixes")
    n_trainable = freeze_non_lora_(policy.model)
    # 27B memory fix (2026-11-28, 5gpao attempts 1-4 OOM postmortem): the 27B
    # backward pass in backward_token_adv holds the full activation graph of a
    # ~4k-token sequence through the 27B backbone (~25G) on top of the 52G bf16
    # weights — 77.16G allocated when log_softmax asked for 1.21G more and the
    # 79.19G card said no.  Gradient checkpointing drops the graph to layer
    # boundaries (~2-3G); no_grad paths (teacher scoring, sample()) are
    # unaffected — checkpointing only engages when grad mode is on.  Auto-on
    # for models >=10B total params so the 9B path stays byte-identical;
    # RSI_TRAIN_GRAD_CKPT=force|off overrides the size rule.
    import os as _os

    _ckpt_env = str(_os.environ.get("RSI_TRAIN_GRAD_CKPT", "")).strip().lower()
    _n_total = sum(p.numel() for p in policy.model.parameters())
    if _ckpt_env == "force":
        _want_ckpt = True
    elif _ckpt_env == "off":
        _want_ckpt = False
    else:
        _want_ckpt = _n_total >= 10_000_000_000
    if _want_ckpt and hasattr(policy.model, "gradient_checkpointing_enable"):
        policy.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        print(f"[lora] gradient checkpointing ON (total params {_n_total/1e9:.1f}B, "
              "27B activation memory fix)", flush=True)
    else:
        print(f"[lora] gradient checkpointing off (total params {_n_total/1e9:.1f}B, "
              f"env={_ckpt_env or 'auto'})", flush=True)
    return {
        "lora": True,
        "rank": cfg_lora.rank,
        "alpha": cfg_lora.alpha,
        "n_modules": len(replaced),
        "n_trainable_tensors": n_trainable,
        "n_trainable_params": lora_param_count(policy.model),
        "target_suffixes": list(cfg_lora.target_suffixes),
        "init_seed": _init_seed,
        "init_adapter_digest": lora_init_digest(policy.model),
    }


def _build_episode_specs(cfg: CampaignConfig, step: int, total: int) -> list[dict[str, Any]]:
    """Deterministic global episode list of exactly ``total`` specs.

    Identical on all ranks (same seed) and shardable with no idle ranks:
    domains round-robin, tasks cycle through each shuffled pool.
    """
    from rsi.environments.registry import global_registry

    registry = global_registry()
    domains = list(cfg.section("suite").get("domains") or [])
    pools: dict[str, list[Any]] = {}
    for domain in domains:
        provider = registry.get(domain).task_provider_factory()
        pool = list(provider.public_tasks("work_train"))
        if pool:
            pools[domain] = pool
    if not pools or total <= 0:
        return []
    rng = random.Random(cfg.seed * 1000 + step)
    order = {d: [i for i in range(len(pools[d]))] for d in pools}
    for d in order:
        rng.shuffle(order[d])
    cursor = {d: 0 for d in pools}
    cycle = sorted(pools)  # deterministic domain round-robin
    specs: list[dict[str, Any]] = []
    k = 0
    while len(specs) < total:
        d = cycle[k % len(cycle)]
        k += 1
        idxs = order[d]
        j = idxs[cursor[d] % len(idxs)]
        cursor[d] += 1
        specs.append(
            {
                "domain": d,
                "task_id": pools[d][j].task_id,
                "seed": cfg.seed + 1000 * step + len(specs),
            }
        )
    return specs


def _resolve_round_plan(
    training_cfg: Any,
    policy_cfg: Any,
    *,
    cli_bank_ref: str = "",
    cli_bank: Any = None,
) -> dict[str, Any]:
    """Round plan §3/§4: one-shot ROLE RESOLUTION at startup.

    ``teacher_sync`` (policy cfg): ``"frozen_initial"`` (legacy frozen-base
    teacher) or ``"frozen_round_start"`` (§5.3 scoped snapshot teacher).

    ``harness_plan`` (training cfg): when present it — not the CLI bank —
    decides the STUDENT's rollout bank (the residual R_r), the GUIDED
    teacher view (the selected capability's overlay only), and the
    capability id recorded on every v2 row.  A conflicting CLI bank is
    REFUSED (digest comparison): a run whose rollout bank is ambiguous
    cannot satisfy the §6 identity audits.  A gated run without
    ``training.aux_weight`` is refused outright — the paired aux term would
    silently contribute 0 (WebShop 27B missing-key incident class).

    Returns ``{"teacher_sync", "teacher_mode", "harness_plan_on",
    "student_bank", "teacher_overlay_bank", "capability_id"}``; the two bank
    slots are ``None`` (keep legacy defaults) unless the harness plan is on.
    """
    teacher_sync = str(policy_cfg.get("teacher_sync", "frozen_initial") or "frozen_initial")
    if teacher_sync not in ("frozen_initial", "frozen_round_start"):
        raise ProtocolViolation(
            f"policy.teacher_sync {teacher_sync!r} unknown (expected "
            "'frozen_initial' or 'frozen_round_start' — plan §5.3)"
        )
    plan: dict[str, Any] = {
        "teacher_sync": teacher_sync,
        "teacher_mode": "frozen_round_start" if teacher_sync == "frozen_round_start" else "frozen_residual_disable",
        "harness_plan_on": False,
        "student_bank": None,
        "teacher_overlay_bank": None,
        "teacher_plain_bank": None,
        "capability_id": "",
        "train_arm": "",
        "auxiliary_mode": "paired_differential",
    }
    # Plan v2 §5.2: the auxiliary mode + train arm are resolved BEFORE the
    # harness-plan early return so a mode declared without a plan is caught.
    auxiliary_mode = str(training_cfg.get("auxiliary_mode", "paired_differential") or "paired_differential")
    if auxiliary_mode not in ("paired_differential", "sampled_teacher_gap"):
        raise ProtocolViolation(
            f"training.auxiliary_mode {auxiliary_mode!r} unknown (expected "
            "'paired_differential' or 'sampled_teacher_gap' — plan v2 §5.2)"
        )
    plan["auxiliary_mode"] = auxiliary_mode
    harness_plan_cfg = training_cfg.get("harness_plan") or {}
    if not harness_plan_cfg:
        if auxiliary_mode != "paired_differential":
            raise ProtocolViolation(
                "auxiliary_mode=sampled_teacher_gap requires training.harness_plan — "
                "the two teacher views (min base + capability overlay) are rendered "
                "by the harness-plan collector path (plan v2 §5.2)"
            )
        return plan
    plan["harness_plan_on"] = True
    student_ref = str(harness_plan_cfg.get("student_bank", "") or "")
    overlay_ref = str(harness_plan_cfg.get("teacher_overlay_bank", "") or "")
    capability_id = str(harness_plan_cfg.get("selected_capability_id", "") or "")
    if not student_ref or not overlay_ref or not capability_id:
        raise ProtocolViolation(
            "harness_plan requires student_bank + teacher_overlay_bank + "
            "selected_capability_id (plan §5.1) — the residual rollout bank, "
            "the hint-only overlay and the capability id must all be explicit"
        )
    student_bank = load_bank_ref(student_ref)  # residual R_r drives rollouts
    plan["teacher_overlay_bank"] = load_bank_ref(overlay_ref)
    # Plan v2 §5.2 three-arm routing.  train_arm is only meaningful (and only
    # allowed) under sampled_teacher_gap: A = outcome-only (aux_weight must be
    # 0.0), B = min-teacher gap, C = q-teacher gap (aux_weight must be > 0).
    # B consumes the PLAIN (min) teacher score, C the GUIDED (q) score; both
    # scores are collected on the same gated set, so D_global is shared.
    train_arm = str(harness_plan_cfg.get("train_arm", "") or "")
    teacher_base_ref = str(harness_plan_cfg.get("teacher_base_bank", "") or "")
    _aux_w = float(training_cfg.get("aux_weight", 0.0))
    if auxiliary_mode == "sampled_teacher_gap":
        if train_arm not in ("A", "B", "C"):
            raise ProtocolViolation(
                f"auxiliary_mode=sampled_teacher_gap requires harness_plan.train_arm "
                f"'A'|'B'|'C', got {train_arm!r} (plan v2 §5.2)"
            )
        if train_arm == "A" and _aux_w != 0.0:
            raise ProtocolViolation(
                f"train_arm='A' is outcome-only: aux_weight must be 0.0, got {_aux_w!r}"
            )
        if train_arm in ("B", "C") and _aux_w <= 0.0:
            raise ProtocolViolation(
                f"train_arm={train_arm!r} consumes the teacher gap term: aux_weight "
                f"must be > 0 (plan v2 §5.2: 0.01), got {_aux_w!r}"
            )
        if teacher_base_ref:
            # B2-style override: the min-teacher (x_0) prefix renders from this
            # bank instead of the student's rollout bank.  B1 leaves it unset
            # (min teacher == student's residual view).
            plan["teacher_plain_bank"] = load_bank_ref(teacher_base_ref)
    else:
        if train_arm or teacher_base_ref:
            raise ProtocolViolation(
                "harness_plan.train_arm / harness_plan.teacher_base_bank are only "
                "meaningful under auxiliary_mode=sampled_teacher_gap (plan v2 "
                "§5.2) — refusing a silently miscombined legacy config"
            )
    plan["train_arm"] = train_arm
    # WebShop 27B missing-key incident class: a gated run without
    # training.aux_weight makes L_H structurally dead (silent 0 signal).
    if "aux_weight" not in training_cfg:
        raise ProtocolViolation(
            "harness_plan is enabled but training.aux_weight is MISSING — the "
            "paired aux term would silently contribute 0 (WebShop 27B "
            "missing-key incident); set aux_weight explicitly (plan §5.2: 0.01)"
        )
    # plan §4: refuse a conflicting CLI bank override — the CLI --bank must
    # name the SAME bank the student actually rolls out under.
    if cli_bank_ref and cli_bank is not None and getattr(cli_bank, "bank_digest", "") != student_bank.bank_digest:
        raise ProtocolViolation(
            f"CLI bank {cli_bank_ref!r} (digest {getattr(cli_bank, 'bank_digest', '')[:12]}) conflicts with "
            f"harness_plan.student_bank (digest {student_bank.bank_digest[:12]}) — "
            "under harness_plan the CLI bank must be the residual rollout bank "
            "or omitted; ambiguous rollout-bank identity is refused"
        )
    plan["student_bank"] = student_bank
    plan["capability_id"] = capability_id
    return plan


def run_train(cfg: CampaignConfig, *, bank_ref: str, policy: Any | None = None, out_dir: Path | None = None) -> dict[str, Any]:
    from rsi.training.distributed import (
        DistInfo,
        all_reduce_grads,
        all_reduce_sum,
        barrier,
        broadcast_object,
        broadcast_trainable_parameters,
        init_from_env,
        shard_items,
        verify_rank_consistency,
    )

    dist_info: DistInfo = init_from_env()
    _cfg_path = str(cfg.config_path)  # spawn children reload this exact config
    bank = load_bank_ref(bank_ref)  # Teacher bank (H0 + Bk) == "all teacher"
    student_bank = load_empty_bank()  # "zero student": H0 only

    # ---------------------------------------------------------------
    # Round plan §3/§4: one-shot ROLE RESOLUTION at startup (see
    # _resolve_round_plan — single source of truth, unit-tested).
    # ---------------------------------------------------------------
    _training_cfg_early = cfg.section("training")
    _round_plan = _resolve_round_plan(
        _training_cfg_early, cfg.section("policy"), cli_bank_ref=bank_ref, cli_bank=bank
    )
    _teacher_sync = _round_plan["teacher_sync"]
    _teacher_mode = _round_plan["teacher_mode"]
    _harness_plan_on = _round_plan["harness_plan_on"]
    _teacher_overlay_bank = _round_plan["teacher_overlay_bank"]
    _selected_capability_id = _round_plan["capability_id"]
    _auxiliary_mode = _round_plan["auxiliary_mode"]
    _train_arm = _round_plan["train_arm"]
    _teacher_plain_bank = _round_plan["teacher_plain_bank"]
    if _harness_plan_on:
        student_bank = _round_plan["student_bank"]
    # PR-09 (guide §8.2): build the runtime parts ONCE, before the execution-
    # mode branches.  The distributed branch previously referenced
    # ``runtime_cfg`` / ``_parts`` assigned only in the serial branch — an
    # UnboundLocalError on the first distributed episode, which the branch's
    # broad ``except Exception`` converted into a silent reward-0 stream.
    # Pool workers rebuild from the same raw section and must verify the
    # contract digest matches (collector_parallel does the digest check).
    runtime_cfg = cfg.section("runtime")
    from rsi.runtime.factory import build_runtime_parts

    runtime_parts = build_runtime_parts(runtime_cfg)
    policy = (
        policy
        if policy is not None
        else build_policy(cfg, device=dist_info.device if dist_info.is_distributed else os.environ.get("RSI_TRAIN_DEVICE") or None)
    )
    # PR-05 (guide §5.1): the formal-training gate.  A bank is not a teacher
    # merely because an evolve run produced it — require a READY readiness
    # artifact bound to the CURRENT identities before any optimizer step.
    # r2 fix: the gate must run AFTER the policy exists (it binds
    # policy.policy_artifact.policy_id) — r1/r2 died on gate-before-policy
    # ordering (UnboundLocalError registry, then NoneType.policy_artifact).
    training_cfg_gate = cfg.section("training")
    if bool(training_cfg_gate.get("require_teacher_readiness", False)):
        from rsi.opd.readiness import check_readiness_for_training, load_readiness

        readiness_ref = training_cfg_gate.get("readiness_ref")
        readiness = load_readiness(readiness_ref) if readiness_ref else None
        if readiness is not None and readiness.domain not in (None, "", "*"):
            _gate_domains = list(cfg.section("suite").get("domains") or [])
            if _gate_domains and readiness.domain not in _gate_domains:
                raise ProtocolViolation(
                    f"readiness artifact covers domain {readiness.domain!r} but the "
                    f"training config targets {_gate_domains!r}"
                )
        _gate_env_digest = ""
        _gate_domains2 = list(cfg.section("suite").get("domains") or [])
        if _gate_domains2:
            from rsi.contracts.common import digest_of as _d
            from rsi.environments.registry import global_registry as _gr

            _gate_env_digest = _d(
                _gr().get(_gate_domains2[0]).adapter_factory().environment_identity()
            )
        problems = check_readiness_for_training(
            readiness=readiness,
            bank_digest=bank.bank_digest,
            policy_digest=policy.policy_artifact.policy_id,
            runtime_contract_digest=runtime_parts.profile.digest(),
            environment_digest=_gate_env_digest,
        )
        if problems:
            raise ProtocolViolation(
                "teacher readiness gate FAILED — formal OPD training refused:\n- "
                + "\n- ".join(problems)
            )
    lora_info = _apply_lora_if_configured(cfg, policy)
    # guide §7.1 (P0): LoRA A is kaiming-initialized per rank on the local RNG —
    # identical seeds are not trusted; broadcast rank0's trainable tensors so
    # every rank starts from IDENTICAL coordinates before the first rollout.
    if lora_info.get("lora"):
        broadcast_trainable_parameters(policy.model, dist_info)

    # ---------------------------------------------------------------
    # Round plan §5.3: resolve the round-start PARENT before the optimizer
    # exists.  Load the init adapter into the fresh LoRA wrappers (A/B2),
    # re-broadcast so every rank holds identical parent coordinates, then
    # take the read-only CPU snapshot that locks the frozen teacher identity
    # for the whole round.  The snapshot holds CLONES — it is structurally
    # outside the optimizer's parameter list; the teacher switches to it via
    # a scoped swap that restores the live tensors bit-exact afterwards.
    # ---------------------------------------------------------------
    _init_adapter_ref = str(cfg.section("training").get("init_adapter", "") or "")
    _init_adapter_info: dict[str, Any] = {}
    if _init_adapter_ref:
        if not lora_info.get("lora"):
            raise ProtocolViolation(
                "training.init_adapter requires LoRA wrappers (plan §5.3) — a parent "
                "adapter cannot be loaded into a non-LoRA policy"
            )
        from rsi.training.lora import load_init_adapter as _load_init_adapter

        _init_path = Path(_init_adapter_ref)
        if not _init_path.is_absolute():
            _init_path = cfg.resolve_path(_init_adapter_ref)
        _init_adapter_info = _load_init_adapter(policy.model, _init_path, strict=True)
        broadcast_trainable_parameters(policy.model, dist_info)
        if dist_info.is_main:
            print(
                f"[round] init adapter loaded: {_init_path} "
                f"(digest {_init_adapter_info.get('digest', '')[:16]}, "
                f"{_init_adapter_info.get('keys', 0)} tensors)",
                flush=True,
            )

    _round_start_snapshot = None
    if _teacher_mode == "frozen_round_start":
        from rsi.training.lora import RoundStartSnapshot, capture_round_start_snapshot

        if _init_adapter_ref:
            _round_start_snapshot = capture_round_start_snapshot(policy.model)
        else:
            # plan §5.3: the base round (B1) uses the EMPTY snapshot — the
            # teacher is the frozen BASE, so scoring disables the residual
            # instead of swapping tensors.  Capturing the freshly-initialized
            # LoRA here would silently score a wrong parent identity.
            _round_start_snapshot = RoundStartSnapshot(state={}, digest="empty", n_tensors=0)
        if dist_info.is_main:
            print(
                f"[round] round-start teacher snapshot: digest={_round_start_snapshot.digest[:16]} "
                f"n_tensors={_round_start_snapshot.n_tensors} (empty = frozen base)",
                flush=True,
            )

    # plan §5.3 startup preflight (runs every process start, incl. restarts —
    # at this point the live model is ALWAYS the round-start state): on a
    # fixed probe input the LIVE student and the teacher scope must agree.
    # For rounds that LOAD a parent adapter (A/B2) the teacher must also
    # DIFFER from the residual-disabled base — an exact match means the
    # adapter load silently no-oped (path cross-wiring class).
    if _round_start_snapshot is not None and lora_info.get("lora"):
        import torch as _pf_torch

        from rsi.training.lora import (
            restore_lora_residual_states as _pf_restore,
            round_start_teacher_scope as _pf_scope,
            set_lora_residual_enabled as _pf_disable,
        )

        _probe_ids = [int(t) for t in policy.encode(_ROUND_PROBE_TEXT)][:64]
        if len(_probe_ids) < 4:
            raise ProtocolViolation("round-start preflight probe tokenized to <4 ids")

        def _pf_logprob() -> float:
            _m = policy.model
            _dev = next(_m.parameters()).device
            _t = _pf_torch.tensor([_probe_ids], device=_dev)
            _was_training = bool(_m.training)
            _m.eval()
            try:
                with _pf_torch.no_grad():
                    _out = _m(input_ids=_t)
                _logits = _out.logits[0, :-1, :].float()
                _lp = _pf_torch.log_softmax(_logits, dim=-1)
                _tgt = _t[0, 1:]
                return float(_lp.gather(-1, _tgt.unsqueeze(-1)).squeeze(-1).sum().item())
            finally:
                if _was_training:
                    _m.train()

        _student_pf_lp = _pf_logprob()
        with _pf_scope(policy.model, _round_start_snapshot):
            _teacher_pf_lp = _pf_logprob()
        if abs(_student_pf_lp - _teacher_pf_lp) > 1e-6:
            raise ProtocolViolation(
                f"round-start identity preflight FAILED: student logprob {_student_pf_lp:.6f} != "
                f"teacher-scope logprob {_teacher_pf_lp:.6f} on the fixed probe — the snapshot "
                "does not reproduce the round-start student (plan §5.3)"
            )
        _teacher_vs_base_delta = ""
        if _init_adapter_ref:
            _prev_res = _pf_disable(policy.model, False)
            try:
                _base_pf_lp = _pf_logprob()
            finally:
                _pf_restore(policy.model, _prev_res)
            if abs(_teacher_pf_lp - _base_pf_lp) <= 1e-9:
                raise ProtocolViolation(
                    "round-start preflight: the loaded parent adapter has EXACTLY the "
                    "base model's logprob on the probe — init_adapter load is a silent "
                    "no-op (path cross-wiring class, plan §5.3); refusing to train"
                )
            _teacher_vs_base_delta = f", teacher-vs-base delta={abs(_teacher_pf_lp - _base_pf_lp):.4f}"
        if dist_info.is_main:
            print(
                f"[round] preflight PASS: student==teacher-scope lp={_student_pf_lp:.6f}"
                f"{_teacher_vs_base_delta}",
                flush=True,
            )

    backend = _build_backend(cfg, policy, device=dist_info.device if dist_info.is_distributed else None)
    spec = MethodSpec.resolve(str(cfg.section("training").get("method", "harness_opd_rl")))
    if spec.gate_mode == "none":
        backend.gate_mode = "none"
    if spec.opd_as_advantage:
        _lambda = float(cfg.section("opd").get("lambda", 0.01))
        _legacy_w = float(cfg.section("opd").get("legacy_projected_gap_weight", 0.0))
        if _lambda != 0.0 or _legacy_w != 0.0:
            raise ProtocolViolation(
                f"training.method={spec.method} forbids the legacy aligned-target loss: "
                f"opd.lambda={_lambda} legacy_projected_gap_weight={_legacy_w} — both must "
                "be 0 or the same teacher signal is double-counted (guide §9.2)"
            )
    if _harness_plan_on and not spec.opd_as_advantage:
        raise ProtocolViolation(
            "harness_plan requires an opd_as_advantage method (paired v2 path, "
            f"plan §5.1) — method {spec.method!r} has no paired scoring path"
        )
    if dist_info.is_distributed:
        backend.grad_sync_hook = lambda: all_reduce_grads(policy.model, dist_info)

    runs_root = cfg.resolve_path(str(cfg.section("execution").get("runs_root", "runs")))
    assert runs_root is not None
    run_dir = Path(out_dir) if out_dir else runs_root / cfg.campaign_id / "train"
    if dist_info.is_main:
        run_dir.mkdir(parents=True, exist_ok=True)

    from rsi.environments.registry import global_registry

    registry = global_registry()
    # PR-09 (guide §8.4): checkpoints previously wrote EMPTY
    # runtime_contract_digest / environment_digest — an unversionable
    # checkpoint identity.  Compute both from the real runtime parts and the
    # first configured domain's environment identity.
    from rsi.runtime.loop import build_runtime_contract

    _domains = list(cfg.section("suite").get("domains") or [])
    _env_identity = registry.get(_domains[0]).adapter_factory().environment_identity() if _domains else {}
    runtime_contract_digest = digest_of(
        {
            "runtime_parts": {
                "max_actions": runtime_parts.budgets.max_actions,
                "max_new_tokens": runtime_parts.sampling.max_new_tokens,
                "temperature": runtime_parts.sampling.temperature,
                "max_chars": runtime_parts.context_policy.max_chars,
                "profile": runtime_parts.profile.digest() if runtime_parts.profile else "",
            },
        }
    )
    environment_digest = digest_of(_env_identity)
    training_cfg = cfg.section("training")
    # Round plan §4: batch_start shifts the ABSOLUTE global batch index of a
    # fresh run (B2 continues B1's numbering at 21): episode specs, spec seeds,
    # collector batch_index and step_* checkpoint dirs all derive from `step`.
    # Resume jobs keep the checkpoint's absolute numbering (never re-add).
    _batch_start = int(training_cfg.get("batch_start", 0) or 0)
    if _batch_start < 0:
        raise ProtocolViolation(f"training.batch_start must be >= 0, got {_batch_start}")
    _episode_schedule_ref = str(training_cfg.get("episode_schedule", "") or "")

    # ---------------------------------------------------------------
    # Round plan §4/§6.1: ROUND IDENTITY LOCK — rank0 writes
    # round_manifest.json on first start; every later process start (elastic
    # restart, RSI_TRAIN_RESUME continuation) must match it field-by-field or
    # refuse.  This pins the frozen parent fingerprint, the bank digests and
    # the role resolution for the whole round (§5.3 same-round-retry semantics:
    # the teacher always reloads THIS round's locked parent adapter).
    # ---------------------------------------------------------------
    _round_manifest = {
        "campaign_id": cfg.campaign_id,
        "round_id": str(cfg.section("execution").get("round_id", "") or cfg.campaign_id),
        "role": (
            "A"
            if (_init_adapter_ref and not _harness_plan_on)
            else ("B1" if (not _init_adapter_ref and _harness_plan_on) else ("B2" if (_init_adapter_ref and _harness_plan_on) else "custom"))
        ),
        "seed": cfg.seed,
        "batch_start": _batch_start,
        "teacher_sync": _teacher_sync,
        "teacher_mode": _teacher_mode,
        "init_adapter": _init_adapter_ref,
        "init_adapter_digest": _init_adapter_info.get("digest", ""),
        "round_start_snapshot_digest": _round_start_snapshot.digest if _round_start_snapshot is not None else "",
        "round_start_snapshot_empty": bool(_round_start_snapshot is not None and _round_start_snapshot.is_empty),
        "bank_ref": bank_ref,
        "bank_digest": bank.bank_digest,
        "student_bank_digest": student_bank.bank_digest,
        "teacher_overlay_bank_digest": _teacher_overlay_bank.bank_digest if _teacher_overlay_bank is not None else "",
        "selected_capability_id": _selected_capability_id,
        "harness_plan_enabled": _harness_plan_on,
        "episode_schedule_ref": _episode_schedule_ref,
        "aux_weight": float(training_cfg.get("aux_weight", 0.0)),
        "aux_capability_gated": bool(training_cfg.get("aux_capability_gated", False)),
        "auxiliary_mode": _auxiliary_mode,
        "train_arm": _train_arm,
        "teacher_plain_bank_digest": (
            _teacher_plain_bank.bank_digest if _teacher_plain_bank is not None else ""
        ),
        "target_optimizer_steps": int(training_cfg.get("target_optimizer_steps", 0) or 0),
        "policy_digest": policy.policy_artifact.policy_id,
    }
    _IDENTITY_LOCK_FIELDS = (
        "role", "seed", "batch_start", "teacher_sync", "teacher_mode", "init_adapter",
        "init_adapter_digest", "round_start_snapshot_digest", "bank_ref", "bank_digest",
        "student_bank_digest", "teacher_overlay_bank_digest", "selected_capability_id",
        "harness_plan_enabled", "episode_schedule_ref", "aux_weight", "aux_capability_gated",
        "auxiliary_mode", "train_arm", "teacher_plain_bank_digest",
        "target_optimizer_steps", "policy_digest",
    )
    if dist_info.is_main:
        _rm_path = run_dir / "round_manifest.json"
        if _rm_path.exists():
            _prev_manifest = json.loads(_rm_path.read_text(encoding="utf-8"))
            _mismatch = [
                k for k in _IDENTITY_LOCK_FIELDS if _prev_manifest.get(k) != _round_manifest.get(k)
            ]
            if _mismatch:
                raise ProtocolViolation(
                    f"round_manifest identity lock mismatch on {_mismatch} — this process "
                    "start does not match the round recorded at first start (plan §5.3: "
                    "the frozen parent fingerprint must not change mid-round)"
                )
        else:
            _rm_path.write_text(json.dumps(_round_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            "[round] role resolved: "
            + json.dumps(
                {
                    k: _round_manifest[k]
                    for k in (
                        "role", "teacher_mode", "batch_start", "bank_digest",
                        "student_bank_digest", "teacher_overlay_bank_digest",
                        "selected_capability_id",
                    )
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    max_steps = int(training_cfg.get("max_optimizer_steps_per_round", 2))
    # guide §7.1: ``target_optimizer_steps`` is the ABSOLUTE effective-update
    # goal — the rollout loop must run until the target is met (bounded by
    # ``max_rollout_batches``), not merely ``max_optimizer_steps_per_round``
    # rounds.  The old legacy key stays the bound only when no target is set.
    _has_target = bool(int(training_cfg.get("target_optimizer_steps", 0) or 0))
    if _has_target:
        max_steps = max(
            int(training_cfg.get("max_rollout_batches", 0) or 0),
            max_steps,
            int(training_cfg.get("target_optimizer_steps", 0)),
        ) + 5  # +5 headroom: rollout batches beyond the target are no-op guarded
    per_rank = int(training_cfg.get("episodes_per_rank_per_step", 2))
    checkpoint_every = int(training_cfg.get("checkpoint_every", 10))
    panel_workers = int(
        os.environ.get("RSI_PANEL_WORKERS") or cfg.section("execution").get("panel_workers", 1) or 1
    )

    step_reports: list[JointStepReport] = []
    reward_trace: list[float] = []
    episode_log: list[dict[str, Any]] = []
    global_step = 0

    # elastic-restart resume (torchrun --max-restarts): if this run_dir already
    # has checkpoints from a prior attempt of the SAME campaign, resume from
    # the latest one — otherwise a restart would silently restart from step 0
    # and overwrite existing step_XXXX dirs.
    # 09ubc postmortem: resume must apply ONLY to a genuine torchrun elastic
    # restart of THIS process tree. A fresh CloudML job reusing the same
    # campaign_id silently adopted a stale step_0005 checkpoint left by a
    # FAILED prior run (spawn-era, reward=0.0, rows=0) — cross-run state
    # pollution. Gate on TORCHELASTIC_RESTART_COUNT: torchrun injects it into
    # every worker and it is 0 on first attempt of any job, N>0 only inside an
    # actual restart of the same job.
    # RSI_TRAIN_RESUME=1 (explicit opt-in): continuation jobs that intentionally
    # extend a SUCCESSFUL prior run (e.g. 50-step pilot -> 200 steps) resume
    # from the latest checkpoint in the SAME run_dir. Only set this env on
    # continuation entries — it bypasses the restart-only gate by design.
    _restart_count = int(os.environ.get("TORCHELASTIC_RESTART_COUNT") or 0)
    _explicit_resume = os.environ.get("RSI_TRAIN_RESUME", "") == "1"
    # guide §7.1 (P0): ALL ranks must restore the SAME checkpoint state — the
    # old rank0-only resume left other ranks with fresh adapter/optimizer and a
    # different global_step, breaking data-parallel semantics.  rank0 selects
    # the checkpoint, the plan is broadcast, and EVERY rank loads (shared
    # storage: each rank reads the same small LoRA ckpt).  Resume failure is
    # fatal under RSI_TRAIN_RESUME_STRICT=1 (default for continuation runs);
    # the old silent "starting fresh" degraded restarts into diverged states.
    _resume_mode = str(cfg.section("training").get("resume_mode", "explicit_strict"))
    _strict_resume = os.environ.get("RSI_TRAIN_RESUME_STRICT", "1" if _resume_mode == "explicit_strict" else "0") == "1"
    if (_restart_count > 0 or _explicit_resume):
        resume_plan: dict[str, Any] | None = None
        if dist_info.is_main:
            _ckpts = sorted(
                p.parent for p in run_dir.glob("step_[0-9]*[0-9]/checkpoint.json")
            )
            if _ckpts:
                resume_plan = {"dir": str(_ckpts[-1])}
        resume_plan = broadcast_object(resume_plan, dist_info)
        if resume_plan:
            from rsi.training.checkpoint import load_checkpoint

            _latest = Path(resume_plan["dir"])
            try:
                _payload = load_checkpoint(_latest, backend=backend, restore_optimizer=True)
                global_step = int(_payload["identity"]["global_step"])
                # restore RNG so sampling streams continue (guide §7.4)
                print(
                    f"[train] rank{dist_info.rank} resumed from {_latest} at global_step={global_step}",
                    flush=True,
                )
            except Exception as _e:  # noqa: BLE001
                if _strict_resume:
                    raise ProtocolViolation(
                        f"rank{dist_info.rank} resume from {_latest} FAILED ({_e!r}) — "
                        "strict resume mode refuses silent fresh-start; delete the "
                        "checkpoint dir or set resume_mode=lenient"
                    ) from _e
                print(f"[train] resume failed ({_e!r}) — starting fresh", flush=True)
        # verify every rank agrees on the restored state before rollout
        if dist_info.is_distributed:
            verify_rank_consistency(
                policy.model,
                getattr(backend, "_optimizer", None),
                global_optimizer_step=global_step,
                dist_info=dist_info,
            )
            if dist_info.is_main:
                print("[train] rank-state consistency verified post-resume", flush=True)
    elif _batch_start and global_step == 0:
        # plan §4: fresh run with an absolute batch index — B2 resumes B1's
        # numbering (21..41) WITHOUT a checkpoint restore.
        global_step = _batch_start
        if dist_info.is_main:
            print(f"[round] batch_start applied: first global batch index = {global_step}", flush=True)

    # Continuation semantics: ``max_steps`` counts the steps THIS process runs,
    # episode sampling and checkpoint numbering continue from the restored
    # global_step, so a 50->200 continuation runs step 51..200 (150 new steps).
    _start_step = global_step

    # guide §7.1: three counters are NOT the same thing.  ``optimizer steps``
    # count real updates; ``rollout batches`` count collection rounds (a
    # no-signal batch consumes a rollout but NOT an optimizer step).  The new
    # absolute targets stop the old "per-process extra max_steps" ambiguity
    # where partially-resumed ranks ran different loop ranges.
    _target_optimizer_steps = int(training_cfg.get("target_optimizer_steps", 0) or 0)
    _max_rollout_batches = int(training_cfg.get("max_rollout_batches", 0) or 0)
    _stop_after_zero_signal = int(training_cfg.get("stop_after_zero_signal_batches", 0) or 0)
    # fnw20 postmortem: independent outcome-channel watchdog (default 5 — the
    # zero_net_signal gate above cannot see a collapsed outcome when the gap
    # channel still emits ~1e-4 coefficients).  0 disables.
    _stop_after_zero_reward = int(training_cfg.get("stop_after_zero_reward_batches", 5) or 0)
    # P2 §5.2 (pre-registered first-round choice): batches whose centered
    # outcome advantage is EXACTLY zero (every episode the same reward) skip
    # the aux update — pure-teacher rescue of such batches is a later ablation.
    _aux_skip_zero_outcome = bool(training_cfg.get("aux_skip_zero_outcome_batches", False))
    # P1 §4: actor-seed namespace — the comparison-group identity.  Default
    # derives from the training seed so arms sharing cfg.seed pair
    # automatically; an explicit config value overrides.
    _actor_seed_namespace = str(
        training_cfg.get("actor_seed_namespace", "") or f"pair-seed-{cfg.seed}"
    )
    # E1 §6.1: fixed-batch replay.  ``dump_rows_dir`` makes every rank write
    # its local v2 rows (PRE-centering outcome, raw episode rewards) per batch
    # so a later arm can re-train the EXACT same batch.  ``replay_rows_glob``
    # replaces rollout with a previously dumped batch set (E1 A0/A1 arms);
    # ``replay_zero_guided`` rewrites each loaded row's guided scores to its
    # plain scores (paired scorer + EMPTY bank ⇒ d_bank ≡ 0, the A1 arm).
    _dump_rows_dir = str(training_cfg.get("dump_rows_dir", "") or "")
    _replay_glob = str(training_cfg.get("replay_rows_glob", "") or "")
    _replay_zero_guided = bool(training_cfg.get("replay_zero_guided", False))
    if _replay_glob and _replay_zero_guided is False:
        pass  # plain A0 replay keeps the dumped rows untouched
    _replay_batches: list[dict[str, Any]] = []

    # Round plan §4/§6.5: frozen episode schedule (B1 slots 0-20, B2 21-41 —
    # the schedule, not the per-step seed RNG, decides which episodes each
    # batch runs, so paired rounds see a fixed task set).  One JSON line per
    # step: {"step": N, "episodes": [{"domain": ..., "task_id": ..., "seed": ...}]}.
    _schedule: dict[int, list[dict[str, Any]]] = {}
    if _episode_schedule_ref:
        # Single source of truth for the schedule file format: the writer
        # (rsi.rounds.schedule.export_episode_schedule) emits one line per
        # step as {"step": N, "episodes": [{domain, task_id, seed}, ...]} —
        # the old inline reader expected flat per-episode lines and would
        # have KeyError'd on the exported file.
        from rsi.rounds.schedule import load_episode_schedule

        _sched_path = Path(_episode_schedule_ref)
        if not _sched_path.is_absolute():
            _sched_path = cfg.resolve_path(_episode_schedule_ref)
        _schedule = load_episode_schedule(_sched_path)
        if not _schedule:
            raise ProtocolViolation(f"episode_schedule file has no usable lines: {_sched_path}")

    def _load_replay_batches(pattern: str) -> list[dict[str, Any]]:
        import glob as _glob

        files = sorted(_glob.glob(str(Path(pattern))))
        if not files:
            raise ProtocolViolation(f"replay_rows_glob matched no files: {pattern}")
        by_batch: dict[int, list[dict[str, Any]]] = {}
        for f in files:
            payload = json.loads(Path(f).read_text(encoding="utf-8"))
            by_batch.setdefault(int(payload["batch_index"]), []).append(payload)
        batches: list[dict[str, Any]] = []
        for b in sorted(by_batch):
            rows: list[Any] = []
            rewards: list[float] = []
            by_rank: dict[int, dict[str, Any]] = {}
            for payload in sorted(by_batch[b], key=lambda p: int(p.get("rank", 0))):
                _rk = int(payload.get("rank", 0))
                by_rank[_rk] = {
                    "rows": payload.get("rows") or [],
                    "rewards": [float(x) for x in payload.get("episode_rewards") or ()],
                }
                rows.extend(payload.get("rows") or [])
                rewards.extend(float(x) for x in payload.get("episode_rewards") or ())
            batches.append(
                {"batch_index": b, "rows": rows, "episode_rewards": rewards, "by_rank": by_rank}
            )
        return batches
    _optimizer_steps_done = 0  # real optimizer updates (backend.step_count carries truth)
    _optimizer_updates_with_aux = 0  # plan v2 §5.2 funnel: steps whose merged backward carried L_H
    _zero_signal_streak = 0
    _zero_reward_streak = 0
    _rollout_batches_done = 0

    # P1 §4: episode-plan digest — the ordered (step -> task, seed) plan for
    # the INTENDED rollout budget, written once by rank0 for audit.
    if dist_info.is_main:
        try:
            if _schedule:
                # scheduled rounds audit the FROZEN schedule itself
                _plan_digest = digest_of({str(k): v for k, v in sorted(_schedule.items())})
                (run_dir / "episode_plan.json").write_text(
                    json.dumps(
                        {"digest": _plan_digest, "namespace": _actor_seed_namespace,
                         "train_seed": cfg.seed, "steps": sorted(_schedule.keys()),
                         "schedule_ref": _episode_schedule_ref,
                         "plan": {str(k): _schedule[k] for k in sorted(_schedule)}},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            else:
                _plan_steps = _max_rollout_batches or max_steps
                _plan: dict[str, Any] = {}
                for _ps in range(_start_step, _start_step + min(_plan_steps, 200)):
                    _plan[str(_ps)] = _build_episode_specs(cfg, _ps, per_rank * (
                        dist_info.world_size if dist_info.is_distributed else max(1, panel_workers)
                    ))
                _plan_digest = digest_of(_plan)
                (run_dir / "episode_plan.json").write_text(
                    json.dumps(
                        {"digest": _plan_digest, "namespace": _actor_seed_namespace,
                         "train_seed": cfg.seed, "steps": list(_plan.keys()),
                         "plan": _plan},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
        except Exception as _pe:  # noqa: BLE001 - audit artifact must not kill training
            print(f"[train] episode_plan write failed (non-fatal): {_pe!r}", flush=True)

    # Step-level watchdog (1hxsn postmortem): the per-episode watchdog in
    # run_episode only covers rollout. rank6 stalled inside joint_update's
    # grad-sync ALLREDUCE (SeqNum=1622, 131072 elems — the same signature as
    # jsrku/2os96), which is OUTSIDE run_episode, so the 90min episode
    # watchdog never fired and the 240min NCCL watchdog killed the gang.
    # This watchdog covers the WHOLE step (rollout + teacher fork + OPD +
    # joint_update): if a rank makes no step progress for
    # RSI_STEP_WATCHDOG_MINUTES it hard-exits so elastic restart takes over.
    import threading as _threading

    _step_watchdog_min = float(os.environ.get("RSI_STEP_WATCHDOG_MINUTES") or 120)
    _sw_progress = [time.perf_counter()]
    _sw_stop = _threading.Event()

    def _step_watchdog() -> None:
        while not _sw_stop.wait(timeout=60.0):
            elapsed_min = (time.perf_counter() - _sw_progress[0]) / 60.0
            if elapsed_min < _step_watchdog_min:
                continue
            print(
                f"[step-watchdog] STALL: no step progress for {elapsed_min:.0f}min "
                f"(limit {_step_watchdog_min:g}min) — hard-exiting for elastic restart",
                flush=True,
            )
            os._exit(71)

    _sw_thread = _threading.Thread(target=_step_watchdog, daemon=True, name="step-watchdog")
    _sw_thread.start()

    for step in range(_start_step, _start_step + max_steps):
        if _target_optimizer_steps and _optimizer_steps_done >= _target_optimizer_steps:
            break
        if _max_rollout_batches and _rollout_batches_done >= _max_rollout_batches:
            if dist_info.is_main:
                print(
                    f"[train] rollout-batch budget exhausted ({_rollout_batches_done}) with "
                    f"{_optimizer_steps_done} optimizer steps — stopping (no infinite resample)",
                    flush=True,
                )
            break
        _sw_progress[0] = time.perf_counter()  # re-arm at every step start
        _rollout_batches_done += 1
        if dist_info.is_distributed:
            total_eps = per_rank * dist_info.world_size
        elif panel_workers >= 2:
            total_eps = per_rank * panel_workers
        else:
            total_eps = per_rank * max(1, len(cfg.section("suite").get("domains") or []))
        if _schedule:
            from rsi.rounds.schedule import require_step

            ep_specs = [dict(e) for e in require_step(_schedule, step)]
        else:
            ep_specs = _build_episode_specs(cfg, step, total_eps)

        if dist_info.is_distributed:
            all_rl: list[Any] = []
            all_opd: list[Any] = []
            all_v2: list[Any] = []
            local_rewards: list[float] = []
            local_infra = 0
            _teacher_scoring_ms_local = 0.0  # plan v2 §5.2 aux compute cost
            _teacher_score_failures_local = 0  # non-ok teacher scores (§5.2 funnel)
            if _replay_glob:
                # E1 §6.1 fixed-batch replay: NO rollout — load the dumped
                # batch, shard deterministically (index stride), then flow
                # through the SAME all-reduce / centering / update path.  The
                # gradient sum and every global normalizer reproduce the
                # original batch exactly.
                if not spec.opd_as_advantage:
                    raise ProtocolViolation(
                        "replay_rows_glob requires an opd_as_advantage method (v2 rows)"
                    )
                if not _replay_batches:
                    _replay_batches.extend(_load_replay_batches(_replay_glob))
                    if dist_info.is_main:
                        print(
                            f"[train] replay: {len(_replay_batches)} fixed batches from {_replay_glob}",
                            flush=True,
                        )
                if _rollout_batches_done > len(_replay_batches):
                    if dist_info.is_main:
                        print(
                            f"[train] replay budget exhausted ({len(_replay_batches)} fixed batches) "
                            f"after {_optimizer_steps_done} optimizer steps — stopping",
                            flush=True,
                        )
                    break
                _rb = _replay_batches[_rollout_batches_done - 1]
                from rsi.opd.records import PolicyGradientRowV2 as _PGRow
                from rsi.opd.records import RLRow as _RLRow

                _rows = [_PGRow.from_json(x) for x in _rb["rows"]]
                if _replay_zero_guided:
                    # A1 arm semantics: paired scorer + EMPTY bank ⇒ guided
                    # scores ARE the plain scores ⇒ d_bank ≡ 0 ⇒ aux silent.
                    from dataclasses import replace as _dc_replace

                    _rows = [
                        _dc_replace(
                            r,
                            teacher_logprobs_on_student=r.teacher_plain_logprobs,
                            teacher_valid_mask=r.teacher_plain_valid_mask,
                            guided_prefix_hash=r.plain_prefix_hash,
                            teacher_context_ref=r.plain_prefix_hash,
                        )
                        for r in _rows
                    ]
                # Shard RANK-ALIGNED when the dump's rank count matches this
                # job's world size: rank r then owns exactly the rows/rewards
                # it owned during the online run, so every per-rank partial
                # sum (and hence every all-reduced normalizer) is bit-identical
                # to the original batch — the E1 "replay == online" claim.
                # Stride sharding stays the fallback for mismatched world sizes.
                _ep_rewards = [float(x) for x in _rb["episode_rewards"]]
                _by_rank = _rb.get("by_rank") or {}
                if len(_by_rank) == dist_info.world_size and dist_info.rank in _by_rank:
                    _mine = _by_rank[dist_info.rank]
                    local_rows_json = list(_mine["rows"])
                    local_rewards = list(_mine["rewards"])
                    all_v2 = [_PGRow.from_json(x) for x in local_rows_json]
                    if _replay_zero_guided:
                        from dataclasses import replace as _dc_replace

                        all_v2 = [
                            _dc_replace(
                                r,
                                teacher_logprobs_on_student=r.teacher_plain_logprobs,
                                teacher_valid_mask=r.teacher_plain_valid_mask,
                                guided_prefix_hash=r.plain_prefix_hash,
                                teacher_context_ref=r.plain_prefix_hash,
                            )
                            for r in all_v2
                        ]
                else:
                    all_v2 = _rows[dist_info.rank :: dist_info.world_size]
                    local_rewards = list(_ep_rewards[dist_info.rank :: dist_info.world_size])
                all_rl = [
                    _RLRow(
                        row_id=f"replay-{r.row_id}",
                        episode_id=r.episode_id,
                        decision_index=r.decision_index,
                        prompt_token_ids=r.prompt_token_ids,
                        action_token_ids=r.action_token_ids,
                        old_logprobs=r.old_logprobs,
                        action_mask=r.action_mask,
                        advantage=float(r.outcome_advantage),
                        reward_ref=r.episode_id,
                        behavior_policy_version=r.behavior_policy_hash,
                    )
                    for r in all_v2
                ]
                if dist_info.is_main:
                    print(
                        f"[train] replay batch {_rb['batch_index']}: {len(_rb['rows'])} rows, "
                        f"{len(_ep_rewards)} episodes (zero_guided={_replay_zero_guided})",
                        flush=True,
                    )
            else:
                # each rank collects its shard in-process on its own GPU
                my_specs = shard_items(ep_specs, dist_info.rank, dist_info.world_size)
                for spec_ep in my_specs:
                    try:
                        bundle = registry.get(spec_ep["domain"])
                        provider = bundle.task_provider_factory()
                        task = next(t for t in provider.all_tasks() if t.task_id == spec_ep["task_id"])
                        from rsi.training.collector import collect_rollouts

                        batch = collect_rollouts(
                        policy=policy,
                        teacher_policy=policy,
                        env_factory=bundle.adapter_factory,
                        scorer_factory=bundle.scorer_factory,
                        task_provider=provider,
                        student_bank=student_bank,
                        teacher_bank=bank,
                        tasks=[task],
                        budgets=runtime_parts.budgets,
                        sampling=runtime_parts.sampling,
                        context_policy=runtime_parts.context_policy,
                        spawn_cfg_path=str(_cfg_path),
                        bank_ref_for_child=bank_ref,
                        collect_opd=spec.use_opd,
                        score_student_actions=spec.opd_as_advantage,
                        uncertain_realizability=str(cfg.section("opd").get("uncertain_realizability", "skip")),
                        max_targets_per_decision=int(cfg.section("opd").get("max_targets_per_decision", 1)),
                        max_shadow_events=int(cfg.section("opd").get("max_shadow_events", 4)),
                        seed=int(spec_ep["seed"]),
                        campaign_id=cfg.campaign_id,
                        batch_index=step,
                        center_advantage=False,
                        seed_namespace=_actor_seed_namespace,
                        teacher_overlay_bank=_teacher_overlay_bank,
                        capability_id=_selected_capability_id,
                        teacher_mode=_teacher_mode,
                        round_start_snapshot=_round_start_snapshot,
                        teacher_plain_bank=_teacher_plain_bank,
                    )
                        all_rl.extend(batch.rl_rows)
                        all_opd.extend(batch.opd_rows)
                        if spec.opd_as_advantage:
                            # guide §6.2: v2 rows carry the outcome advantage as
                            # reward (centering pass below rewrites outcome_advantage)
                            all_v2.extend(batch.v2_rows)
                        local_rewards.extend(batch.rewards)
                        _teacher_scoring_ms_local += float(batch.teacher_pair_scoring_ms)
                        _teacher_score_failures_local += int(getattr(batch, "teacher_score_failures", 0) or 0)
                    except (NameError, UnboundLocalError, ProtocolViolation, KeyError, TypeError, AttributeError) as e:
                        # PR-09 (guide §8.2): programming/config errors are NOT
                        # episode outcomes.  Swallowing them produced the "job
                        # running, zero valid training data" failure mode.
                        raise
                    except Exception as e:  # noqa: BLE001 - one bad episode must not
                        # kill the rank (which would tear down the whole 32-rank job)
                        local_rewards.append(0.0)
                        local_infra += 1
                        if dist_info.is_main:
                            print(f"[train] rank0 episode error (recorded, continuing): {e!r}", flush=True)

            # guide §10: GLOBAL metrics — the old rank0-only reward_trace fed
            # progress.json a single-shard statistic that two reports mistook
            # for the whole 32-GPU batch.  All-reduce sums; every rank logs the
            # same global summary; per-rank diagnostics keep local detail.
            # P2 §5.2: the 9th slot all-reduces the paired-decision count |D_H|
            # (rows with a valid guided+plain pair) so the aux denominator is
            # rank-uniform.
            norm_local = GlobalNormalizers.from_rows(all_rl, all_opd, world_size=1)
            # Round plan §5.2 funnel (collector-side, pre-gate): how many
            # decisions the selected capability TRIGGERED on, how many paired
            # views actually differ, and how many pairs carry a non-zero bank
            # effect.  n_aux_rows_used (post-gate, actual loss eligibility)
            # comes from backward_token_adv via rl_metrics.
            _n_trigger_loc = float(
                sum(1 for r in all_v2 if int(getattr(r, "capability_applies", -1)) == 1)
            )
            _n_views_differ_loc = float(
                sum(
                    1
                    for r in all_v2
                    if callable(getattr(r, "has_valid_pair", None)) and r.has_valid_pair()
                    and r.guided_prefix_hash != r.plain_prefix_hash
                )
            )
            _n_nonzero_loc = float(
                sum(
                    1
                    for r in all_v2
                    if callable(getattr(r, "has_valid_pair", None)) and r.has_valid_pair()
                    and any(
                        bool(m) and float(g) != float(p)
                        for m, g, p in zip(
                            r.teacher_valid_mask or (),
                            r.teacher_logprobs_on_student or (),
                            r.teacher_plain_logprobs or (),
                        )
                    )
                )
            )
            g_tokens, g_opd_w, g_rsum, g_rcount, g_rsq, g_infra, g_absadv, g_tokens_l, g_aux_d, g_n_trigger, g_n_differ, g_n_nonzero, g_n_decisions = all_reduce_sum(
                [
                    float(norm_local.global_action_tokens),
                    float(norm_local.global_opd_weight),
                    float(sum(local_rewards)),
                    float(len(local_rewards)),
                    float(sum(r * r for r in local_rewards)),
                    float(local_infra),
                    float(sum(abs(r.advantage) * sum(r.action_mask or ()) for r in all_rl)),
                    float(sum(len(r.action_token_ids) for r in all_rl)),
                    float(
                        sum(
                            1
                            for r in all_v2
                            if callable(getattr(r, "has_valid_pair", None)) and r.has_valid_pair()
                        )
                    ),
                    _n_trigger_loc,
                    _n_views_differ_loc,
                    _n_nonzero_loc,
                    float(len(all_v2)),
                ],
                dist_info,
            )
            mean_r = (g_rsum / g_rcount) if g_rcount > 0 else 0.0
            var_r = ((g_rsq - g_rcount * mean_r * mean_r) / max(1.0, g_rcount - 1)) if g_rcount > 2 else 0.0
            # P2 §5.2 (pre-registered): a batch whose centered outcome is
            # exactly zero (every episode the same reward) skips the aux term.
            # var_r==0 under outcome_advantage=official ⟺ all outcome advs are 0.
            _aux_decisions = float(g_aux_d)
            if _aux_skip_zero_outcome and var_r < 1e-12 and int(g_rcount) > 0:
                _aux_decisions = 0.0
            global_norms = GlobalNormalizers(
                global_action_tokens=max(1, int(g_tokens)),
                global_opd_weight=float(g_opd_w),
                world_size=1,
                # all-reduced pre-step signal: joint_update's no-signal gates
                # become rank-uniform (an empty local shard follows the GLOBAL
                # decision instead of early-returning into a divergent
                # collective sequence — the §7.2 deadlock class)
                global_abs_advantage_sum=float(g_absadv),
                global_aux_decisions=_aux_decisions,
            )
            if g_rcount > 1:
                from rsi.opd.records import RLRow

                all_rl = [
                    RLRow(
                        row_id=r.row_id,
                        episode_id=r.episode_id,
                        decision_index=r.decision_index,
                        prompt_token_ids=r.prompt_token_ids,
                        action_token_ids=r.action_token_ids,
                        old_logprobs=r.old_logprobs,
                        action_mask=r.action_mask,
                        advantage=r.advantage - mean_r,
                        reward_ref=r.reward_ref,
                        behavior_policy_version=r.behavior_policy_version,
                    )
                    for r in all_rl
                ]
            if spec.opd_as_advantage:
                # guide §4.4: outcome-advantage mode — "official" centers the
                # batch (global mean, all-reduced); "zero" is the T2 arm
                # (OPD-advantage-only, outcome coefficient = 0); "rloo" needs
                # samples_per_task groups (landed separately).
                from dataclasses import replace as _dc_replace

                # E1 §6.1: dump the batch BEFORE centering — raw
                # outcome_advantage (= episode reward) + raw episode rewards,
                # so a replay arm can reproduce centering and every global
                # normalizer exactly.  Per-rank files; the replay loader
                # concatenates rank order.
                if _dump_rows_dir:
                    try:
                        _rows_dir = Path(_dump_rows_dir)
                        _rows_dir.mkdir(parents=True, exist_ok=True)
                        (_rows_dir / f"batch_{step:04d}_rank_{dist_info.rank}.json").write_text(
                            json.dumps(
                                {
                                    "batch_index": step,
                                    "rank": dist_info.rank,
                                    "actor_seed_namespace": _actor_seed_namespace,
                                    "episode_rewards": [float(x) for x in local_rewards],
                                    "rows": [r.to_json() for r in all_v2],
                                },
                                ensure_ascii=False,
                            ),
                            encoding="utf-8",
                        )
                    except Exception as _dre:  # noqa: BLE001 - evidence dump must not kill training
                        print(f"[train] rows dump failed (non-fatal): {_dre!r}", flush=True)
                _outcome_mode = str(cfg.section("training").get("outcome_advantage", "official"))
                if _outcome_mode == "zero":
                    all_v2 = [_dc_replace(r, outcome_advantage=0.0) for r in all_v2]
                elif _outcome_mode == "official":
                    all_v2 = [
                        _dc_replace(r, outcome_advantage=r.outcome_advantage - mean_r)
                        for r in all_v2
                    ]
                elif _outcome_mode == "rloo":
                    raise ProtocolViolation(
                        "outcome_advantage=rloo requires samples_per_task grouping — "
                        "not yet wired; use official or zero for this run"
                    )
                else:
                    raise ProtocolViolation(f"unknown outcome_advantage mode {_outcome_mode!r}")
                _joint_rows = all_v2
            else:
                _joint_rows = all_rl
            report = joint_update(
                backend,
                rl_rows=_joint_rows,
                opd_rows=all_opd,
                spec=spec,
                lambda_opd=float(cfg.section("opd").get("lambda", 0.01)),
                normalizers=global_norms,
            )
            # guide §7.2: a globally no-signal batch is skipped UNIFORMLY (the
            # joint gate reads all-reduced normalizers); track the streak and
            # stop after N instead of resampling forever.
            if report.skip_reason in ("zero_net_signal", "zero_net_gradient"):
                _zero_signal_streak += 1
            else:
                _zero_signal_streak = 0
                _optimizer_steps_done += 1
            # plan v2 §5.2 funnel: a REAL optimizer update whose merged backward
            # actually carried the aux term L_H (rows entering loss eligibility).
            if float(report.rl_metrics.get("aux_entered_backward", 0.0)) > 0.0:
                _optimizer_updates_with_aux += 1
            _global_summary = {
                "step": step,
                "global_episodes": int(g_rcount),
                "global_reward_mean": mean_r,
                "global_reward_std": var_r ** 0.5,
                "local_nonzero_rewards": sum(1 for r in local_rewards if r != 0.0),
                "infra_episodes_local": local_infra,
                "global_infra_episodes": int(g_infra),
                "global_action_tokens": int(g_tokens_l),
                "global_abs_advantage_sum": g_absadv,
                "global_aux_decisions": _aux_decisions,
                # plan v2 §5.2 funnel chain (global, all-reduced):
                # n_decisions → n_trigger → n_teacher_inputs_differ →
                # n_common_valid_pairs → n_nonzero_q_gap_pairs →
                # n_aux_rows_used (rl_metrics) → n_optimizer_updates_with_aux
                "funnel_n_decisions": int(g_n_decisions),
                "funnel_n_common_valid_pairs": int(g_aux_d),
                "optimizer_updates_with_aux": _optimizer_updates_with_aux,
                # plan §5.2 funnel: n_trigger / n_views_differ /
                # n_nonzero_trigger_pairs are the collector-side pre-gate
                # counts; n_aux_rows_used & gate-blocked counters live in
                # rl_metrics (post-gate, real loss eligibility).
                "funnel_n_trigger": int(g_n_trigger),
                "funnel_n_views_differ": int(g_n_differ),
                "funnel_n_nonzero_trigger_pairs": int(g_n_nonzero),
                "n_rl_rows_local": len(all_rl),
                "n_opd_rows_local": len(all_opd),
                "optimizer_steps": report.n_optimizer_steps,
                "skip_reason": report.skip_reason,
                "zero_signal_streak": _zero_signal_streak,
                "optimizer_steps_done": _optimizer_steps_done,
                "rl_metrics": dict(report.rl_metrics),
                "opd_metrics": dict(report.opd_metrics),
            }
            # rank0-only append: every rank computes the identical gathered
            # summary, but multi-node multi-writer appends to one shared
            # JuiceFS file TEAR lines across clients (1ep27b smoke r1: 4/20
            # lines fused mid-JSON, health-check json.loads died on it).
            # Per-rank files below stay per-rank; nothing is lost by this.
            if dist_info.rank == 0:
                with (run_dir / "metrics_global.jsonl").open("a", encoding="utf-8") as _mf:
                    _mf.write(json.dumps(_global_summary, ensure_ascii=False) + "\n")
            _rank_dir = run_dir / "rank_metrics"
            _rank_dir.mkdir(parents=True, exist_ok=True)
            with (_rank_dir / f"rank_{dist_info.rank}.jsonl").open("a", encoding="utf-8") as _rf:
                _rf.write(
                    json.dumps(
                        {
                            "step": step,
                            "rank": dist_info.rank,
                            "episodes": len(local_rewards),
                            "rewards": local_rewards,
                            "n_rl_rows": len(all_rl),
                            "n_opd_rows": len(all_opd),
                            "teacher_pair_scoring_ms": _teacher_scoring_ms_local,
                            "teacher_score_failures": _teacher_score_failures_local,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            if dist_info.is_main:
                reward_trace.extend(local_rewards)
                episode_log.append(
                    {
                        "step": step,
                        "global_episodes": int(g_rcount),
                        "global_reward_mean": mean_r,
                        "n_rl": len(all_rl),
                        "n_opd": len(all_opd),
                        "optimizer_steps": report.n_optimizer_steps,
                        "skip_reason": report.skip_reason,
                    }
                )
            if _stop_after_zero_signal and _zero_signal_streak >= _stop_after_zero_signal:
                if dist_info.is_main:
                    print(
                        f"[train] {_zero_signal_streak} consecutive globally no-signal batches — "
                        "stopping with diagnostics (guide §11.4); raise alpha/coverage or fix collection",
                        flush=True,
                    )
                    (run_dir / "zero_signal_diagnosis.json").write_text(
                        json.dumps(
                            {"streak": _zero_signal_streak, "last_step": step, "summary": _global_summary},
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                barrier(dist_info)
                break
            # fnw20 postmortem (20261125): the joint zero_net_signal gate only
            # sees the joint_update skip_reason.  A policy collapse that zeroes
            # the OUTCOME channel (every episode scores 0.0) can leave the OPD
            # gap channel alive at ~1e-4, so the batch keeps "signal" and the
            # gate never fires — 30 consecutive zero-reward batches burned 3h
            # of GPU before an unrelated NCCL death.  Watchdog 2 watches the
            # OUTCOME channel directly: N consecutive batches with globally
            # positive episode count but zero mean reward = dead policy, stop.
            if _stop_after_zero_reward and mean_r <= 0.0 and int(g_rcount) > 0:
                _zero_reward_streak += 1
            else:
                _zero_reward_streak = 0
            if _stop_after_zero_reward and _zero_reward_streak >= _stop_after_zero_reward:
                if dist_info.is_main:
                    print(
                        f"[train] {_zero_reward_streak} consecutive zero-mean-reward batches "
                        f"(episodes={int(g_rcount)}) — outcome channel dead (policy collapse or "
                        "scorer break); stopping (fnw20 postmortem)",
                        flush=True,
                    )
                    (run_dir / "zero_reward_diagnosis.json").write_text(
                        json.dumps(
                            {
                                "streak": _zero_reward_streak,
                                "last_step": step,
                                "summary": _global_summary,
                                "watchdog": "zero_reward_mean",
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                barrier(dist_info)
                break
            barrier(dist_info)
        elif panel_workers >= 2:
            # single-node pool mode (rollout workers on pinned GPUs)
            if _harness_plan_on:
                # collect_rollouts_mp has no harness_plan wiring (no overlay
                # bank, no capability probe, no v2-row pair fields) — a
                # pool-mode harness-plan run would silently produce UNGATED,
                # PAIRLESS rows.
                raise ProtocolViolation(
                    "harness_plan runs require the in-process episode path: "
                    "the pool collector cannot render the two teacher views or "
                    "the g_i probe (plan v2 §5.2)"
                )
            from rsi.training.collector_parallel import collect_rollouts_mp

            lora_state_path = None
            if lora_info.get("lora"):
                import torch

                from rsi.training.lora import lora_state_dict

                snap_dir = run_dir / "batches" / f"step_{step:04d}"
                snap_dir.mkdir(parents=True, exist_ok=True)
                lora_state_path = str(snap_dir / "lora_state.pt")
                torch.save(lora_state_dict(policy.model), lora_state_path)
            merged = collect_rollouts_mp(
                cfg,
                lora_state_path=lora_state_path,
                teacher_bank_ref=bank_ref,
                episodes=ep_specs,
                campaign_id=cfg.campaign_id,
                batch_index=step,
                workers=panel_workers,
                collect_opd=spec.use_opd,
            )
            report = joint_update(
                backend,
                rl_rows=merged["rl_rows"],
                opd_rows=merged["opd_rows"],
                spec=spec,
                lambda_opd=float(cfg.section("opd").get("lambda", 0.01)),
            )
            reward_trace.extend(float(e.get("reward", 0.0)) for e in merged["episodes"])
            episode_log.extend(merged["episodes"])
        else:
            # serial in-process mode
            from dataclasses import replace as _dc_replace

            from rsi.training.collector import collect_rollouts

            all_rl = []
            all_opd = []
            all_v2 = []
            _serial_rewards: list[float] = []
            _serial_teacher_scoring_ms = 0.0  # plan v2 §5.2 aux compute cost
            for domain in {s["domain"] for s in ep_specs}:
                bundle = registry.get(domain)
                provider = bundle.task_provider_factory()
                tasks = [
                    next(t for t in provider.all_tasks() if t.task_id == e["task_id"])
                    for e in ep_specs
                    if e["domain"] == domain
                ]
                batch = collect_rollouts(
                    policy=policy,
                    teacher_policy=policy,
                    env_factory=bundle.adapter_factory,
                    scorer_factory=bundle.scorer_factory,
                    task_provider=provider,
                    student_bank=student_bank,
                    teacher_bank=bank,
                    tasks=tasks,
                    budgets=runtime_parts.budgets,
                    sampling=runtime_parts.sampling,
                    context_policy=runtime_parts.context_policy,
                    collect_opd=spec.use_opd,
                    score_student_actions=spec.opd_as_advantage,
                    uncertain_realizability=str(cfg.section("opd").get("uncertain_realizability", "skip")),
                    max_targets_per_decision=int(cfg.section("opd").get("max_targets_per_decision", 1)),
                    max_shadow_events=int(cfg.section("opd").get("max_shadow_events", 4)),
                    seed=cfg.seed + 1000 * step,
                    campaign_id=cfg.campaign_id,
                    batch_index=step,
                    seed_namespace=_actor_seed_namespace,
                    teacher_overlay_bank=_teacher_overlay_bank,
                    capability_id=_selected_capability_id,
                    teacher_mode=_teacher_mode,
                    round_start_snapshot=_round_start_snapshot,
                    teacher_plain_bank=_teacher_plain_bank,
                )
                all_rl.extend(batch.rl_rows)
                all_opd.extend(batch.opd_rows)
                if spec.opd_as_advantage:
                    all_v2.extend(batch.v2_rows)
                reward_trace.extend(batch.rewards)
                _serial_rewards.extend(float(x) for x in batch.rewards)
                _serial_teacher_scoring_ms += float(batch.teacher_pair_scoring_ms)
            if _serial_teacher_scoring_ms > 0 and dist_info.is_main:
                print(
                    f"[train] step {step}: teacher pair scoring "
                    f"{_serial_teacher_scoring_ms:.0f} ms (plan v2 §5.2 aux cost)",
                    flush=True,
                )
            if spec.opd_as_advantage and all_v2:
                # E1 §6.1 serial dump: raw (pre-centering) rows + episode
                # rewards — replay-comparable with the distributed dump.
                if _dump_rows_dir:
                    try:
                        _rows_dir = Path(_dump_rows_dir)
                        _rows_dir.mkdir(parents=True, exist_ok=True)
                        (_rows_dir / f"batch_{step:04d}_rank_0.json").write_text(
                            json.dumps(
                                {
                                    "batch_index": step,
                                    "rank": 0,
                                    "actor_seed_namespace": _actor_seed_namespace,
                                    "episode_rewards": list(_serial_rewards),
                                    "rows": [r.to_json() for r in all_v2],
                                },
                                ensure_ascii=False,
                            ),
                            encoding="utf-8",
                        )
                    except Exception as _dre:  # noqa: BLE001 - evidence dump must not kill training
                        print(f"[train] rows dump failed (non-fatal): {_dre!r}", flush=True)
                # serial-mode outcome centering mirrors the distributed
                # "official" mode on the local batch (smoke semantics)
                _mode = str(cfg.section("training").get("outcome_advantage", "official"))
                if _mode == "official":
                    _mr = sum(float(r.outcome_advantage) for r in all_v2) / max(1, len(all_v2))
                    all_v2 = [_dc_replace(r, outcome_advantage=r.outcome_advantage - _mr) for r in all_v2]
                elif _mode == "zero":
                    all_v2 = [_dc_replace(r, outcome_advantage=0.0) for r in all_v2]
            _serial_norms = GlobalNormalizers.from_rows(all_rl, all_opd)
            if spec.opd_as_advantage:
                _serial_norms = _dc_replace(
                    _serial_norms,
                    global_aux_decisions=float(sum(1 for r in all_v2 if r.has_valid_pair())),
                )
            report = joint_update(
                backend,
                rl_rows=(all_v2 if spec.opd_as_advantage else all_rl),
                opd_rows=all_opd,
                spec=spec,
                lambda_opd=float(cfg.section("opd").get("lambda", 0.01)),
                normalizers=_serial_norms,
            )

        step_reports.append(report)
        global_step += 1
        if dist_info.is_main and checkpoint_every > 0 and global_step % checkpoint_every == 0:
            save_checkpoint(
                run_dir / f"step_{global_step:04d}",
                backend=backend,
                identity=CheckpointIdentity(
                    policy_digest=policy.policy_artifact.policy_id,
                    bank_digest=bank.bank_digest,
                    runtime_contract_digest=runtime_contract_digest,
                    environment_digest=environment_digest,
                    data_digest=cfg.digest(),
                    global_step=global_step,
                    batch_identity=f"step={global_step}",
                    method=spec.method,
                ),
                rng_state=None,  # capture_rng_state() runs inside save_checkpoint
                sampler_position=step,
            )
            _last = _global_summary if dist_info.is_distributed else {}
            (run_dir / "progress.json").write_text(
                json.dumps(
                    {
                        "global_step": global_step,
                        "optimizer_steps_done": _optimizer_steps_done,
                        "rollout_batches_done": _rollout_batches_done,
                        # guide §10: this is the GLOBAL batch mean (all-ranks,
                        # all-reduced), not the rank0-only trace of the pre-fix
                        # code that two reports mistook for 32-GPU statistics.
                        "last_global_reward_mean": _last.get("global_reward_mean", 0.0),
                        "last_global_episodes": _last.get("global_episodes", 0),
                        "last_skip_reason": _last.get("skip_reason", ""),
                        "n_opd_rows_last": step_reports[-1].n_opd_rows,
                        "n_rl_rows_last": step_reports[-1].n_rl_rows,
                    },
                    indent=2,
                ),
                "utf-8",
            )
        _sw_progress[0] = time.perf_counter()  # re-arm after every completed step

    _sw_stop.set()  # training finished — disarm the step watchdog

    # ---------------------------------------------------------------
    # Round plan §5.3 post-loop verification: the frozen teacher must be
    # UNCHANGED after training — same snapshot digest, same teacher-scope
    # logprob on the fixed probe input as at startup.  A leaked scoped swap
    # (restore missed) corrupts the live weights; a mutated snapshot breaks
    # the digest.  (Empty snapshots = frozen-base rounds have nothing to
    # verify — the residual-disable mechanism is stateless.)
    # ---------------------------------------------------------------
    if _round_start_snapshot is not None and not _round_start_snapshot.is_empty:
        from rsi.training.lora import adapter_digest as _adapter_digest
        from rsi.training.lora import round_start_teacher_scope as _pl_scope

        if _adapter_digest(_round_start_snapshot.state) != _round_start_snapshot.digest:
            raise ProtocolViolation(
                "round-start snapshot MUTATED during training (digest mismatch) — "
                "the frozen teacher identity no longer holds (plan §5.3)"
            )
        if lora_info.get("lora"):
            import torch as _pl_torch

            _probe_ids2 = [int(t) for t in policy.encode(_ROUND_PROBE_TEXT)][:64]
            if _probe_ids2 != _probe_ids:
                raise ProtocolViolation("round-start probe ids changed between startup and teardown")

            def _pl_logprob() -> float:
                _m = policy.model
                _dev = next(_m.parameters()).device
                _t = _pl_torch.tensor([_probe_ids2], device=_dev)
                _was_training = bool(_m.training)
                _m.eval()
                try:
                    with _pl_torch.no_grad():
                        _out = _m(input_ids=_t)
                    _logits = _out.logits[0, :-1, :].float()
                    _lp = _pl_torch.log_softmax(_logits, dim=-1)
                    _tgt = _t[0, 1:]
                    return float(_lp.gather(-1, _tgt.unsqueeze(-1)).squeeze(-1).sum().item())
                finally:
                    if _was_training:
                        _m.train()

            with _pl_scope(policy.model, _round_start_snapshot):
                _post_teacher_lp = _pl_logprob()
            if abs(_post_teacher_lp - _teacher_pf_lp) > 1e-6:
                raise ProtocolViolation(
                    f"round-start teacher DRIFTED during training: teardown teacher-scope "
                    f"logprob {_post_teacher_lp:.6f} != startup {_teacher_pf_lp:.6f} — a scoped "
                    "swap leaked into the live weights or the snapshot moved (plan §5.3)"
                )
            if dist_info.is_main:
                print(
                    f"[round] post-loop verification PASS: teacher snapshot digest "
                    f"{_round_start_snapshot.digest[:16]} unchanged, teacher-scope logprob "
                    f"{_post_teacher_lp:.6f} matches startup",
                    flush=True,
                )
    payload: dict[str, Any] = {"ok": True}
    if dist_info.is_main:
        identity = CheckpointIdentity(
            policy_digest=policy.policy_artifact.policy_id,
            bank_digest=bank.bank_digest,
            runtime_contract_digest=runtime_contract_digest,
            environment_digest=environment_digest,
            data_digest=cfg.digest(),
            global_step=global_step,
            batch_identity=f"steps={global_step}",
            method=spec.method,
        )
        ckpt_dir = save_checkpoint(
            run_dir / f"step_{global_step:04d}",
            backend=backend,
            identity=identity,
            sampler_position=_start_step + _rollout_batches_done,
        )
        try:
            exported = export_adapter(
                backend, run_dir / "export", parent_policy_id=policy.policy_artifact.policy_id
            )
            export_ok = True
            export_error = None
        except Exception as e:  # noqa: BLE001
            export_ok = False
            export_error = repr(e)
            exported = {}
        payload = {
            "ok": export_ok,
            "command": "train",
            "method": spec.method,
            "backend": backend.name,
            "student_harness": "H0_only",
            "teacher_harness": "H0_plus_bank",
            "bank_ref": bank_ref,
            "bank_digest": bank.bank_digest,
            "round": {
                "role": _round_manifest["role"],
                "teacher_mode": _teacher_mode,
                "init_adapter": _init_adapter_ref,
                "init_adapter_digest": _init_adapter_info.get("digest", ""),
                "round_start_snapshot_digest": _round_start_snapshot.digest if _round_start_snapshot is not None else "",
                "student_bank_digest": student_bank.bank_digest,
                "teacher_overlay_bank_digest": _teacher_overlay_bank.bank_digest if _teacher_overlay_bank is not None else "",
                "selected_capability_id": _selected_capability_id,
                "batch_start": _batch_start,
                "harness_plan_enabled": _harness_plan_on,
            },
            "policy_digest_in": policy.policy_artifact.policy_id,
            "lora": lora_info,
            "n_trainable_params": getattr(backend, "n_trainable_params", None),
            "world_size": dist_info.world_size,
            "global_steps": global_step,
            "optimizer_steps_done": _optimizer_steps_done,
            "rollout_batches_done": _rollout_batches_done,
            "step_reports": [r.to_json() for r in step_reports],
            "reward_trace": reward_trace,
            "episodes": episode_log[:200],
            "checkpoint": str(ckpt_dir),
            "export": exported,
            "export_error": export_error,
        }
        out_path = run_dir / "train_result.json"
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), "utf-8")
        payload["result_path"] = str(out_path)
    return payload
