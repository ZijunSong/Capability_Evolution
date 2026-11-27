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
    decision_dump_dir = str(training.get("decision_dump_dir", ""))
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
            decision_dump_dir=decision_dump_dir,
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
    """Cumulative-adapter main path: attach LoRA and freeze the base model."""
    training = cfg.section("training")
    if str(training.get("adapter_mode", "cumulative")) != "cumulative":
        return {"lora": False}
    from rsi.training.lora import LoRAConfig, apply_lora, freeze_non_lora_, lora_param_count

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
    return {
        "lora": True,
        "rank": cfg_lora.rank,
        "alpha": cfg_lora.alpha,
        "n_modules": len(replaced),
        "n_trainable_tensors": n_trainable,
        "n_trainable_params": lora_param_count(policy.model),
        "target_suffixes": list(cfg_lora.target_suffixes),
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
    _optimizer_steps_done = 0  # real optimizer updates (backend.step_count carries truth)
    _zero_signal_streak = 0
    _zero_reward_streak = 0
    _rollout_batches_done = 0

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
        ep_specs = _build_episode_specs(cfg, step, total_eps)

        if dist_info.is_distributed:
            # each rank collects its shard in-process on its own GPU
            my_specs = shard_items(ep_specs, dist_info.rank, dist_info.world_size)
            all_rl: list[Any] = []
            all_opd: list[Any] = []
            all_v2: list[Any] = []
            local_rewards: list[float] = []
            local_infra = 0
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
                )
                    all_rl.extend(batch.rl_rows)
                    all_opd.extend(batch.opd_rows)
                    if spec.opd_as_advantage:
                        # guide §6.2: v2 rows carry the outcome advantage as
                        # reward (centering pass below rewrites outcome_advantage)
                        all_v2.extend(batch.v2_rows)
                    local_rewards.extend(batch.rewards)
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
            norm_local = GlobalNormalizers.from_rows(all_rl, all_opd, world_size=1)
            g_tokens, g_opd_w, g_rsum, g_rcount, g_rsq, g_infra, g_absadv, g_tokens_l = all_reduce_sum(
                [
                    float(norm_local.global_action_tokens),
                    float(norm_local.global_opd_weight),
                    float(sum(local_rewards)),
                    float(len(local_rewards)),
                    float(sum(r * r for r in local_rewards)),
                    float(local_infra),
                    float(sum(abs(r.advantage) * sum(r.action_mask or ()) for r in all_rl)),
                    float(sum(len(r.action_token_ids) for r in all_rl)),
                ],
                dist_info,
            )
            global_norms = GlobalNormalizers(
                global_action_tokens=max(1, int(g_tokens)),
                global_opd_weight=float(g_opd_w),
                world_size=1,
                # all-reduced pre-step signal: joint_update's no-signal gates
                # become rank-uniform (an empty local shard follows the GLOBAL
                # decision instead of early-returning into a divergent
                # collective sequence — the §7.2 deadlock class)
                global_abs_advantage_sum=float(g_absadv),
            )
            mean_r = (g_rsum / g_rcount) if g_rcount > 0 else 0.0
            var_r = ((g_rsq - g_rcount * mean_r * mean_r) / max(1.0, g_rcount - 1)) if g_rcount > 2 else 0.0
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
                "n_rl_rows_local": len(all_rl),
                "n_opd_rows_local": len(all_opd),
                "optimizer_steps": report.n_optimizer_steps,
                "skip_reason": report.skip_reason,
                "zero_signal_streak": _zero_signal_streak,
                "optimizer_steps_done": _optimizer_steps_done,
                "rl_metrics": dict(report.rl_metrics),
                "opd_metrics": dict(report.opd_metrics),
            }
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
            from rsi.training.collector import collect_rollouts

            all_rl = []
            all_opd = []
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
                    uncertain_realizability=str(cfg.section("opd").get("uncertain_realizability", "skip")),
                    max_targets_per_decision=int(cfg.section("opd").get("max_targets_per_decision", 1)),
                    max_shadow_events=int(cfg.section("opd").get("max_shadow_events", 4)),
                    seed=cfg.seed + 1000 * step,
                    campaign_id=cfg.campaign_id,
                    batch_index=step,
                )
                all_rl.extend(batch.rl_rows)
                all_opd.extend(batch.opd_rows)
                reward_trace.extend(batch.rewards)
            report = joint_update(
                backend,
                rl_rows=all_rl,
                opd_rows=all_opd,
                spec=spec,
                lambda_opd=float(cfg.section("opd").get("lambda", 0.01)),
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
