"""Rollout collector: Student on-policy episodes -> RL/OPD training rows.

Student trajectories are driven ONLY by the Student's own sampled actions under
H0.  Teacher branches are separate (``opd.pipeline``) and never replace the
sampled actions or share old logprobs.  Outcome reward is the allowed
supervision channel; hidden answer content is never a runtime observation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from rsi.contracts.events import CostRecord, total_cost
from rsi.contracts.observation import ScoreRecord
from rsi.contracts.task import PublicTask
from rsi.contracts.trace import EpisodeTrace
from rsi.harness.loader import LoadedBank
from rsi.opd.pipeline import DecisionAlignmentRecord, collect_opd_rows
from rsi.opd.records import OPDRow, PolicyGradientRowV2, RLRow, build_rl_row
from rsi.contracts.common import digest_of
from rsi.opd.recipes import Recipe
from rsi.runtime.budgets import BudgetSpec
from rsi.runtime.loop import MinimalLoop


@dataclass
class RolloutBatch:
    traces: tuple[EpisodeTrace, ...]
    rewards: tuple[float, ...]
    rl_rows: tuple[RLRow, ...]
    opd_rows: tuple[OPDRow, ...]
    score_records: tuple[ScoreRecord, ...]
    cost: CostRecord
    wall_ms: float = 0.0
    alignment_records: tuple[DecisionAlignmentRecord, ...] = ()
    v2_rows: tuple[PolicyGradientRowV2, ...] = ()
    # plan v2 §5.2: total wall time spent teacher-force scoring the sampled
    # action tokens under BOTH prefixes (the aux computation cost, recorded
    # separately from the actor rollout cost).
    teacher_pair_scoring_ms: float = 0.0
    # plan v2 §5.2 funnel: decisions whose teacher score came back non-ok
    # (scoring failure / length mismatch / nonfinite / empty action) — the
    # row stays valid for outcome RL with its aux contribution zeroed.
    teacher_score_failures: int = 0

    @property
    def n_episodes(self) -> int:
        return len(self.traces)


def _empty_trace(task):
    """Minimal trace for a timed-out episode (no decisions, honest marker)."""
    from rsi.contracts.trace import EpisodeTrace

    return EpisodeTrace(
        episode_id=f"timeout-{task.task_id}", task_id=task.task_id,
        domain=task.domain, policy_digest="", bank_digest="",
        events=(), decisions=(), final_answer=None, outcome_reward=None,
        terminated_reason="episode_timeout", synthetic=False,
    )


def _run_episode_child(config_path, task_dict, seed, bank_ref, q):
    """Child entry for the episode-timeout wrapper (SPAWN context — a fresh
    interpreter with its own CUDA context; fork breaks CUDA).

    Builds its own policy + env + loop from the config, runs ONE episode,
    scores it, and puts back a picklable result bundle. Zero inheritance from
    the parent (which holds CUDA) — that was the fork-mode bug where every
    child died on its first CUDA call and the whole training degraded to
    reward-0 skips (mqg3o evidence)."""
    try:
        import yaml
        from rsi.config import load_config

        cfg = load_config(config_path)
        # resolve the runtime config the parent prepared (model_path already
        # pointed at the /tmp pre-copy by the entry)
        from rsi.providers.factory import build_policy
        from rsi.harness.loader import load_bank_ref, load_empty_bank
        from rsi.runtime.factory import build_runtime_parts
        from rsi.runtime.loop import MinimalLoop
        from rsi.environments.registry import global_registry

        # ypw5 postmortem: the parent rank holds the full model on GPU0; a
        # spawn child ALSO loading the model on cuda:0 needs 2x19G + activations
        # on one 80G card -> OOM on every episode. The child runs its rollout on
        # CPU (slow but correct), keeping GPU0 exclusively with the parent.
        device = "cpu"
        policy = build_policy(cfg, device=device)
        parts = build_runtime_parts(cfg.section("runtime"))
        registry = global_registry()
        bundle = registry.get(task_dict["domain"])
        provider = bundle.task_provider_factory()
        env = bundle.adapter_factory()

        from rsi.contracts.task import PublicTask

        task = PublicTask(
            task_id=task_dict["task_id"], domain=task_dict["domain"],
            instruction=task_dict["instruction"], group_id=task_dict["group_id"],
            metadata=task_dict["metadata"],
        )
        loop = MinimalLoop(
            env=env, policy=policy, bank=load_empty_bank(),
            budgets=parts.budgets, sampling=parts.sampling,
            context_policy=parts.context_policy,
            campaign_id="episode-child", batch_index=0,
        )
        result = loop.run_episode(task, seed=seed)
        scorer = bundle.scorer_factory()
        artifact = result.final_artifact
        if artifact is None:
            from rsi.contracts.observation import ArtifactRef

            artifact = ArtifactRef(ref_id=task.task_id, kind="answer")
        record = scorer.evaluate(artifact, provider.private_ref(task.task_id))
        trace_payload = {
            "decisions": [
                {
                    "prompt_token_ids": list(d.student_prompt_token_ids),
                    "action_token_ids": list(d.sampled_action_token_ids),
                    "old_logprobs": list(d.old_logprobs),
                    "action_mask": list(d.action_mask),
                }
                for d in result.trace.decisions
            ],
            "terminated_reason": result.trace.terminated_reason,
            "final_answer": result.trace.final_answer,
        }
        q.put({"ok": True, "value": record.value, "success": record.success,
               "details": dict(record.details), "metric_name": record.metric_name,
               "task_id": record.task_id, "trace": trace_payload})
    except Exception as e:  # noqa: BLE001 - child errors surface as failure
        try:
            q.put({"ok": False, "error": repr(e)[:500]})
        except Exception:  # noqa: BLE001
            pass


def materialize_teacher_fields(
    score: Any,
    student_lp: Sequence[float],
    *,
    ok: bool,
) -> tuple[tuple[float, ...], tuple[int, ...]]:
    """Row-schema materialization of the guided teacher score (plan §5.2).

    ``PolicyGradientRowV2.validate`` requires ``teacher_logprobs_on_student``
    and ``teacher_valid_mask`` to be action-length on EVERY row, while
    ``score_decision_pair`` returns EMPTY vectors for a non-ok score (either
    prefix failed) with the contract "the caller then zeroes the row's
    auxiliary contribution (RL/outcome rows stay valid)".  This helper is
    that caller contract: a non-ok (or length-mismatched) score becomes a
    zero logprob vector + all-zero valid mask — ``validate`` passes and
    ``has_valid_pair`` (status == "ok") keeps the row out of every aux
    block; the outcome term replays unchanged.
    """
    n = len(student_lp)
    if ok:
        return (
            tuple(float(x) for x in score.guided_logprobs),
            tuple(int(m) for m in score.guided_valid_mask),
        )
    return tuple(0.0 for _ in range(n)), tuple(0 for _ in range(n))


def collect_rollouts(
    *,
    policy: Any,
    teacher_policy: Any,
    env_factory: Any,
    scorer_factory: Any,
    task_provider: Any,
    student_bank: LoadedBank,
    teacher_bank: LoadedBank,
    tasks: Sequence[PublicTask],
    budgets: BudgetSpec | None = None,
    sampling: Any | None = None,
    context_policy: Any | None = None,
    reward_fn=None,
    collect_opd: bool = True,
    score_student_actions: bool = False,
    recipes: Sequence[Recipe] = (),
    uncertain_realizability: str = "skip",
    max_targets_per_decision: int = 1,
    max_shadow_events: int = 8,
    seed: int = 0,
    campaign_id: str = "train",
    batch_index: int = 0,
    center_advantage: bool = True,
    spawn_cfg_path: str | None = None,
    bank_ref_for_child: str | None = None,
    seed_namespace: str | None = None,
    teacher_overlay_bank: LoadedBank | None = None,
    capability_id: str = "",
    teacher_mode: str = "frozen_residual_disable",
    round_start_snapshot: Any = None,
    teacher_plain_bank: LoadedBank | None = None,
) -> RolloutBatch:
    """Run Student rollouts (H0), score outcomes, build RL rows, align OPD.

    ``seed_namespace`` (P1 §4): the actor-seed namespace passed to every
    MinimalLoop — paired arms MUST pass the same value so campaign /
    output-dir / bank changes do not perturb matched rollouts' random
    streams.

    Round-plan §5.1 additions:

    - ``teacher_overlay_bank`` — under ``harness_plan`` the GUIDED side scores
      the SELECTED capability's overlay hint only; ``plain`` scores the
      STUDENT's actual rollout bank (``student_bank``, the residual).  None
      keeps the legacy routing (guided == ``teacher_bank``).
    - ``teacher_mode`` — ``frozen_residual_disable`` (legacy: teacher scores
      with the LoRA residual turned off) or ``frozen_round_start`` (teacher
      scores under the round-start snapshot; ``round_start_snapshot`` is the
      captured :class:`RoundStartSnapshot`, an empty snapshot meaning the
      frozen base).
    - ``capability_id`` — recorded on every v2 row together with the g_i
      prefix-gate verdict (``capability_applies``) so the aux eligibility can
      be checked at consumption time.
    - ``teacher_plain_bank`` — plan v2 §5.2 B2-style override: the MIN
      teacher (x_0) prefix renders from this bank instead of the student's
      rollout bank.  None (default, B1) keeps the §5.1 routing
      (plain == student_bank).  Only consumed by the aux pair rendering.
    """
    from rsi.opd.teacher import TeacherForkRunner

    budgets = budgets or BudgetSpec()
    guided_bank = teacher_overlay_bank if teacher_overlay_bank is not None else teacher_bank
    traces: list[EpisodeTrace] = []
    rewards: list[float] = []
    score_records: list[ScoreRecord] = []
    rl_rows: list[RLRow] = []
    opd_rows: list[OPDRow] = []
    v2_rows: list[PolicyGradientRowV2] = []
    alignment_records: list[DecisionAlignmentRecord] = []
    cost = CostRecord()
    _pair_scoring_ms = 0.0  # plan v2 §5.2 aux compute cost (both prefixes)
    _n_teacher_score_failures = 0  # non-ok teacher scores (rows kept, aux zeroed)
    t0 = time.perf_counter()
    _spawn_cfg_path = spawn_cfg_path
    _bank_ref_for_child = bank_ref_for_child

    teacher_runner = (
        TeacherForkRunner(
            env_factory=env_factory,
            policy=teacher_policy,
            bank=teacher_bank,
            max_shadow_events=max_shadow_events,
            sampling=sampling,
            budgets=budgets,
            context_policy=context_policy,
        )
        if collect_opd
        else None
    )

    for i, task in enumerate(tasks):
        env = env_factory()
        loop = MinimalLoop(
            env=env,
            policy=policy,
            bank=student_bank,  # Student runs H0 (+empty bank == H0)
            budgets=budgets,
            sampling=sampling,
            context_policy=context_policy,
            campaign_id=campaign_id,
            batch_index=batch_index,
            seed_namespace=seed_namespace,
        )
        # 8qsy3/r2 模式：episode 在父进程内跑（GPU 独占，已验证能跑 6.5h+数十
        # step）。单 rank 卡死风险由 torchrun elastic restart + checkpoint 恢复
        # 兜底（--max-restarts=5，checkpoint_every=5）。spawn/fork 隔离均不可行：
        # fork 破坏 CUDA（mqg3o），spawn-CPU 无法进 Triton kernel（envpp），
        # spawn-GPU 与父进程双份 19G 模型 OOM（ypw5）。
        result = loop.run_episode(task, seed=seed + i)
        trace = result.trace
        scorer = scorer_factory()
        artifact = result.final_artifact
        if artifact is None:
            from rsi.contracts.observation import ArtifactRef

            artifact = ArtifactRef(ref_id=task.task_id, kind="answer")
        record = scorer.evaluate(artifact, task_provider.private_ref(task.task_id))
        score_records.append(record)
        reward = float(reward_fn(trace, record)) if reward_fn else float(record.value)
        rewards.append(reward)
        traces.append(trace)
        cost = CostRecord(
            actor_input_tokens=cost.actor_input_tokens + total_cost(trace.events).actor_input_tokens,
            actor_output_tokens=cost.actor_output_tokens + total_cost(trace.events).actor_output_tokens,
            tool_calls=cost.tool_calls + total_cost(trace.events).tool_calls,
            wall_ms=cost.wall_ms,
        )
        # RL rows: the Student's real sampled actions with outcome advantage.
        for decision in trace.decisions:
            rl_rows.append(build_rl_row(decision, advantage=reward, reward_ref=record.task_id))
        # guide §5.1 + P0 §3.2: the OPD-as-advantage channel scores the
        # student's OWN sampled tokens under BOTH teacher prefixes (plain H0
        # and H0+bank) built from the DECISION-PRE view, with the FROZEN base
        # weights (LoRA residual disabled for scoring, restored in finally).
        # d_bank = guided - plain is the pure bank effect; the legacy fallback
        # (teacher == student prefix + live LoRA) is gone — if the pair cannot
        # be built the row records the failure and carries ZERO aux signal.
        if score_student_actions:
            from rsi.contracts.errors import ProtocolViolation
            from rsi.opd.decision_scoring import (
                build_decision_prefixes,
                score_decision_pair,
            )
            from rsi.training.lora import (
                restore_lora_residual_states,
                round_start_teacher_scope,
                set_lora_residual_enabled,
            )

            _teacher_policy_hash = (
                getattr(teacher_policy, "policy_artifact", None)
                and teacher_policy.policy_artifact.policy_id
                or ""
            )
            # plan §5.1: under harness_plan the GUIDED side is the selected
            # capability's overlay hint ONLY (teacher_overlay_bank), while the
            # PLAIN side scores the student's actual rollout view (student_bank
            # = residual).  The probe runs on the UNPATCHED decision view so
            # the g_i gate is a state-independent prefix property.
            _capability_probe = None
            if teacher_overlay_bank is not None:
                from rsi.opd.decision_scoring import capability_applies_for

                def _capability_probe(view, _b=teacher_overlay_bank, _cid=capability_id):  # noqa: E306
                    return capability_applies_for(_b, view, _cid)

            _prev_residual: list[bool] | None = None
            _prev_training_mode = False
            _round_scope: Any = None
            _round_scope_entered = False
            try:
                if hasattr(teacher_policy, "model"):
                    _prev_training_mode = bool(teacher_policy.model.training)
                    teacher_policy.model.eval()
                    if teacher_mode == "frozen_round_start":
                        if round_start_snapshot is None:
                            raise ProtocolViolation(
                                "teacher_mode=frozen_round_start requires a captured "
                                "round_start_snapshot (plan §5.3) — scoring against an "
                                "undefined teacher identity is a round-identity violation"
                            )
                        _round_scope = round_start_teacher_scope(
                            teacher_policy.model, round_start_snapshot
                        )
                        _round_scope.__enter__()
                        _round_scope_entered = True
                        _snapshot_digest = (
                            f"{_teacher_policy_hash}:round_start:{round_start_snapshot.digest}"
                        )
                    elif teacher_mode == "frozen_residual_disable":
                        _prev_residual = set_lora_residual_enabled(teacher_policy.model, False)
                        _snapshot_digest = f"{_teacher_policy_hash}:frozen_base"
                    else:
                        raise ProtocolViolation(
                            f"unknown teacher_mode {teacher_mode!r} (expected "
                            "'frozen_residual_disable' or 'frozen_round_start')"
                        )
                else:
                    _snapshot_digest = f"{_teacher_policy_hash}:frozen_base"
                _scored: list[tuple[Any, Any, Any]] = []
                for decision in trace.decisions:
                    prefixes = build_decision_prefixes(
                        decision=decision,
                        events=trace.events,
                        task=task,
                        tool_catalog=env.tool_catalog(),
                        plain_bank=student_bank if teacher_plain_bank is None else teacher_plain_bank,
                        guided_bank=guided_bank,
                        context_policy=context_policy,
                        encode_fn=teacher_policy.encode,
                        capability_probe=_capability_probe,
                        capability_id=capability_id,
                    )
                    score = score_decision_pair(
                        decision=decision,
                        prefixes=prefixes,
                        teacher_policy=teacher_policy,
                        teacher_policy_hash=_teacher_policy_hash,
                        teacher_snapshot_digest=_snapshot_digest,
                    )
                    _scored.append((decision, prefixes, score))
                    _pair_scoring_ms += score.latency_ms
            finally:
                if _round_scope_entered:
                    _round_scope.__exit__(None, None, None)
                    if _prev_training_mode and hasattr(teacher_policy, "model"):
                        teacher_policy.model.train()
                elif _prev_residual is not None and hasattr(teacher_policy, "model"):
                    restore_lora_residual_states(teacher_policy.model, _prev_residual)
                    if _prev_training_mode:
                        teacher_policy.model.train()
            for decision, prefixes, score in _scored:
                student_lp = list(decision.old_logprobs)
                if len(student_lp) != len(decision.sampled_action_token_ids):
                    continue  # length contract violation — skip, never truncate
                # score_decision_pair contract: a non-ok score (either prefix
                # failed / length mismatch / nonfinite) returns EMPTY vectors
                # and "the caller then zeroes the row's auxiliary contribution
                # (RL/outcome rows stay valid)".  The row schema requires the
                # guided vector to be action-length ALWAYS, so a failed score
                # is materialized as ZERO logprobs + all-zero valid mask + the
                # failure status: validate() passes, has_valid_pair() (status
                # == "ok") keeps the row out of every aux block, the outcome
                # term replays unchanged (r2 smoke postmortem: raw empty
                # vectors hit the length-mismatch ProtocolViolation and killed
                # the whole 16-rank run on 2 failed scores out of ~700).
                _score_ok = (
                    score.teacher_status == "ok"
                    and len(score.guided_logprobs) == len(student_lp)
                    and len(score.guided_valid_mask) == len(student_lp)
                )
                guided_vec, valid = materialize_teacher_fields(score, student_lp, ok=_score_ok)
                if not _score_ok:
                    _n_teacher_score_failures += 1
                    if _n_teacher_score_failures <= 8:
                        print(
                            f"[collector] teacher score non-ok ({score.teacher_status}) "
                            f"decision={decision.record_id()} action_len={len(student_lp)} "
                            "— row kept for outcome RL, aux contribution zeroed",
                            flush=True,
                        )
                # clamp confidence: valid-token coverage of this action
                n_valid = sum(valid)
                confidence = (n_valid / len(valid)) if valid else 0.0
                v2_rows.append(
                    PolicyGradientRowV2(
                        row_id=digest_of({"d": decision.record_id(), "kind": "pgv2"}),
                        episode_id=decision.episode_id,
                        decision_index=decision.decision_index,
                        task_group_id=task.group_id,
                        prompt_token_ids=tuple(decision.student_prompt_token_ids),
                        action_token_ids=tuple(decision.sampled_action_token_ids),
                        old_logprobs=tuple(float(x) for x in student_lp),
                        action_mask=tuple(decision.action_mask),
                        # episode outcome; the service.py centering pass rewrites it
                        # to reward - batch_mean under outcome_advantage=official.
                        outcome_advantage=reward,
                        # guided-prefix score (canonical teacher feedback)
                        teacher_logprobs_on_student=guided_vec,
                        teacher_valid_mask=tuple(valid),
                        teacher_confidence=float(confidence),
                        reference_logprobs=tuple(score.reference_logprobs) if hasattr(score, "reference_logprobs") else (),
                        # P0 §3.2 paired-plain counterpart + identity
                        teacher_plain_logprobs=tuple(score.plain_logprobs),
                        teacher_plain_valid_mask=tuple(score.plain_valid_mask),
                        plain_prefix_hash=score.plain_prefix_hash,
                        guided_prefix_hash=score.guided_prefix_hash,
                        teacher_snapshot_digest=score.teacher_snapshot_digest,
                        teacher_status=score.teacher_status,
                        # plan §5.2 g_i prefix gate: -1 = no probe ran (legacy
                        # ungated rows), 0/1 = the selected capability's
                        # applies-verdict on this decision's unpatched view.
                        capability_applies=(
                            -1
                            if score.capability_applies is None
                            else (1 if score.capability_applies else 0)
                        ),
                        capability_id=score.capability_id or capability_id,
                        behavior_policy_hash=decision.policy_digest,
                        teacher_policy_hash=_teacher_policy_hash,
                        reference_policy_hash="",
                        teacher_context_ref=score.guided_prefix_hash,
                        actor_seed=int(decision.actor_sampling_seed or 0),
                        env_seed=int(seed + i),
                    )
                )
        # OPD rows: Teacher branches aligned to Student-native supervision.
        if collect_opd and teacher_runner is not None:
            records, _stats = collect_opd_rows(
                policy=policy,
                teacher_policy=teacher_policy,
                env=env,
                bank=teacher_bank,
                task=task,
                trace=trace,
                recipes=recipes,
                uncertain_realizability=uncertain_realizability,
                max_targets_per_decision=max_targets_per_decision,
                max_shadow_events=max_shadow_events,
                teacher_runner=teacher_runner,
                # guide §2 P0 (collector.py): the teacher branch must render
                # under the SAME context policy the student rendered under —
                # the pre-fix default ContextPolicy silently diverged from the
                # H0 profile and invalidated same-state supervision.
                context_policy=context_policy,
            )
            alignment_records.extend(records)
            opd_rows.extend(r.opd_row for r in records if r.opd_row is not None)
        env.close()

    # Batch-centered advantage (REINFORCE-style baseline); per-row reward kept
    # in reward_ref for audit.  Distributed callers center later with the
    # GLOBAL mean reward (center_advantage=False).
    if rl_rows and center_advantage:
        mean_r = sum(rewards) / max(1, len(rewards))
        rl_rows = [
            RLRow(
                row_id=r.row_id,
                episode_id=r.episode_id,
                decision_index=r.decision_index,
                prompt_token_ids=r.prompt_token_ids,
                action_token_ids=r.action_token_ids,
                old_logprobs=r.old_logprobs,
                action_mask=r.action_mask,
                advantage=r.advantage - mean_r if len(rewards) > 1 else r.advantage,
                reward_ref=r.reward_ref,
                behavior_policy_version=r.behavior_policy_version,
            )
            for r in rl_rows
        ]
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return RolloutBatch(
        traces=tuple(traces),
        rewards=tuple(rewards),
        rl_rows=tuple(rl_rows),
        opd_rows=tuple(opd_rows),
        v2_rows=tuple(v2_rows),
        score_records=tuple(score_records),
        cost=cost,
        wall_ms=wall_ms,
        alignment_records=tuple(alignment_records),
        teacher_pair_scoring_ms=_pair_scoring_ms,
        teacher_score_failures=_n_teacher_score_failures,
    )
