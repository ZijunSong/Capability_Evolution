"""Teacher-signal audit (guide §5.3) — does the teacher prompt actually carry
Harness capability, and is its signed gap informative?

Per domain: sample work_train tasks, run student H0 episodes, fork teacher
branches (H0 + champion bank) at decision points, and score the student's
SAMPLED action tokens under the teacher prefix.  Checks:

1. prefix quality      — teacher prefix differs from the student prompt
                         (bank guidance present), changed-view rate.
2. coverage            — teacher_valid_token_coverage over eligible decisions
                         (denominator: ALL student tokens AND eligible tokens).
3. signed-gap health   — delta_abs_mean, positive/negative/zero fractions,
                         per action-type breakdown (finish / search / click /
                         other), clipping rate at ±gap_clip.
4. empty-bank control  — same weights, same prompt, EMPTY bank ⇒ gap must be
                         numerical noise (|gap| <= eps).

Writes ``teacher_signal_audit.json`` per domain; nothing is trained.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from rsi.contracts.common import digest_of
from rsi.contracts.task import PublicTask


@dataclass
class SignalAudit:
    domain: str
    n_tasks: int = 0
    n_episodes: int = 0
    n_decisions: int = 0
    n_eligible: int = 0  # decisions with a valid teacher prefix candidate
    n_scored: int = 0
    n_valid_tokens: int = 0
    n_student_tokens: int = 0
    n_eligible_tokens: int = 0
    # prefix-quality
    teacher_prefix_matches_student: int = 0  # identical prefix = bank added nothing
    teacher_changed_view_rate: float = 0.0
    # gap distribution
    gaps: list[float] = field(default_factory=list)
    gap_pos: int = 0
    gap_neg: int = 0
    gap_zero: int = 0
    clip_hits: int = 0
    per_action_kind: dict[str, list[float]] = field(default_factory=dict)
    # empty-bank control
    control_gaps: list[float] = field(default_factory=list)
    # rejects (§10: where the signal is being lost)
    reject_reasons: dict[str, int] = field(default_factory=dict)
    fork_failures: int = 0
    extra_cost_ms: float = 0.0

    # ------------------------------------------------------------------
    @property
    def teacher_valid_token_coverage(self) -> float:
        return self.n_valid_tokens / max(1, self.n_student_tokens)

    @property
    def eligible_coverage(self) -> float:
        return self.n_valid_tokens / max(1, self.n_eligible_tokens)

    @property
    def delta_abs_mean(self) -> float:
        return statistics.fmean([abs(g) for g in self.gaps]) if self.gaps else 0.0

    def control_abs_mean(self) -> float:
        return statistics.fmean([abs(g) for g in self.control_gaps]) if self.control_gaps else 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "n_tasks": self.n_tasks,
            "n_episodes": self.n_episodes,
            "n_decisions": self.n_decisions,
            "n_eligible": self.n_eligible,
            "n_scored": self.n_scored,
            "teacher_valid_token_coverage": self.teacher_valid_token_coverage,
            "eligible_coverage": self.eligible_coverage,
            "n_student_tokens": self.n_student_tokens,
            "n_eligible_tokens": self.n_eligible_tokens,
            "n_valid_tokens": self.n_valid_tokens,
            "teacher_prefix_matches_student": self.teacher_prefix_matches_student,
            "teacher_changed_view_rate": self.teacher_changed_view_rate,
            "delta_abs_mean": self.delta_abs_mean,
            "gap_positive_frac": self.gap_pos / max(1, len(self.gaps)),
            "gap_negative_frac": self.gap_neg / max(1, len(self.gaps)),
            "gap_zero_frac": self.gap_zero / max(1, len(self.gaps)),
            "clip_fraction": self.clip_hits / max(1, len(self.gaps)),
            "per_action_kind": {
                k: {
                    "n": len(v),
                    "abs_mean": statistics.fmean([abs(x) for x in v]) if v else 0.0,
                    "mean": statistics.fmean(v) if v else 0.0,
                    "negative_frac": sum(1 for x in v if x < 0) / max(1, len(v)),
                }
                for k, v in sorted(self.per_action_kind.items())
            },
            "empty_bank_control_abs_mean": self.control_abs_mean(),
            "reject_reasons": dict(self.reject_reasons),
            "fork_failures": self.fork_failures,
            "extra_cost_ms": self.extra_cost_ms,
        }


def classify_action(action_text: str) -> str:
    t = (action_text or "").strip().lower()
    head = t.split("(")[0].strip().strip('"\'')
    if "finish" in head or "submit" in head or head.startswith("finish"):
        return "finish"
    for k in ("search", "click", "navigate", "goto"):
        if head.startswith(k):
            return k
    if "put" in head or "take" in head or "pick" in head or "place" in head:
        return "manipulate"
    return "other"


def run_teacher_signal_audit(
    *,
    domain: str,
    cfg: Any,
    bank_ref: str,
    out_path: str | Path,
    n_tasks: int = 64,
    max_decisions_per_episode: int = 8,
    max_control_decisions: int = 16,
    seed: int = 0,
    gap_clip: float = 2.0,
    bank_empty_ref: str | None = None,
    device: str | None = None,
) -> SignalAudit:
    """Run the §5.3 audit for one domain.  Scoring-only — never trains."""
    import os

    from rsi.harness.loader import load_bank_ref, load_empty_bank
    from rsi.opd.student_scoring import score_student_decision
    from rsi.providers.factory import build_policy
    from rsi.runtime.factory import build_runtime_parts
    from rsi.runtime.loop import MinimalLoop
    from rsi.environments.registry import global_registry

    cfg_path = cfg.config_path
    parts = build_runtime_parts(cfg.section("runtime"))
    policy = build_policy(cfg, device=device)
    bank = load_bank_ref(bank_ref)
    empty_bank = load_empty_bank()
    registry = global_registry()
    bundle = registry.get(domain)
    provider = bundle.task_provider_factory()
    pool = list(provider.public_tasks("work_train"))
    if not pool:
        raise RuntimeError(f"domain {domain}: empty work_train pool")
    import random

    rng = random.Random(seed or cfg.seed)
    tasks = rng.sample(pool, min(n_tasks, len(pool)))
    audit = SignalAudit(domain=domain)
    audit.n_tasks = len(tasks)
    t_start = time.perf_counter()

    for i, task in enumerate(tasks):
        env = bundle.adapter_factory()
        loop = MinimalLoop(
            env=env,
            policy=policy,
            bank=empty_bank,
            budgets=parts.budgets,
            sampling=parts.sampling,
            context_policy=parts.context_policy,
            campaign_id=f"audit-{domain}",
            batch_index=0,
        )
        try:
            result = loop.run_episode(task, seed=seed + i)
        except Exception as e:  # noqa: BLE001 - audit survives per-episode errors
            audit.reject_reasons[f"episode_error:{type(e).__name__}"] = (
                audit.reject_reasons.get(f"episode_error:{type(e).__name__}", 0) + 1
            )
            env.close()
            continue
        audit.n_episodes += 1
        trace = result.trace
        decisions = list(trace.decisions)[:max_decisions_per_episode]
        from rsi.opd.pipeline import _resolve_decision_snapshot
        from rsi.opd.teacher import TeacherForkRunner

        runner = TeacherForkRunner(
            env_factory=bundle.adapter_factory,
            policy=policy,
            bank=bank,
            sampling=parts.sampling,
            budgets=parts.budgets,
            context_policy=parts.context_policy,
            max_shadow_events=4,
        )
        for j, decision in enumerate(decisions):
            audit.n_decisions += 1
            audit.n_student_tokens += sum(decision.action_mask or ())
            if decision.public_event_end is None or int(decision.public_event_end) < 0:
                audit.reject_reasons["no_public_event_end"] = (
                    audit.reject_reasons.get("no_public_event_end", 0) + 1
                )
                continue
            audit.n_eligible += 1
            audit.n_eligible_tokens += sum(decision.action_mask or ())
            # teacher fork at THIS decision's snapshot with the causal prefix
            try:
                snapshot = _resolve_decision_snapshot(env, decision)
                branch = runner.run_branch(
                    base_env=env,
                    snapshot_ref=snapshot,
                    task=task,
                    student_events=tuple(trace.events[: int(decision.public_event_end)]),
                    decision_index=j,
                )
            except Exception as e:  # noqa: BLE001 - recorded, audit continues
                audit.fork_failures += 1
                key = f"fork_fail:{type(e).__name__}"
                audit.reject_reasons[key] = audit.reject_reasons.get(key, 0) + 1
                continue
            audit.extra_cost_ms += branch.cost.wall_ms
            teacher_prefix = branch.decision_prompt_token_ids or ()
            if teacher_prefix and tuple(teacher_prefix) == tuple(decision.student_prompt_token_ids):
                audit.teacher_prefix_matches_student += 1
            score = score_student_decision(
                decision=decision,
                teacher_policy=policy,
                teacher_prefix_token_ids=teacher_prefix or None,
                teacher_policy_hash=policy.policy_artifact.policy_id,
                bank_hash=bank.bank_digest,
            )
            if score.reject_reason:
                audit.reject_reasons[score.reject_reason] = (
                    audit.reject_reasons.get(score.reject_reason, 0) + 1
                )
            if not score.teacher_logprobs or not any(score.teacher_valid_mask):
                continue
            audit.n_scored += 1
            action_text = score.student_action_digest  # full text kept in trace
            # gap per valid token vs the student's recorded behavior logprobs
            for t_idx, (tlp, vmask) in enumerate(
                zip(score.teacher_logprobs, score.teacher_valid_mask)
            ):
                if not vmask or t_idx >= len(decision.old_logprobs):
                    continue
                slp = decision.old_logprobs[t_idx]
                gap = float(tlp) - float(slp)
                audit.gaps.append(gap)
                audit.n_valid_tokens += 1
                if abs(gap) > gap_clip:
                    audit.clip_hits += 1
                if gap > 1e-6:
                    audit.gap_pos += 1
                elif gap < -1e-6:
                    audit.gap_neg += 1
                else:
                    audit.gap_zero += 1
                # per-action-kind: classify from the decoded action text
                kind = classify_action(policy.decode(list(decision.sampled_action_token_ids)))
                audit.per_action_kind.setdefault(kind, []).append(gap)

            # empty-bank control on a small subset (same weights, same prompt,
            # empty bank ⇒ gap must be numerical noise)
            if audit.n_scored <= max_control_decisions:
                ctrl = score_student_decision(
                    decision=decision,
                    teacher_policy=policy,
                    teacher_prefix_token_ids=tuple(decision.student_prompt_token_ids),
                    teacher_policy_hash=policy.policy_artifact.policy_id,
                    bank_hash=empty_bank.bank_digest,
                )
                for t_idx, (tlp, vmask) in enumerate(
                    zip(ctrl.teacher_logprobs, ctrl.teacher_valid_mask)
                ):
                    if vmask and t_idx < len(decision.old_logprobs):
                        audit.control_gaps.append(float(tlp) - float(decision.old_logprobs[t_idx]))
        env.close()

    # changed-view rate: fraction of scored decisions whose teacher prefix was
    # NOT byte-identical to the student prompt (bank actually added guidance)
    audited_prefix = audit.n_scored + audit.teacher_prefix_matches_student
    audit.teacher_changed_view_rate = (
        1.0 - (audit.teacher_prefix_matches_student / max(1, audited_prefix))
    )
    payload = {
        "schema": "teacher_signal_audit_v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config_digest": cfg.digest(),
        "bank_ref": str(bank_ref),
        "bank_digest": bank.bank_digest,
        "policy_id": policy.policy_artifact.policy_id,
        "gap_clip": gap_clip,
        "audit": audit.to_json(),
        "wall_ms": (time.perf_counter() - t_start) * 1000.0,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
    print(f"[audit:{domain}] scored={audit.n_scored} coverage={audit.teacher_valid_token_coverage:.3f} "
          f"delta_abs_mean={audit.delta_abs_mean:.4f} control={audit.control_abs_mean():.5f} "
          f"rejects={sum(audit.reject_reasons.values())}", flush=True)
    return audit
