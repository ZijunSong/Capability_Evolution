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
    use_teacher_fork: bool = False,
) -> SignalAudit:
    """Run the §5.3 audit for one domain.  Scoring-only — never trains.

    P0 §3.2: the DEFAULT path rebuilds the decision-pre view from the verified
    trace slice and scores the (guided, plain) prefix pair through the SHARED
    ``opd.decision_scoring`` entry — the same path training uses.  The old
    TeacherForkRunner branch path stays behind ``use_teacher_fork=True`` for
    alternative-action validation; it is NOT used for scoring-only audits
    (it re-initialized components per decision and historically consumed a
    late event boundary)."""
    import os

    from rsi.harness.loader import load_bank_ref, load_empty_bank
    from rsi.opd.decision_scoring import (
        build_decision_prefixes,
        paired_gap_stats,
        score_decision_pair,
    )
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
    pair_decisions = 0
    d_base_all: list[float] = []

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
        for j, decision in enumerate(decisions):
            audit.n_decisions += 1
            audit.n_student_tokens += sum(decision.action_mask or ())
            prefixes = build_decision_prefixes(
                decision=decision,
                events=trace.events,
                task=task,
                tool_catalog=env.tool_catalog(),
                plain_bank=empty_bank,
                guided_bank=bank,
                context_policy=parts.context_policy,
                encode_fn=policy.encode,
            )
            if not prefixes.ok:
                key = f"prefix:{prefixes.error}"
                audit.reject_reasons[key] = audit.reject_reasons.get(key, 0) + 1
                continue
            if prefixes.reconstruction_ok is False:
                key = "reconstruction_mismatch"
                audit.reject_reasons[key] = audit.reject_reasons.get(key, 0) + 1
                continue
            audit.n_eligible += 1
            audit.n_eligible_tokens += sum(decision.action_mask or ())
            pair_decisions += 1
            teacher_prefix = prefixes.guided_prefix_token_ids
            if tuple(teacher_prefix) == tuple(decision.student_prompt_token_ids):
                audit.teacher_prefix_matches_student += 1
            score = score_decision_pair(
                decision=decision,
                prefixes=prefixes,
                teacher_policy=policy,
                teacher_policy_hash=policy.policy_artifact.policy_id,
                teacher_snapshot_digest=f"{policy.policy_artifact.policy_id}:frozen_base",
            )
            if score.teacher_status != "ok":
                audit.reject_reasons[score.teacher_status] = (
                    audit.reject_reasons.get(score.teacher_status, 0) + 1
                )
            if not score.paired_ok:
                continue
            audit.n_scored += 1
            # gap per valid pair token: d_bank = guided - plain (the BANK
            # effect — the audit's signal metric), vs the empty-bank control
            # d_base = plain - behavior (frozen-base/numerics noise floor).
            stats = paired_gap_stats(score, decision.old_logprobs)
            for t_idx in range(len(score.guided_logprobs)):
                if not (score.guided_valid_mask[t_idx] and score.plain_valid_mask[t_idx]):
                    continue
                if t_idx >= len(decision.old_logprobs):
                    continue
                gap = score.guided_logprobs[t_idx] - score.plain_logprobs[t_idx]
                audit.gaps.append(gap)
                audit.n_valid_tokens += 1
                d_base_all.append(score.plain_logprobs[t_idx] - decision.old_logprobs[t_idx])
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

            # empty-bank control (numerical noise floor): the plain score vs
            # the student's recorded behavior logprobs, on a small subset.
            if audit.n_scored <= max_control_decisions:
                for t_idx in range(len(score.plain_logprobs)):
                    if score.plain_valid_mask[t_idx] and t_idx < len(decision.old_logprobs):
                        audit.control_gaps.append(
                            score.plain_logprobs[t_idx] - decision.old_logprobs[t_idx]
                        )
        env.close()

    # changed-view rate: fraction of ELIGIBLE decisions whose guided prefix was
    # NOT byte-identical to the student prompt (bank actually added guidance).
    # r2 fix (2026-11-27): the old denominator (n_scored + matches) double-
    # counted matched decisions — a bank that adds nothing to every decision
    # (matches == n_eligible, e.g. a reactive bank whose text never reaches the
    # decision-pre view) reported 0.5 instead of 0.0.
    audit.teacher_changed_view_rate = (
        1.0 - (audit.teacher_prefix_matches_student / max(1, audit.n_eligible))
    )
    payload = {
        "schema": "teacher_signal_audit_v2_paired",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config_digest": cfg.digest(),
        "bank_ref": str(bank_ref),
        "bank_digest": bank.bank_digest,
        "policy_id": policy.policy_artifact.policy_id,
        "gap_clip": gap_clip,
        "scoring_version": "decision_scoring_paired_v1",
        "boundary_version": "pre_sample_v1",
        "n_pair_decisions": pair_decisions,
        "d_base_abs_mean": (
            sum(abs(x) for x in d_base_all) / len(d_base_all) if d_base_all else 0.0
        ),
        "d_base_mean": sum(d_base_all) / len(d_base_all) if d_base_all else 0.0,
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
