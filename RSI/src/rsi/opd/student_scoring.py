"""Sampled-action teacher/reference scoring (guide §5.1 — OPD as advantage).

A DIFFERENT supervision path from ``opd.scoring.score_aligned_target``:

===========================  ===================  ====================  ==========
path                          supervises            needs teacher target   used by
===========================  ===================  ====================  ==========
``collect_opd_rows``          aligned teacher       yes                   CE / gated
                              action                                       gap (legacy)
``score_student_decision``    the student's OWN     no — any legal        harness_opd_adv_rl
``score_student_decisions``   sampled action ids    teacher prefix works  (signed advantage)
===========================  ===================  ====================  ==========

The teacher NEVER regenerates a replacement action here: it teacher-forces the
student's exact sampled token ids under a bank-conditioned prefix.  Nothing
downstream of the decision (observations, outcomes, final answers) is read;
nothing private (gold refs, outcome rewards) enters the prompt.

``SampledTeacherScore`` carries the identity fields §5.1 requires
(decision_id, teacher prompt ids, action digest, validity mask, teacher/bank/
prefix/renderer hashes, reject reason, latency).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from rsi.contracts.common import digest_of
from rsi.contracts.errors import InfraError
from rsi.contracts.trace import DecisionRecord

STUDENT_SCORING_VERSION = "student_scoring_v1"
RENDERER_VERSION = "h0_renderer_v1"


@dataclass(frozen=True)
class SampledTeacherScore:
    """Teacher/reference logprobs on the student's sampled action tokens."""

    decision_id: str
    teacher_prompt_token_ids: tuple[int, ...]
    student_action_digest: str
    teacher_logprobs: tuple[float, ...]
    teacher_valid_mask: tuple[int, ...]
    reference_logprobs: tuple[float, ...]
    teacher_policy_hash: str
    bank_hash: str
    prefix_hash: str
    renderer_version: str
    reject_reason: str | None = None
    latency_ms: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "teacher_prompt_token_ids": list(self.teacher_prompt_token_ids),
            "student_action_digest": self.student_action_digest,
            "teacher_logprobs": list(self.teacher_logprobs),
            "teacher_valid_mask": list(self.teacher_valid_mask),
            "reference_logprobs": list(self.reference_logprobs),
            "teacher_policy_hash": self.teacher_policy_hash,
            "bank_hash": self.bank_hash,
            "prefix_hash": self.prefix_hash,
            "renderer_version": self.renderer_version,
            "reject_reason": self.reject_reason,
            "latency_ms": self.latency_ms,
        }


def score_student_decision(
    *,
    decision: DecisionRecord,
    teacher_policy: Any,
    reference_policy: Any | None = None,
    teacher_prefix_token_ids: Sequence[int] | None = None,
    teacher_policy_hash: str = "",
    bank_hash: str = "",
    scoring_version: str = STUDENT_SCORING_VERSION,
) -> SampledTeacherScore:
    """Teacher-score ONE student decision's exact sampled action tokens.

    Inputs (all causal, guide §5.1/§5.2):

    - ``decision``: the student's recorded decision —
      ``student_prompt_token_ids`` (the prefix the student actually rendered)
      and ``sampled_action_token_ids`` (its raw sampled tokens) are used
      VERBATIM; nothing is re-encoded or re-rendered.
    - ``teacher_prefix_token_ids``: the teacher-side prompt ids at the same
      decision state (H0 base + bank guidance, e.g. the TeacherBranch's
      recorded ``decision_prompt_token_ids``).  Falls back to the student's
      own prompt ids ONLY when no bank-conditioned prefix exists (teacher ==
      student + empty bank) — that fallback is flagged in ``reject_reason``
      as ``student_prefix_fallback`` so signal audits can distinguish it.
    - ``reference_policy``: optional frozen base policy scored on the same
      tokens (the A^ref term; §4.2).  Missing reference scores are NOT
      fabricated — the row's reference fields stay empty and the training
      entry refuses to enable beta>0 without them.

    Reads nothing after ``decision.public_event_end``; never sees outcomes.
    """
    t0 = time.perf_counter()
    action_ids = tuple(int(t) for t in decision.sampled_action_token_ids)
    action_digest = digest_of({"action_ids": list(action_ids)})[:16]
    if not action_ids:
        return SampledTeacherScore(
            decision_id=decision.record_id(),
            teacher_prompt_token_ids=(),
            student_action_digest=action_digest,
            teacher_logprobs=(),
            teacher_valid_mask=(),
            reference_logprobs=(),
            teacher_policy_hash=teacher_policy_hash,
            bank_hash=bank_hash,
            prefix_hash="",
            renderer_version=RENDERER_VERSION,
            reject_reason="empty_action",
            latency_ms=0.0,
        )
    if teacher_prefix_token_ids:
        prefix_ids = tuple(int(t) for t in teacher_prefix_token_ids)
        fallback = False
    else:
        # teacher==student+empty-bank degenerate case: same prompt ids.
        prefix_ids = tuple(int(t) for t in decision.student_prompt_token_ids)
        fallback = True
    prefix_hash = digest_of({"prefix_ids": list(prefix_ids)})[:16]

    reject: str | None = "student_prefix_fallback" if fallback else None
    try:
        teacher_lp = list(teacher_policy.teacher_force_logprobs(list(prefix_ids), list(action_ids)))
    except InfraError:
        raise
    except Exception as e:  # noqa: BLE001 - scoring failure masks the row, never fakes it
        return SampledTeacherScore(
            decision_id=decision.record_id(),
            teacher_prompt_token_ids=prefix_ids,
            student_action_digest=action_digest,
            teacher_logprobs=(),
            teacher_valid_mask=tuple(0 for _ in action_ids),
            reference_logprobs=(),
            teacher_policy_hash=teacher_policy_hash,
            bank_hash=bank_hash,
            prefix_hash=prefix_hash,
            renderer_version=RENDERER_VERSION,
            reject_reason=f"teacher_scoring_failed:{type(e).__name__}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    if len(teacher_lp) != len(action_ids):
        return SampledTeacherScore(
            decision_id=decision.record_id(),
            teacher_prompt_token_ids=prefix_ids,
            student_action_digest=action_digest,
            teacher_logprobs=(),
            teacher_valid_mask=tuple(0 for _ in action_ids),
            reference_logprobs=(),
            teacher_policy_hash=teacher_policy_hash,
            bank_hash=bank_hash,
            prefix_hash=prefix_hash,
            renderer_version=RENDERER_VERSION,
            reject_reason="teacher_logprob_length_mismatch",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    import math as _math

    valid_mask = tuple(1 if _math.isfinite(x) else 0 for x in teacher_lp)
    ref_lp: list[float] = []
    if reference_policy is not None:
        ref_lp = list(reference_policy.teacher_force_logprobs(list(prefix_ids), list(action_ids)))
        if len(ref_lp) != len(action_ids):
            ref_lp = []
    latency = (time.perf_counter() - t0) * 1000.0
    return SampledTeacherScore(
        decision_id=decision.record_id(),
        teacher_prompt_token_ids=prefix_ids,
        student_action_digest=action_digest,
        teacher_logprobs=tuple(float(x) for x in teacher_lp),
        teacher_valid_mask=valid_mask,
        reference_logprobs=tuple(float(x) for x in ref_lp),
        teacher_policy_hash=teacher_policy_hash,
        bank_hash=bank_hash,
        prefix_hash=prefix_hash,
        renderer_version=RENDERER_VERSION,
        reject_reason=reject,
        latency_ms=latency,
    )


def score_student_decisions(
    *,
    decisions: Sequence[DecisionRecord],
    teacher_policy: Any,
    reference_policy: Any | None = None,
    teacher_prefixes: Mapping[str, Sequence[int]] | None = None,
    teacher_policy_hash: str = "",
    bank_hash: str = "",
) -> list[SampledTeacherScore]:
    """Batch wrapper over :func:`score_student_decision`.

    ``teacher_prefixes`` maps ``decision.record_id()`` -> teacher prompt ids
    (from the teacher branch fork at that decision).  Decisions without an
    entry fall back to the student prefix and are flagged.
    """
    teacher_prefixes = teacher_prefixes or {}
    out = []
    for d in decisions:
        out.append(
            score_student_decision(
                decision=d,
                teacher_policy=teacher_policy,
                reference_policy=reference_policy,
                teacher_prefix_token_ids=teacher_prefixes.get(d.record_id()),
                teacher_policy_hash=teacher_policy_hash,
                bank_hash=bank_hash,
            )
        )
    return out
