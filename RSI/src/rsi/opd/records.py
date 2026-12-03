"""Training-row construction (task book §8.1).

Two row kinds that must never be confused:

- **RL row** — the Student's *real sampled action* under the exact H0 token
  prefix it saw; feeds CISPO/outcome RL.  Teacher actions never replace the
  sampled action; old logprobs are never mixed.
- **OPD row** — the aligned Teacher-derived Student action under (Student H0
  prefix + private Teacher prefix, stored separately); feeds the gated
  projected-gap loss.

``DecisionRecord`` fields are the audit backbone; rows carry references, not
re-assembled prompts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from rsi.contracts.action import Action
from rsi.contracts.common import JSONValue, digest_of
from rsi.contracts.errors import ProtocolViolation
from rsi.contracts.trace import AlignmentResult, DecisionRecord
from rsi.opd.scoring import TargetScore


@dataclass(frozen=True)
class RLRow:
    row_id: str
    episode_id: str
    decision_index: int
    prompt_token_ids: tuple[int, ...]
    action_token_ids: tuple[int, ...]
    old_logprobs: tuple[float, ...]
    action_mask: tuple[int, ...]
    advantage: float
    reward_ref: str
    behavior_policy_version: str

    def to_json(self) -> dict[str, JSONValue]:
        return {
            "row_id": self.row_id,
            "episode_id": self.episode_id,
            "decision_index": self.decision_index,
            "prompt_token_ids": list(self.prompt_token_ids),
            "action_token_ids": list(self.action_token_ids),
            "old_logprobs": list(self.old_logprobs),
            "action_mask": list(self.action_mask),
            "advantage": self.advantage,
            "reward_ref": self.reward_ref,
            "behavior_policy_version": self.behavior_policy_version,
        }

    @staticmethod
    def from_json(obj: Mapping[str, Any]) -> "RLRow":
        return RLRow(
            row_id=str(obj["row_id"]),
            episode_id=str(obj["episode_id"]),
            decision_index=int(obj["decision_index"]),
            prompt_token_ids=tuple(int(x) for x in obj["prompt_token_ids"]),
            action_token_ids=tuple(int(x) for x in obj["action_token_ids"]),
            old_logprobs=tuple(float(x) for x in obj["old_logprobs"]),
            action_mask=tuple(int(x) for x in obj["action_mask"]),
            advantage=float(obj["advantage"]),
            reward_ref=str(obj["reward_ref"]),
            behavior_policy_version=str(obj["behavior_policy_version"]),
        )


@dataclass(frozen=True)
class OPDRow:
    row_id: str
    episode_id: str
    decision_index: int
    student_prompt_token_ids: tuple[int, ...]
    teacher_prompt_token_ids: tuple[int, ...]
    target_token_ids: tuple[int, ...]
    target_mask: tuple[int, ...]
    target_action: Action | None
    target_kind: str
    alignment_route: str
    source_event_ids: tuple[str, ...]
    realizability_json: Mapping[str, JSONValue]
    provenance_json: Mapping[str, JSONValue]
    token_weight: tuple[float, ...] = ()
    # Teacher-forced logprobs of the target tokens on both sides (auditable).
    student_logprobs: tuple[float, ...] = ()
    teacher_logprobs: tuple[float, ...] = ()

    def to_json(self) -> dict[str, JSONValue]:
        return {
            "row_id": self.row_id,
            "episode_id": self.episode_id,
            "decision_index": self.decision_index,
            "student_prompt_token_ids": list(self.student_prompt_token_ids),
            "teacher_prompt_token_ids": list(self.teacher_prompt_token_ids),
            "target_token_ids": list(self.target_token_ids),
            "target_mask": list(self.target_mask),
            "target_action": self.target_action.to_json() if self.target_action else None,
            "target_kind": self.target_kind,
            "alignment_route": self.alignment_route,
            "source_event_ids": list(self.source_event_ids),
            "realizability": dict(self.realizability_json),
            "provenance": dict(self.provenance_json),
            "token_weight": list(self.token_weight),
            "student_logprobs": list(self.student_logprobs),
            "teacher_logprobs": list(self.teacher_logprobs),
        }

    @staticmethod
    def from_json(obj: Mapping[str, Any]) -> "OPDRow":
        from rsi.contracts.action import action_from_json

        raw_action = obj.get("target_action")
        return OPDRow(
            row_id=str(obj["row_id"]),
            episode_id=str(obj["episode_id"]),
            decision_index=int(obj["decision_index"]),
            student_prompt_token_ids=tuple(int(x) for x in obj["student_prompt_token_ids"]),
            teacher_prompt_token_ids=tuple(int(x) for x in obj["teacher_prompt_token_ids"]),
            target_token_ids=tuple(int(x) for x in obj["target_token_ids"]),
            target_mask=tuple(int(x) for x in obj["target_mask"]),
            target_action=action_from_json(raw_action) if raw_action else None,
            target_kind=str(obj["target_kind"]),
            alignment_route=str(obj["alignment_route"]),
            source_event_ids=tuple(str(x) for x in obj["source_event_ids"]),
            realizability_json=dict(obj.get("realizability") or {}),
            provenance_json=dict(obj.get("provenance") or {}),
            token_weight=tuple(float(x) for x in (obj.get("token_weight") or ())),
            student_logprobs=tuple(float(x) for x in (obj.get("student_logprobs") or ())),
            teacher_logprobs=tuple(float(x) for x in (obj.get("teacher_logprobs") or ())),
        )


def build_rl_row(decision: DecisionRecord, *, advantage: float, reward_ref: str) -> RLRow:
    return RLRow(
        row_id=digest_of({"d": decision.record_id(), "kind": "rl"}),
        episode_id=decision.episode_id,
        decision_index=decision.decision_index,
        prompt_token_ids=tuple(decision.student_prompt_token_ids),
        action_token_ids=tuple(decision.sampled_action_token_ids),
        old_logprobs=tuple(decision.old_logprobs),
        action_mask=tuple(decision.action_mask),
        advantage=float(advantage),
        reward_ref=reward_ref,
        behavior_policy_version=decision.behavior_policy_version,
    )


def build_opd_row(decision: DecisionRecord, score: TargetScore, alignment: AlignmentResult) -> OPDRow:
    return OPDRow(
        row_id=digest_of({"d": decision.record_id(), "kind": "opd"}),
        episode_id=decision.episode_id,
        decision_index=decision.decision_index,
        student_prompt_token_ids=tuple(score.student_prompt_token_ids),
        teacher_prompt_token_ids=tuple(score.teacher_prompt_token_ids),
        target_token_ids=tuple(score.target_token_ids),
        target_mask=tuple(1 for _ in score.target_token_ids),
        target_action=alignment.target_action,
        target_kind=score.target_kind,
        alignment_route=alignment.route,
        source_event_ids=tuple(alignment.source_event_ids),
        realizability_json=alignment.legality.to_json() if alignment.legality else {},
        provenance_json=alignment.provenance.to_json() if alignment.provenance else {},
        token_weight=tuple(1.0 for _ in score.target_token_ids),
        student_logprobs=tuple(score.student_logprobs),
        teacher_logprobs=tuple(score.teacher_logprobs),
    )


# ---------------------------------------------------------------------------
# guide §4/§6.1: OPD-as-advantage v2 contract (harness_opd_adv_rl)
# ---------------------------------------------------------------------------

OPD_ADV_SCHEMA_V2 = "policy_gradient_row_v2"


def aux_row_family_allowed(
    task_group_id: str,
    aux_task_id_prefixes: Sequence[str] = (),
) -> bool:
    """M2 (family-conditional aux λ): row eligibility for the bank term L_H.

    Empty prefix list = legacy uniform behavior — every paired row eligible,
    bit-identical to the λ-screen runs (0.05 / 0.01 / 0.005).

    Otherwise a row is eligible only when the task-id BASENAME (the segment
    after the last ``/`` — ids are namespaced like
    ``alfworld:train/pick_two_obj_and_place-...``) starts with one of the
    prefixes; the ALFWorld family IS the basename prefix.

    Weight semantics (pre-registered in docs/e2_m2_family_conditional_lambda_20261129.md):
    the outer denominator |D_H| (``global_aux_decisions``) still counts ALL
    paired decisions across families — this gate only drops ineligible rows
    from the L_H sum, never re-normalizes.  Eligible rows therefore keep the
    EXACT per-decision weight they had under the corresponding uniform-λ run.
    """
    if not aux_task_id_prefixes:
        return True
    basename = str(task_group_id).rsplit("/", 1)[-1]
    return basename.startswith(tuple(aux_task_id_prefixes))


@dataclass(frozen=True)
class PolicyGradientRowV2:
    """One student-sampled decision carrying SIGNED teacher/reference feedback.

    Contract invariants (guide §6.1 — all validated by :meth:`validate`):

    - ``action_token_ids`` are the STUDENT's raw sampled ids — never the
      teacher's target re-encoded, never canonical-JSON re-encodings.
    - ``old_logprobs`` match the behavior distribution that produced the
      sample (same temperature/top-p processors).
    - ``teacher_logprobs_on_student`` scores the SAME action ids under the
      teacher prompt; invalid slots carry mask 0 (never a zero logprob).
    - all token vectors share one length; ``min(len(...))`` truncation is
      forbidden — length mismatch is a validation error.
    """

    row_id: str
    episode_id: str
    decision_index: int
    task_group_id: str
    prompt_token_ids: tuple[int, ...]
    action_token_ids: tuple[int, ...]
    old_logprobs: tuple[float, ...]
    action_mask: tuple[int, ...]
    outcome_advantage: float
    teacher_logprobs_on_student: tuple[float, ...]
    teacher_valid_mask: tuple[int, ...]
    teacher_confidence: float
    reference_logprobs: tuple[float, ...]
    behavior_policy_hash: str
    teacher_policy_hash: str
    reference_policy_hash: str
    teacher_context_ref: str
    actor_seed: int
    env_seed: int
    # P0 §3.2 paired scoring (decision_scoring_paired_v1).  ``teacher_
    # logprobs_on_student`` stays the CANONICAL guided-prefix score; the
    # fields below add its paired plain-prefix counterpart and identity.
    # Legacy rows (missing fields) are valid: aux terms default to zero and
    # the outcome term replays unchanged (§6.1 backward compatibility).
    teacher_plain_logprobs: tuple[float, ...] = ()
    teacher_plain_valid_mask: tuple[int, ...] = ()
    plain_prefix_hash: str = ""
    guided_prefix_hash: str = ""
    teacher_snapshot_digest: str = ""
    # ok | prefix_build_failed:* | teacher_scoring_failed:* | empty_action |
    # public_context_changed | student_prompt_mismatch | legacy_no_pair —
    # non-ok rows carry ZERO auxiliary contribution.
    teacher_status: str = ""
    # Round-plan §5.2 (capability-gated aux): g_i — whether the SELECTED
    # capability applies to this decision's pre-sampling public view.
    # -1 = legacy row / no gating in effect (aux gate treated as 1.0);
    # 0/1 = harness_plan run (the aux term includes the row ONLY when 1).
    # The |D_H| denominator is NOT affected by this gate (computed before it).
    capability_applies: int = -1
    capability_id: str = ""

    def has_valid_pair(self) -> bool:
        """True iff a usable (guided, plain) pair exists on this row."""
        return (
            self.teacher_status == "ok"
            and bool(self.teacher_plain_valid_mask)
            and any(self.teacher_plain_valid_mask)
            and bool(self.teacher_logprobs_on_student)
            and any(self.teacher_valid_mask)
            and len(self.teacher_plain_logprobs) == len(self.action_token_ids)
            and len(self.teacher_logprobs_on_student) == len(self.action_token_ids)
        )

    def validate(self) -> None:
        n = len(self.action_token_ids)
        vectors = {
            "old_logprobs": len(self.old_logprobs),
            "action_mask": len(self.action_mask),
            "teacher_logprobs_on_student": len(self.teacher_logprobs_on_student),
            "teacher_valid_mask": len(self.teacher_valid_mask),
        }
        if self.reference_logprobs:
            vectors["reference_logprobs"] = len(self.reference_logprobs)
        bad = {k: v for k, v in vectors.items() if v != n}
        if bad:
            raise ProtocolViolation(
                f"PolicyGradientRowV2 {self.row_id}: token-vector length mismatch "
                f"(action={n}, {bad}) — min() truncation is forbidden"
            )
        if any(m not in (0, 1) for m in self.action_mask):
            raise ProtocolViolation(f"PolicyGradientRowV2 {self.row_id}: action_mask must be 0/1")
        if any(m not in (0, 1) for m in self.teacher_valid_mask):
            raise ProtocolViolation(f"PolicyGradientRowV2 {self.row_id}: teacher_valid_mask must be 0/1")
        if self.teacher_plain_valid_mask:
            if any(m not in (0, 1) for m in self.teacher_plain_valid_mask):
                raise ProtocolViolation(
                    f"PolicyGradientRowV2 {self.row_id}: teacher_plain_valid_mask must be 0/1"
                )
        if self.teacher_plain_logprobs:
            if len(self.teacher_plain_logprobs) != n:
                raise ProtocolViolation(
                    f"PolicyGradientRowV2 {self.row_id}: teacher_plain_logprobs length "
                    f"{len(self.teacher_plain_logprobs)} != action length {n}"
                )
        if self.capability_applies not in (-1, 0, 1):
            raise ProtocolViolation(
                f"PolicyGradientRowV2 {self.row_id}: capability_applies must be -1/0/1, "
                f"got {self.capability_applies!r}"
            )
        import math as _math

        for i, lp in enumerate(self.old_logprobs):
            if self.action_mask[i] and not _math.isfinite(lp):
                raise ProtocolViolation(f"PolicyGradientRowV2 {self.row_id}: non-finite old_logprob at {i}")
        for i, lp in enumerate(self.teacher_logprobs_on_student):
            if self.teacher_valid_mask[i] and not _math.isfinite(lp):
                raise ProtocolViolation(
                    f"PolicyGradientRowV2 {self.row_id}: non-finite teacher logprob at valid slot {i}"
                )
        if not (0.0 <= self.teacher_confidence <= 1.0):
            raise ProtocolViolation(f"PolicyGradientRowV2 {self.row_id}: teacher_confidence out of [0,1]")
        if not self.action_mask or all(m == 0 for m in self.action_mask):
            raise ProtocolViolation(f"PolicyGradientRowV2 {self.row_id}: no active action tokens")

    def to_json(self) -> dict[str, JSONValue]:
        return {
            "schema": OPD_ADV_SCHEMA_V2,
            "row_id": self.row_id,
            "episode_id": self.episode_id,
            "decision_index": self.decision_index,
            "task_group_id": self.task_group_id,
            "prompt_token_ids": list(self.prompt_token_ids),
            "action_token_ids": list(self.action_token_ids),
            "old_logprobs": list(self.old_logprobs),
            "action_mask": list(self.action_mask),
            "outcome_advantage": self.outcome_advantage,
            "teacher_logprobs_on_student": list(self.teacher_logprobs_on_student),
            "teacher_valid_mask": list(self.teacher_valid_mask),
            "teacher_confidence": self.teacher_confidence,
            "reference_logprobs": list(self.reference_logprobs),
            "behavior_policy_hash": self.behavior_policy_hash,
            "teacher_policy_hash": self.teacher_policy_hash,
            "reference_policy_hash": self.reference_policy_hash,
            "teacher_context_ref": self.teacher_context_ref,
            "actor_seed": self.actor_seed,
            "env_seed": self.env_seed,
            "teacher_plain_logprobs": list(self.teacher_plain_logprobs),
            "teacher_plain_valid_mask": list(self.teacher_plain_valid_mask),
            "plain_prefix_hash": self.plain_prefix_hash,
            "guided_prefix_hash": self.guided_prefix_hash,
            "teacher_snapshot_digest": self.teacher_snapshot_digest,
            "teacher_status": self.teacher_status,
            "capability_applies": self.capability_applies,
            "capability_id": self.capability_id,
        }

    @staticmethod
    def from_json(obj: Mapping[str, Any]) -> "PolicyGradientRowV2":
        schema = str(obj.get("schema", OPD_ADV_SCHEMA_V2))
        if schema != OPD_ADV_SCHEMA_V2:
            raise ProtocolViolation(
                f"expected schema {OPD_ADV_SCHEMA_V2!r}, got {schema!r} — v1 rows must "
                "never be reinterpreted as v2 (guide §6.1)"
            )
        return PolicyGradientRowV2(
            row_id=str(obj["row_id"]),
            episode_id=str(obj["episode_id"]),
            decision_index=int(obj["decision_index"]),
            task_group_id=str(obj.get("task_group_id", "")),
            prompt_token_ids=tuple(int(x) for x in obj["prompt_token_ids"]),
            action_token_ids=tuple(int(x) for x in obj["action_token_ids"]),
            old_logprobs=tuple(float(x) for x in obj["old_logprobs"]),
            action_mask=tuple(int(x) for x in obj["action_mask"]),
            outcome_advantage=float(obj["outcome_advantage"]),
            teacher_logprobs_on_student=tuple(float(x) for x in obj.get("teacher_logprobs_on_student") or ()),
            teacher_valid_mask=tuple(int(x) for x in obj.get("teacher_valid_mask") or ()),
            teacher_confidence=float(obj.get("teacher_confidence", 0.0)),
            reference_logprobs=tuple(float(x) for x in obj.get("reference_logprobs") or ()),
            behavior_policy_hash=str(obj.get("behavior_policy_hash", "")),
            teacher_policy_hash=str(obj.get("teacher_policy_hash", "")),
            reference_policy_hash=str(obj.get("reference_policy_hash", "")),
            teacher_context_ref=str(obj.get("teacher_context_ref", "")),
            actor_seed=int(obj.get("actor_seed", 0)),
            env_seed=int(obj.get("env_seed", 0)),
            teacher_plain_logprobs=tuple(float(x) for x in obj.get("teacher_plain_logprobs") or ()),
            teacher_plain_valid_mask=tuple(int(x) for x in obj.get("teacher_plain_valid_mask") or ()),
            plain_prefix_hash=str(obj.get("plain_prefix_hash", "")),
            guided_prefix_hash=str(obj.get("guided_prefix_hash", "")),
            teacher_snapshot_digest=str(obj.get("teacher_snapshot_digest", "")),
            teacher_status=str(obj.get("teacher_status", "")),
            capability_applies=int(obj.get("capability_applies", -1)),
            capability_id=str(obj.get("capability_id", "")),
        )
