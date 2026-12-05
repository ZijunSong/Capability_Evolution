"""Teacher-score failure rows: outcome stays valid, aux zeroed (r2 smoke postmortem).

The B1 three-arm smoke r2 (t-20261205185237-gotdd) died on 2 teacher-scoring
failures out of ~700 decisions: the collector embedded the EMPTY vectors
returned by ``score_decision_pair`` for a non-ok score, and
``PolicyGradientRowV2.validate`` rejected the length mismatch (min()
truncation is forbidden) — tearing down the whole 16-rank run.

Contract (decision_scoring.score_decision_pair docstring): a non-ok score
means "the caller then zeroes the row's auxiliary contribution (RL/outcome
rows stay valid)".  These tests pin that caller contract:
  * failed score -> zero logprob vector + all-zero valid mask (validate passes)
  * has_valid_pair() is False (status != ok) -> excluded from every aux block
  * ok score -> raw passthrough
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rsi.opd.records import PolicyGradientRowV2
from rsi.training.collector import materialize_teacher_fields


def _score(status="ok", guided=(0.3, -0.4), mask=(1, 0), plain=(-0.1, -0.2), plain_mask=(1, 1)):
    return SimpleNamespace(
        teacher_status=status,
        guided_logprobs=tuple(guided),
        guided_valid_mask=tuple(mask),
        plain_logprobs=tuple(plain),
        plain_valid_mask=tuple(plain_mask),
    )


def _row(score, student_lp, action_mask=(1, 1), status=None):
    guided, valid = materialize_teacher_fields(score, student_lp, ok=status if status is not None else score.teacher_status == "ok")
    row = PolicyGradientRowV2(
        row_id="t",
        episode_id="e",
        decision_index=0,
        task_group_id="g",
        prompt_token_ids=(1, 2, 3),
        action_token_ids=(10, 11),
        old_logprobs=tuple(float(x) for x in student_lp),
        action_mask=action_mask,
        outcome_advantage=0.5,  # outcome MUST survive a failed teacher score
        teacher_logprobs_on_student=guided,
        teacher_valid_mask=valid,
        teacher_confidence=0.0,
        teacher_plain_logprobs=tuple(score.plain_logprobs),
        teacher_plain_valid_mask=tuple(score.plain_valid_mask),
        teacher_status=score.teacher_status,
        reference_logprobs=(),
        behavior_policy_hash="behash",
        teacher_policy_hash="tehash",
        reference_policy_hash="",
        teacher_context_ref="gref",
        actor_seed=17,
        env_seed=42,
        capability_applies=1,
        capability_id="finish_clear_pending",
    )
    row.validate()
    return row


def test_failed_score_materializes_action_length_zero_vectors():
    s = _score(status="teacher_scoring_failed:RuntimeError", guided=(), mask=())
    g, v = materialize_teacher_fields(s, (-1.0, -2.0), ok=False)
    assert g == (0.0, 0.0) and v == (0, 0)


def test_failed_score_row_validates_and_is_aux_ineligible():
    s = _score(status="teacher_scoring_failed:RuntimeError", guided=(), mask=())
    row = _row(s, (-1.0, -2.0))
    assert row.teacher_logprobs_on_student == (0.0, 0.0)
    assert row.teacher_valid_mask == (0, 0)
    assert row.outcome_advantage == 0.5
    assert not row.has_valid_pair()


def test_prefix_build_failed_row_stays_aux_ineligible():
    s = _score(status="prefix_build_failed:context_overflow", guided=(), mask=())
    row = _row(s, (-1.0, -2.0))
    row.validate()
    assert not row.has_valid_pair()


def test_ok_score_passthrough():
    s = _score()
    g, v = materialize_teacher_fields(s, (-1.0, -2.0), ok=True)
    assert g == (0.3, -0.4) and v == (1, 0)
    row = _row(s, (-1.0, -2.0))
    assert row.has_valid_pair()


def test_ok_status_with_length_mismatch_is_treated_as_failure():
    s = _score(guided=(0.3,), mask=(1,))  # status ok but wrong length
    g, v = materialize_teacher_fields(s, (-1.0, -2.0), ok=False)
    assert g == (0.0, 0.0) and v == (0, 0)


def test_nonfinite_case_status_from_scorer_shape():
    s = _score(status="teacher_nonfinite_logprobs", guided=(), mask=())
    row = _row(s, (-1.0, -2.0))
    row.validate()
    assert not row.has_valid_pair()
