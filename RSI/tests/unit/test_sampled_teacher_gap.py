"""Plan v2 §5.2 regression: the sampled_teacher_gap auxiliary mode.

- ``sampled_teacher_gap_vector``: d_j = clip(lp_Tj - lp_ref) with the common
  valid mask (no fake zeros, no half-pairs);
- ``cispo_sampled_teacher_gap_row_loss``: spec-exact L_H(j) — mean over the
  COMMON VALID tokens only (not all action tokens like the legacy paired
  term), g_i numerator gate, GLOBAL |D_H| denominator, CISPO ratio weight;
- ``HFReferenceBackend`` arm routing: arm B consumes the PLAIN (min) teacher
  score against lp_ref, arm C the GUIDED (q) score; legacy mode on the same
  rows keeps the guided-plain differential; q-gap diagnostic recorded;
- construction validation: mode/arm/aux_weight couplings refused loudly;
- ``_resolve_round_plan``: mode declared without a plan, train_arm under the
  legacy mode, arm/aux_weight mismatches — all refused (plan v2 §5.2).

lp_ref semantics note (2026-12-05 verification): row.old_logprobs are
full-vocab log_softmax over the RAW step logits (providers/tiny_hf.py sample
path) — the SAME convention as teacher_force_logprobs — so lp_ref =
old_logprobs needs no separate actor-scoring field (plan v2 §5.2 line-139
check resolved: no top-p/top-k renormalized distribution involved).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rsi.contracts.errors import ProtocolViolation
from rsi.opd.advantage import (
    cispo_sampled_teacher_gap_row_loss,
    sampled_teacher_gap_vector,
)
from rsi.opd.records import PolicyGradientRowV2
from rsi.providers.tiny_hf import build_tiny_model
from rsi.training.backend import GlobalNormalizers
from rsi.training.hf_reference import HFReferenceBackend
from rsi.training.lora import LoRAConfig, apply_lora
from rsi.training.service import _resolve_round_plan

pytestmark = pytest.mark.integration

RSI_ROOT = Path(__file__).resolve().parents[2]
ROUND_STUDENT_REF = str(RSI_ROOT / "banks/round_20261202/round_b1_residual")
ROUND_OVERLAY_REF = str(RSI_ROOT / "banks/round_20261202/round_b1_overlay")


# ---------------------------------------------------------------------------
# sampled_teacher_gap_vector
# ---------------------------------------------------------------------------


def test_gap_vector_clamps_and_masks() -> None:
    teacher = torch.tensor([-0.5, -3.5, -1.0, -2.0])
    ref = torch.tensor([-1.5, -1.5, -0.5, -0.5])
    mask = torch.tensor([1, 1, 1, 0])  # slot 3 missing from the common pair
    d = sampled_teacher_gap_vector(teacher, ref, mask, gap_clip=2.0)
    # raw gaps: +1.0, -2.0 (at the clip edge), -0.5, masked -> 0
    assert torch.equal(d, torch.tensor([1.0, -2.0, -0.5, 0.0]))


def test_gap_vector_clips_beyond_band() -> None:
    teacher = torch.tensor([-4.0])
    ref = torch.tensor([-0.5])
    d = sampled_teacher_gap_vector(teacher, ref, torch.tensor([1]), gap_clip=2.0)
    assert float(d[0]) == -2.0


# ---------------------------------------------------------------------------
# cispo_sampled_teacher_gap_row_loss
# ---------------------------------------------------------------------------


def test_row_loss_spec_exact_reference() -> None:
    new = torch.tensor([-3.0, -1.0, -0.8])
    old = torch.tensor([-1.0, -1.0, -1.0])
    d = torch.tensor([0.5, -0.5, 1.0])
    action_mask = torch.tensor([1.0, 1.0, 1.0])
    pair_mask = torch.tensor([1, 1, 0])  # token 2 NOT in the common pair
    loss = cispo_sampled_teacher_gap_row_loss(
        new, old, d, action_mask, pair_mask,
        aux_decisions_global=2.0, aux_weight=0.01,
        clip_low=0.8, clip_high=1.2,
    )
    # ratios: exp(-2)=0.135->0.8; exp(0)=1.0; exp(0.2)=1.221->1.2 (but slot 2 masked)
    # common-valid tokens = {0, 1}; per_tok = -(w*d*new*m)
    expected = -((0.8 * 0.5 * -3.0) + (1.0 * -0.5 * -1.0)) / 2.0 / 2.0 * 0.01
    assert float(loss) == pytest.approx(expected, rel=1e-5)


def test_row_loss_means_over_common_valid_tokens_not_all_action_tokens() -> None:
    """THE §5.2 denominator difference vs the legacy paired term: a partially
    invalid pair must NOT dilute surviving tokens by dead slots."""
    new = torch.tensor([-1.0, -1.0, -1.0])
    old = torch.tensor([-1.0, -1.0, -1.0])
    d = torch.tensor([0.3, -0.6, 9.0])
    action_mask = torch.tensor([1.0, 1.0, 1.0])
    pair_mask = torch.tensor([1, 1, 0])
    loss = cispo_sampled_teacher_gap_row_loss(
        new, old, d, action_mask, pair_mask, aux_decisions_global=1.0, aux_weight=1.0
    )
    # w=1 everywhere; mean over the TWO common-valid tokens: -((0.3*-1)+(-0.6*-1))/2
    expected = -((-0.3) + (0.6)) / 2.0
    assert float(loss) == pytest.approx(expected, rel=1e-6)


def test_row_loss_respects_action_mask() -> None:
    new = torch.tensor([-1.0, -1.2])
    old = torch.tensor([-1.0, -1.2])
    action_mask = torch.tensor([0.0, 1.0])  # token 0 outside the sampled action
    l_a = cispo_sampled_teacher_gap_row_loss(
        new, old, torch.tensor([100.0, -0.5]), action_mask, torch.tensor([1, 1]),
        aux_decisions_global=1.0,
    )
    l_b = cispo_sampled_teacher_gap_row_loss(
        new, old, torch.tensor([0.0, -0.5]), action_mask, torch.tensor([1, 1]),
        aux_decisions_global=1.0,
    )
    assert float(l_a) == pytest.approx(float(l_b), abs=1e-8)


def test_row_loss_gates_and_denominator() -> None:
    new = torch.tensor([-1.0, -1.2])
    old = torch.tensor([-1.0, -1.2])
    d = torch.tensor([0.5, -0.5])
    m = torch.tensor([1.0, 1.0])
    pm = torch.tensor([1, 1])
    for bad in (0.0, -1.0):
        with pytest.raises(ProtocolViolation):
            cispo_sampled_teacher_gap_row_loss(new, old, d, m, pm, aux_decisions_global=bad)
    with pytest.raises(ProtocolViolation, match="capability_gate"):
        cispo_sampled_teacher_gap_row_loss(
            new, old, d, m, pm, aux_decisions_global=1.0, capability_gate=0.5
        )
    l1 = cispo_sampled_teacher_gap_row_loss(new, old, d, m, pm, aux_decisions_global=2.0, aux_weight=1.0)
    l2 = cispo_sampled_teacher_gap_row_loss(new, old, d, m, pm, aux_decisions_global=4.0, aux_weight=1.0)
    assert float(l2) == pytest.approx(0.5 * float(l1), rel=1e-6)
    # gate 0 = structural zero (row counted in D_global, contributes nothing)
    l_g0 = cispo_sampled_teacher_gap_row_loss(
        new, old, d, m, pm, aux_decisions_global=2.0, capability_gate=0.0
    )
    assert float(l_g0) == 0.0


# ---------------------------------------------------------------------------
# backward_token_adv arm routing
# ---------------------------------------------------------------------------


def _mk_v2_row(
    i: int,
    guided=(-0.2, -0.3),
    plain=(-0.8, -0.9),
    status="ok",
    outcome=0.5,
) -> PolicyGradientRowV2:
    return PolicyGradientRowV2(
        row_id=f"v2s-{i}",
        episode_id="ep",
        decision_index=i,
        task_group_id="g",
        prompt_token_ids=(256, 65, 66, 67),
        action_token_ids=(68, 69),
        old_logprobs=(-1.0, -1.2),
        action_mask=(1, 1),
        outcome_advantage=outcome,
        teacher_logprobs_on_student=tuple(guided),
        teacher_valid_mask=(1, 1),
        teacher_confidence=1.0,
        reference_logprobs=(),
        behavior_policy_hash="p0",
        teacher_policy_hash="t1",
        reference_policy_hash="",
        teacher_context_ref="c",
        actor_seed=1,
        env_seed=1,
        teacher_plain_logprobs=tuple(plain),
        teacher_plain_valid_mask=(1, 1),
        plain_prefix_hash="ph",
        guided_prefix_hash="gh",
        teacher_snapshot_digest="snap",
        teacher_status=status,
        capability_applies=1,
        capability_id="finish_clear_pending",
    )


def _mk_backend(aux_weight: float, *, mode: str = "paired_differential", arm: str = ""):
    model = build_tiny_model()
    apply_lora(model, LoRAConfig(rank=4, alpha=8.0))
    return HFReferenceBackend(
        model=model,
        lr=1e-4,
        aux_weight=aux_weight,
        reference_beta=0.0,
        auxiliary_mode=mode,
        train_arm=arm,
    )


def _norms(aux_decisions: float = 1.0) -> GlobalNormalizers:
    return GlobalNormalizers(
        global_action_tokens=4,
        global_opd_weight=0.0,
        global_aux_decisions=aux_decisions,
    )


# Row used by the routing tests: old=(-1.0,-1.2); plain=(-0.8,-0.9) ->
# arm-B gaps (+0.2,+0.3) mean |gap| 0.25; guided=(-0.2,-0.3) -> arm-C gaps
# (+0.8,+0.9) mean 0.85; legacy guided-plain -> mean 0.6.
_ROUTING_ROW = dict(guided=(-0.2, -0.3), plain=(-0.8, -0.9))


def test_arm_b_consumes_min_teacher_side() -> None:
    row = _mk_v2_row(0, **_ROUTING_ROW)
    b = _mk_backend(0.01, mode="sampled_teacher_gap", arm="B")
    rep = b.backward_token_adv([row], _norms(1.0))
    assert rep["n_aux_rows"] == 1
    assert float(rep["aux_uses_min_teacher"]) == 1.0
    # the loss-side gap vector is |plain - old|, NOT |guided - old|
    assert float(rep["d_bank_abs_mean"]) == pytest.approx(0.25, abs=1e-6)
    # q-gap diagnostic still logs guided - plain (mean +0.6)
    assert float(rep["q_gap_raw_mean"]) == pytest.approx(0.6, abs=1e-6)
    assert float(rep["n_nonzero_q_gap_rows"]) == 1.0


def test_arm_c_consumes_q_teacher_side() -> None:
    row = _mk_v2_row(0, **_ROUTING_ROW)
    b = _mk_backend(0.01, mode="sampled_teacher_gap", arm="C")
    rep = b.backward_token_adv([row], _norms(1.0))
    assert float(rep["aux_uses_min_teacher"]) == 0.0
    assert float(rep["d_bank_abs_mean"]) == pytest.approx(0.85, abs=1e-6)
    assert float(rep["q_gap_raw_mean"]) == pytest.approx(0.6, abs=1e-6)


def test_legacy_mode_keeps_guided_minus_plain_differential() -> None:
    row = _mk_v2_row(0, **_ROUTING_ROW)
    b = _mk_backend(0.01)  # default paired_differential
    rep = b.backward_token_adv([row], _norms(1.0))
    assert float(rep["aux_uses_min_teacher"]) == 0.0
    assert float(rep["d_bank_abs_mean"]) == pytest.approx(0.6, abs=1e-6)  # |guided - plain|
    # legacy mode reports no q-gap rows (counter stays 0)
    assert float(rep["n_nonzero_q_gap_rows"]) == 0.0


def test_sampled_gap_moves_gradient_against_outcome_only() -> None:
    row = _mk_v2_row(0, **_ROUTING_ROW)
    torch.manual_seed(0)
    b_aux = _mk_backend(0.05, mode="sampled_teacher_gap", arm="C")
    state = copy.deepcopy(b_aux.model.state_dict())
    torch.manual_seed(0)
    b_plain = _mk_backend(0.0, mode="sampled_teacher_gap", arm="C")
    b_aux.model.load_state_dict(state)
    b_plain.model.load_state_dict(state)
    rep_aux = b_aux.backward_token_adv([row], _norms(1.0))
    rep_plain = b_plain.backward_token_adv([row], _norms(0.0))
    assert float(rep_aux["aux_loss"]) > 0.0
    assert rep_plain["n_aux_rows"] == 0
    assert float(rep_aux["aux_entered_backward"]) == 1.0


def test_arm_a_is_outcome_only_and_requires_zero_aux_weight() -> None:
    with pytest.raises(ProtocolViolation, match="outcome-only"):
        _mk_backend(0.01, mode="sampled_teacher_gap", arm="A")
    row = _mk_v2_row(0, **_ROUTING_ROW)
    b = _mk_backend(0.0, mode="sampled_teacher_gap", arm="A")
    rep = b.backward_token_adv([row], _norms(1.0))
    assert rep["n_aux_rows"] == 0


# ---------------------------------------------------------------------------
# construction + config validation
# ---------------------------------------------------------------------------


def test_backend_construction_validation() -> None:
    with pytest.raises(ProtocolViolation, match="unknown auxiliary_mode"):
        _mk_backend(0.01, mode="differential_v3", arm="B")
    # train_arm outside the sampled mode is a silent-miscombination risk
    with pytest.raises(ProtocolViolation, match="only meaningful"):
        _mk_backend(0.01, arm="B")
    # sampled mode without an arm is incomplete
    with pytest.raises(ProtocolViolation, match="train_arm"):
        _mk_backend(0.01, mode="sampled_teacher_gap")


def test_resolve_round_plan_mode_requires_harness_plan() -> None:
    with pytest.raises(ProtocolViolation, match="requires training.harness_plan"):
        _resolve_round_plan({"auxiliary_mode": "sampled_teacher_gap"}, {})


def test_resolve_round_plan_unknown_mode_refused() -> None:
    with pytest.raises(ProtocolViolation, match="unknown"):
        _resolve_round_plan({"auxiliary_mode": "min_teacher_only"}, {})


def _plan_training(**over):
    cfg = {
        "harness_plan": {
            "student_bank": ROUND_STUDENT_REF,
            "teacher_overlay_bank": ROUND_OVERLAY_REF,
            "selected_capability_id": "finish_clear_pending",
            "train_arm": "C",
        },
        "aux_weight": 0.01,
        "auxiliary_mode": "sampled_teacher_gap",
    }
    cfg.update(over)
    return cfg


def test_resolve_round_plan_sampled_arms_resolved() -> None:
    plan = _resolve_round_plan(_plan_training(), {})
    assert plan["auxiliary_mode"] == "sampled_teacher_gap"
    assert plan["train_arm"] == "C"
    assert plan["teacher_plain_bank"] is None  # B1 default: min == student view
    plan_b = _resolve_round_plan(_plan_training(harness_plan={
        "student_bank": ROUND_STUDENT_REF,
        "teacher_overlay_bank": ROUND_OVERLAY_REF,
        "selected_capability_id": "finish_clear_pending",
        "train_arm": "B",
    }, aux_weight=0.01), {})
    assert plan_b["train_arm"] == "B"
    # arm A = outcome-only: aux_weight must be exactly 0.0
    plan_a = _resolve_round_plan(_plan_training(harness_plan={
        "student_bank": ROUND_STUDENT_REF,
        "teacher_overlay_bank": ROUND_OVERLAY_REF,
        "selected_capability_id": "finish_clear_pending",
        "train_arm": "A",
    }, aux_weight=0.0), {})
    assert plan_a["train_arm"] == "A"


def test_resolve_round_plan_arm_aux_weight_coupling_refused() -> None:
    # arm A with a live aux weight
    with pytest.raises(ProtocolViolation, match="outcome-only"):
        _resolve_round_plan(_plan_training(harness_plan={
            "student_bank": ROUND_STUDENT_REF,
            "teacher_overlay_bank": ROUND_OVERLAY_REF,
            "selected_capability_id": "finish_clear_pending",
            "train_arm": "A",
        }), {})
    # arm B/C with a dead aux term
    for arm in ("B", "C"):
        with pytest.raises(ProtocolViolation, match="aux_weight"):
            _resolve_round_plan(_plan_training(
                aux_weight=0.0,
                harness_plan={
                    "student_bank": ROUND_STUDENT_REF,
                    "teacher_overlay_bank": ROUND_OVERLAY_REF,
                    "selected_capability_id": "finish_clear_pending",
                    "train_arm": arm,
                },
            ), {})
    # missing arm entirely under the sampled mode
    with pytest.raises(ProtocolViolation, match="train_arm"):
        _resolve_round_plan(_plan_training(harness_plan={
            "student_bank": ROUND_STUDENT_REF,
            "teacher_overlay_bank": ROUND_OVERLAY_REF,
            "selected_capability_id": "finish_clear_pending",
        }), {})


def test_resolve_round_plan_train_arm_refused_under_legacy_mode() -> None:
    with pytest.raises(ProtocolViolation, match="only meaningful"):
        _resolve_round_plan(_plan_training(
            auxiliary_mode="paired_differential",
            harness_plan={
                "student_bank": ROUND_STUDENT_REF,
                "teacher_overlay_bank": ROUND_OVERLAY_REF,
                "selected_capability_id": "finish_clear_pending",
                "train_arm": "C",
            },
        ), {})


def test_resolve_round_plan_teacher_base_bank_resolved_and_gated() -> None:
    from rsi.harness.loader import load_bank_ref

    plan = _resolve_round_plan(_plan_training(harness_plan={
        "student_bank": ROUND_STUDENT_REF,
        "teacher_overlay_bank": ROUND_OVERLAY_REF,
        "selected_capability_id": "finish_clear_pending",
        "train_arm": "C",
        "teacher_base_bank": str(RSI_ROOT / "banks/empty"),
    }), {})
    assert plan["teacher_plain_bank"] is not None
    assert plan["teacher_plain_bank"].bank_digest == load_bank_ref(str(RSI_ROOT / "banks/empty")).bank_digest
    # teacher_base_bank under the legacy mode is a miscombination
    with pytest.raises(ProtocolViolation, match="only meaningful"):
        _resolve_round_plan(_plan_training(
            auxiliary_mode="paired_differential",
            harness_plan={
                "student_bank": ROUND_STUDENT_REF,
                "teacher_overlay_bank": ROUND_OVERLAY_REF,
                "selected_capability_id": "finish_clear_pending",
                "teacher_base_bank": str(RSI_ROOT / "banks/empty"),
            },
        ), {})
