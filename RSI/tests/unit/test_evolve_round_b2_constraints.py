"""Round-B2 §4.3.1 proposer constraints (2026-12-08).

The round-B2 harness evolution starts from the DEPLOYED pair (M_1, H_1) whose
finish_clear_pending duty is already internalized into the policy weights.
Plan §4.3.1 requires the candidate constraints (duties that must NOT be
re-assumed + the priority failure class) to reach the proposer.  These tests
pin the plumbing: config → SelfProposer → every propose() prompt.
"""

from __future__ import annotations

from pathlib import Path

import pytest  # noqa: E402

from rsi.config import CampaignConfig  # noqa: E402
from rsi.evolution.proposer import SelfProposer, render_proposer_prompt  # noqa: E402
from rsi.evolution.service import _build_proposer  # noqa: E402


_CONSTRAINTS = [
    "The parent bank already had the premature-finish interception duty "
    "(finish_clear_pending) REMOVED because the policy model internalized it "
    "in round B1 — do NOT propose components that block, gate, or rewrite "
    "finish proposals for clearly-incomplete states.",
    "Priority failure class: repeated failed commands in the same public "
    "state (a parseable command received explicit failure feedback and the "
    "public state did not change) — prefer before_model guidance or "
    "after_proposal interception for IMMEDIATE same-command repeats.",
]


def _packet_with_failure():
    from rsi.evolution.diagnosis import FailureCategory, GenerationDiagnosis
    from rsi.evolution.packet import EvolutionPacket, TraceFragment

    return EvolutionPacket(
        generation=0,
        policy_digest="toy-policy",
        parent_bank_digest="deadbeef",
        parent_files={},
        baseline_scores={},
        parent_scores={},
        paired_summary={},
        failure_fragments=(
            TraceFragment(
                task_id="alfworld:train/json_2.1.1/train/look_at_obj_in_light-CD-None-DeskLamp-324/trial_T20190907_230854_854662",
                outcome="fail",
                events_text="...",
                decisions=3,
                error_kind="budget_tools",
            ),
        ),
        success_summaries=(),
        diagnosis=GenerationDiagnosis(
            generation=0,
            failure_categories=(FailureCategory(kind="budget_tools", count=1),),
            success_sample_task_ids=(),
            regression_task_ids=(),
            trigger_stats={},
            cost_stats={},
        ),
        candidate_history=(),
        budgets={},
    )


def _tmp_campaign_config(tmp_path, evolution: dict) -> CampaignConfig:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "toy.yaml"
    cfg_path.write_text("schema_version: '2.1'\n", encoding="utf-8")
    return CampaignConfig(raw={"evolution": evolution}, config_path=cfg_path, config_dir=cfg_dir)


def test_render_prompt_carries_constraints() -> None:
    prompt = render_proposer_prompt(_packet_with_failure(), constraints=_CONSTRAINTS)
    assert "ROUND CONSTRAINTS (HARD" in prompt
    assert "finish_clear_pending" in prompt
    assert "repeated failed commands" in prompt


def test_render_prompt_without_constraints_has_no_block() -> None:
    prompt = render_proposer_prompt(_packet_with_failure())
    assert "ROUND CONSTRAINTS" not in prompt


def test_render_prompt_constraints_do_not_displace_output_skeleton() -> None:
    """Recency rule (9fhn3/3b1bb): the OUTPUT ENVELOPE skeleton must stay the
    LAST thing before the response request — constraints ride BEFORE the
    packet JSON, never after the skeleton."""
    prompt = render_proposer_prompt(_packet_with_failure(), constraints=_CONSTRAINTS)
    assert prompt.index("ROUND CONSTRAINTS") < prompt.index("OUTPUT ENVELOPE")
    # the "respond now" instruction stays at the tail of the skeleton section
    assert prompt.index("Respond with a single JSON object for the CandidatePatch now.") > \
        prompt.index("ROUND CONSTRAINTS")
    assert prompt.index("WORKED EXAMPLE") > prompt.index("OUTPUT ENVELOPE")


def test_build_proposer_plumbs_constraints_from_config(tmp_path) -> None:
    cfg = _tmp_campaign_config(tmp_path, {"proposer_constraints": _CONSTRAINTS})
    proposer = _build_proposer(cfg, policy=object())
    assert isinstance(proposer, SelfProposer)
    assert tuple(proposer.constraints) == tuple(_CONSTRAINTS)


def test_build_proposer_accepts_single_string_constraint(tmp_path) -> None:
    cfg = _tmp_campaign_config(tmp_path, {"proposer_constraints": "one plain constraint"})
    proposer = _build_proposer(cfg, policy=object())
    assert proposer.constraints == ("one plain constraint",)


def test_build_proposer_default_empty_constraints(tmp_path) -> None:
    cfg = _tmp_campaign_config(tmp_path, {})
    proposer = _build_proposer(cfg, policy=object())
    assert proposer.constraints == ()


def test_build_proposer_base_policy_flag_unaffected(tmp_path) -> None:
    cfg = _tmp_campaign_config(
        tmp_path, {"proposer_policy": "base", "proposer_constraints": _CONSTRAINTS}
    )
    proposer = _build_proposer(cfg, policy=object())
    assert proposer.use_base_weights is True
    assert len(proposer.constraints) == 2
