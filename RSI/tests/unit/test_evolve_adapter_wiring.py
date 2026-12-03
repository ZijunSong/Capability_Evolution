"""Round-A evolution adapter wiring + proposer base-weights (2026-12-03).

Covers the two defects that killed the first smoke car (t-20261203004043-lo4mw):
1. run_panel_mp workers built policies WITHOUT the trained adapter — the
   master-only explicit load left the env unset, so workers measured the BASE
   model while reporting self-consistent identities.  The fix wires
   RSI_POLICY_ADAPTER BEFORE build_policy via ``_wire_policy_adapter_env``.
2. The RL-tuned parent (M_F) degenerates in the proposer format (bare
   flat-file envelope, no hypothesis/evidence_refs) — ``SelfProposer
   .use_base_weights`` disables the LoRA residual for generation only and
   restores it in a finally block (the same object is the serial-path actor).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from rsi.config import CampaignConfig
from rsi.contracts.errors import ProtocolViolation
from rsi.evolution.proposer import SelfProposer
from rsi.evolution.service import _wire_policy_adapter_env
from rsi.training.lora import LoRAConfig, apply_lora


# ---------------------------------------------------------------------------


def _tmp_campaign_config(tmp_path: Path, evolution: dict) -> CampaignConfig:
    """CampaignConfig with a configs/-named dir so resolve_path mirrors the
    production layout (configs/ top-level resolves to RSI_ROOT)."""
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "toy.yaml"
    cfg_path.write_text("schema_version: '2.1'\n", encoding="utf-8")
    return CampaignConfig(raw={"evolution": evolution}, config_path=cfg_path, config_dir=cfg_dir)


@pytest.fixture(autouse=True)
def _clean_adapter_env(monkeypatch):
    monkeypatch.delenv("RSI_POLICY_ADAPTER", raising=False)


# ---- fix 1: env-based adapter wiring --------------------------------------


def test_wire_sets_env_from_config_ref(tmp_path) -> None:
    cfg = _tmp_campaign_config(
        tmp_path,
        {"policy_adapter": "runs/harnessopd_adv_alfworld_1ep27b_harnessopd_r1/train/export"},
    )
    info = _wire_policy_adapter_env(cfg, "")
    resolved = tmp_path / "runs/harnessopd_adv_alfworld_1ep27b_harnessopd_r1/train/export"
    assert os.environ["RSI_POLICY_ADAPTER"] == str(resolved)
    assert info["ref"] == "runs/harnessopd_adv_alfworld_1ep27b_harnessopd_r1/train/export"
    assert info["resolved_path"] == str(resolved)
    assert "run_panel_mp workers" in info["loaded_via"]


def test_wire_absolute_ref_passthrough(tmp_path) -> None:
    abs_ref = str(tmp_path / "adapter.pt")
    cfg = _tmp_campaign_config(tmp_path, {})
    info = _wire_policy_adapter_env(cfg, abs_ref)
    assert os.environ["RSI_POLICY_ADAPTER"] == abs_ref
    assert info["resolved_path"] == abs_ref


def test_wire_empty_ref_leaves_env_untouched(tmp_path) -> None:
    cfg = _tmp_campaign_config(tmp_path, {"policy_adapter": ""})
    assert _wire_policy_adapter_env(cfg, "") == {}
    assert "RSI_POLICY_ADAPTER" not in os.environ


def test_wire_refuses_to_shadow_foreign_env(tmp_path) -> None:
    cfg = _tmp_campaign_config(tmp_path, {"policy_adapter": "runs/a/export"})
    os.environ["RSI_POLICY_ADAPTER"] = str(tmp_path / "elsewhere")
    with pytest.raises(ProtocolViolation, match="refusing to"):
        _wire_policy_adapter_env(cfg, "")


def test_wire_idempotent_same_ref(tmp_path) -> None:
    cfg = _tmp_campaign_config(tmp_path, {"policy_adapter": "runs/a/export"})
    first = _wire_policy_adapter_env(cfg, "")
    second = _wire_policy_adapter_env(cfg, "")
    assert first["resolved_path"] == second["resolved_path"]


# ---- fix 2: proposer base-weights toggle -----------------------------------


class _RecordingPolicy:
    """Minimal policy double: one LoRALinear-wrapped module; sample() records
    the residual state observed DURING generation."""

    def __init__(self, texts: list[str]) -> None:
        self.model = _NamedModel(torch.nn.Linear(4, 4))
        replaced = apply_lora(
            self.model,
            LoRAConfig(rank=2, alpha=4.0, target_suffixes=("q_proj",)),
        )
        assert len(replaced) == 1, replaced  # fixture must actually wrap
        self.texts = texts
        self._i = 0
        self.residual_during_sample: list[bool] = []

    def encode(self, text: str):
        return [1, 2, 3]

    def sample(self, prompt_ids, params):
        for m in self.model.modules():
            if hasattr(m, "residual_enabled"):
                self.residual_during_sample.append(bool(m.residual_enabled))
        text = self.texts[min(self._i, len(self.texts) - 1)]
        self._i += 1

        class _S:  # noqa: SIM108 - tiny record struct
            pass

        s = _S()
        s.text = text
        return s


class _NamedModel(torch.nn.Module):
    def __init__(self, lin: torch.nn.Linear) -> None:
        super().__init__()
        self.q_proj = lin


def _valid_patch_text() -> str:
    return json.dumps(
        {
            "path": "components/toy_fix.py",
            "entrypoint": "toy_fix",
            "hypothesis": "tasks fail on repeated action loops; a loop breaker resets state",
            "evidence_refs": ["task-1", "task-2"],
            "content": "def toy_fix(view):\n    return view\n",
        }
    )


def test_base_weights_disables_residual_during_generation_only() -> None:
    pol = _RecordingPolicy([_valid_patch_text()])
    prop = SelfProposer(policy=pol, max_retries=0, use_base_weights=True)
    patch = prop.propose(packet=_packet())
    assert any(f.path == "components/toy_fix.py" for f in patch.files)
    assert pol.residual_during_sample == [False]
    for m in pol.model.modules():
        if hasattr(m, "residual_enabled"):
            assert bool(m.residual_enabled) is True  # restored


def test_default_proposer_keeps_residuals() -> None:
    pol = _RecordingPolicy([_valid_patch_text()])
    SelfProposer(policy=pol, max_retries=0).propose(packet=_packet())
    assert pol.residual_during_sample == [True]


def test_residual_restored_even_when_generation_fails() -> None:
    pol = _RecordingPolicy(["not json at all", "still not json"])
    prop = SelfProposer(policy=pol, max_retries=1, use_base_weights=True)
    with pytest.raises(Exception, match="failed after retries"):
        prop.propose(packet=_packet())
    assert pol.residual_during_sample == [False, False]
    for m in pol.model.modules():
        if hasattr(m, "residual_enabled"):
            assert bool(m.residual_enabled) is True


def _packet():
    from rsi.evolution.diagnosis import GenerationDiagnosis  # noqa: PLC0415
    from rsi.evolution.packet import EvolutionPacket  # noqa: PLC0415

    return EvolutionPacket(
        generation=0,
        policy_digest="toy-policy",
        parent_bank_digest="deadbeef",
        parent_files={},
        baseline_scores={},
        parent_scores={},
        paired_summary={},
        failure_fragments=(),
        success_summaries=(),
        diagnosis=GenerationDiagnosis(
            generation=0,
            failure_categories=(),
            success_sample_task_ids=(),
            regression_task_ids=(),
            trigger_stats={},
            cost_stats={},
        ),
        candidate_history=(),
        budgets={},
    )


# ---- few-shot worked example (round A smoke x3 escalation) ------------------


def _packet_with_failure():
    from rsi.evolution.diagnosis import FailureCategory, GenerationDiagnosis  # noqa: PLC0415
    from rsi.evolution.packet import EvolutionPacket, TraceFragment  # noqa: PLC0415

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


def test_prompt_carries_packet_grounded_worked_example() -> None:
    from rsi.evolution.proposer import render_proposer_prompt  # noqa: PLC0415

    prompt = render_proposer_prompt(_packet_with_failure())
    assert "WORKED EXAMPLE" in prompt
    # the evidence_ref slot must carry THIS packet's real failure task_id so a
    # verbatim copy is already contract-compliant (no fictional refs)
    assert "alfworld:train/json_2.1.1/train/look_at_obj_in_light-CD-None-DeskLamp-324/trial_T20190907_230854_854662" in prompt
    assert "budget_tools because" in prompt
    assert '"parent_bank_digest": "deadbeef"' in prompt


def test_worked_example_falls_back_without_failures() -> None:
    from rsi.evolution.proposer import render_proposer_prompt  # noqa: PLC0415

    prompt = render_proposer_prompt(_packet())
    assert "WORKED EXAMPLE" in prompt
    assert "<copy a failure task_id from the packet>" in prompt
