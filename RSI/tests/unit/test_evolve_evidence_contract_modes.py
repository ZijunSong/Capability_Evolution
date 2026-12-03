"""Evidence-contract modes: enforce (PR-04 §4.3 prose gate) vs e1_salvage.

Timeline evidence (2026-12-03, r5 autopsy): E1 completed 11-05 19:53 — two
days BEFORE the evidence contract landed (0c6830f, 11-07 17:55).  E1's
proposer emitted bare flat-file envelopes, the coercion funnel salvaged them
with an EMPTY hypothesis, and there was no prose gate to reject them.  Round
A's E1-way smoke r5 then failed 2 attempts with the contract rejecting the
exact output shape round 1 accepted.  ``e1_salvage`` restores E1's actual
mechanism (funnel salvage + empirical panel gate) while stamping honest
provenance on the candidate; NOTHING is fabricated.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.contracts.artifact import CandidateFile, CandidatePatch
from rsi.contracts.errors import CandidateInvalid
from rsi.evolution.search import EvolutionSearch, stamped_e1_salvage_patch
from rsi.harness.loader import load_empty_bank

BARE_MANIFEST_PATCH = {
    "id": "action_budget_guard",
    "version": "1",
    "files": ["components/action_budget_guard.py"],
    "entrypoint": "components.action_budget_guard:ActionBudgetGuard",
    "depends_on": [],
    "conflicts_with": [],
    "hook_order": 100,
    "required_capabilities": [],
    "state_schema": {},
    "resource_caps": {},
    "provenance": {},
    "alignment_hints": {},
    "kind": "decision_hook",
}

GUARD_SOURCE = '''
from rsi.harness.component import FinishEffect, ProposalEffect, PublicView, RuntimeAPI, StatePatch, ViewPatch


class ActionBudgetGuard:
    def initialize(self, ctx):
        self._calls = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        self._calls += 1
        return ViewPatch(changed=False)

    def after_proposal(self, action, view, api) -> ProposalEffect:
        return ProposalEffect(action=None)

    def after_observation(self, event, api) -> StatePatch:
        return StatePatch()

    def before_finish(self, action, view, api) -> FinishEffect:
        return FinishEffect()
'''


def _bare_patch(parent_digest: str) -> CandidatePatch:
    """The coercion-funnel shape: hypothesis="", evidence_refs=() — exactly
    what E1's coerced candidates looked like (and what 12/12 smoke attempts
    produced)."""
    return CandidatePatch(
        parent_bank_digest=parent_digest,
        operation="add",
        hypothesis="",
        files=(CandidateFile(path="components/action_budget_guard.py", content=GUARD_SOURCE),),
        manifest_patch=dict(BARE_MANIFEST_PATCH),
        evidence_refs=(),
    )


def _compliant_patch(parent_digest: str) -> CandidatePatch:
    return CandidatePatch(
        parent_bank_digest=parent_digest,
        operation="add",
        hypothesis=(
            "mechanism: the actor repeats budget-consuming actions because no guard "
            "tracks the tool budget; a before_model counter that forces an early "
            "finish once the budget is half spent restores completions. "
            "expected_change: fewer budget_tools terminations."
        ),
        files=(CandidateFile(path="components/action_budget_guard.py", content=GUARD_SOURCE),),
        manifest_patch=dict(BARE_MANIFEST_PATCH),
        evidence_refs=("alfworld:train/json_2.1.1/train/look_at_obj_in_light-CD-None-DeskLamp-324/trial_T20190907_230854_854662",),
    )


def _search(tmp_path, mode: str) -> EvolutionSearch:
    from tests.unit.test_evolve_adapter_wiring import _packet_with_failure

    class _FakeProposer:
        def __init__(self, patch):
            self._patch = patch

        def propose(self, packet, *, retry_notes=()):
            return self._patch

    return EvolutionSearch(
        proposer=_FakeProposer(None),
        archive=type("_A", (), {"root": tmp_path})(),
        panel_runner=lambda bank: {"scores": {}, "per_task": {}, "cost": {}},
        packet_builder=lambda **kw: _packet_with_failure(),
        candidates_root=tmp_path / "candidates",
        evidence_contract=mode,
    )


def _packet_for(packet_builder):
    return packet_builder()


# ---- stamping helper --------------------------------------------------------


def test_salvage_stamp_marks_component_provenance_without_fabrication():
    patch = _bare_patch("deadbeef")
    new_patch = stamped_e1_salvage_patch(
        patch, ("hypothesis too short to name a mechanism", "no failure_evidence_refs cited (guide §4.3)")
    )
    assert new_patch is not None
    prov = new_patch.manifest_patch["provenance"]
    assert prov["evidence_contract"] == "e1_salvage"
    assert prov["salvage_problems"] == [
        "hypothesis too short to name a mechanism",
        "no failure_evidence_refs cited (guide §4.3)",
    ]
    # nothing fabricated: hypothesis/refs untouched (original AND copy)
    assert patch.hypothesis == "" and new_patch.hypothesis == ""
    assert patch.evidence_refs == () and new_patch.evidence_refs == ()
    # code content untouched
    assert new_patch.files[0].content == GUARD_SOURCE


def test_salvage_stamp_skips_manifestless_patch():
    patch = CandidatePatch(
        parent_bank_digest="deadbeef",
        operation="add",
        hypothesis="",
        files=(CandidateFile(path="components/x.py", content=GUARD_SOURCE),),
        manifest_patch={},
        evidence_refs=(),
    )
    assert stamped_e1_salvage_patch(patch, ("hypothesis too short",)) is None


def test_salvage_stamp_preserves_existing_provenance():
    patch = _bare_patch("deadbeef")
    patch = dataclasses.replace(
        patch, manifest_patch={**BARE_MANIFEST_PATCH, "provenance": {"author": "model"}}
    )
    new_patch = stamped_e1_salvage_patch(patch, ("hypothesis too short",))
    prov = new_patch.manifest_patch["provenance"]
    assert prov["author"] == "model"
    assert prov["evidence_contract"] == "e1_salvage"


# ---- full _propose_materialize branch ---------------------------------------


def test_enforce_mode_rejects_bare_envelope(tmp_path):
    search = _search(tmp_path, "enforce")
    patch = _bare_patch(load_empty_bank().bank_digest)
    search.proposer._patch = patch
    parent = load_empty_bank()
    mat = search._propose_materialize(search.packet_builder(), parent)
    assert mat is None  # contract rejection -> no candidate


def test_e1_salvage_mode_materializes_bare_envelope(tmp_path):
    search = _search(tmp_path, "e1_salvage")
    patch = _bare_patch(load_empty_bank().bank_digest)
    search.proposer._patch = patch
    parent = load_empty_bank()
    mat = search._propose_materialize(search.packet_builder(), parent)
    assert mat is not None, "e1_salvage must materialize the coerced bare envelope"
    # the stamp is durable: it lands in the materialized bank manifest
    manifest = json.loads((Path(mat.bank_dir) / "manifest.json").read_text())
    comp = next(c for c in manifest["components"] if c["id"] == "action_budget_guard")
    assert comp["provenance"]["evidence_contract"] == "e1_salvage"
    assert comp["provenance"]["salvage_problems"]


def test_e1_salvage_mode_leaves_compliant_patch_untouched(tmp_path):
    search = _search(tmp_path, "e1_salvage")
    patch = _compliant_patch(load_empty_bank().bank_digest)
    search.proposer._patch = patch
    parent = load_empty_bank()
    mat = search._propose_materialize(search.packet_builder(), parent)
    assert mat is not None
    # hq empty -> no salvage event, no provenance rewrite
    assert not any(h.get("event") == "evidence_contract_salvaged" for h in search._history)


def test_unknown_mode_rejected_at_construction(tmp_path):
    with pytest.raises(ValueError, match="evidence_contract"):
        _search(tmp_path, "yolo")
