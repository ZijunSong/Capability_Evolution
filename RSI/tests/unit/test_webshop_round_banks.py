"""WebShop round-B1 compiled products + panel support (plan §4.2 regression).

Mirrors tests/unit/test_finish_owner_split.py for the WebShop line:

- ``full``     — verbatim champion copy: digest MUST equal the first-gen
                 WebShop champion (a691cf12) — the ablation reference M_0+E_1.
- ``residual`` — student rollout bank R_r: EVERY champion before_finish is
                 compiled neutral (the W1 ``finish_clear_pending`` veto scope
                 removed); the W2 loop/error hints stay untouched.
- ``overlay``  — hint-only product: the trigger predicate is module-level and
                 PURE, and must give the SAME verdict on the runtime
                 PublicView form and the probe's serialized dict-candidate
                 form (``run_round_pipeline probe`` feeds ``c["view"]`` dicts).

Plus the panel-layer regression: ``webshop_task_type`` is registered as the
stratification key for domain ``webshop`` (proportional allocation degrades
to fixed-hash order over asin-family groups) and ``freeze_round_panels``
accepts ``domain="webshop"`` end-to-end on a stub manifest.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event, EventKind, Visibility
from rsi.contracts.observation import Observation
from rsi.contracts.task import PublicTask
from rsi.harness.component import PublicView
from rsi.harness.loader import load_bank_ref

pytestmark = pytest.mark.integration

RSI_ROOT = Path(__file__).resolve().parents[2]
PRODUCTS = {
    name: RSI_ROOT / f"banks/webshop_round_20261203/round_b1_{name}"
    for name in ("full", "residual", "overlay")
}
CHAMPION_DIGEST = "a691cf12403ca224"

RESIDUAL_CLASSES = {
    "completion_gate.py": "CompletionGate",
    "verification_gate.py": "VerificationGate",
    "context_tracker.py": "ContextTracker",
    "loop_detector.py": "LoopDetector",
    "stateful_completion_verifier.py": "StatefulCompletionVerifier",
}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _task():
    return PublicTask(
        task_id="webshop:B078HXTQDN",
        domain="webshop",
        instruction="i need a shampoo that is affordable, and smells good.",
        group_id="webshop:B078HXTQDN",
    )


def _tool_event(order: int, name: str, text: str, obs: str) -> Event:
    return Event(
        event_id=f"ev-{order}",
        order=order,
        component_id="h0",
        event_kind=EventKind.TOOL_CALL,
        pre_state_digest="p",
        post_state_digest="q",
        action=ToolCall(name=name, arguments={"text": text}),
        observation=Observation(content=obs, ok=True),
        visibility=Visibility.STUDENT,
    )


def _view(*events: Event) -> PublicView:
    return PublicView(
        task=_task(),
        tool_catalog=(),
        history=tuple(events),
        remaining_action_budget=20,
    )


# ------------------------------------------------------------ full product


def test_full_is_verbatim_champion() -> None:
    bank = load_bank_ref(str(PRODUCTS["full"]))
    assert bank.bank_digest.startswith(CHAMPION_DIGEST), bank.bank_digest
    assert {c.manifest.id for c in bank.components} == {
        "completion_gate",
        "verification_gate",
        "context_tracker",
        "loop_detector",
        "stateful_completion_verifier",
    }


# -------------------------------------------------------- residual product


def test_residual_before_finish_neutral_all_five() -> None:
    for fname, cls_name in RESIDUAL_CLASSES.items():
        mod = _load_module(PRODUCTS["residual"] / "components" / fname, "resid_" + fname[:-3])
        inst = getattr(mod, cls_name)()
        eff = inst.before_finish(Finish(answer=None), _view(), None)
        assert eff.block is False, (fname, eff)


def test_residual_keeps_champion_bank_identity_fields() -> None:
    import json

    m = json.loads((PRODUCTS["residual"] / "manifest.json").read_text())
    assert m["bank_id"] == "webshop_round_b1_residual"
    assert m["extra"]["source_champion_digest"].startswith(CHAMPION_DIGEST)
    assert "W1" in m["extra"]["compiled_scope"]


# --------------------------------------------------------- overlay product


def _overlay_mod():
    return _load_module(
        PRODUCTS["overlay"] / "components" / "finish_owner_gate.py", "ovl_finish_owner_gate"
    )


def test_overlay_module_contract_and_cmd_probe_file() -> None:
    mod = _overlay_mod()
    assert mod.CAPABILITY_ID == "finish_clear_pending"
    assert mod.OWNER_MODE == "overlay"
    # cmd_probe (run_round_pipeline) hardcodes exactly this file inside --bank
    assert (PRODUCTS["overlay"] / "components" / "finish_owner_gate.py").is_file()


def test_overlay_trigger_pred_agrees_between_view_forms() -> None:
    mod = _overlay_mod()
    buy = _tool_event(1, "click", "buy now", "purchase recorded")
    search = _tool_event(1, "search", "shampoo", "10 results shown")

    for events in ((), (search,), (search, _tool_event(2, "click", "B0XXX", "item page"))):
        v = _view(*events)
        d = {"task_id": "t", "events": [e.to_json() for e in events]}
        assert mod.capability_applies(v) is True
        assert mod.capability_applies(d) is True, "dict-candidate form must agree (trigger)"

    v = _view(buy)
    d = {"task_id": "t", "events": [buy.to_json()]}
    assert mod.capability_applies(v) is False
    assert mod.capability_applies(d) is False, "dict-candidate form must agree (control)"

    # secondary signal: ONLY the official done-page text confirms a purchase
    # (generic "purchased" words are false positives on item/review pages —
    # smoke t-ybpfw misclassified 2/7 records that way)
    obs_mark = _tool_event(1, "click", "buy now", "Thank you for shopping with us!")
    assert mod.capability_applies(_view(obs_mark)) is False
    assert mod.capability_applies(
        _view(_tool_event(1, "click", "B0XXX", "I purchased this last year and it is great"))
    ) is True, "review-text 'purchased' must NOT deny the trigger"


def test_overlay_before_model_hints_trigger_only_and_never_vetoes() -> None:
    mod = _overlay_mod()
    gate = mod.WebshopFinishOwnerGate()
    trigger = _view()
    patch = gate.before_model(trigger, None)
    assert patch.changed and mod._FINISH_CLEAR_PENDING_GUIDANCE in (patch.append_instructions or "")

    buy = _tool_event(1, "click", "buy now", "purchase recorded")
    control = _view(buy)
    patch2 = gate.before_model(control, None)
    assert not patch2.changed

    for v in (trigger, control):
        eff = gate.before_finish(Finish(answer=None), v, None)
        assert eff.block is False
        assert gate.after_proposal(ToolCall(name="search", arguments={"text": "x"}), v, None).action is None


# ------------------------------------------------------- panel webshop path


def test_webshop_task_type_registered() -> None:
    from rsi.rounds.panels import webshop_task_type, _TASK_TYPE_BY_DOMAIN

    assert webshop_task_type("webshop:B078HXTQDN") == "webshop"
    assert _TASK_TYPE_BY_DOMAIN["webshop"] is webshop_task_type


def test_freeze_round_panels_webshop_domain_end_to_end() -> None:
    from rsi.rounds.panels import freeze_round_panels

    class _StubManifest:
        def __init__(self, ids):
            self._ids = list(ids)
            self.groups = {t: t for t in self._ids}

        def role_tasks(self, role):
            return list(self._ids)

        def digest(self):
            return "stub-digest"

    ids = [f"webshop:g{i:05d}" for i in range(200)]
    # freeze_round_panels writes the file itself; use a tmp path
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        payload = freeze_round_panels(
            manifests={"webshop": _StubManifest(ids)},
            out_path=str(Path(td) / "panels.json"),
            domain="webshop",
        )
    assert payload["group_intact"] is True
    assert {p["size"] for p in payload["panels"].values()} == {48, 32, 96}
    for p in payload["panels"].values():
        assert p["type_counts"] == {"webshop": p["size"]}
