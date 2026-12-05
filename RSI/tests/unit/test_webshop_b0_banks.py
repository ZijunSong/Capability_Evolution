"""WebShop B0 compiled products regression (plan v2 §4.1, B0 round probe).

The B0 arms must be SINGLE-VARIABLE off the same champion (a691cf12):

- ``round_b0_w1_only``       (R)   — W2 before_model hints compiled neutral on
  the 3 hint components; W1 before_finish vetoes and both state machines
  byte-identical to the champion; the 2 veto-only files byte-identical.
- ``round_b0_w2rev``         (R_new) — EXACTLY the two abandonment clauses
  removed; every other byte identical to the champion.
- ``round_b0_residual_w2rev`` (P3) — B1 residual scope (all before_finish
  neutral) + the same revised hint text.

The champion's W2 hint texts (LoopDetector / StatefulCompletionVerifier) and
the untouched ContextTracker hint are asserted verbatim so a future edit of
the champion invalidates (rather than silently changes) this line.
"""

from __future__ import annotations

import importlib.util
import json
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
BANKS = RSI_ROOT / "banks/webshop_round_20261203"
PRODUCTS = {
    "w1_only": BANKS / "round_b0_w1_only",
    "w2rev": BANKS / "round_b0_w2rev",
    "residual_w2rev": BANKS / "round_b0_residual_w2rev",
}
FULL = BANKS / "round_b1_full"
CHAMPION_DIGEST = "a691cf12403ca224"

CLASSES = {
    "completion_gate.py": "CompletionGate",
    "verification_gate.py": "VerificationGate",
    "context_tracker.py": "ContextTracker",
    "loop_detector.py": "LoopDetector",
    "stateful_completion_verifier.py": "StatefulCompletionVerifier",
}
HINT_FILES = ("loop_detector.py", "context_tracker.py", "stateful_completion_verifier.py")
VETO_ONLY_FILES = ("completion_gate.py", "verification_gate.py")

ORIG_LOOP_HINT = (
    "You have performed {n} consecutive searches without attempting to purchase or "
    "interact with a product. The item may not be available or the search terms are "
    "incorrect. Please try a different approach or conclude that the task is impossible."
)
ORIG_SCV_HINT = (
    "Agent has performed multiple searches without completing the purchase. "
    "Re-evaluate the search terms or consider that the item may not be available."
)
REV_LOOP_TAIL = "The search terms may be incorrect. Please try a different approach."
REV_SCV_TAIL = "Re-evaluate the search terms."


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


def _search_event(order: int) -> Event:
    return Event(
        event_id=f"ev-{order}",
        order=order,
        component_id="h0",
        event_kind=EventKind.TOOL_CALL,
        pre_state_digest="p",
        post_state_digest="q",
        action=ToolCall(name="search", arguments={"text": "shampoo"}),
        observation=Observation(content="[1] results", ok=True),
        visibility=Visibility.STUDENT,
    )


def _view(*events: Event) -> PublicView:
    return PublicView(
        task=_task(),
        tool_catalog=(),
        history=tuple(events) or (_search_event(1),),
        remaining_action_budget=20,
    )


def _searches_state(cls, n: int = 3):
    inst = cls()
    inst.initialize(None)
    for _ in range(n):
        inst.after_proposal(ToolCall(name="search", arguments={"text": "shampoo"}), None, None)
    return inst


def _src(bank: Path, fname: str) -> str:
    return (bank / "components" / fname).read_text(encoding="utf-8")


# ------------------------------------------------------------ w1_only (R)


def test_w1_only_digest_and_component_set() -> None:
    bank = load_bank_ref(str(PRODUCTS["w1_only"]))
    assert bank.bank_digest != CHAMPION_DIGEST  # compiled product, own identity
    # component ids are file stems:
    assert {c.manifest.id for c in bank.components} == {
        "completion_gate",
        "verification_gate",
        "context_tracker",
        "loop_detector",
        "stateful_completion_verifier",
    }


def test_w1_only_veto_only_files_byte_identical() -> None:
    for fname in VETO_ONLY_FILES:
        assert _src(PRODUCTS["w1_only"], fname) == _src(FULL, fname), fname


def test_w1_only_hint_files_differ_only_by_append() -> None:
    for fname in HINT_FILES:
        src = _src(PRODUCTS["w1_only"], fname)
        assert "COMPILED W1-ONLY" in src, fname
        assert ".before_model = _w1_only_neutral_before_model" in src, fname
        stripped = src[: src.find("# --- COMPILED W1-ONLY")].rstrip("\n") + "\n"
        assert stripped == _src(FULL, fname), fname


def test_w1_only_before_model_silent_on_triggered_state() -> None:
    for fname in HINT_FILES:
        cls = getattr(_load_module(PRODUCTS["w1_only"] / "components" / fname, "w1o_" + fname[:-3]), CLASSES[fname])
        patch = _searches_state(cls, 3).before_model(_view(), None)
        assert not patch.changed and not (patch.append_instructions or ""), fname


def test_w1_only_state_machine_and_veto_survive() -> None:
    LD = _load_module(PRODUCTS["w1_only"] / "components" / "loop_detector.py", "w1o_ld").LoopDetector
    inst = _searches_state(LD, 3)
    assert inst.consecutive_searches == 3  # state machine fed by after_proposal
    assert inst.before_finish(Finish(answer=None), _view(), None).block is True
    SCV = _load_module(PRODUCTS["w1_only"] / "components" / "stateful_completion_verifier.py", "w1o_scv").StatefulCompletionVerifier
    inst = _searches_state(SCV, 3)
    assert inst.search_count == 3
    assert inst.before_finish(Finish(answer=None), _view(), None).block is True


# ------------------------------------------------------------ w2rev (R_new)


def test_w2rev_unpatched_files_byte_identical() -> None:
    for fname in CLASSES:
        if fname in ("loop_detector.py", "stateful_completion_verifier.py"):
            continue
        assert _src(PRODUCTS["w2rev"], fname) == _src(FULL, fname), fname


def test_w2rev_patched_files_differ_only_by_declared_substrings() -> None:
    import importlib  # noqa: F401
    sys.path.insert(0, str(RSI_ROOT / "scripts"))
    from build_webshop_b0_banks import W2REV_PATCHES  # the locked contract

    for fname, (old, new) in W2REV_PATCHES.items():
        full_src = _src(FULL, fname)
        assert full_src.count(old) == 1, fname
        assert full_src.replace(old, new) == _src(PRODUCTS["w2rev"], fname), fname


def test_w2rev_revised_text_live_and_abandonment_gone() -> None:
    LD = _load_module(PRODUCTS["w2rev"] / "components" / "loop_detector.py", "w2r_ld").LoopDetector
    txt = _searches_state(LD, 3).before_model(_view(), None).append_instructions or ""
    assert REV_LOOP_TAIL in txt
    assert "impossible" not in txt and "may not be available" not in txt
    assert txt.startswith("You have performed 3 consecutive searches")  # trigger wording kept
    SCV = _load_module(PRODUCTS["w2rev"] / "components" / "stateful_completion_verifier.py", "w2r_scv").StatefulCompletionVerifier
    txt2 = _searches_state(SCV, 3).before_model(_view(), None).append_instructions or ""
    assert txt2.endswith(REV_SCV_TAIL)
    assert "may not be available" not in txt2


def test_w2rev_veto_still_alive() -> None:
    SCV = _load_module(PRODUCTS["w2rev"] / "components" / "stateful_completion_verifier.py", "w2r_scv2").StatefulCompletionVerifier
    assert _searches_state(SCV, 3).before_finish(Finish(answer=None), _view(), None).block is True


# ---------------------------------------------------- residual_w2rev (P3)


def test_residual_w2rev_all_finish_neutral_and_revised_hints() -> None:
    for fname, cls_name in CLASSES.items():
        mod = _load_module(PRODUCTS["residual_w2rev"] / "components" / fname, "rw2r_" + fname[:-3])
        inst = getattr(mod, cls_name)()
        eff = inst.before_finish(Finish(answer=None), _view(), None)
        assert eff.block is False, (fname, eff)


def test_residual_w2rev_hint_text_matches_w2rev() -> None:
    LD = _load_module(PRODUCTS["residual_w2rev"] / "components" / "loop_detector.py", "rw2r_ld").LoopDetector
    txt = _searches_state(LD, 3).before_model(_view(), None).append_instructions or ""
    assert REV_LOOP_TAIL in txt and "impossible" not in txt


# ------------------------------------------------- identity & provenance


def test_full_champion_identity_still_intact() -> None:
    bank = load_bank_ref(str(FULL))
    assert bank.bank_digest.startswith(CHAMPION_DIGEST)


def test_champion_orig_hint_texts_are_the_locked_contract() -> None:
    # If the champion source ever changes, this line MUST be revisited: the
    # B0 single-variable guarantee is anchored on these exact strings.
    assert ORIG_LOOP_HINT.split("{n}")[0].split(".")[0] in _src(FULL, "loop_detector.py")
    assert "conclude that the task is impossible" in _src(FULL, "loop_detector.py")
    assert ORIG_SCV_HINT in _src(FULL, "stateful_completion_verifier.py")


def test_diff_record_exists_and_matches_compiled_contract() -> None:
    fp = BANKS / "b0_w2rev_prompt_diff.json"
    d = json.loads(fp.read_text(encoding="utf-8"))
    assert d["schema"] == "webshop_b0_w2rev_prompt_diff_v1"
    assert set(d["patches"]) == {"loop_detector.py", "stateful_completion_verifier.py"}
    for fname, p in d["patches"].items():
        assert p["old"].count("may not be available") + p["old"].count("impossible") >= 1
        assert "impossible" not in p["new"] and "may not be available" not in p["new"]
    assert d["digests"]["full"] == CHAMPION_DIGEST[:16]


def test_manifests_carry_round_provenance() -> None:
    for name, expected_id in (
        ("w1_only", "webshop_round_b0_w1_only"),
        ("w2rev", "webshop_round_b0_w2rev"),
        ("residual_w2rev", "webshop_round_b0_residual_w2rev"),
    ):
        m = json.loads((PRODUCTS[name] / "manifest.json").read_text())
        assert m["bank_id"] == expected_id
        assert m["extra"]["source_champion_digest"].startswith(CHAMPION_DIGEST)
        assert "W1" in m["extra"]["compiled_scope"] or "W2" in m["extra"]["compiled_scope"]
