"""Unit tests for the CandidateLedger view-layer component
(banks/webshop_round_20261203/round_b0_ledger)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

RSI_ROOT = Path(__file__).resolve().parent.parent.parent
BANK = RSI_ROOT / "banks/webshop_round_20261203/round_b0_ledger"
sys.path.insert(0, str(RSI_ROOT / "src"))
sys.path.insert(0, str(BANK))

from components.candidate_ledger import (  # noqa: E402
    CandidateLedger, parse_item_page, parse_search_page,
)
from rsi.contracts.action import ToolCall  # noqa: E402
from rsi.contracts.events import EventKind  # noqa: E402
from rsi.harness.component import Event  # noqa: E402

SEARCH_PAGE = (
    "Instruction: [SEP] i would like to buy a x-large purple cardigan [SEP] "
    "Back to Search [SEP] Page 1 (Total results: 50) [SEP] Next > [SEP] "
    "B084NTJW56 [SEP] Blouses for Women Scoop Neck [SEP] $0.01 to $22.99 [SEP] "
    "B09MKTTTN5 [SEP] Winter Fleece Vest Plaid [SEP] $11.49 [SEP]"
)
ITEM_PAGE = (
    "Instruction: [SEP] buy a x-large purple cardigan [SEP] Back to Search [SEP] "
    "< Prev [SEP] size [SEP] small [SEP] x-large [SEP] color [SEP] b01 purple [SEP] "
    "Jaqqra Cardigan Sweaters for Women Loose [SEP] Price: $0.01 to $16.99 [SEP] "
    "Rating: N.A. [SEP] Description [SEP] Features [SEP] Reviews [SEP] Buy Now"
)


def _mk_event(action: dict | None, content: str | None, ok: bool = True) -> Event:
    from rsi.contracts.action import action_from_json
    from rsi.contracts.observation import Observation

    return Event(
        event_id="e", order=1, component_id="h0",
        event_kind=EventKind.TOOL_CALL,
        pre_state_digest="a", post_state_digest="b",
        action=action_from_json(action) if action else None,
        observation=Observation(content=content, ok=ok) if content is not None else None,
    )


def _search(q: str) -> dict:
    return {"type": "tool_call", "name": "search", "arguments": {"query": q}}


def _click(t: str) -> dict:
    return {"type": "tool_call", "name": "click", "arguments": {"text": t}}


def test_parse_search_page() -> None:
    meta = parse_search_page(SEARCH_PAGE)
    assert meta == {"total": 50, "page": 1}


def test_parse_search_page_negative() -> None:
    assert parse_search_page("no markers here") is None


def test_parse_item_page() -> None:
    page = parse_item_page(ITEM_PAGE)
    assert page is not None
    assert page["title"].startswith("Jaqqra Cardigan")
    assert page["price"] == "Price: $0.01 to $16.99"
    assert page["rating"] == "Rating: N.A."


def test_parse_item_page_negative() -> None:
    assert parse_item_page(SEARCH_PAGE) is None  # no Price:/Buy Now


def test_ledger_empty_state_no_patch() -> None:
    led = CandidateLedger()
    led.initialize(None)
    assert led.build_ledger_text() is None
    patch = led.before_model(None, None)
    assert patch.changed is False


def test_search_absorption_and_dedup() -> None:
    led = CandidateLedger()
    led.initialize(None)
    led.after_observation(_mk_event(_search("purple cardigan"), SEARCH_PAGE), None)
    led.after_observation(_mk_event(_search("purple cardigan"), SEARCH_PAGE), None)
    led.after_observation(_mk_event(_search("fleece vest"), SEARCH_PAGE), None)
    text = led.build_ledger_text()
    assert text.count('searched: "purple cardigan"') == 1
    assert 'searched: "fleece vest"' in text


def test_item_absorption_dedup_by_asin() -> None:
    led = CandidateLedger()
    led.initialize(None)
    led.after_observation(_mk_event(_click("B09J3J11F2"), ITEM_PAGE), None)
    led.after_observation(_mk_event(_click("B09J3J11F2"), ITEM_PAGE), None)
    text = led.build_ledger_text()
    assert text.count("B09J3J11F2") == 1
    assert "item viewed: B09J3J11F2" in text


def test_non_asin_clicks_tracked() -> None:
    led = CandidateLedger()
    led.initialize(None)
    led.after_observation(_mk_event(_click("x-large"), ITEM_PAGE), None)
    led.after_observation(_mk_event(_click("Buy Now"), ITEM_PAGE), None)
    text = led.build_ledger_text()
    assert "clicks: x-large, Buy Now" in text


def test_error_obs_ignored() -> None:
    led = CandidateLedger()
    led.initialize(None)
    led.after_observation(_mk_event(_search("q"), "garbage", ok=False), None)
    led.after_observation(_mk_event(_click("B0A1234567"), "garbage", ok=False), None)
    assert led.build_ledger_text() is None


def test_no_action_no_patch() -> None:
    led = CandidateLedger()
    led.initialize(None)
    led.after_observation(_mk_event(None, SEARCH_PAGE), None)
    assert led.build_ledger_text() is None


def test_cap_enforced() -> None:
    led = CandidateLedger(max_chars=300)
    led.initialize(None)
    for i in range(10):
        led.after_observation(
            _mk_event(_click(f"B0{i:09d}"), ITEM_PAGE), None)
    text = led.build_ledger_text()
    assert len(text) <= 300
    assert text.endswith("...") or len(text) <= 300


def test_deterministic() -> None:
    led1, led2 = CandidateLedger(), CandidateLedger()
    for led in (led1, led2):
        led.initialize(None)
        led.after_observation(_mk_event(_search("q"), SEARCH_PAGE), None)
        led.after_observation(_mk_event(_click("B09J3J11F2"), ITEM_PAGE), None)
        led.after_observation(_mk_event(_click("x-large"), ITEM_PAGE), None)
    assert led1.build_ledger_text() == led2.build_ledger_text()


def test_facts_only_no_imperatives() -> None:
    led = CandidateLedger()
    led.initialize(None)
    led.after_observation(_mk_event(_search("q"), SEARCH_PAGE), None)
    led.after_observation(_mk_event(_click("B09J3J11F2"), ITEM_PAGE), None)
    text = led.build_ledger_text()
    for bad in ("consider", "please", "should ", "must ", "impossible",
                "may not be available", "try a different"):
        assert bad not in text.lower()


def test_full_hooks_neutral() -> None:
    led = CandidateLedger()
    led.initialize(None)
    from rsi.harness.component import FinishEffect, ProposalEffect
    assert led.after_proposal(None, None, None).action is None
    assert led.before_finish(None, None, None).block is False
    assert isinstance(led.after_proposal(None, None, None), ProposalEffect)
    assert isinstance(led.before_finish(None, None, None), FinishEffect)


def test_bank_loads_six_components() -> None:
    from rsi.harness.loader import load_bank_ref
    ref = load_bank_ref(str(BANK))
    ids = [c.manifest.id for c in ref.components]
    assert len(ids) == 6 and "candidate_ledger" in ids
