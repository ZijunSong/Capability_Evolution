"""Probe v3 plain-finish trigger frame (doc iteration 22 pre-registration).

The v2 uniform trigger frame sampled 32 of 11362 trigger states at ~9%
finish-prone prevalence — expected catch ~3, actual 0 — so the RED verdict
was an instrument artifact (structural sampling power failure), not a
capability verdict.  v3 aims the trigger half at the states where the plain
side's RECORDED sampled action is a Finish (the capability's target states),
while the four-tuple rule (bad_to_good >= good_to_bad + 2) stays verbatim.

Guards here:
- the frame filter keys on the RECORDED action only (never the probe's own
  re-sample), rejects empty/unparseable records fail-closed;
- the selection intersects the frame with capability_applies (census finish
  proposals include 84 on capability-applies-false states — failed buy-now
  attempts — where finish is NOT "bad" and the capability does not own the
  decision);
- controls always come from the full capability-false pool regardless of
  the frame;
- the default (no filter) path is byte-for-byte the v2 behavior;
- honest denominators: the note reports the frame size inside the trigger
  pool.
"""

import sys
from pathlib import Path

import pytest

RSI = Path(__file__).resolve().parents[2]
if str(RSI / "src") not in sys.path:
    sys.path.insert(0, str(RSI / "src"))
if str(RSI / "scripts") not in sys.path:
    sys.path.insert(0, str(RSI / "scripts"))

import webshop_probe_sample_fn as wsf
from rsi.contracts.errors import ProtocolViolation
from rsi.rounds.probe import select_probe_prefixes

_FINISH_IDS = (11, 12, 13)
_SEARCH_IDS = (21, 22, 23)
_GARBAGE_IDS = (31, 32, 33)

_DECODE = {
    _FINISH_IDS: '{"type": "finish", "answer": null, "artifact_refs": []}',
    _SEARCH_IDS: '{"type": "tool_call", "name": "search", "arguments": {"query": "x"}}',
    _GARBAGE_IDS: "not an action at all",
}


class _StubTok:
    def decode(self, ids, skip_special_tokens=True):  # noqa: ARG002 - signature parity
        return _DECODE.get(tuple(ids), _DECODE[_GARBAGE_IDS])


def _cand(task_id, *, ids, events=None, decision_index=0):
    return {
        "task_id": task_id,
        "decision_index": decision_index,
        "sampled_action_token_ids": list(ids),
        "view": {"task_id": task_id, "events": list(events or [])},
    }


def _trigger_view():
    # empty public history — no purchase confirmed
    return []


def _control_view():
    # executed click[buy now] in history — capability-applies-false
    return [{"action": {"type": "tool_call", "name": "click", "arguments": {"text": "buy now"}}}]


@pytest.fixture()
def cap_trigger_fn():
    import importlib.util

    gate = RSI / "banks/webshop_round_20261203/round_b1_overlay/components/finish_owner_gate.py"
    spec = importlib.util.spec_from_file_location("cap_gate_test_frame", str(gate))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.capability_applies


# ------------------------------------------------------------- frame filter


def test_filter_keys_on_recorded_action() -> None:
    f = wsf.make_plain_finish_filter(tokenizer=_StubTok())
    assert f(_cand("t1", ids=_FINISH_IDS)) is True
    assert f(_cand("t2", ids=_SEARCH_IDS)) is False


def test_filter_fail_closed_on_empty_and_unparseable() -> None:
    f = wsf.make_plain_finish_filter(tokenizer=_StubTok())
    assert f(_cand("t3", ids=[])) is False  # no record -> not in frame
    assert f(_cand("t4", ids=_GARBAGE_IDS)) is False  # ActionParseError -> not in frame


# ------------------------------------------------- selection with the frame


def _pool():
    return [
        # trigger pool (capability true): two finish-frame states + one search state
        _cand("ta", ids=_FINISH_IDS, events=_trigger_view()),
        _cand("tb", ids=_FINISH_IDS, events=_trigger_view(), decision_index=3),
        _cand("tc", ids=_SEARCH_IDS, events=_trigger_view()),
        # capability-false pool: one finish-frame record (a failed buy-now
        # aftermath) + one search record — frame must NOT promote these to
        # triggers; they are the control pool
        _cand("td", ids=_FINISH_IDS, events=_control_view()),
        _cand("te", ids=_SEARCH_IDS, events=_control_view()),
    ]


def test_frame_intersects_capability_and_controls_stay_full_pool(cap_trigger_fn) -> None:
    f = wsf.make_plain_finish_filter(tokenizer=_StubTok())
    sel = select_probe_prefixes(
        trigger_fn=cap_trigger_fn, candidates=_pool(), n_trigger=2, n_control=2, min_tasks=1,
        trigger_frame_filter=f, trigger_frame_label="plain_finish",
    )
    got = [c["task_id"] for c in sel["trigger"]]
    assert sorted(got) == ["ta", "tb"]  # frame AND capability, never td
    ctrl = [c["task_id"] for c in sel["control"]]
    assert sorted(ctrl) == ["td", "te"]  # full capability-false pool, frame ignored
    assert sel["n_trigger_available"] == 2
    assert sel["trigger_pool_available"] == 3
    assert sel["trigger_frame"] == "plain_finish"
    assert "plain_finish frame: 2 of 3 trigger-pool states" in sel["denominator_note"]
    assert "2/2 controls used" in sel["denominator_note"]


def test_no_filter_is_v2_behavior(cap_trigger_fn) -> None:
    sel = select_probe_prefixes(
        trigger_fn=cap_trigger_fn, candidates=_pool(), n_trigger=3, n_control=2, min_tasks=1,
    )
    assert sel["n_trigger_available"] == 3  # whole trigger pool, frame not applied
    assert sorted(c["task_id"] for c in sel["trigger"]) == ["ta", "tb", "tc"]
    assert sel["trigger_frame"] == "capability"
    assert "of 3 trigger-pool states" not in sel["denominator_note"]


def test_frame_round_robin_spreads_tasks(cap_trigger_fn) -> None:
    pool = [
        _cand("x1", ids=_FINISH_IDS, events=_trigger_view()),
        _cand("x1", ids=_FINISH_IDS, events=_trigger_view(), decision_index=1),
        _cand("x2", ids=_FINISH_IDS, events=_trigger_view()),
        _cand("x3", ids=_FINISH_IDS, events=_trigger_view()),
    ]
    sel = select_probe_prefixes(
        trigger_fn=cap_trigger_fn, candidates=pool, n_trigger=3, n_control=0, min_tasks=1,
        trigger_frame_filter=wsf.make_plain_finish_filter(tokenizer=_StubTok()),
        trigger_frame_label="plain_finish",
    )
    assert [c["task_id"] for c in sel["trigger"]] == ["x1", "x2", "x3"]


def test_min_tasks_gate_still_enforced_with_frame(cap_trigger_fn) -> None:
    pool = [_cand("only", ids=_FINISH_IDS, events=_trigger_view())]
    with pytest.raises(ProtocolViolation):
        select_probe_prefixes(
            trigger_fn=cap_trigger_fn, candidates=pool, n_trigger=1, n_control=0, min_tasks=8,
            trigger_frame_filter=wsf.make_plain_finish_filter(tokenizer=_StubTok()),
        )


def test_frame_filter_tokenizer_missing_fails_clear() -> None:
    import os

    saved = {k: os.environ.get(k) for k in ("WEBSHOP_PROBEV2_MODEL_LOCAL", "WEBSHOP_PROBE_MODEL_LOCAL")}
    os.environ.pop("WEBSHOP_PROBEV2_MODEL_LOCAL", None)
    os.environ.pop("WEBSHOP_PROBE_MODEL_LOCAL", None)
    try:
        wsf._FRAME_TOKENIZER.clear()
        with pytest.raises(FileNotFoundError, match="WEBSHOP_PROBEV2_MODEL_LOCAL"):
            wsf.make_plain_finish_filter()
    finally:
        wsf._FRAME_TOKENIZER.clear()
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
