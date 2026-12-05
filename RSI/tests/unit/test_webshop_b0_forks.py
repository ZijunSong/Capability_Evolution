"""WebShop B0 P1 fork-instrument logic tests (plan v2 §4.1).

Covers the parts of scripts/webshop_b0_forks.py that are testable without a
GPU/webshop env: episode grouping, event-stream replay-script construction,
own-event veto classification, replay/tail verification, and the round-robin
selection spread.  The scoring legs are integration-tested by the smoke run
on the queue.

Key fixture semantics (smoke r1 post-mortem, doc iteration 26): executed
actions are derived from the EVENT STREAM (``action`` not None), never from
``executed_action_text`` (that field is only set on component rewrites).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location(
    "webshop_b0_forks", RSI_ROOT / "scripts/webshop_b0_forks.py"
)
forks = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("webshop_b0_forks", forks)
_spec.loader.exec_module(forks)

SEARCH_ACT = {"type": "tool_call", "name": "search", "arguments": {"query": "q"}}
SEARCH_TEXT = json.dumps(SEARCH_ACT, sort_keys=True)
CLICK_ACT = {"type": "tool_call", "name": "click", "arguments": {"text": "buy now"}}
CLICK_TEXT = json.dumps(CLICK_ACT, sort_keys=True)


def _event(task, di, i, *, action=None, content="start", kind="info"):
    return {
        "event_id": f"ev-{task}-{di}-{i}", "order": i + 1, "component_id": "h0",
        "event_kind": kind,
        "pre_state_digest": "p", "post_state_digest": "q",
        "action": action,
        "observation": {"content": content, "ok": True, "error_kind": None, "structured": {}},
        "visibility": "student", "effect_type": "state_change",
        "information_provenance": [], "cost": {}, "data": {},
    }


def _rec(task, di, *, sampled=None, executed_positions=(), contents=None,
         n_events=None, own_action=None, own_content="start", own_kind="info",
         include_own=True):
    """A decision record shaped like the collector's output.

    ``executed_positions``: prefix event indices carrying executed tool-call
    actions.  ``own_action``/``own_content``: the decision's OWN event (the
    one its processing pushed at public_event_end) — an executed step carries
    an action, a veto/parse-fail carries None with a "finish blocked:"/"invalid
    action format" observation.  ``include_own=False`` builds legacy records.
    """
    if n_events is None:
        n_events = max(len(executed_positions), 1)
    events = []
    for i in range(n_events):
        if i in executed_positions:
            ev = _event(task, di, i, action=SEARCH_ACT,
                        content=(contents or {}).get(i, "page"), kind="tool_call")
        else:
            ev = _event(task, di, i, content=(contents or {}).get(i, "start"),
                        kind="reset" if i == 0 else "info")
        events.append(ev)
    own = None
    if include_own:
        own = _event(task, di, n_events, action=own_action, content=own_content,
                     kind=own_kind)
    return {
        "task_id": task, "domain": "webshop", "group_id": task,
        "episode_id": f"ep-{task}", "decision_index": di,
        "public_event_end": len(events),
        "events": events,
        "own_event": own,
        "view": {"task_id": task, "events": events},
        "student_prompt_token_ids": [1],
        "sampled_action_token_ids": sampled or [],
        "executed_action_text": None,
        "extra": {}, "bank_digest": "0" * 64, "manifest_digest": "m" * 64,
        "collect_seed": 42,
    }


def test_group_episodes_sorts_by_decision_index() -> None:
    recs = [
        _rec("t1", 2, executed_positions=(1,)),
        _rec("t1", 1, executed_positions=(1,)),
        _rec("t2", 1, executed_positions=(1,)),
    ]
    eps = forks._group_episodes(recs)
    assert set(eps) == {("t1", 42, "ep-t1"), ("t2", 42, "ep-t2")}
    assert [int(r["decision_index"]) for r in eps[("t1", 42, "ep-t1")]] == [1, 2]


def test_executed_pairs_from_event_stream() -> None:
    """Replay texts come from events (canonical json), skipping action=None
    events; the expected obs content rides along for byte-comparison."""
    rec = _rec("t1", 3, executed_positions=(1, 2), n_events=4, contents={1: "page1", 2: "page2"})
    pairs = forks._executed_pairs(rec["events"])
    assert [p[0] for p in pairs] == [SEARCH_TEXT, SEARCH_TEXT]
    assert [p[1] for p in pairs] == ["page1", "page2"]


def test_own_pairs_matches_prefix_stream() -> None:
    """The own-event stream of decisions < d equals the executed prefix of
    decision d — the integrity check fork A relies on."""
    ep = [
        _rec("t1", 1, executed_positions=(1,), own_action=SEARCH_ACT, own_content="page1"),
        _rec("t1", 2, executed_positions=(1,), own_action=SEARCH_ACT, own_content="page2"),
        _rec("t1", 3, executed_positions=(1, 2), n_events=4,
             contents={1: "page1", 2: "page2"}),
    ]
    prefix_pairs = forks._executed_pairs(ep[2]["events"])
    own_stream = forks._own_pairs(ep, upto_exclusive=3)
    assert [p[0] for p in own_stream] == [p[0] for p in prefix_pairs]
    assert [p[0] for p in prefix_pairs] == [SEARCH_TEXT, SEARCH_TEXT]
    assert [p[1] for p in own_stream] == ["page1", "page2"]


def test_classify_own_event_veto_is_candidate() -> None:
    ep = [
        _rec("t1", 1, sampled=[5, 6], own_action=None, own_content="finish blocked: no pending item"),
    ]
    cls = forks._classify_finish_record(ep[0], ep)
    assert cls["kind"] == "candidate"
    assert cls["via"] == "own_event"
    assert "no pending item" in cls["veto"]["block_reason"]


def test_classify_executed_finish_is_not_a_candidate() -> None:
    """A sampled finish that actually executed ends the episode — normal, not
    a veto fork, and NOT a problem (the smoke r1 false positives)."""
    ep = [
        _rec("t1", 1, sampled=[5, 6], own_action={"type": "finish"},
             own_content="finish", own_kind="finish"),
    ]
    cls = forks._classify_finish_record(ep[0], ep)
    assert cls["kind"] == "executed"


def test_classify_inconsistent_own_event_is_flagged() -> None:
    ep = [
        _rec("t1", 1, sampled=[5, 6], own_action=None, own_content="invalid action format"),
    ]
    cls = forks._classify_finish_record(ep[0], ep)
    assert cls["kind"] == "inconsistent"


def test_classify_legacy_falls_back_to_later_prefix() -> None:
    ep = [
        _rec("t1", 1, sampled=[5, 6], include_own=False),
        _rec("t1", 2, executed_positions=(1,), n_events=3,
             contents={2: "finish blocked: pending cart"}),
    ]
    # decision 2's prefix ends with the veto feedback (action None)
    ep[1]["events"][2] = _event("t1", 2, 2, content="finish blocked: pending cart", kind="error")
    cls = forks._classify_finish_record(ep[0], ep)
    assert cls["kind"] == "candidate"
    assert cls["via"] == "later_prefix"
    assert "pending cart" in cls["veto"]["block_reason"]


def test_veto_evidence_ignores_own_prefix() -> None:
    """A veto feedback inside the proposal's OWN prefix is not evidence (the
    legacy later-prefix rule)."""
    ep = [
        _rec("t1", 1, sampled=[5, 6], include_own=False),
        _rec("t1", 2, executed_positions=(1,)),
    ]
    ep[0]["events"][0] = _event("t1", 1, 0, content="finish blocked: x", kind="error")
    assert forks._veto_evidence(ep, 1)["found"] is False


class FakeAdapter:
    def __init__(self, responses=None):
        self.steps: list = []
        self.responses = responses or {}

    def step(self, action):
        from rsi.contracts.observation import Observation

        self.steps.append(action)
        want = self.responses.get(len(self.steps) - 1, "page")
        return type("R", (), {"observation": Observation(content=want, ok=True)})()


def test_replay_verifies_observations_and_steps() -> None:
    ad = FakeAdapter(responses={0: "page1", 1: "page2"})
    out = forks._replay(ad, [(SEARCH_TEXT, "page1"), (CLICK_TEXT, "page2")], [], "t")
    assert out["ok"] is True and out["n_verified"] == 2 and out["n_actions"] == 2
    assert len(ad.steps) == 2


def test_replay_obs_mismatch_fails_closed() -> None:
    ad = FakeAdapter(responses={0: "something else"})
    problems = []
    out = forks._replay(ad, [(SEARCH_TEXT, "page1")], problems, "t")
    assert out["ok"] is False
    assert any("observation mismatch" in p for p in problems)
    assert len(ad.steps) == 1


def test_replay_non_toolcall_fails_closed() -> None:
    ad = FakeAdapter()
    problems = []
    fin = json.dumps({"type": "finish"}, sort_keys=True)
    out = forks._replay(ad, [(fin, "done")], problems, "t")
    assert out["ok"] is False
    assert any("not a ToolCall" in p for p in problems)
    assert ad.steps == []


def test_replay_tail_none_action_is_noop() -> None:
    """An action=None own event (veto/parse-fail/budget-terminal) = nothing
    executed at the tail."""
    own = _event("t1", 9, 3, action=None, content="finish blocked: x", kind="error")
    ad = FakeAdapter()
    out = forks._replay_tail(ad, own, [], "t", 5)
    assert out["ok"] is True and out["tail_action"] is None
    assert ad.steps == []


def test_replay_tail_steps_and_verifies() -> None:
    own = _event("t1", 9, 3, action=CLICK_ACT, content="bought page", kind="tool_call")
    ad = FakeAdapter(responses={0: "bought page"})
    out = forks._replay_tail(ad, own, [], "t", 5)
    assert out["ok"] is True and out["tail_action"] == "tool_call" and out["n_verified"] == 6
    assert len(ad.steps) == 1


def test_replay_tail_mismatch_fails_closed() -> None:
    own = _event("t1", 9, 3, action=CLICK_ACT, content="bought page", kind="tool_call")
    ad = FakeAdapter(responses={0: "other"})
    problems = []
    out = forks._replay_tail(ad, own, problems, "t", 5)
    assert out["ok"] is False
    assert any("tail observation mismatch" in p for p in problems)


def test_round_robin_selection_spreads_tasks() -> None:
    candidates = [
        {"task_id": f"t{i // 4}", "decision_index": i % 4, "n": i}
        for i in range(16)  # 4 tasks x 4 candidates each
    ]
    by_task = {}
    for c in candidates:
        by_task.setdefault(c["task_id"], []).append(c)
    for lst in by_task.values():
        lst.sort(key=lambda c: c["decision_index"])
    selected = []
    task_cycle = sorted(by_task)
    max_forks = 9
    while len(selected) < max_forks and any(by_task[t] for t in task_cycle):
        for t in task_cycle:
            if by_task[t] and len(selected) < max_forks:
                selected.append(by_task[t].pop(0))
    assert len(selected) == 9
    assert {c["task_id"] for c in selected} == {"t0", "t1", "t2", "t3"}


def test_module_imports_standalone() -> None:
    assert forks.PRE_REGISTERED["max_forks"] == 24
    assert forks.PRE_REGISTERED["min_tasks"] == 8
