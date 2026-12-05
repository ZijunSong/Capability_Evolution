"""WebShop B0 P1 fork-instrument logic tests (plan v2 §4.1).

Covers the parts of scripts/webshop_b0_forks.py that are testable without a
GPU/webshop env: episode grouping, veto-evidence detection on recorded
prefixes, and the round-robin selection spread.  The replay/scoring legs are
integration-tested by the smoke run on the queue.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

RSI_ROOT = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location(
    "webshop_b0_forks", RSI_ROOT / "scripts/webshop_b0_forks.py"
)
forks = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("webshop_b0_forks", forks)
_spec.loader.exec_module(forks)


def _rec(task, di, *, executed=None, sampled=None, n_events=2,
         executed_positions=(1,), veto_event=False):
    """A minimal decision record shaped like the collector's output.

    ``executed_positions``: prefix event indices that carry an executed
    tool-call action; ``veto_event``: the LAST prefix event is the
    "finish blocked:" feedback (action None).
    """
    events = []
    for i in range(n_events):
        if veto_event and i == n_events - 1:
            action, content, kind = None, "finish blocked: some reason", "error"
        elif i in executed_positions:
            action = {"type": "tool_call", "name": "search", "arguments": {"query": "q"}}
            content, kind = "page", "tool_call"
        else:
            action, content, kind = None, "start", "reset" if i == 0 else "info"
        events.append({
            "event_id": f"ev-{task}-{di}-{i}", "order": i + 1, "component_id": "h0",
            "event_kind": kind,
            "pre_state_digest": "p", "post_state_digest": "q",
            "action": action,
            "observation": {"content": content, "ok": True, "error_kind": None, "structured": {}},
            "visibility": "student", "effect_type": "state_change",
            "information_provenance": [], "cost": {}, "data": {},
        })
    return {
        "task_id": task, "domain": "webshop", "group_id": task,
        "episode_id": f"ep-{task}", "decision_index": di,
        "public_event_end": len(events),
        "events": events,
        "view": {"task_id": task, "events": events},
        "student_prompt_token_ids": [1],
        "sampled_action_token_ids": sampled or [],
        "executed_action_text": executed,
        "extra": {}, "bank_digest": "0" * 64, "manifest_digest": "m" * 64,
        "collect_seed": 42,
    }


def test_group_episodes_sorts_by_decision_index() -> None:
    recs = [
        _rec("t1", 2, executed='{"type": "tool_call", "name": "search", "arguments": {"query": "q"}}'),
        _rec("t1", 1, executed='{"type": "tool_call", "name": "search", "arguments": {"query": "q"}}'),
        _rec("t2", 1, executed='{"type": "tool_call", "name": "search", "arguments": {"query": "q"}}'),
    ]
    eps = forks._group_episodes(recs)
    assert set(eps) == {("t1", 42, "ep-t1"), ("t2", 42, "ep-t2")}
    assert [int(r["decision_index"]) for r in eps[("t1", 42, "ep-t1")]] == [1, 2]


def test_veto_evidence_found_in_later_prefix() -> None:
    ep = [
        _rec("t1", 1, sampled=[5, 6]),                      # the finish proposal
        _rec("t1", 2, executed='{"type": "tool_call", "name": "search", "arguments": {"query": "q"}}',
             n_events=3, veto_event=True),                  # later prefix carries the veto feedback
    ]
    ev = forks._veto_evidence(ep, 1)
    assert ev["found"] is True
    assert ev["in_decision_index"] == 2
    assert "some reason" in (ev["block_reason"] or "")


def test_veto_evidence_absent_for_last_decision() -> None:
    ep = [_rec("t1", 1, sampled=[5, 6], n_events=2, executed_positions=())]
    assert forks._veto_evidence(ep, 1)["found"] is False
    # a proposal whose veto feedback sits only in ITS OWN prefix does not count
    ep2 = [
        _rec("t1", 1, sampled=[5, 6], n_events=2, executed_positions=(), veto_event=True),
        _rec("t1", 2, executed='{"type": "tool_call", "name": "search", "arguments": {"query": "q"}}'),
    ]
    # (the proposal record's own event stream is deliberately ignored —
    # evidence must come from LATER prefixes)
    assert forks._veto_evidence(ep2, 1)["found"] is False


def test_executed_events_alignment_ignores_veto_events() -> None:
    ep = [
        _rec("t1", 1, executed='{"type": "tool_call", "name": "search", "arguments": {"query": "q"}}'),
        _rec("t1", 2, sampled=[5, 6]),                       # vetoed finish (no executed)
        _rec("t1", 3, executed='{"type": "tool_call", "name": "click", "arguments": {"text": "buy now"}}',
             n_events=5, executed_positions=(1, 3), veto_event=True),
    ]
    # decision 3's prefix = reset, executed, veto-free gap, executed, veto —
    # the executed alignment must yield exactly 2 events, skipping the veto.
    ref = ep[2]["events"]
    assert len(forks._executed_events(ref)) == 2


def test_round_robin_selection_spreads_tasks(tmp_path: Path) -> None:
    """The selection loop (mirrored here) must spread forks across tasks."""
    candidates = [
        {"task_id": f"t{i // 4}", "decision_index": i % 4, "n": i}
        for i in range(16)  # 4 tasks x 4 candidates each, task = i//4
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
    tasks_covered = {c["task_id"] for c in selected}
    assert len(selected) == 9
    assert tasks_covered == {"t0", "t1", "t2", "t3"}  # all four tasks reached


def test_replay_count_mismatch_fails_closed() -> None:
    """A replay script longer than the recorded executed-event prefix must
    abort under the strict mode (tail_unverified_ok=False), never pad."""

    class FakeAdapter:  # stepped only for the VERIFIED prefix positions
        def __init__(self):
            self.steps = 0

        def step(self, action):
            self.steps += 1
            from rsi.contracts.observation import Observation

            class R:
                observation = Observation(content="page", ok=True)

            return R()

    problems = []
    events = [_rec("t1", 1, executed='{"type": "tool_call", "name": "search", "arguments": {"query": "q"}}')]
    ref = events[0]["events"]  # 1 executed event
    texts = ['{"type": "tool_call", "name": "search", "arguments": {"query": "q"}}'] * 3
    adapter = FakeAdapter()
    out = forks._replay(adapter, ref, texts, problems, "test", tail_unverified_ok=False)
    # 3 replay texts vs 1 recorded executed event → the strict mode must abort
    # (either as a count mismatch or as unverified-tail-beyond-prefix); only
    # the verified position was stepped, the unverified tail never ran.
    assert out["ok"] is False
    assert any("count mismatch" in p or "beyond the recorded prefix" in p for p in problems)
    assert adapter.steps == 1


def test_module_imports_standalone() -> None:
    assert forks.PRE_REGISTERED["max_forks"] == 24
    assert forks.PRE_REGISTERED["min_tasks"] == 8
