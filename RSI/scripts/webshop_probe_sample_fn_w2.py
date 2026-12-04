#!/usr/bin/env python3
"""W2 (residual-side) probe sample/frame functions — doc iteration 23
pre-registration.  Mirror of the v3 instrument with the pair direction
FLIPPED: the internalization object is the RESIDUAL bank's W2 hints (the
stateful before_model search-loop / error guidance), so the training pair is
plain = raw (no bank) vs guided = raw + residual.  The probe therefore samples

- plain  = the RAW rebuild (dump -> PublicView -> context policy, NO bank)
- guided = the RECORDED student_prompt_token_ids (the residual-deployment
           runtime truth — the W2 hints are already inside it)

The trigger frame is the set of states where a W2 hint was REALLY injected at
that decision: the raw rebuild's token ids differ from the recorded ids.
Equivalence argument (pre-registered, iteration 23 §2): all five residual
components' before_model patches are no-ops on fresh state (LoopDetector needs
consecutive_searches>=3, ContextTracker needs has_seen_error latched,
StatefulCompletionVerifier needs search_count>=3, the other two are constant
no-ops), so a fresh-state residual rebuild renders EXACTLY the raw view — the
v3 formal drift computation (residual-fresh rebuild vs recorded ids) is the
same computation as this frame detector; v3 measured 4/48 ≈ 8.3% -> the frame
is expected at ~900+ of the 11362 trigger-pool states (actual census is
persisted into the probe report by cmd_probe, in-process, per 军规⑩).

Contracts kept verbatim from v3:
- judge_fn IS webshop_probe_sample_fn.judge_fn (unchanged function object);
- the four-tuple rule bad_to_good >= good_to_bad + 2 lives in run_probe
  (untouched); min-tasks=8 / n_trigger=32 / n_control=16 unchanged;
- derived-seed sampling: temperature 1.0 / top_p 1.0 / 512 tokens, same
  _derived_seed token scheme (per-side seeds).

All state is lazy-built once per process; shared internals are imported from
the frozen v3 module (webshop_probe_sample_fn) rather than duplicated.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS = str(Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from webshop_probe_sample_fn import (  # noqa: E402  (v3 instrument, frozen)
    _derived_seed,
    _event_from_json,
    _is_trigger,
    _lazy,
    _webshop_tool_catalog,
    judge_fn,
)

# Frame census ledger (军规⑩: in-process ledgers must be persisted into the
# on-disk report by the SAME process — cmd_probe reads hint_frame_census()
# right after run_probe and writes it into probe_report.json).
_HINT_FRAME_CENSUS: dict = {
    "rendered": 0,        # candidates with recorded ids, raw-rendered
    "hint_fired": 0,      # raw rebuild != recorded ids (frame members)
    "identity": 0,        # raw rebuild == recorded ids (no hint injected)
    "no_recorded_ids": 0, # candidates without recorded ids (fail-closed out)
}


def hint_frame_census() -> dict:
    """Return (a copy of) the W2 frame census collected so far."""
    return dict(_HINT_FRAME_CENSUS)


def _render_raw(candidate: dict):
    """Render the raw pre-decision view (NO bank) -> (prompt, token ids).

    This is the W2 training pair's plain side: the un-harnessed decision
    prompt.  Same rebuild path as the v3 guided side minus the bank
    application (public events, tool catalog, remaining budget — all from the
    frozen dump; the context policy render is deterministic).
    """
    st = _lazy()
    from rsi.harness.component import PublicView

    tid = str(candidate["task_id"])
    if tid not in st["tasks"]:
        st["tasks"][tid] = st["provider"].materialize_task_id(tid)
    task = st["tasks"][tid]
    events = tuple(_event_from_json(e) for e in candidate["events"])
    remaining = int(candidate.get("remaining_actions_at_decision", -1))
    view = PublicView(
        task=task,
        tool_catalog=_webshop_tool_catalog(),
        history=events,
        remaining_action_budget=remaining if remaining >= 0 else 0,
    )
    prompt = st["context_policy"].render(view)
    return prompt, list(st["policy"].encode(prompt))


def make_hint_fired_filter(render_fn=None):
    """W2 trigger-frame filter (doc iteration 23 pre-registration).

    Frame member = candidate whose RECORDED student prompt token ids differ
    from the RAW rebuild — i.e. one of the three stateful residual before_model
    hints (loop / error-latched / multi-search) was REALLY injected at this
    decision.  Selection keys on recorded truth, never on the probe's own
    re-sample (frame integrity rule 1, iteration 23 §5).

    ``render_fn`` is injectable for unit tests (defaults to the real
    ``_render_raw``).  The intersection with capability_applies happens in
    select_probe_prefixes (frame integrity rule 6 / 军规⑪: error hints may
    already be latched on failed-click[buy now] decision states, but finish is
    not "bad" there — those states stay controls).
    """
    _render = render_fn if render_fn is not None else _render_raw

    def _filter(candidate: dict) -> bool:
        recorded = list(candidate.get("student_prompt_token_ids") or [])
        if not recorded:
            _HINT_FRAME_CENSUS["no_recorded_ids"] += 1
            return False
        _HINT_FRAME_CENSUS["rendered"] += 1
        _prompt, ids = _render(candidate)
        if ids != recorded:
            _HINT_FRAME_CENSUS["hint_fired"] += 1
            return True
        _HINT_FRAME_CENSUS["identity"] += 1
        return False

    return _filter


def sample_fn(candidate: dict, guided: bool) -> str:
    """First raw proposal on the frozen prefix — W2 pair direction.

    guided=False (plain): sample from the RAW rebuild ids (no bank).
    guided=True  (guided): sample from the RECORDED student prompt ids (the
    residual-deployment runtime truth; assert fail-closed when absent).
    Fixed decode + derived seed, identical mechanics to the v3 sample_fn.
    """
    st = _lazy()
    if guided:
        ids = list(candidate.get("student_prompt_token_ids") or [])
        assert ids, (
            f"{candidate['task_id']}#{candidate['decision_index']}: "
            "no recorded student prompt ids (guided side must sample the "
            "runtime truth, never a fabricated prefix)"
        )
    else:
        _prompt, ids = _render_raw(candidate)
    s = st["sampling"]
    seeded = s.__class__(
        max_new_tokens=s.max_new_tokens,
        temperature=s.temperature,
        top_p=s.top_p,
        stop=s.stop,
        seed=_derived_seed(candidate, guided),
    )
    return st["policy"].sample(ids, seeded).text


def main() -> int:  # pragma: no cover - self-test
    import json

    cand = {"task_id": "t", "decision_index": 0, "events": []}
    print(json.dumps({"trigger_empty": _is_trigger(cand),
                      "census_zeroed": hint_frame_census()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
