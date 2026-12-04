"""W2 (residual-side) probe: hint-fired trigger frame + mirrored pair
(doc iteration 23 pre-registration).

The internalization object pivots to the RESIDUAL bank's W2 hints (the
stateful before_model search-loop / error guidance), so the pair flips:
plain = RAW rebuild (no bank), guided = the RECORDED student prompt (the
residual-deployment runtime truth).  The trigger frame = states where the
raw rebuild differs from the recorded ids — a W2 hint was REALLY injected
there.

Guards here:
- the frame filter keys on the RECORDED ids only (never the probe's own
  re-sample), rejects missing records fail-closed;
- the frame census ledger exists and snapshot() copies (no shared-mutable
  leakage), and cmd_probe persists it in-process (source guard — 军规⑩);
- sample_fn mirrors the pair direction: guided samples the recorded ids,
  plain samples the raw render ids; missing recorded ids on the guided side
  fail closed;
- judge_fn is the frozen v3 function object (unchanged semantics);
- selection still intersects the frame with capability_applies and controls
  come from the full capability-false pool (same contract as v3, exercised
  through the same select_probe_prefixes code path).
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
import webshop_probe_sample_fn_w2 as w2
from rsi.rounds.probe import select_probe_prefixes

_RAW_IDS = [101, 102, 103]
_HINTED_IDS = [101, 102, 103, 999, 998]  # raw render + a hint tail (+31-token drift shape)


def _cand(task, recorded, decision=0):
    return {"task_id": task, "decision_index": decision,
            "student_prompt_token_ids": list(recorded) if recorded is not None else None}


@pytest.fixture(autouse=True)
def _reset_census():
    # the census is a module-global ledger; zero it between tests
    for k in list(w2._HINT_FRAME_CENSUS):
        w2._HINT_FRAME_CENSUS[k] = 0
    yield


class _StubRender:
    """Injectable render_fn: the RAW render is fixed ids (deterministic rebuild).

    A candidate is hint-fired iff its RECORDED ids differ from the raw render
    (the runtime appended a hint before encoding) — exactly the real detector.
    """

    def __init__(self):
        self.calls = []

    def __call__(self, candidate):
        self.calls.append((candidate["task_id"], candidate["decision_index"]))
        return "raw prompt", list(_RAW_IDS)


# ---------------------------------------------------------------- frame filter

def test_filter_diff_is_frame_member_and_counted():
    f = w2.make_hint_fired_filter(render_fn=_StubRender())
    c = _cand("t1", _HINTED_IDS)  # recorded = raw + hint tail -> hint fired
    assert f(c) is True
    census = w2.hint_frame_census()
    assert census["hint_fired"] == 1 and census["rendered"] == 1


def test_filter_identity_is_not_frame_member():
    f = w2.make_hint_fired_filter(render_fn=_StubRender())
    c = _cand("t1", _RAW_IDS)  # recorded == raw render -> identity held
    assert f(c) is False
    census = w2.hint_frame_census()
    assert census["identity"] == 1 and census["hint_fired"] == 0


def test_filter_missing_recorded_fails_closed():
    f = w2.make_hint_fired_filter(render_fn=_StubRender())
    assert f(_cand("t1", None)) is False
    census = w2.hint_frame_census()
    assert census["no_recorded_ids"] == 1 and census["rendered"] == 0


def test_filter_keys_on_recorded_never_on_resample():
    # the filter must not mutate the candidate nor depend on any probe-side
    # sampled action field
    f = w2.make_hint_fired_filter(render_fn=_StubRender())
    c = _cand("t1", _HINTED_IDS)
    before = dict(c)
    f(c)
    assert c == before


def test_census_snapshot_is_a_copy():
    f = w2.make_hint_fired_filter(render_fn=_StubRender())
    f(_cand("t1", _HINTED_IDS))
    snap = w2.hint_frame_census()
    snap["hint_fired"] = 999
    assert w2.hint_frame_census()["hint_fired"] == 1


# ------------------------------------------------------------------ sample_fn

class _StubSampling:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _StubPolicy:
    def __init__(self):
        self.sampled_ids = []

    def sample(self, ids, seeded):
        self.sampled_ids.append((list(ids), seeded))
        return type("Out", (), {"text": '{"type": "tool_call", "name": "search", "arguments": {"query": "q"}}'})()


@pytest.fixture()
def stub_lazy(monkeypatch):
    st = {"sampling": _StubSampling(max_new_tokens=512, temperature=1.0, top_p=1.0,
                                    stop=None, seed=0),
          "policy": _StubPolicy()}
    monkeypatch.setattr(w2, "_lazy", lambda: st)
    monkeypatch.setattr(w2, "_render_raw", lambda c: ("raw prompt", list(_RAW_IDS)))
    return st


def test_sample_fn_guided_uses_recorded_ids(stub_lazy):
    w2.sample_fn(_cand("t1", _HINTED_IDS), guided=True)
    assert stub_lazy["policy"].sampled_ids[0][0] == _HINTED_IDS


def test_sample_fn_plain_uses_raw_render(stub_lazy):
    w2.sample_fn(_cand("t1", _HINTED_IDS), guided=False)
    assert stub_lazy["policy"].sampled_ids[0][0] == _RAW_IDS


def test_sample_fn_guided_missing_recorded_fails_closed(stub_lazy):
    with pytest.raises(AssertionError):
        w2.sample_fn(_cand("t1", None), guided=True)


def test_sample_fn_derived_seeds_differ_by_side(stub_lazy):
    c = _cand("t1", _HINTED_IDS)
    w2.sample_fn(c, guided=True)
    w2.sample_fn(c, guided=False)
    seeds = [s[1].seed for s in stub_lazy["policy"].sampled_ids]
    assert seeds[0] != seeds[1]


# ------------------------------------------------------- judge re-export (frozen)

def test_judge_fn_is_the_frozen_v3_object():
    assert w2.judge_fn is wsf.judge_fn


# ------------------------------------------------ selection ∩ discipline (W2 frame)

def _cap_true(_view):
    return True


def _cap_false(_view):
    return False


def test_selection_intersects_frame_with_capability():
    # hint-fired but capability-false states must NOT enter the trigger half
    # (军规⑪): the frame filter fires, but trigger_fn gates it out.
    f = w2.make_hint_fired_filter(render_fn=_StubRender())
    hinted_cap_true = dict(_cand("tA", _HINTED_IDS), view="v")
    hinted_cap_false = dict(_cand("tB", _HINTED_IDS), view="v")
    plain_cap_false = dict(_cand("tC", _RAW_IDS), view="v")
    sel = select_probe_prefixes(
        trigger_fn=_cap_false, candidates=[hinted_cap_true, hinted_cap_false, plain_cap_false],
        n_trigger=2, n_control=2, min_tasks=1, trigger_frame_filter=f,
        trigger_frame_label="hint_fired")
    # with trigger_fn false EVERYWHERE, nothing is a trigger — controls only,
    # capped at n_control=2 by the selection spread
    assert sel["trigger"] == [] and len(sel["control"]) == 2


def test_selection_keeps_hint_fired_capable_states_in_trigger_half():
    f = w2.make_hint_fired_filter(render_fn=_StubRender())
    hinted = dict(_cand("tA", _HINTED_IDS), view="trigger")
    identity = dict(_cand("tB", _RAW_IDS), view="control")
    sel = select_probe_prefixes(
        trigger_fn=lambda v: v == "trigger", candidates=[hinted, identity],
        n_trigger=2, n_control=2, min_tasks=1, trigger_frame_filter=f,
        trigger_frame_label="hint_fired")
    assert [c["task_id"] for c in sel["trigger"]] == ["tA"]
    assert [c["task_id"] for c in sel["control"]] == ["tB"]
    # denominator: the hint-fired state is 1 of the 1 trigger-pool state
    # (the control-side candidate never enters the trigger pool)
    assert "hint_fired frame: 1 of 1 trigger-pool states" in sel["denominator_note"]


# ------------------------------------------------- in-process persistence (军规⑩)

def test_cmd_probe_persists_hint_frame_census_in_process():
    src = (RSI / "scripts" / "run_round_pipeline.py").read_text(encoding="utf-8")
    assert 'report["hint_frame_census"] = _fmod.hint_frame_census()' in src
    # and it must be read from the frame module resolved in THIS process
    # (sys.modules.get), never from a fresh import
    assert "sys.modules.get(frame_filter_module_name)" in src


def test_frame_filter_module_name_wired_for_both_frame_branches():
    src = (RSI / "scripts" / "run_round_pipeline.py").read_text(encoding="utf-8")
    assert 'frame_filter_module_name = "webshop_probe_sample_fn"' in src
    assert 'frame_filter_module_name = "webshop_probe_sample_fn_w2"' in src
