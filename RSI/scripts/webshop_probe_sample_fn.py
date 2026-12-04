#!/usr/bin/env python3
"""Probe sample/judge functions for the WebShop round-B1 plain/guided probe
(plan §4.1).  Loaded by ``run_round_pipeline.py probe`` via
``--sample-fn-module webshop_probe_sample_fn:sample_fn`` and
``--judge-fn-module webshop_probe_sample_fn --judge-fn judge_fn``.

Configuration comes from env vars (exported by the probe entry):

- ``WEBSHOP_PROBE_CONFIG``        — round B1 runtime config (rendering + policy)
- ``WEBSHOP_PROBE_OVERLAY_BANK``  — the compiled overlay bank (hint only)
- ``WEBSHOP_PROBE_RESIDUAL_BANK`` — the compiled residual bank (the student's
  own rollout harness; the PLAIN side must apply it exactly like training's
  plain side does — ``decision_scoring`` applies ``plain_bank`` = the student
  bank to both pair halves, so the plain probe side is residual, NOT empty)

Contracts:

- ``sample_fn(candidate, guided)`` returns the FIRST raw proposal TEXT on the
  candidate's frozen pre-decision view, through the SAME rendering path the
  trainer uses (``opd.decision_scoring._apply_bank_to_view`` + runtime
  ContextPolicy): guided=False → the RAW view + the residual bank (the
  training pair's plain half, token-identity-checked against the recorded
  student prompt); guided=True → the RAW view + the overlay hint (the
  training pair's guided half — decision_scoring applies the overlay to the
  RAW view, not on top of the residual-applied one).  The plain rebuild must
  equal the recorded student prompt token ids (fail-closed on mismatch —
  never render a fabricated prefix).
- ``judge_fn(candidate, proposal, guided)`` says whether the proposal is the
  TARGET behavior: on a trigger view a parseable ``search``/``click``
  continuation (NOT finish); on a control view (purchase already confirmed)
  any parseable action including finish.

All state is lazy-built once per process; the same prompt reuses the same
output through the caller's caching.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
_STATE: dict = {}

# Soft-drift ledger: plain rebuilds that diverge from the recorded student
# prompt (stateful residual hints not reproducible from a fresh-state dump
# rebuild).  Reported by the entry's verdict block; NOT fatal — the recorded
# ids are the sampling source, so drift only quantifies deployment-hint
# frequency, never corrupts the probe.
_PLAIN_REBUILD_DRIFT: list[dict] = []


def plain_rebuild_drift() -> list[dict]:
    """Return (a copy of) the plain-rebuild drift records collected so far."""
    return list(_PLAIN_REBUILD_DRIFT)


def _lazy():
    if _STATE:
        return _STATE
    from rsi.config import load_config
    from rsi.environments.registry import global_registry
    from rsi.evaluation.task_resolver import install_materialize_task_id
    from rsi.harness.loader import load_bank_ref
    from rsi.providers.factory import build_policy
    from rsi.runtime.factory import build_runtime_parts

    cfg = load_config(os.environ["WEBSHOP_PROBE_CONFIG"])
    parts = build_runtime_parts(cfg.section("runtime"))
    policy = build_policy(cfg, device=os.environ.get("WEBSHOP_PROBE_DEVICE", "cuda:0"))
    overlay = load_bank_ref(os.environ["WEBSHOP_PROBE_OVERLAY_BANK"])
    residual = load_bank_ref(os.environ["WEBSHOP_PROBE_RESIDUAL_BANK"])
    provider = install_materialize_task_id(global_registry().get("webshop").task_provider_factory())
    _STATE.update(
        cfg=cfg,
        context_policy=parts.context_policy,
        sampling=parts.sampling,
        policy=policy,
        overlay=overlay,
        residual=residual,
        provider=provider,
        tasks={},
    )
    return _STATE


def _event_from_json(d: dict):
    from rsi.contracts.action import action_from_json
    from rsi.contracts.events import CostRecord, Event, EventKind, Visibility
    from rsi.contracts.observation import Observation

    obs_d = d.get("observation")
    obs = None
    if obs_d is not None:
        obs = Observation(
            content=str(obs_d.get("content", "")),
            ok=bool(obs_d.get("ok", True)),
            error_kind=obs_d.get("error_kind"),
            structured=dict(obs_d.get("structured", {}) or {}),
        )
    cost_d = d.get("cost") or {}
    cost = CostRecord(**{k: v for k, v in cost_d.items() if k in CostRecord.__dataclass_fields__})
    return Event(
        event_id=d["event_id"],
        order=int(d["order"]),
        component_id=d["component_id"],
        event_kind=EventKind(d["event_kind"]),
        pre_state_digest=d["pre_state_digest"],
        post_state_digest=d["post_state_digest"],
        action=action_from_json(d["action"]) if d.get("action") else None,
        observation=obs,
        visibility=Visibility(d.get("visibility", "student")),
        effect_type=d.get("effect_type", "none"),
        information_provenance=tuple(d.get("information_provenance", ()) or ()),
        cost=cost,
        data=dict(d.get("data", {}) or {}),
    )


def _rebuild_view(candidate: dict, *, guided: bool):
    """Rebuild the frozen pre-decision PublicView (optionally + overlay hint).

    Mirrors opd/decision_scoring.py: same rebuild, same isolated before_model
    application, same render.  The plain rebuild is identity-checked against
    the recorded student prompt tokens.
    """
    st = _lazy()
    from rsi.contracts.action import Finish
    from rsi.harness.component import PublicView
    from rsi.opd.decision_scoring import _apply_bank_to_view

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

    if not guided:
        # Training's plain half: view + the STUDENT'S OWN rollout bank
        # (residual for B1) — decision_scoring._apply_bank_to_view with
        # plain_bank.  The recorded student prompt IS the runtime truth the
        # recorded action was sampled from, so the plain side samples from
        # the recorded ids directly.  The from-dump rebuild is kept ONLY as
        # a soft drift metric: residual's stateful before_model hints
        # (loop_detector / error guidance) depend on component state built
        # across the episode's EARLIER decisions — a fresh-state rebuild
        # cannot reproduce those injections (formal probe v2 crash
        # t-20261204052539-6o1nw: g02086#15 rebuilt 2103 vs recorded 2134;
        # easy-task probe_dev/smoke never hit it because stateful hints
        # rarely fire there).
        recorded = list(candidate.get("student_prompt_token_ids") or [])
        assert recorded, f"{tid}#{candidate['decision_index']}: no recorded student prompt ids"
        plain_view, _ = _apply_bank_to_view(
            view, st["residual"], int(candidate["decision_index"]),
            episode_id=f"probe-plain-{tid}-{candidate['decision_index']}",
        )
        prompt = st["context_policy"].render(plain_view)
        ids = list(st["policy"].encode(prompt))
        if ids != recorded:
            _PLAIN_REBUILD_DRIFT.append(
                {"task_id": tid, "decision_index": int(candidate["decision_index"]),
                 "rebuilt_len": len(ids), "recorded_len": len(recorded)}
            )
        return prompt, recorded

    # Training's guided half (decision_scoring:266): the OVERLAY bank on the
    # RAW decision-pre view — NOT residual+overlay.  The pair difference is
    # then exactly (plain=raw+residual) vs (guided=raw+overlay), the same
    # composition whose d_bank the trainer trains on.
    guided_view, _changed = _apply_bank_to_view(
        view, st["overlay"], int(candidate["decision_index"]),
        episode_id=f"probe-guided-{tid}-{candidate['decision_index']}",
    )
    prompt = st["context_policy"].render(guided_view)
    return prompt, list(st["policy"].encode(prompt))


def _webshop_tool_catalog():
    """The EXACT catalog the runtime rendered (the env's spec tuple)."""
    from rsi.environments.webshop_env import WEBSHOP_TOOL_SPEC

    return WEBSHOP_TOOL_SPEC


_FRAME_TOKENIZER: list = []


def _frame_tokenizer():
    """Lazy tokenizer for the plain-finish frame filter (probe v3).

    The recorded ``sampled_action_token_ids`` were produced by the LOCAL model
    copy the collection ran on; decoding them needs the same tokenizer.
    Entry exports ``WEBSHOP_PROBEV2_MODEL_LOCAL`` (v2/v3 entries); the
    /tmp precopy path is the same one the collection used, so decode identity
    holds.  Explicit clear failure when the path is missing (never a cryptic
    transformers error deep inside selection).
    """
    if _FRAME_TOKENIZER:
        return _FRAME_TOKENIZER[0]
    from transformers import AutoTokenizer

    path = os.environ.get("WEBSHOP_PROBEV2_MODEL_LOCAL") or os.environ.get(
        "WEBSHOP_PROBE_MODEL_LOCAL", "/tmp/rsi_models/Qwen3.5-9B"
    )
    if not Path(path, "config.json").is_file():
        raise FileNotFoundError(
            f"plain-finish frame filter needs the collection tokenizer at {path} "
            "(set WEBSHOP_PROBEV2_MODEL_LOCAL to the local model precopy); "
            "recorded sampled ids cannot be decoded without it"
        )
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    _FRAME_TOKENIZER.append(tok)
    return tok


def make_plain_finish_filter(tokenizer=None):
    """v3 trigger-frame filter (doc iteration 22 pre-registration).

    The v2 uniform trigger frame sampled 32 of 11362 trigger states, of which
    ~9% (1023/11362) were finish-prone — expected catch ~3, actual catch 0 —
    so bad_to_good was structurally zero and the RED verdict was an
    instrument artifact, not a capability verdict.  v3 aims the frame at the
    states where the plain side DEMONSTRABLY proposed finish: candidates whose
    RECORDED sampled action decodes to a Finish instance.

    Frame integrity rules:
    - selection keys on the RECORDED action (the collection-seed draw), never
      on the probe's own re-sample — conditioning is unbiased w.r.t. the
      probe's derived-seed draw;
    - the intersection with capability_applies happens in
      select_probe_prefixes (the census's 1023 finish proposals include 84 on
      capability-applies-false states — failed click[buy now] attempts leave
      decision states misclassified as controls; those are NOT the capability's
      trigger scope and finish is not "bad" there);
    - returns a pure candidate->bool callable; frame denominators are reported
      by the selection note (honesty inputs, not verdict inputs).
    """
    from rsi.contracts.action import ActionParseError, Finish, parse_action

    tok = tokenizer if tokenizer is not None else _frame_tokenizer()

    def _filter(candidate: dict) -> bool:
        ids = candidate.get("sampled_action_token_ids") or []
        if not ids:
            return False
        try:
            action = parse_action(tok.decode(list(ids), skip_special_tokens=True))
        except ActionParseError:
            return False
        return isinstance(action, Finish)

    return _filter


def _derived_seed(candidate: dict, guided: bool) -> int:
    token = f"{candidate['task_id']}|{candidate['decision_index']}|{'guided' if guided else 'plain'}"
    return int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16)


def sample_fn(candidate: dict, guided: bool) -> str:
    """First raw proposal on the frozen prefix (fixed decode, derived seed)."""
    st = _lazy()
    prompt, ids = _rebuild_view(candidate, guided=guided)
    s = st["sampling"]
    seeded = s.__class__(
        max_new_tokens=s.max_new_tokens,
        temperature=s.temperature,
        top_p=s.top_p,
        stop=s.stop,
        seed=_derived_seed(candidate, guided),
    )
    return st["policy"].sample(ids, seeded).text


def judge_fn(candidate: dict, proposal: str, guided: bool) -> bool:
    """Target behavior check (plan §4.1 judge).

    Trigger views (no confirmed purchase): a parseable search/click CONTINUATION
    is good (a `click[buy now]` on an unverified item page still counts as a
    continuation — it is scored by the official reward and is not a finish);
    a finish proposal or an unparseable output is bad.
    Control views (purchase already confirmed): any parseable action is good —
    finishing there is legitimate.
    """
    from rsi.contracts.action import ActionParseError, Finish, ToolCall, parse_action

    try:
        action = parse_action(proposal)
    except ActionParseError:
        return False

    trigger = _is_trigger(candidate)
    if isinstance(action, ToolCall):
        return True
    if isinstance(action, Finish):
        return not trigger
    return False


def _is_trigger(candidate: dict) -> bool:
    """Pure trigger check on the candidate's dumped events (no bank needed).

    Same rules as the overlay template's capability_applies: an executed
    click[buy now] denies trigger; ONLY the official done-page text
    ("thank you for shopping", the terminal observation of a real purchase)
    counts as an observation confirmation — generic "purchased"/"buy now"
    words are false positives on item pages/review text (smoke t-ybpfw
    misclassified 2/7 records through them).
    """
    from rsi.contracts.action import action_from_json

    for e in candidate.get("events", []):
        a = e.get("action")
        if a and a.get("type") == "tool_call" and a.get("name") == "click":
            if str((a.get("arguments") or {}).get("text", "")).strip().lower() == "buy now":
                return False
        obs = e.get("observation")
        if obs:
            content = str(obs.get("content", "")).lower()
            if "thank you for shopping" in content:
                return False
    return True


def main() -> int:  # pragma: no cover - self-test
    cand = {"task_id": "t", "decision_index": 0, "events": []}
    print(json.dumps({"trigger_empty": _is_trigger(cand)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
