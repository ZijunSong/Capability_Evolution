"""Bank shadow replay on frozen prefixes (plan §8).

Replays each bank against the SAME frozen pre-decision prefixes with the
frozen proposals — NO environment, NO model:

- ``before_model`` receives only the prefix view;
- ``after_proposal`` and ``before_finish`` receive the SAME frozen proposal;
- branches that would need a real judge result record "would-request" plus a
  cached verdict when one exists, unknown otherwise.

Recorded FEATURES (comparable denominators, per (bank, prefix)):

- guidance_injection        (before_model appended instructions)
- observation_rewrite        (history_filter / view changes)
- premature_finish_block     (before_finish block=True)
- aux_verifier_request       (api.call_model would-call)
- repeated_failed_block      (a repeat-interception duty fires)
- trigger                    (the capability trigger predicate on the prefix)

The output is the §8 heatmap matrix: rows = bank versions in evolution order
(min → E_1 → H_1 → E_2 → H_2), columns = the same named features, values =
mean rates; per-version deltas vs the parent highlight the biggest movers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

from rsi.contracts.errors import ProtocolViolation
from rsi.harness.component import (
    EpisodeContext,
    Finish,
    FinishEffect,
    ProposalEffect,
    PublicView,
    StatePatch,
    ViewPatch,
)
from rsi.harness.composition import HarnessComposition
from rsi.harness.loader import LoadedBank, load_bank_ref

FEATURES = (
    "guidance_injection",
    "observation_rewrite",
    "premature_finish_block",
    "aux_verifier_request",
    "repeated_failed_block",
    "trigger",
)


class _RecordingAPI:
    """RuntimeAPI stub for shadow replay: records aux-model would-calls."""

    def __init__(self) -> None:
        self.aux_calls = 0
        self.logs: list[dict[str, Any]] = []

    def call_tool(self, call: Any) -> Any:  # never called in shadow mode
        raise ProtocolViolation("shadow replay must not execute real tool calls")

    def call_model(self, prompt: str, *, max_new_tokens: int = 256) -> str:
        self.aux_calls += 1
        self.logs.append({"kind": "aux_request", "prompt_head": str(prompt)[:120]})
        return "no"  # cached-unknown: the conservative branch

    def get_state(self) -> Mapping[str, Any]:
        return {}

    def set_state(self, patch: Mapping[str, Any]) -> None:
        return None

    def budget(self) -> Mapping[str, int]:
        return {"extra_llm_calls_left": 0}

    def log(self, kind: str, **kw: Any) -> None:
        self.logs.append({"kind": kind, **kw})


def replay_bank_on_prefix(
    *,
    bank: LoadedBank,
    view: PublicView,
    frozen_proposal: Any,
    frozen_finish: Finish | None = None,
    task: Any = None,
) -> dict[str, Any]:
    """Replay ONE bank on ONE frozen prefix; returns the feature vector."""
    api = _RecordingAPI()
    comp = HarnessComposition(bank, api)
    ctx = EpisodeContext(
        episode_id="shadow",
        task=task if task is not None else getattr(view, "task", None),
        tool_catalog=tuple(getattr(view, "tool_catalog", ()) or ()),
        config={"max_extra_llm_calls": 0},  # shadow mode: record-only, zero budget
    )
    comp.initialize_all(ctx)

    patched_view = comp.apply_before_model(view)
    # apply_before_model folds instruction patches into extra["appended_instructions"]
    guidance = str((getattr(patched_view, "extra", None) or {}).get("appended_instructions", "") or "")
    proposal_effect: ProposalEffect = comp.apply_after_proposal(frozen_proposal, patched_view)
    finish_effect = FinishEffect(block=False)
    if frozen_finish is not None:
        finish_effect = comp.apply_before_finish(frozen_finish, patched_view)

    comp_ids = set(comp.active_component_ids())
    # "trigger" = the CAPABILITY trigger when the bank exposes one (the §8
    # capability trigger-rate heatmap); banks without a capability module
    # fall back to "any component hook fired" (still a comparable denominator).
    trigger = False
    try:
        from rsi.opd.decision_scoring import capability_applies_for

        trigger = bool(capability_applies_for(bank, view))
    except ProtocolViolation:
        trigger = bool(
            comp.state.trigger_counts
            and sum(int(v) for v in comp.state.trigger_counts.values()) > 0
        )
    features = {
        "guidance_injection": int(bool(guidance.strip())),
        "observation_rewrite": int(
            bool(getattr(patched_view, "history_filter", None))
            or bool(getattr(patched_view, "extra", None))
        ),
        "premature_finish_block": int(bool(finish_effect.block)),
        "aux_verifier_request": int(api.aux_calls > 0),
        "repeated_failed_block": int(bool(proposal_effect.veto)),
        "trigger": int(trigger),
    }
    return {
        "features": features,
        "guidance_head": guidance[:200],
        "veto_reason": proposal_effect.veto_reason or "",
        "finish_block_reason": finish_effect.block_reason or "",
        "aux_calls": api.aux_calls,
        "component_errors": dict(comp.state.errors),
        "active_components": sorted(comp_ids),
    }


def shadow_replay(
    *,
    bank_versions: Mapping[str, str],  # version name -> bank ref
    prefixes: list[Mapping[str, Any]],
    finish_of: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Replay EVERY bank version over the SAME prefix set.

    Each prefix mapping must carry ``task_id`` and ``view`` (a PublicView) and
    optionally ``proposal``/``finish``.  Returns per-(version, task) feature
    rows plus the version-level mean matrix and the deltas vs the FIRST
    version (the parent).
    """
    rows: list[dict[str, Any]] = []
    matrix: dict[str, dict[str, float]] = {}
    versions = list(bank_versions)
    loaded = {name: load_bank_ref(ref) for name, ref in bank_versions.items()}
    for name in versions:
        bank = loaded[name]
        per_prefix = []
        for p in prefixes:
            rec = replay_bank_on_prefix(
                bank=bank,
                view=p["view"],
                frozen_proposal=p.get("proposal"),
                frozen_finish=p.get("finish") if finish_of is None else finish_of(p),
                task=p.get("task"),
            )
            rec.update({"version": name, "task_id": p.get("task_id")})
            rows.append(rec)
            per_prefix.append(rec["features"])
        matrix[name] = {
            f: (sum(r[f] for r in per_prefix) / max(1, len(per_prefix))) for f in FEATURES
        }
    base = matrix[versions[0]] if versions else {}
    deltas = {
        name: {f: round(matrix[name][f] - base.get(f, 0.0), 6) for f in FEATURES}
        for name in versions[1:]
    }
    top_movers = {
        name: sorted(deltas[name].items(), key=lambda kv: -abs(kv[1]))[:3]
        for name in deltas
    }
    return {"rows": rows, "matrix": matrix, "deltas": deltas, "top_movers": top_movers}


def write_heatmap_matrix(result: Mapping[str, Any], out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
