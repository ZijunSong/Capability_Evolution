#!/usr/bin/env python3
"""Round-B2 §8 shadow replay over frozen ALFWorld prefixes — CLI.

Input prefixes: the frozen sample JSONL produced by select_round2_prefix_
sample.py (records carry ``view`` = {task, tool_catalog, history, remaining_
action_budget} with ``history`` as Event.to_json dicts, plus ``proposal`` /
``finish`` in constructor form).  This loader rebuilds the REAL contract
objects — PublicTask, ToolSpec, Event (with Observation) — so bank components
see exactly the attribute surface they see in a live episode (e.g.
``ev.observation.content``).  Rebuilt Observations lose provenance/cost
(to_public_dict drops them); nothing in the §8 feature path reads those.

Null-proposal rows (veto/parse-fail decisions) are PRE-SPLIT and scored by a
before_model-only path (proposal-effect features 0, reason
``no_parseable_proposal``): components must never receive a None action —
they dereference proposal fields directly.  Their before_model features
(guidance_injection / observation_rewrite / trigger) are still scored, so no
decision silently drops out of the pool.

Banks are passed in EVOLUTION ORDER: version=name:bank_ref (repeatable),
e.g.  min=banks/empty  e1_full=banks/round_20261202/round_b1_full
      h1_res=banks/round_20261202/round_b1_residual  e2=runs/.../champion_bank
Writes the §8 matrix JSON (rows + version-level matrix + deltas + top_movers),
each row enriched with the prefix's stratum/decision_index for the UMAP step.
The version-level matrix is recomputed from the final merged rows so the
heatmap/UMAP and the JSON always carry the same numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))


def _rebuild_view(rec: dict):
    from rsi.contracts.task import PublicTask
    from rsi.contracts.observation import ToolSpec
    from rsi.harness.component import PublicView
    sys.path.insert(0, str(RSI_ROOT / "scripts"))
    from collect_round2_prefixes_alfworld import _event_from_json

    task_payload = rec["view"]["task"]
    task = PublicTask(
        task_id=task_payload["task_id"],
        domain=task_payload.get("domain", "alfworld"),
        instruction=task_payload.get("instruction", ""),
        group_id=task_payload.get("group_id", ""),
        metadata=dict(task_payload.get("metadata") or {}),
    )
    catalog = tuple(ToolSpec(**t) for t in rec["view"].get("tool_catalog") or ())
    history = tuple(_event_from_json(d) for d in rec["view"].get("history") or [])
    view = PublicView(
        task=task,
        tool_catalog=catalog,
        history=history,
        remaining_action_budget=int(rec.get("remaining_action_budget", len(history))),
    )
    return view, task


def _rebuild_proposal(rec: dict):
    from rsi.contracts.action import Finish, ToolCall

    prop = rec.get("proposal")
    fin = rec.get("finish")
    proposal = ToolCall(name=prop["name"], arguments=dict(prop.get("arguments") or {})) if prop else None
    finish = Finish(answer=fin.get("answer"), artifact_refs=tuple(fin.get("artifact_refs") or ())) if fin else None
    return proposal, finish


def _replay_null_proposal(bank, view, task) -> dict:
    """before_model-only replay for veto/parse-fail decisions: proposal-effect
    features are 0 by construction (no parseable action existed)."""
    from rsi.contracts.errors import ProtocolViolation
    from rsi.harness.component import EpisodeContext
    from rsi.harness.composition import HarnessComposition
    from rsi.opd.decision_scoring import capability_applies_for
    from rsi.rounds.shadow import _RecordingAPI

    api = _RecordingAPI()
    comp = HarnessComposition(bank, api)
    ctx = EpisodeContext(
        episode_id="shadow",
        task=task if task is not None else getattr(view, "task", None),
        tool_catalog=tuple(getattr(view, "tool_catalog", ()) or ()),
        config={"max_extra_llm_calls": 0},
    )
    comp.initialize_all(ctx)
    patched = comp.apply_before_model(view)
    guidance = str((getattr(patched, "extra", None) or {}).get("appended_instructions", "") or "")
    trigger = False
    try:
        trigger = bool(capability_applies_for(bank, view))
    except ProtocolViolation:
        trigger = bool(
            comp.state.trigger_counts
            and sum(int(v) for v in comp.state.trigger_counts.values()) > 0
        )
    return {
        "features": {
            "guidance_injection": int(bool(guidance.strip())),
            "observation_rewrite": int(
                bool(getattr(patched, "history_filter", None)) or bool(getattr(patched, "extra", None))
            ),
            "premature_finish_block": 0,
            "aux_verifier_request": int(api.aux_calls > 0),
            "repeated_failed_block": 0,
            "trigger": int(trigger),
        },
        "guidance_head": guidance[:200],
        "veto_reason": "no_parseable_proposal",
        "finish_block_reason": "",
        "aux_calls": api.aux_calls,
        "component_errors": dict(comp.state.errors),
        "active_components": sorted(comp.active_component_ids()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", action="append", required=True, help="version=name:bank_ref (repeatable, in evolution order)")
    ap.add_argument("--prefixes", required=True, help="frozen sample JSONL")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from rsi.harness.loader import load_bank_ref
    from rsi.rounds.shadow import FEATURES, shadow_replay

    rows_in = [json.loads(l) for l in Path(args.prefixes).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"prefixes: {len(rows_in)}")

    normal, nulls = [], []
    for rec in rows_in:
        view, task = _rebuild_view(rec)
        proposal, finish = _rebuild_proposal(rec)
        entry = {
            "task_id": rec.get("task_id"),
            "view": view,
            "proposal": proposal,
            "finish": finish,
            "task": task,
            "_meta": {
                "stratum": rec.get("stratum", ""),
                "decision_index": rec.get("decision_index"),
                "remaining_action_budget": rec.get("remaining_action_budget"),
            },
        }
        (nulls if (proposal is None and finish is None) else normal).append(entry)
    print(f"rebuilt views: {len(normal)} normal + {len(nulls)} null-proposal")

    versions = {}
    for spec in args.bank:
        name, ref = spec.split("=", 1)
        versions[name] = ref
    loaded = {name: load_bank_ref(ref) for name, ref in versions.items()}

    # normal rows via the proven §8 core (row order: version-major, prefix-minor)
    result = shadow_replay(bank_versions=versions, prefixes=normal)
    assert len(result["rows"]) == len(normal) * len(versions), (
        f"row count {len(result['rows'])} != {len(normal)}x{len(versions)}"
    )
    rows = []
    cursor = 0
    for name in versions:
        for p in normal:
            row = result["rows"][cursor]
            assert row["version"] == name and row["task_id"] == p["task_id"], \
                f"row order mismatch at {cursor}: {row.get('version')}/{row.get('task_id')}"
            row["_meta"] = p["_meta"]
            rows.append(row)
            cursor += 1
    # null rows via the before_model-only path
    n_null_rows = 0
    for name in versions:
        for p in nulls:
            alt = _replay_null_proposal(loaded[name], p["view"], p["task"])
            alt.update({"version": name, "task_id": p["task_id"], "_meta": p["_meta"]})
            rows.append(alt)
            n_null_rows += 1

    # version-level matrix recomputed from the FINAL merged rows
    matrix = {}
    for name in versions:
        per = [r["features"] for r in rows if r["version"] == name]
        matrix[name] = {f: (sum(r[f] for r in per) / max(1, len(per))) for f in FEATURES}
    first = list(versions)[0] if versions else None
    deltas = {
        name: {f: round(matrix[name][f] - matrix[first][f], 6) for f in FEATURES}
        for name in list(versions)[1:]
    } if first else {}
    top_movers = {
        name: sorted(deltas[name].items(), key=lambda kv: -abs(kv[1]))[:3]
        for name in deltas
    }
    result = {
        "rows": rows,
        "matrix": matrix,
        "deltas": deltas,
        "top_movers": top_movers,
        "prefix_meta": {
            "n_prefixes": len(rows_in),
            "n_normal": len(normal),
            "n_null_proposal": len(nulls),
            "n_null_rows": n_null_rows,
            "banks": versions,
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(out), "matrix": matrix, "top_movers": top_movers},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
