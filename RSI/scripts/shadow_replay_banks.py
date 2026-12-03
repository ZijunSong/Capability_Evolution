#!/usr/bin/env python3
"""Shadow-replay banks over frozen prefixes (plan §8) — CLI.

Prefixes file: JSONL of ``{"task_id", "view": {...}, "proposal": {...},
"finish": {...}|null, "task": {...}|null}`` where view/proposal/finish are
the JSON payloads of PublicView / Action / Finish produced by the runtime's
decision dump.  Minimal usage with live view objects: pass ``--views-file``
holding pickled/dumped views, or build candidates in-process.

Writes the §8 matrix JSON (rows = bank versions, columns = named features).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", action="append", required=True, help="version=name:bank_ref (repeatable)")
    ap.add_argument("--prefixes", required=True, help="jsonl with {task_id, view, proposal, finish}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from rsi.contracts.action import Finish, ToolCall
    from rsi.contracts.observation import Observation
    from rsi.contracts.task import PublicTask
    from rsi.contracts.events import Event, EventKind, Visibility
    from rsi.harness.component import PublicView
    from rsi.rounds.shadow import shadow_replay, write_heatmap_matrix

    def _obj(cls, payload):
        if payload is None:
            return None
        if hasattr(cls, "from_json"):
            return cls.from_json(payload)
        return cls(**payload)

    prefixes = []
    for line in Path(args.prefixes).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        view = PublicView(
            task=_obj(PublicTask, rec.get("task")),
            tool_catalog=(),
            history=tuple(rec.get("history") or ()),
            remaining_action_budget=int(rec.get("remaining_action_budget", 48)),
        )
        proposal = _obj(ToolCall, rec.get("proposal"))
        finish = _obj(Finish, rec.get("finish"))
        prefixes.append({"task_id": rec.get("task_id"), "view": view, "proposal": proposal, "finish": finish, "task": view.task})

    versions = {}
    for spec in args.bank:
        name, ref = spec.split("=", 1)
        versions[name] = ref
    result = shadow_replay(bank_versions=versions, prefixes=prefixes)
    out = write_heatmap_matrix(result, args.out)
    print(json.dumps({"out": str(out), "matrix": result["matrix"], "top_movers": result["top_movers"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
