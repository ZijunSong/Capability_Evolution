#!/usr/bin/env python3
"""Stratified sample of collected round-B2 prefixes (plan §8, 2026-12-08).

Input: the collectors' prefixes JSONL (8 shards concatenated).  Output: a
deterministic frozen subset (~64) with the pre-registered strata:

- finish-adjacent   : the decision's own event action is a Finish intent —
                      ALL of them up to --cap-finish (they are the scarcest
                      and the premature-finish features need them);
- repeat-adjacent   : the frozen proposal repeats a ToolCall (same name AND
                      same arguments) that was already executed earlier in the
                      SAME public history (the plan §4.3.2 priority failure
                      class neighbourhood) — up to --cap-repeat;
- mid-episode       : remaining records evenly spaced over the deterministic
                      record order, no stratification semantics — up to
                      --cap-mid.

No RNG anywhere: strata are picked in stable sorted order (task_id,
decision_index), so the sample is reproducible from the pool alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="collected prefixes JSONL (all shards)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap-finish", type=int, default=24)
    ap.add_argument("--cap-repeat", type=int, default=20)
    ap.add_argument("--cap-mid", type=int, default=20)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.pool).read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        r["_k"] = (r.get("task_id", ""), int(r.get("decision_index", 0)))
    rows.sort(key=lambda r: r["_k"])
    print(f"pool: {len(rows)} records from {len({r['task_id'] for r in rows})} episodes")

    finish_rows = []
    repeat_rows = []
    for r in rows:
        # finish-adjacent: the record itself declares the finish intent
        if r.get("finish") is not None:
            finish_rows.append(r)
            continue
        # repeat-adjacent: frozen proposal == an executed ToolCall earlier in
        # the SAME history (name + arguments identical)
        prop = r.get("proposal")
        if isinstance(prop, dict) and prop.get("name"):
            for ev in r["view"]["history"]:
                aj = ev.get("action")
                if isinstance(aj, dict) and aj.get("type") == "tool_call" \
                        and aj.get("name") == prop["name"] \
                        and (aj.get("arguments") or {}) == (prop.get("arguments") or {}):
                    repeat_rows.append(r)
                    break
    finish_rows.sort(key=lambda r: r["_k"])
    repeat_rows.sort(key=lambda r: r["_k"])

    taken_ids = set()
    picked = []

    def take(rows_, cap, stratum):
        n = 0
        for r in rows_:
            if n >= cap:
                break
            key = (r["_k"], r.get("episode_id", ""))
            if key in taken_ids:
                continue
            r2 = dict(r)
            r2["stratum"] = stratum
            picked.append(r2)
            taken_ids.add(key)
            n += 1
        return n

    nf = take(finish_rows, args.cap_finish, "finish")
    nr = take(repeat_rows, args.cap_repeat, "repeat")
    # mid-episode: evenly spaced over the sorted pool, skipping already-taken
    rest = [r for r in rows if (r["_k"], r.get("episode_id", "")) not in taken_ids]
    cap_mid = min(args.cap_mid, len(rest))
    step = max(1, len(rest) // max(1, cap_mid))
    nm = 0
    for r in rest[::step]:
        if nm >= cap_mid:
            break
        r2 = dict(r)
        r2["stratum"] = "mid"
        picked.append(r2)
        nm += 1

    picked.sort(key=lambda r: r["_k"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in picked:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {}
    for r in picked:
        counts[r["stratum"]] = counts.get(r["stratum"], 0) + 1
    print(json.dumps({
        "out": str(out),
        "pool": len(rows),
        "picked": len(picked),
        "strata": counts,
        "pool_finish_total": len(finish_rows),
        "pool_repeat_total": len(repeat_rows),
    }, indent=2))
    if len(picked) < 8:
        print("FATAL: sample too small", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
