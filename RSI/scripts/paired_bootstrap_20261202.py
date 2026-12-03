#!/usr/bin/env python3
"""Paired bootstrap for the round comparisons (plan §7.2).

Task/seed-aligned paired difference, resampled BY TASK — every resample
keeps ALL of a task's seeds (the plan's cluster rule).  10,000 fixed-seed
resamples; reports the point estimate and the 97.5% two-sided interval
(2.5th/97.5th percentiles).

Input files: either ``{"per_task": {task_id: {seed: value}}}`` or a JSONL
list of ``{"task_id", "seed", "value"}`` records (e.g. eval exports).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def load_per_task(path: str) -> dict[str, dict[str, float]]:
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    per_task: dict[str, dict[str, float]] = defaultdict(dict)
    if text.startswith("{") and '"per_task"' in text[:60]:
        raw = json.loads(text)["per_task"]
        for t, seeds in raw.items():
            for s, v in seeds.items():
                per_task[t][str(s)] = float(v)
        return dict(per_task)
    for line in text.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        per_task[str(rec["task_id"])][str(rec["seed"])] = float(rec["value"])
    return dict(per_task)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file-a", required=True, help="treatment (M_A / (M_r,R_r)) per-task values")
    ap.add_argument("--file-b", required=True, help="reference (M_F / (M_{r-1},E_r)) per-task values")
    ap.add_argument("--value-key", default="", help="when records carry multiple metrics")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    a = load_per_task(args.file_a)
    b = load_per_task(args.file_b)
    shared = sorted(set(a) & set(b))
    if not shared:
        print("FATAL: no shared task ids between the two files", file=sys.stderr)
        return 2

    # task-level paired diffs: keep ALL seeds of each task, average within task
    diffs = []
    skipped_seeds = 0
    for t in shared:
        seeds_a, seeds_b = a[t], b[t]
        common = sorted(set(seeds_a) & set(seeds_b))
        if not common:
            continue
        skipped_seeds += len(set(seeds_a) ^ set(seeds_b))
        diffs.append(sum(seeds_a[s] - seeds_b[s] for s in common) / len(common))
    if not diffs:
        print("FATAL: no (task, seed)-aligned pairs", file=sys.stderr)
        return 2

    rng = random.Random(args.seed)
    n = len(diffs)
    point = sum(diffs) / n
    boots = []
    for _ in range(int(args.n)):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1]
    summary = {
        "n_tasks": n,
        "skipped_seed_mismatch": skipped_seeds,
        "point_estimate": round(point, 6),
        "ci_lower_2_5pct": round(lo, 6),
        "ci_upper_97_5pct": round(hi, 6),
        "resamples": int(args.n),
        "bootstrap_seed": int(args.seed),
        "note": "interval conditional on the existing training checkpoints and eval seeds (plan §7.2)",
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
