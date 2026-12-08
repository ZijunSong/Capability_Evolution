#!/usr/bin/env python3
"""Merge seed-split final-test alignment artifacts into the full 3-seed report.

User order 2026-12-08: the remaining 9 seed-cells were split into three
8-GPU jobs (one seed each, isolated campaigns).  This script merges the
original campaign's 6 artifacts (BASE_MIN/C_MIN × 42/123/2024) with the
three split campaigns' artifacts (BASE_E/C_R/BASE_R × one seed each),
re-runs the same identity gates, and produces the full report:
per-cell 3-seed mean±std, the three paired comparisons (task-level 10k
bootstrap pooled across seeds), the evalfill anchor check, and the
alignment reference rows.

Usage:
  python3 scripts/merge_b1_finaltest_align.py \
    --campaigns eval_round_b1_finaltest_align_27b_formal \
                eval_round_b1_finaltest_align_27b_formal_s42 \
                eval_round_b1_finaltest_align_27b_formal_s123 \
                eval_round_b1_finaltest_align_27b_formal_s2024 \
    --out runs/round_b1_finaltest_align_27b_formal_r1_merged
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")
sys.path.insert(0, str(RSI_ROOT / "scripts"))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "align_driver", RSI_ROOT / "scripts/run_b1_finaltest_align.py")
_d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_d)

# (policy16 prefix, harness, bank8 prefix) -> cell
FACE_MAP = {
    ("944c658da474face", "minimal", "1beba6d6"): "BASE_MIN",
    ("0d6e646c1548ea4a", "minimal", "1beba6d6"): "C_MIN",
    ("944c658da474face", "bank", "a8107d83"): "BASE_E",
    ("0d6e646c1548ea4a", "bank", "60495c0c"): "C_R",
    ("944c658da474face", "bank", "60495c0c"): "BASE_R",
}


def cell_of(art: dict) -> str:
    key = (str(art.get("policy_digest") or "")[:16],
           str(art.get("harness") or ""),
           str(art.get("bank_digest") or "")[:8])
    if key not in FACE_MAP:
        raise SystemExit(f"FATAL: unknown artifact face {key}")
    return FACE_MAP[key]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaigns", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--panel", default="final_test")
    args = ap.parse_args()

    runs_root = RSI_ROOT / "runs"
    rows_by_key: dict = {}
    per_seed_entries: dict = {}
    files_seen = []
    for camp in args.campaigns:
        eval_dir = runs_root / camp / "eval"
        if not eval_dir.is_dir():
            print(f"WARN: missing campaign eval dir: {eval_dir}")
            continue
        for fp in sorted(eval_dir.glob("eval_*.json")):
            art = json.load(open(fp))
            if not art.get("ok"):
                raise SystemExit(f"FATAL: artifact not ok: {fp}")
            if art.get("split") != args.panel:
                continue
            cell = cell_of(art)
            seed = int(art["seed"])
            if (cell, seed) in rows_by_key:
                raise SystemExit(f"FATAL: duplicate (cell,seed): {cell}/{seed} "
                                 f"already loaded, second file {fp}")
            rows_by_key[(cell, seed)] = _d.per_task_rows(cell, seed, art)
            per_seed_entries[(cell, seed)] = {
                "seed": seed,
                "macro_score": art["result"]["suite"]["macro_score"],
                "n_tasks": art["result"]["costs"]["n_tasks"],
                "extra_llm_calls": art["result"]["costs"].get("extra_llm_calls"),
                "resumed_from": f"{camp}/eval/{fp.name}",
            }
            files_seen.append(f"{camp}/eval/{fp.name}")

    seeds = sorted({s for (_, s) in rows_by_key})
    cells = sorted({c for (c, _) in rows_by_key})
    print(f"[merge] loaded {len(rows_by_key)} (cell,seed) pairs "
          f"from {len(args.campaigns)} campaigns; cells={cells} seeds={seeds}")

    # ---- identity gates (same as the driver) --------------------------------
    problems = []
    expect = {"BASE_MIN": _d.FROZEN["base"], "C_MIN": _d.FROZEN["C_worker"],
              "BASE_E": _d.FROZEN["base"], "C_R": _d.FROZEN["C_worker"],
              "BASE_R": _d.FROZEN["base"]}
    task_sets = {}
    for (cell, seed), rows in rows_by_key.items():
        task_sets[(cell, seed)] = {r["task_id"] for r in rows}
        for r in rows:
            if r["component_errors"]:
                problems.append(f"component_errors {cell}/s{seed} {r['task_id']}")
            pd = str(r["policy_digest"] or "")
            if pd and not pd.startswith(expect[cell]):
                problems.append(f"policy identity {cell}/s{seed} {r['task_id']}: "
                                f"{pd[:8]} != {expect[cell]}")
        if len(rows) != 134:
            problems.append(f"n_tasks {cell}/s{seed}: {len(rows)} != 134")
    ref_set = next(iter(task_sets.values()), None)
    for k, ts in task_sets.items():
        if ref_set is not None and ts != ref_set:
            problems.append(f"coverage {k}: differs from first cell")
    if problems:
        print("FATAL: identity gates failed:", *problems[:20], sep="\n  ",
              file=sys.stderr)
        for p in problems[20:]:
            print("  " + p, file=sys.stderr)

    # ---- cell stats ----------------------------------------------------------
    cell_stats = {}
    for cell in cells:
        st = {"per_seed": [per_seed_entries[(cell, s)] for s in seeds
                           if (cell, s) in per_seed_entries]}
        m = [e["macro_score"] for e in st["per_seed"]]
        st["mean"] = statistics.fmean(m)
        st["std_sample"] = statistics.stdev(m) if len(m) > 1 else 0.0
        st["std_population"] = statistics.pstdev(m) if len(m) > 1 else 0.0
        cell_stats[cell] = st

    # ---- paired comparisons (cross-campaign merge) ---------------------------
    paired = {}
    for base_c, treat_c, label in [
        ("BASE_MIN", "C_MIN", "trained_student_vs_base_min"),
        ("BASE_R", "C_R", "deployment_face_vs_base_residual"),
        ("BASE_E", "C_MIN", "trained_student_vs_b1_teacher"),
    ]:
        if base_c in cell_stats and treat_c in cell_stats:
            paired[label] = _d.comparison(base_c, treat_c, rows_by_key, seeds)

    # ---- completeness --------------------------------------------------------
    expected_pairs = {(c, s) for c in _d.CELL_ORDER for s in (42, 123, 2024)}
    missing = sorted(f"{c}/s{s}" for (c, s) in expected_pairs
                     if (c, s) not in rows_by_key)

    cs_for_anchor = {c: {**st} for c, st in cell_stats.items()}
    rep = {
        "ok": not problems and not missing,
        "problems": problems[:50],
        "missing_pairs": missing,
        "mode": "formal-merged",
        "panel": args.panel,
        "n_tasks_per_cell": 134,
        "seeds": seeds,
        "cells": cells,
        "cell_stats": cell_stats,
        "paired": paired,
        "anchor_check_evalfill_base_min": _d._anchor_check(cs_for_anchor, "formal"),
        "alignment_reference": _d._alignment_reference(),
        "fingerprints": {
            "campaigns": args.campaigns,
            "artifact_files": files_seen,
            "merge_driver": "scripts/merge_b1_finaltest_align.py",
            "upstream_driver": "scripts/run_b1_finaltest_align.py",
        },
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "finaltest_align_report_merged.json"
    rp.write_text(json.dumps(rep, indent=1, ensure_ascii=False))

    print(f"[merge] ok={rep['ok']} missing={missing or 'none'}")
    for c in _d.CELL_ORDER:
        if c not in cell_stats:
            continue
        st = cell_stats[c]
        ps = " ".join(f"s{e['seed']}={100 * e['macro_score']:.2f}" for e in st["per_seed"])
        print(f"  {c}: {100 * st['mean']:.2f}% +- {100 * st['std_sample']:.2f}%  [{ps}]")
    for label, cmp_ in paired.items():
        p = cmp_["pooled"]
        print(f"  {label}: {p['mean_delta_pp']}pp "
              f"CI[{p['bootstrap']['lo_pp']},{p['bootstrap']['hi_pp']}] "
              f"b2g/g2b={p['n_bad_to_good']}/{p['n_good_to_bad']} "
              f"(pooled {p['n_pairs']} pairs)")
    ac = rep["anchor_check_evalfill_base_min"]
    if ac.get("present"):
        print(f"  anchor determinism vs evalfill: "
              f"{'BIT-EXACT' if ac.get('determinism_ok') else 'DRIFT (image-stack numerics, see 迭代5)'}")
    print(f"report -> {rp}")
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
