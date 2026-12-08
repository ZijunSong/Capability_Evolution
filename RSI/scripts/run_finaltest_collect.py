#!/usr/bin/env python3
"""Final_test alignment collector (round B1-D, 2026-12-08).

Extracted from the entry heredoc after the 3x smoke zombie incident
(16KB image_command truncation hypothesis: entries >16384B wedged 3/3,
smaller entries green 4+). Logic is byte-identical to the verified
heredoc (offline battery 7/7 GREEN on 2026-12-07); only the input
plumbing changed: bash heredoc substitution -> env vars.

Env inputs:
  FT_OUT_ROOT     runs dir holding eval/*.json artifacts
  FT_CELLS        space-separated cell names (e.g. "pre_min pre_R pre_E d_min d_R")
  FT_SEEDS        space-separated seeds (e.g. "42 123 2024")
  FT_EXPECT_N     hard pool-size gate (134 formal / 6 smoke)
  FT_SMOKE        0|1 (recorded in the report)
  FT_CAMPAIGN     campaign id (recorded in the report)
  FT_P16_PRE      policy16 face of pre-training cells (63eea503...)
  FT_P16_D        policy16 face of D-adapter cells (e42dfb5b...)
  FT_BANK_RESIDUAL / FT_BANK_FULL / FT_BANK_EMPTY   full bank digests
  FT_D_EXPORT     D export dir (provenance record)

Faces verified against REAL artifacts on 2026-12-07:
  pre  minimal files: policy 63eea503..., bank 1beba6d6...
  D    bank files:    policy e42dfb5b..., bank 60495c0c.../a8107d83...
"""
import glob
import json
import os
import statistics
import sys

out_root = os.environ["FT_OUT_ROOT"]
cells = os.environ["FT_CELLS"].split()
seeds = [int(s) for s in os.environ["FT_SEEDS"].split()]
expect_n = int(os.environ["FT_EXPECT_N"])
P16_PRE, P16_D = os.environ["FT_P16_PRE"], os.environ["FT_P16_D"]
D_EXPORT = os.environ["FT_D_EXPORT"]
BANK8 = {"pre_min": "1beba6d6", "pre_R": "60495c0c", "pre_E": "a8107d83",
         "d_min": "1beba6d6", "d_R": "60495c0c"}
HARNESS = {"pre_min": "minimal", "pre_R": "bank", "pre_E": "bank",
           "d_min": "minimal", "d_R": "bank"}
P16 = {"pre_min": P16_PRE, "pre_R": P16_PRE, "pre_E": P16_PRE,
       "d_min": P16_D, "d_R": P16_D}


def valid(fp):
    try:
        return json.load(open(fp)).get("ok") is True
    except Exception:
        return False


rows = {}
skipped = []
for fp in sorted(glob.glob(out_root + "/eval/eval_final_test_*.json")):
    if not valid(fp):
        continue
    d = json.load(open(fp))
    r = d["result"]
    for dom_name, reason in (r.get("skipped_domains", {}) or {}).items():
        skipped.append(f"{os.path.basename(fp)}: {dom_name}: {str(reason)[:120]}")
    dom = (r.get("suite", {}).get("domains") or [{}])[0]
    n = dom.get("n", 0)
    score = dom.get("score", 0.0)
    costs = r.get("costs", {})
    tok = (costs.get("actor_output_tokens") or 0) / max(costs.get("n_tasks") or 1, 1)
    pd16 = str(d.get("policy_digest") or "")[:16]
    rows[os.path.basename(fp)] = {"n": n, "score": score, "tok": tok, "policy": pd16,
                                  "component_errors": any(
                                      (tv.get("component_errors") for tv in (r.get("per_task") or {}).values()))}
if skipped:
    print("[FATAL] skipped domains present:", *skipped, sep="\n  ", file=sys.stderr)
    sys.exit(1)

missing = []
for cell in cells:
    for s in seeds:
        want = f"eval_final_test_{HARNESS[cell]}_{BANK8[cell]}_{s}_{P16[cell]}"
        got = [k for k in rows if k.startswith(want)]
        if len(got) != 1:
            missing.append(f"{cell} s{s}: {len(got)} artifacts (want {want}*)")
for name, rr in rows.items():
    if rr["n"] != expect_n:
        print(f"[FATAL] pool-size gate failed: {name} n={rr['n']} != {expect_n}", file=sys.stderr)
        sys.exit(1)
    if rr["component_errors"]:
        print(f"[FATAL] component_errors present: {name}", file=sys.stderr)
        sys.exit(1)
    cell = None
    for c in cells:
        if name.startswith(f"eval_final_test_{HARNESS[c]}_{BANK8[c]}_") and f"_{P16[c]}" in name:
            cell = c
            break
    if cell and rr["policy"] != P16[cell]:
        print(f"[FATAL] policy identity {name}: {rr['policy']} != {P16[cell]}", file=sys.stderr)
        sys.exit(1)
if missing:
    print("[FATAL] missing eval artifacts:", *missing, sep="\n  ", file=sys.stderr)
    sys.exit(1)

table = {}
for cell in cells:
    sc = [next(rr["score"] for k, rr in rows.items()
               if k.startswith(f"eval_final_test_{HARNESS[cell]}_{BANK8[cell]}_{s}_{P16[cell]}"))
          for s in seeds]
    tk = [next(rr["tok"] for k, rr in rows.items()
               if k.startswith(f"eval_final_test_{HARNESS[cell]}_{BANK8[cell]}_{s}_{P16[cell]}"))
          for s in seeds]
    mean = statistics.fmean(sc)
    std = statistics.stdev(sc) if len(sc) > 1 else 0.0
    tmean = statistics.fmean(tk)
    tstd = statistics.stdev(tk) if len(tk) > 1 else 0.0
    table[cell] = {"per_seed_score": {str(s): round(v, 4) for s, v in zip(seeds, sc)},
                   "mean": round(mean, 4), "std_sample": round(std, 4),
                   "per_seed_tok": {str(s): round(v, 1) for s, v in zip(seeds, tk)},
                   "tok_mean": round(tmean, 1), "tok_std_sample": round(tstd, 1)}
    print(f"  {cell:8s} per-seed {[round(v, 4) for v in sc]}  mean={mean:.4f}±{std:.4f}  tok/ep={tmean:.0f}±{tstd:.0f}")

rep = {
    "ok": True,
    "mode": os.environ.get("FT_SMOKE", "?"),
    "campaign": os.environ.get("FT_CAMPAIGN", "?"),
    "panel": "final_test", "n_tasks": expect_n, "seeds": seeds, "cells": cells,
    "identity": {"p16_pre": P16_PRE, "p16_d": P16_D,
                 "banks": {"residual": os.environ["FT_BANK_RESIDUAL"],
                           "full": os.environ["FT_BANK_FULL"],
                           "empty": os.environ["FT_BANK_EMPTY"]},
                 "d_export": D_EXPORT},
    "table": table,
    "files": sorted(rows.keys()),
}
dst = os.environ.get("FT_REPORT_PATH") or (out_root + "/finaltest_report.json")
json.dump(rep, open(dst, "w"), indent=1, ensure_ascii=False)
print("report written:", dst)
