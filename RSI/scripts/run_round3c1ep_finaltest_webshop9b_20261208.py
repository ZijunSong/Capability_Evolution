#!/usr/bin/env python3
"""WebShop 9B round-3C final_test POST-TRAINING readout (2026-12-08).

Pre-registration (doc webshop_round3c_1ep_qteacher_9B_20261208.md §六,
written BEFORE any run; user approved the C1min supplement after asking
whether the student-after-training final_test eval was already running —
verified it was NOT: yiwnu in flight is the decision_dev acceptance panel,
final_test only carries the pre-training baselines ztttj measured this
morning).

Cell (final_test 500 tasks x seeds {42,123,2024}; official scorer; ALL
fresh — no adopt source exists for this adapter on final_test):
  C1min_final   42-step adapter 7cfcc03c (worker e522c4f0a0e8810d)
                + minimal empty bank 1beba6d6   — pruned-deploy shape

NO statistical gate: verdict = FINALTEST_READOUT_ONLY (the gate lives on
decision_dev in the yiwnu panel).  Readouts: per-seed rates + n=3 mean±std
(ddof=1), capability axes, and the PAIRED comparison against the FROZEN
pre-training baseline (ztttj episode_baseline.jsonl rows arm=='M0_final',
identity re-gated: bank 23e1b316, 500 rows/seed, component_errors==0):
  C1min_final - M0_final   task-level paired 10k bootstrap (frozen P2
  instrument seed 20261205) on 42/123 and 3-seed.  Baseline is NOT re-run.

Hard gates (identity/completeness, NOT statistical): formal n==500 per
panel; policy == worker e522c4f0a0e8810d recomputed from the export
(drift = FATAL); bank digest 1beba6d6; component_errors==0; fresh task set
== frozen M0_final task set (pairing precondition); problems==[].

smoke: 12 tasks x seed 42 on the SAME final_test manifest (ztttj capping
path) — stack validation only; frozen pairing skipped (12 != 500 task set).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")
sys.path.insert(0, str(RSI_ROOT / "src"))
sys.path.insert(0, str(RSI_ROOT / "scripts"))

from run_round_b1_prune_accept_webshop9b_20261207 import (  # noqa: E402
    cell_mean_std,
    run_fresh_cell,
)
from run_round2_accept_webshop9b_20261207 import (  # noqa: E402
    build_pairs,
    log,
    paired_effect,
    summary,
    worker_identity,
)
from webshop_b0_round_probe import (  # noqa: E402
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    _collect_rows,
)

SPLIT = "final_test"          # BOTH modes — smoke capped by --max-tasks
FORMAL_N = 500
ALL_SEEDS = [42, 123, 2024]
SMOKE_SEEDS = [42]

C1EP_EXPORT = str(RSI_ROOT / "runs/round3c1ep_webshop9b_20261208_r1_armC/train/export")
WORKER_PIN = "e522c4f0a0e8810d"          # worker(C1EP_EXPORT), pinned from smoke
FTB_EPISODES = str(RSI_ROOT / "runs/eval_finaltest_pretrain_9b/accept/episode_baseline.jsonl")

BANK_REFS = {"minimal": "minimal"}
BANK_PREFIXES = {"minimal": "1beba6d6"}
CELLS = {"C1min_final": (C1EP_EXPORT, "minimal")}


def adopt_frozen_m0(seed: int, problems: list[str]) -> list[dict]:
    """Frozen pre-training baseline rows (ztttj), re-gated per run."""
    rows = []
    with open(FTB_EPISODES, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("arm") == "M0_final" and int(r.get("seed", -1)) == int(seed):
                rows.append(r)
    if len(rows) != FORMAL_N:
        problems.append(f"M0_final frozen s{seed}: n={len(rows)} != {FORMAL_N}")
    bad_bank = [r for r in rows if not str(r.get("bank_digest16", "")).startswith("23e1b316")]
    if bad_bank:
        problems.append(f"M0_final frozen s{seed}: {len(bad_bank)} rows wrong bank")
    err_rows = [r for r in rows if r.get("component_errors")]
    if err_rows:
        problems.append(f"M0_final frozen s{seed}: {len(err_rows)} rows carry component_errors")
    log(f"  M0_final s{seed}: frozen reuse {len(rows)} rows (ztttj baseline)")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["smoke", "formal"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tasks", type=int, default=0)
    args = ap.parse_args()

    from rsi.config import load_config
    from rsi.harness.loader import load_bank_ref

    cfg = load_config(args.config)
    expect_n = args.max_tasks or None
    smoke = args.mode == "smoke"

    bank_full = {k: load_bank_ref(v).bank_digest for k, v in BANK_REFS.items()}
    for k, pref in BANK_PREFIXES.items():
        assert bank_full[k].startswith(pref), f"bank {k}: {bank_full[k][:16]} != {pref}"
    log("banks: " + ", ".join(f"{k}={bank_full[k][:8]}" for k in bank_full))
    log(f"split={SPLIT} mode={args.mode} expect_n={expect_n or 'full(500)'}")

    wid, parent, adig = worker_identity(C1EP_EXPORT)
    log(f"C1min_final identity: worker={wid[:16]} parent={parent[:16]} adapter={adig[:16]}")
    if wid[:16] != WORKER_PIN:
        log(f"FATAL: worker {wid[:16]} != pinned {WORKER_PIN} (42-step export drifted?)")
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    rows_by_cell: dict[str, list[dict]] = {}
    arts_by_cell: dict[str, dict[int, dict]] = {}
    frozen_rows: list[dict] = []

    t0 = time.time()
    for cell, (export, bank_key) in CELLS.items():
        rows_by_cell[cell] = []
        arts_by_cell[cell] = {}
        full = bank_full[bank_key]
        seeds = SMOKE_SEEDS if smoke else ALL_SEEDS
        for seed in seeds:
            art = run_fresh_cell(cfg, seed, expect_n, BANK_REFS[bank_key], full,
                                 export, cell, SPLIT)
            arts_by_cell[cell][seed] = art
            got_bank = (art.get("bank_digest") or "")[:8]
            got_pol = (art.get("policy_digest") or "")[:16]
            if got_bank != BANK_PREFIXES[bank_key]:
                problems.append(f"{cell} s{seed}: bank {got_bank} != {BANK_PREFIXES[bank_key]}")
            if got_pol != wid[:16]:
                problems.append(f"{cell} s{seed}: policy {got_pol} != worker {wid[:16]}")
            n = len((art.get("result") or art).get("per_task", {}))
            want_n = expect_n if expect_n else FORMAL_N
            if n != want_n:
                problems.append(f"{cell} s{seed}: n={n} != {want_n}")
            errs = sum(len((e or {}).get("component_errors") or [])
                       for e in (art.get("result") or art).get("per_task", {}).values()
                       if isinstance(e, dict))
            if errs:
                problems.append(f"{cell} s{seed}: {errs} component_errors")
            rows, probs = _collect_rows(art, int(seed), cell, full)
            problems.extend(probs)
            rows_by_cell[cell].extend(rows)
            log(f"  {cell} s{seed}: n={n} harsh="
                f"{sum(1 for r in rows if r['harsh_success'])}/{len(rows)} "
                f"({(time.time() - t0) / 60:.0f}min elapsed)")
        if not smoke:
            for seed in ALL_SEEDS:
                frozen_rows.extend(adopt_frozen_m0(seed, problems))

    # ---- pairing preconditions (formal only) ----
    if not smoke:
        fresh_tasks = {r["task_id"] for r in rows_by_cell["C1min_final"]}
        frozen_tasks = {r["task_id"] for r in frozen_rows}
        if fresh_tasks != frozen_tasks:
            problems.append("C1min_final: task set differs from frozen M0_final "
                            f"(missing {sorted(frozen_tasks - fresh_tasks)[:3]}, "
                            f"extra {sorted(fresh_tasks - frozen_tasks)[:3]})")
        if len(frozen_rows) != 3 * FORMAL_N:
            problems.append(f"frozen M0_final rows {len(frozen_rows)} != {3 * FORMAL_N}")

    if problems:
        rep = {"schema": "webshop_round3c1ep_finaltest_report_v1", "ok": False,
               "problems": problems}
        (out / "accept_report.json").write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        log("FATAL problems: " + "; ".join(problems[:10]))
        return 2

    # ---- per-cell summary + n=3 mean±std ----
    seeds = SMOKE_SEEDS if smoke else ALL_SEEDS
    cell_summary = {}
    costs = {}
    for cell, rows in rows_by_cell.items():
        per_seed = {}
        tpts = []
        for seed in seeds:
            srows = [r for r in rows if int(r["seed"]) == int(seed)]
            if not srows:
                continue
            per_seed[str(seed)] = round(
                statistics.fmean([1.0 if r["harsh_success"] else 0.0 for r in srows]), 4)
            art = arts_by_cell[cell].get(seed)
            if art:
                c = (art.get("result") or {}).get("costs") or {}
                if c.get("actor_output_tokens") and c.get("n_tasks"):
                    tpts.append(c["actor_output_tokens"] / c["n_tasks"])
        tpt = statistics.fmean(tpts) if tpts else None
        cell_summary[cell] = summary(rows, tpt)
        cell_summary[cell]["n3_mean_std"] = cell_mean_std(per_seed)
        costs[cell] = round(tpt, 1) if tpt else None
    if frozen_rows and not smoke:
        fr = {}
        for seed in ALL_SEEDS:
            srows = [r for r in frozen_rows if int(r["seed"]) == int(seed)]
            fr[str(seed)] = round(statistics.fmean(
                [1.0 if r["harsh_success"] else 0.0 for r in srows]), 4)
        cell_summary["M0_final_frozen"] = {
            "n3_mean_std": cell_mean_std(fr), "per_seed": fr,
            "note": "ztttj frozen pre-training baseline (not re-run)"}

    # ---- paired readout vs frozen baseline (NO gate) ----
    comparisons = {}
    if not smoke:
        comparisons["GAIN_VS_M0_FINAL"] = paired_effect(
            build_pairs(rows_by_cell["C1min_final"], frozen_rows, [42, 123]),
            [42, 123], "C1min_final - M0_final (42/123, vs frozen ztttj baseline)")
        comparisons["GAIN_VS_M0_FINAL_3seed"] = paired_effect(
            build_pairs(rows_by_cell["C1min_final"], frozen_rows, ALL_SEEDS),
            ALL_SEEDS, "C1min_final - M0_final (3-seed readout)")
        verdict = "FINALTEST_READOUT_ONLY"
    else:
        verdict = "SMOKE_STACK_ONLY"

    rep = {
        "schema": "webshop_round3c1ep_finaltest_report_v1",
        "pre_registered": {
            "rule": "NO statistical gate — FINALTEST_READOUT_ONLY; paired "
                    "readout vs frozen ztttj M0_final baseline (10k seed "
                    "20261205); identity hard gates (n==500 formal, worker "
                    f"{WORKER_PIN}, bank 1beba6d6, component_errors=0, task "
                    "set == frozen)",
            "panel": f"final_test x {FORMAL_N} tasks x seeds [42,123,2024] (mode={args.mode})",
            "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
            "identity": {"worker": wid[:16], "parent": parent[:16], "adapter": adig[:16],
                         "banks": {k: v[:16] for k, v in bank_full.items()}},
        },
        "cells": cell_summary,
        "actor_output_tokens_per_task": costs,
        "comparisons": comparisons,
        "verdict": verdict,
        "problems": [],
    }
    (out / "accept_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "episode_finaltest_readout.jsonl").open("w", encoding="utf-8") as fh:
        for cell, rows in rows_by_cell.items():
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    log(f"verdict: {verdict}")
    for name, eff in comparisons.items():
        log(f"  {name}: {eff['point_estimate_pp']}pp CI[{eff['ci_low_pp']},{eff['ci_high_pp']}] "
            f"per-seed {eff['per_seed_estimate_pp']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
