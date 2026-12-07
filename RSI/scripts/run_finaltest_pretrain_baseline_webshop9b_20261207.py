#!/usr/bin/env python3
"""WebShop 9B final_test PRE-TRAINING BASELINE supplement (2026-12-07).

Pre-registration (doc webshop_finaltest_pretrain_baseline_9B_20261207.md,
fixed BEFORE any run).  User asked whether pre-training student/teacher
results exist on final_test — verified: they do NOT (every cell of rounds
2/3 and the five-cell prune panel ran on decision_dev only; the only
final_test artifacts are the old 1ep-line leftovers with DIFFERENT bank
identities).  User approved the supplement.

Cells (final_test 500 tasks x seeds {42,123,2024}; official scorer; ALL
fresh — no adopt source exists with these identities on final_test):
  M0_final    base 63eea503 + champion 23e1b316 (w1 veto)  — student before
  Efull_final base 63eea503 + e5caf6bb q-overlay (GUIDED)   — teacher before

NO statistical gate: pure baseline readout, verdict = BASELINE_READOUT_ONLY.
Readouts: per-cell per-seed rates + n=3 mean±std (ddof=1), capability axes,
and TEACHER_VIEW_final = Efull - M0 paired 10k bootstrap (frozen P2
instrument seed 20261205) on 42/123 and 3-seed — cross-split companion of
the five-cell panel's decision_dev TEACHER_VIEW (-17.71pp).

Identity/completeness hard gates (NOT statistical): formal n==500 per
panel, policy prefix 63eea503, bank digests 23e1b316/e5caf6bb,
component_errors==0, problems==[] — any mismatch is FATAL.

smoke mode: same final_test split capped by --max-tasks (single webshop
domain bucket -> max_per_domain caps exactly) x seed 42, stack validation
only — exercises the EXACT formal manifest resolution path.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")
sys.path.insert(0, str(RSI_ROOT / "src"))
sys.path.insert(0, str(RSI_ROOT / "scripts"))

# Battle-tested helpers: run_fresh_cell generalized in the b1 prune driver;
# summary/pairing machinery from the round-2/3 acceptance driver.
from run_round_b1_prune_accept_webshop9b_20261207 import (  # noqa: E402
    cell_mean_std,
    run_fresh_cell,
)
from run_round2_accept_webshop9b_20261207 import (  # noqa: E402
    BASE_POLICY_PREFIX,
    build_pairs,
    log,
    paired_effect,
    summary,
)
from webshop_b0_round_probe import (  # noqa: E402
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    _collect_rows,
)

SPLIT = "final_test"          # BOTH modes — smoke is capped by --max-tasks
FORMAL_N = 500                # goals[0:500], pinned in the doc (pre-registered)
ALL_SEEDS = [42, 123, 2024]
SMOKE_SEEDS = [42]

BANK_W1 = str(RSI_ROOT / "banks/webshop_round_20261203/round_b0_w1_only")
BANK_OVERLAY = str(RSI_ROOT / "banks/webshop_round_20261203/round_b1_overlay")
BANK_REFS = {"w1": BANK_W1, "overlay": BANK_OVERLAY}
BANK_PREFIXES = {"w1": "23e1b316", "overlay": "e5caf6bb"}

# cell -> (export_path or None for base policy, bank key)  — both base cells
CELLS = {
    "M0_final":    (None, "w1"),
    "Efull_final": (None, "overlay"),
}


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
        assert bank_full[k].startswith(pref), f"bank {k} digest {bank_full[k][:16]} != {pref}"
    log("banks: " + ", ".join(f"{k}={bank_full[k][:8]}" for k in bank_full))
    log(f"split={SPLIT} mode={args.mode} expect_n={expect_n or 'full(500)'}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    rows_by_cell: dict[str, list[dict]] = {}
    arts_by_cell: dict[str, dict[int, dict]] = {}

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
            got_pol = (art.get("policy_digest") or "")[:8]
            if got_bank != BANK_PREFIXES[bank_key]:
                problems.append(f"{cell} s{seed}: bank {got_bank} != {BANK_PREFIXES[bank_key]}")
            if got_pol != BASE_POLICY_PREFIX:
                problems.append(f"{cell} s{seed}: policy {got_pol} != base {BASE_POLICY_PREFIX}")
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

    # ---- task-set consistency across cells (paired analysis precondition) ----
    task_sets = {c: {r["task_id"] for r in rows} for c, rows in rows_by_cell.items()}
    ref_tasks = task_sets["M0_final"]
    for c, ts in task_sets.items():
        if ts != ref_tasks:
            problems.append(f"{c}: task set differs from M0_final "
                            f"(missing {sorted(ref_tasks - ts)[:3]}, extra {sorted(ts - ref_tasks)[:3]})")

    if problems:
        rep = {"schema": "webshop_finaltest_pretrain_baseline_report_v1", "ok": False,
               "problems": problems}
        (out / "accept_report.json").write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        log("FATAL problems: " + "; ".join(problems[:10]))
        return 2

    # ---- per-cell summaries + n=3 mean±std ----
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
            import statistics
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

    # ---- readout comparisons (NO gate) ----
    comparisons = {}
    if not smoke:
        comparisons["TEACHER_VIEW_final"] = paired_effect(
            build_pairs(rows_by_cell["Efull_final"], rows_by_cell["M0_final"], [42, 123]),
            [42, 123], "Efull_final - M0_final (42/123, cross-split readout)")
        comparisons["TEACHER_VIEW_final_3seed"] = paired_effect(
            build_pairs(rows_by_cell["Efull_final"], rows_by_cell["M0_final"], ALL_SEEDS),
            ALL_SEEDS, "Efull_final - M0_final (3-seed readout)")
        verdict = "BASELINE_READOUT_ONLY"
    else:
        verdict = "SMOKE_STACK_ONLY"

    rep = {
        "schema": "webshop_finaltest_pretrain_baseline_report_v1",
        "pre_registered": {
            "rule": "NO statistical gate — pre-training baseline supplement; "
                    "readouts only (n=3 mean±std, TEACHER_VIEW_final paired "
                    "bootstrap readout); identity/completeness hard gates "
                    "(n==500 formal, policy 63eea503, bank digests, "
                    "component_errors=0)",
            "panel": f"final_test x {FORMAL_N} tasks x seeds [42,123,2024] (mode={args.mode})",
            "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
            "identity": {"banks": {k: v[:16] for k, v in bank_full.items()},
                         "base_policy": BASE_POLICY_PREFIX},
        },
        "cells": cell_summary,
        "actor_output_tokens_per_task": costs,
        "comparisons": comparisons,
        "verdict": verdict,
        "problems": [],
    }
    (out / "accept_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "episode_baseline.jsonl").open("w", encoding="utf-8") as fh:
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
