#!/usr/bin/env python3
"""WebShop 9B round-3C FULL-EPOCH (42-step) q-teacher acceptance panel.

Pre-registration (doc webshop_round3c_1ep_qteacher_9B_20261208.md §三,
fixed BEFORE any run).  The 21-step round-3 C arm already proved the
q-teacher signal (+10.94pp decisive) and bank-free delivery
(PASS_internalized_prunable, prune cost exactly 0).  This panel judges the
FULL-EPOCH (42-step, batch 0-41, no init) arm-C adapter — strictly
batch-for-batch comparable to round-2's 42-step outcome training (3gdau).

Cells (decision_dev 96 x seeds {42,123,2024}; official scorer; paired by
(task, seed)):
  C1min    THE GATE CELL — 42-step adapter + minimal 1beba6d6   (fresh x3)
  C1champ  42-step adapter + champion 23e1b316                  (fresh x3)
  M0       base + champion (frozen adopt s42/s123 from B0 probe, s2024 fresh)
  TR21     21-step C adapter + minimal (frozen adopt s42/s123 from uaya5
           episode rows, s2024 fresh) — the half-epoch对照 for EPOCH_GAIN

Gate (pre-registered, exactly ONE): C1min - M0 >= +2.0pp task-level paired
10k bootstrap (seed 20261205, frozen P2 instrument) on seeds 42/123 AND
both gate seeds positive -> PASS_1ep_internalized_prunable.  Seed 2024 is
the third measurement (n=3 mean±std readout, NOT in the gate).

Readouts (no gate): PRUNE_COST = C1champ - C1min (prune cost at full epoch;
21-step version was exactly 0), EPOCH_GAIN = C1min - TR21 (full vs half
epoch), CHAMP_MIRROR = C1champ - M0, capability axes.

smoke mode: all 4 cells fresh on decision_dev_smoke x seed 42, NO adopt,
NO gate — stack validation only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")
sys.path.insert(0, str(RSI_ROOT / "src"))
sys.path.insert(0, str(RSI_ROOT / "scripts"))

# Battle-tested helpers (same P2 machinery as rounds 2/3 + five-cell panel).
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
    worker_identity,
)
from webshop_b0_round_probe import (  # noqa: E402
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    _collect_rows,
    _find_artifact,
    _load_eval_artifact,
)

SPLIT = "decision_dev"
SPLIT_SMOKE = "decision_dev_smoke"
GATE_SEEDS = [42, 123]
THIRD_SEED = 2024
SMOKE_SEEDS = [42]

BANK_W1 = str(RSI_ROOT / "banks/webshop_round_20261203/round_b0_w1_only")
BANK_OVERLAY = str(RSI_ROOT / "banks/webshop_round_20261203/round_b1_overlay")
C1EP_EXPORT = str(RSI_ROOT / "runs/round3c1ep_webshop9b_20261208_r1_armC/train/export")
TR21_EXPORT = str(RSI_ROOT / "runs/round3_webshop9b_20261207_r1_armC/train/export")
UAYA5_REPORT = str(RSI_ROOT / "runs/eval_round_b1_prune_9b/accept/accept_report.json")
UAYA5_EPISODES = str(RSI_ROOT / "runs/eval_round_b1_prune_9b/accept/episode_prune_accept.jsonl")
PROBE_EVAL_DIR = str(RSI_ROOT / "runs/webshop_b0_round_probe_20261205/eval")

BANK_REFS = {"w1": BANK_W1, "overlay": BANK_OVERLAY, "minimal": "minimal"}
BANK_PREFIXES = {"w1": "23e1b316", "overlay": "e5caf6bb", "minimal": "1beba6d6"}

# cell -> (export_path or None for base policy, bank key)
CELLS = {
    "C1min":   (C1EP_EXPORT, "minimal"),
    "C1champ": (C1EP_EXPORT, "w1"),
    "M0":      (None,        "w1"),
    "TR21":    (TR21_EXPORT, "minimal"),
}
FRESH_FORMAL_SEEDS = {
    "C1min":   GATE_SEEDS + [THIRD_SEED],
    "C1champ": GATE_SEEDS + [THIRD_SEED],
    "M0":      [THIRD_SEED],
    "TR21":    [THIRD_SEED],
}
ADOPT_CELLS = {"M0": "probe", "TR21": "tr21"}  # formal mode only


def run_fresh_cell_c1(cfg, seed, expect_n, bank_ref, full_digest, export_path,
                      label, split):
    """Thin wrapper: identical to the b1 driver's generalized fresh cell."""
    return run_fresh_cell(cfg, seed, expect_n, bank_ref, full_digest,
                          export_path, label, split)


def adopt_probe_rows(seed: int, full_digest: str, problems: list[str]) -> list[dict]:
    """M_0 frozen reuse: B0 probe formal artifact, identity re-gated per run."""
    fp = _find_artifact(PROBE_EVAL_DIR, int(seed), full_digest, SPLIT)
    art = _load_eval_artifact(fp)
    pol = (art.get("policy_digest") or "")[:8]
    if pol != BASE_POLICY_PREFIX:
        problems.append(f"M0 s{seed}: frozen policy {pol} != {BASE_POLICY_PREFIX}")
    rows, probs = _collect_rows(art, int(seed), "M0", full_digest)
    problems.extend(probs)
    if len(rows) != 96:
        problems.append(f"M0 s{seed}: frozen n={len(rows)} != 96")
    errs = sum(len((e or {}).get("component_errors") or [])
               for e in (art.get("result", {}).get("per_task") or {}).values()
               if isinstance(e, dict))
    if errs:
        problems.append(f"M0 s{seed}: frozen artifact carries {errs} component_errors")
    log(f"  M0 s{seed}: frozen reuse {Path(fp).name} n={len(rows)} policy={pol}")
    return rows


def adopt_tr21_rows(seed: int, full_digest: str, worker_id: str,
                    problems: list[str]) -> list[dict]:
    """TR21 frozen reuse: uaya5 five-cell panel TRmin episode rows, re-gated.

    Identity chain: the 21-step C export (TR21_EXPORT) recomputes to the
    worker pinned in the uaya5 report (pre_registered.identity.TRmin_worker);
    the episode rows themselves must carry bank 1beba6d6, 96 rows/seed, no
    component_errors, and the frozen task set (checked cross-cell in main).
    """
    rep = json.load(open(UAYA5_REPORT, encoding="utf-8"))
    pinned = ((rep.get("pre_registered") or {}).get("identity") or {}).get("TRmin_worker") or ""
    if pinned != worker_id[:16]:
        problems.append(f"TR21 s{seed}: uaya5 pinned TRmin worker {pinned} != "
                        f"recomputed {worker_id[:16]} (21-step export drifted?)")
    rows = []
    with open(UAYA5_EPISODES, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("arm") == "TRmin" and int(r.get("seed", -1)) == int(seed):
                rows.append(r)
    if len(rows) != 96:
        problems.append(f"TR21 s{seed}: episode rows n={len(rows)} != 96")
    bad_bank = [r for r in rows if not str(r.get("bank_digest16", "")).startswith("1beba6d6")]
    if bad_bank:
        problems.append(f"TR21 s{seed}: {len(bad_bank)} rows wrong bank")
    err_rows = [r for r in rows if r.get("component_errors")]
    if err_rows:
        problems.append(f"TR21 s{seed}: {len(err_rows)} rows carry component_errors")
    log(f"  TR21 s{seed}: frozen reuse {len(rows)} episode rows "
        f"(identity chain 21-step export -> uaya5 pinned {worker_id[:16]} ok)")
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
    split = SPLIT_SMOKE if smoke else SPLIT

    bank_full = {k: load_bank_ref(v).bank_digest for k, v in BANK_REFS.items()}
    for k, pref in BANK_PREFIXES.items():
        assert bank_full[k].startswith(pref), f"bank {k} digest {bank_full[k][:16]} != {pref}"
    log("banks: " + ", ".join(f"{k}={bank_full[k][:8]}" for k in bank_full))

    workers_id = {}
    for cell, (export, _bank) in CELLS.items():
        if export:
            wid, parent, adig = worker_identity(export)
            workers_id[cell] = wid
            log(f"{cell} identity: worker={wid[:16]} parent={parent[:16]} adapter={adig[:16]}")
    if not smoke and workers_id.get("C1min") != workers_id.get("C1champ"):
        problems_local = ["C1min/C1champ workers differ — same export expected"]
        log("FATAL " + "; ".join(problems_local))
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    rows_by_cell: dict[str, list[dict]] = {}
    arts_by_cell: dict[str, dict[int, dict]] = {}

    for cell, (export, bank_key) in CELLS.items():
        rows_by_cell[cell] = []
        arts_by_cell[cell] = {}
        full = bank_full[bank_key]
        # ---- adopt (formal only) ----
        if not smoke and ADOPT_CELLS.get(cell) == "probe":
            for seed in GATE_SEEDS:
                rows_by_cell[cell].extend(
                    adopt_probe_rows(seed, full, problems))
        elif not smoke and ADOPT_CELLS.get(cell) == "tr21":
            for seed in GATE_SEEDS:
                rows_by_cell[cell].extend(
                    adopt_tr21_rows(seed, full, workers_id[cell], problems))
        # ---- fresh ----
        seeds = SMOKE_SEEDS if smoke else FRESH_FORMAL_SEEDS[cell]
        for seed in seeds:
            art = run_fresh_cell_c1(cfg, seed, expect_n, BANK_REFS[bank_key], full,
                                    export, cell, split)
            arts_by_cell[cell][seed] = art
            got_bank = (art.get("bank_digest") or "")[:8]
            got_pol = (art.get("policy_digest") or "")[:16]
            if got_bank != BANK_PREFIXES[bank_key]:
                problems.append(f"{cell} s{seed}: bank {got_bank} != {BANK_PREFIXES[bank_key]}")
            if export:
                if got_pol != workers_id[cell][:16]:
                    problems.append(f"{cell} s{seed}: policy {got_pol} != worker {workers_id[cell][:16]}")
            else:
                if got_pol[:8] != BASE_POLICY_PREFIX:
                    problems.append(f"{cell} s{seed}: policy {got_pol} != base {BASE_POLICY_PREFIX}")
            n = len((art.get("result") or art).get("per_task", {}))
            if expect_n and n != expect_n:
                problems.append(f"{cell} s{seed}: n={n} != {expect_n}")
            errs = sum(len((e or {}).get("component_errors") or [])
                       for e in (art.get("result") or art).get("per_task", {}).values()
                       if isinstance(e, dict))
            if errs:
                problems.append(f"{cell} s{seed}: {errs} component_errors")
            rows, probs = _collect_rows(art, int(seed), cell, full)
            problems.extend(probs)
            rows_by_cell[cell].extend(rows)

    # ---- task-set consistency across cells (paired analysis precondition) ----
    task_sets = {c: {r["task_id"] for r in rows} for c, rows in rows_by_cell.items()}
    ref_tasks = task_sets["M0"]
    for c, ts in task_sets.items():
        if ts != ref_tasks:
            problems.append(f"{c}: task set differs from M0 "
                            f"(missing {sorted(ref_tasks - ts)[:3]}, extra {sorted(ts - ref_tasks)[:3]})")

    if problems:
        rep = {"schema": "webshop_round3c1ep_accept_report_v1", "ok": False,
               "problems": problems}
        (out / "accept_report.json").write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        log("FATAL problems: " + "; ".join(problems[:10]))
        return 2

    # ---- per-cell summaries + n=3 mean±std ----
    import statistics
    all_seeds = GATE_SEEDS + [THIRD_SEED] if not smoke else SMOKE_SEEDS
    cell_summary = {}
    costs = {}
    for cell, rows in rows_by_cell.items():
        per_seed = {}
        tpts = []
        for seed in all_seeds:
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

    # ---- comparisons: ONE gate + readouts (multiple-comparison discipline) ----
    comparisons = {}
    if not smoke:
        comparisons["EPOCH_GATE"] = paired_effect(
            build_pairs(rows_by_cell["C1min"], rows_by_cell["M0"], GATE_SEEDS),
            GATE_SEEDS, "C1min - M0 (GATE)")
        comparisons["PRUNE_COST"] = paired_effect(
            build_pairs(rows_by_cell["C1champ"], rows_by_cell["C1min"], GATE_SEEDS),
            GATE_SEEDS, "C1champ - C1min (prune cost at full epoch)")
        comparisons["EPOCH_GAIN"] = paired_effect(
            build_pairs(rows_by_cell["C1min"], rows_by_cell["TR21"], GATE_SEEDS),
            GATE_SEEDS, "C1min - TR21 (full vs half epoch)")
        comparisons["CHAMP_MIRROR"] = paired_effect(
            build_pairs(rows_by_cell["C1champ"], rows_by_cell["M0"], GATE_SEEDS),
            GATE_SEEDS, "C1champ - M0 (champion-deployment mirror, readout)")
        eff = comparisons["EPOCH_GATE"]
        gate_ok = (eff["point_estimate_pp"] >= 2.0
                   and all(v is not None and v > 0
                           for v in eff["per_seed_estimate_pp"].values()))
        verdict = "PASS_1ep_internalized_prunable" if gate_ok else "FAIL_epoch_gate"
    else:
        verdict = "SMOKE_STACK_ONLY"

    rep = {
        "schema": "webshop_round3c1ep_accept_report_v1",
        "pre_registered": {
            "rule": "C1min - M0 >= +2.0pp paired bootstrap (10k seed 20261205) "
                    "on seeds 42/123 AND both gate seeds positive -> "
                    "PASS_1ep_internalized_prunable; seed 2024 = third "
                    "measurement only; PRUNE_COST/EPOCH_GAIN/CHAMP_MIRROR = readouts",
            "panel": f"decision_dev x seeds [42,123,2024] (mode={args.mode})",
            "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
            "identity": {
                "C1_worker": workers_id.get("C1min", "")[:16] or None,
                "TR21_worker": workers_id.get("TR21", "")[:16] or None,
                "banks": {k: v[:16] for k, v in bank_full.items()},
            },
        },
        "cells": cell_summary,
        "actor_output_tokens_per_task": costs,
        "comparisons": comparisons,
        "verdict": verdict,
        "problems": [],
    }
    (out / "accept_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "episode_c1ep_accept.jsonl").open("w", encoding="utf-8") as fh:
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
