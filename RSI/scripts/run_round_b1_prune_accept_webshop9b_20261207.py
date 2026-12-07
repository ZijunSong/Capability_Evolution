#!/usr/bin/env python3
"""WebShop 9B B1 PRUNE-DEPLOYMENT ACCEPTANCE — HarnessOPD partial internalization panel.

Pre-registration (doc webshop_b1_prune_internalization_9B_20261207.md §二/§三,
fixed BEFORE any run).  Two formal facts motivate this panel:
  1. B0 probe (12-05): base policy + three bank views ALL 28.65% — runtime
     harness net ≈ 0 for the base policy (student runtime harness minimizable).
  2. Round-3 arm C (12-07): q-teacher-signal training, champion deployment,
     +10.94pp CI[+4.17,+18.23] decisive GREEN.

ONE question: does the round-3 arm-C adapter's gain DELIVER under PRUNED
deployment (empty bank `minimal` 1beba6d6 — zero components, W1 veto not in
loop, 8000-char window runtime fields unchanged)?

Cells (decision_dev 96 x seeds {42,123,2024}; official scorer; paired by
(task, seed)):
  M0      base 63eea503 + champion 23e1b316   (s42/s123 frozen adopt, s2024 fresh)
  Efull   base + e5caf6bb overlay (GUIDED)    (fresh x3 — teacher view FIRST measurement)
  TRmin   C adapter 47fa67e6 + minimal        (fresh x3 — THE internalization cell)
  TRchamp C adapter + 23e1b316                (s42/s123 frozen adopt from round-3
                                               accept episodes, s2024 fresh)
  Apruned A adapter dedba8bd + minimal        (fresh x3 — EXPLORATORY, no gate:
                                               "any RL makes the bank redundant" vs
                                               "teacher signal internalized it")

Gate (pre-registered): PRUNE_GAIN = TRmin - M0 >= +2.0pp task-level paired
10k bootstrap (seed 20261205, frozen P2 instrument) on seeds 42/123 AND
positive in both gate seeds -> PASS_internalized_prunable.  Seed 2024 is the
third measurement (n=3 mean±std readout, NOT in the gate — ALFWorld B1-D s7
discipline).  All other comparisons are readouts (multiple-comparison
discipline: exactly ONE gate).

smoke mode: all 5 cells fresh on decision_dev_smoke x seed 42, NO adopt, NO
gate — stack validation only.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")
sys.path.insert(0, str(RSI_ROOT / "src"))
sys.path.insert(0, str(RSI_ROOT / "scripts"))

# Battle-tested helpers from the round-2/3 acceptance driver (same P2 machinery).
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
C_EXPORT = str(RSI_ROOT / "runs/round3_webshop9b_20261207_r1_armC/train/export")
A_EXPORT = str(RSI_ROOT / "runs/round2_webshop9b_20261206_r1/train/export")
C_ACCEPT_REPORT = str(RSI_ROOT / "runs/eval_round3_accept_9b_formal_armC/accept/accept_report.json")
C_ACCEPT_EPISODES = str(RSI_ROOT / "runs/eval_round3_accept_9b_formal_armC/accept/episode_accept.jsonl")
PROBE_EVAL_DIR = str(RSI_ROOT / "runs/webshop_b0_round_probe_20261205/eval")

BANK_REFS = {"w1": BANK_W1, "overlay": BANK_OVERLAY, "minimal": "minimal"}
BANK_PREFIXES = {"w1": "23e1b316", "overlay": "e5caf6bb", "minimal": "1beba6d6"}

# cell -> (export_path or None for base policy, bank key)
CELLS = {
    "M0":      (None,      "w1"),
    "Efull":   (None,      "overlay"),
    "TRmin":   (C_EXPORT,  "minimal"),
    "TRchamp": (C_EXPORT,  "w1"),
    "Apruned": (A_EXPORT,  "minimal"),
}
FRESH_FORMAL_SEEDS = {
    "M0": [THIRD_SEED],
    "Efull": GATE_SEEDS + [THIRD_SEED],
    "TRmin": GATE_SEEDS + [THIRD_SEED],
    "TRchamp": [THIRD_SEED],
    "Apruned": GATE_SEEDS + [THIRD_SEED],
}
ADOPT_CELLS = {"M0": "probe", "TRchamp": "acceptC"}  # formal mode only


def run_fresh_cell(cfg, seed: int, expect_n: int | None, bank_ref: str,
                   full_digest: str, export_path: str | None, label: str,
                   split: str) -> dict:
    """Generalized accept-driver fresh cell: adapter optional, any bank ref."""
    from rsi.evaluation.service import run_eval

    os.environ["RSI_PANEL_WORKERS"] = os.environ.get("RSI_PANEL_WORKERS", "7")
    if export_path:
        os.environ["RSI_POLICY_ADAPTER"] = export_path
        os.environ.pop("RSI_POLICY_ADAPTER_RANK", None)
        os.environ.pop("RSI_POLICY_ADAPTER_ALPHA", None)
        os.environ.pop("RSI_POLICY_ADAPTER_TARGETS", None)
        worker_id, _, _ = worker_identity(export_path)
        exp_pol: str | None = worker_id
    else:
        for k in ("RSI_POLICY_ADAPTER", "RSI_POLICY_ADAPTER_RANK",
                  "RSI_POLICY_ADAPTER_ALPHA", "RSI_POLICY_ADAPTER_TARGETS"):
            os.environ.pop(k, None)
        exp_pol = None
    bname = bank_ref if "/" not in bank_ref else Path(bank_ref).name
    log(f"  {label} s{seed}: panel n={expect_n or 'full'} bank={bname} "
        f"adapter={'yes' if export_path else 'base'} ...")
    return run_eval(
        cfg,
        harness="bank",
        bank_ref=bank_ref,
        split=split,
        seed=seed,
        max_per_domain=expect_n,
        expected_policy_digest=exp_pol,
        expected_bank_digest=full_digest,
        write=True,
    )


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


def adopt_acceptc_rows(seed: int, full_digest: str, worker_id: str,
                       problems: list[str]) -> list[dict]:
    """T_R_champ frozen reuse: round-3 arm-C accept episode rows, re-gated."""
    rep = json.load(open(C_ACCEPT_REPORT, encoding="utf-8"))
    pinned = ((rep.get("pre_registered") or {}).get("identity") or {}).get("worker") or ""
    if pinned != worker_id:
        problems.append(f"TRchamp s{seed}: accept report worker {pinned[:16]} != "
                        f"recomputed {worker_id[:16]} (export drifted?)")
    rows = []
    with open(C_ACCEPT_EPISODES, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("arm") == "C" and int(r.get("seed", -1)) == int(seed):
                rows.append(r)
    if len(rows) != 96:
        problems.append(f"TRchamp s{seed}: episode rows n={len(rows)} != 96")
    bad_bank = [r for r in rows if not str(r.get("bank_digest16", "")).startswith("23e1b316")]
    if bad_bank:
        problems.append(f"TRchamp s{seed}: {len(bad_bank)} rows wrong bank")
    err_rows = [r for r in rows if r.get("component_errors")]
    if err_rows:
        problems.append(f"TRchamp s{seed}: {len(err_rows)} rows carry component_errors")
    log(f"  TRchamp s{seed}: frozen reuse {len(rows)} episode rows "
        f"(identity chain export->report worker {worker_id[:16]} ok)")
    return rows


def cell_mean_std(per_seed_rates: dict) -> dict:
    """n=3 mean ± sample stdev (ddof=1) over per-seed success rates."""
    vals = [v for v in per_seed_rates.values() if v is not None]
    if len(vals) >= 2:
        sd = statistics.stdev(vals)
    else:
        sd = None
    return {"per_seed": per_seed_rates,
            "mean": round(statistics.fmean(vals), 4) if vals else None,
            "std": round(sd, 4) if sd is not None else None,
            "n_seeds": len(vals)}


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
    campaign = str(cfg.raw.get("campaign_id"))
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
        elif not smoke and ADOPT_CELLS.get(cell) == "acceptC":
            for seed in GATE_SEEDS:
                rows_by_cell[cell].extend(
                    adopt_acceptc_rows(seed, full, workers_id[cell], problems))
        # ---- fresh ----
        seeds = SMOKE_SEEDS if smoke else FRESH_FORMAL_SEEDS[cell]
        for seed in seeds:
            art = run_fresh_cell(cfg, seed, expect_n, BANK_REFS[bank_key], full,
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
        rep = {"schema": "webshop_b1_prune_accept_report_v1", "ok": False,
               "problems": problems}
        (out / "accept_report.json").write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        log("FATAL problems: " + "; ".join(problems[:10]))
        return 2

    # ---- per-cell summaries + n=3 mean±std ----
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

    # ---- paired comparisons (seeds 42/123 = frozen protocol; 2024 = readout) ----
    comparisons = {}
    if not smoke:
        comparisons["PRUNE_GAIN_GATE"] = paired_effect(
            build_pairs(rows_by_cell["TRmin"], rows_by_cell["M0"], GATE_SEEDS),
            GATE_SEEDS, "TRmin - M0 (GATE)")
        comparisons["PRUNE_GAIN_3seed"] = paired_effect(
            build_pairs(rows_by_cell["TRmin"], rows_by_cell["M0"], all_seeds),
            all_seeds, "TRmin - M0 (3-seed readout)")
        comparisons["PRUNE_COST"] = paired_effect(
            build_pairs(rows_by_cell["TRchamp"], rows_by_cell["TRmin"], GATE_SEEDS),
            GATE_SEEDS, "TRchamp - TRmin (pruning cost)")
        comparisons["TEACHER_VIEW"] = paired_effect(
            build_pairs(rows_by_cell["Efull"], rows_by_cell["M0"], GATE_SEEDS),
            GATE_SEEDS, "Efull - M0 (teacher view net)")
        comparisons["A_PRUNED_EXPLORATORY"] = paired_effect(
            build_pairs(rows_by_cell["Apruned"], rows_by_cell["M0"], GATE_SEEDS),
            GATE_SEEDS, "Apruned - M0 (exploratory)")
        eff = comparisons["PRUNE_GAIN_GATE"]
        gate_ok = (eff["point_estimate_pp"] >= 2.0
                   and all(v is not None and v > 0
                           for v in eff["per_seed_estimate_pp"].values()))
        verdict = "PASS_internalized_prunable" if gate_ok else "FAIL_prune_gain_below_gate"
    else:
        verdict = "SMOKE_STACK_ONLY"

    rep = {
        "schema": "webshop_b1_prune_accept_report_v1",
        "pre_registered": {
            "rule": "TRmin - M0 >= +2.0pp paired bootstrap (10k seed 20261205) "
                    "on seeds 42/123 AND both gate seeds positive -> "
                    "PASS_internalized_prunable; seed 2024 = third measurement only",
            "panel": f"decision_dev x seeds [42,123,2024] (mode={args.mode})",
            "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
            "identity": {
                "TRmin_worker": workers_id.get("TRmin", "")[:16] or None,
                "Apruned_worker": workers_id.get("Apruned", "")[:16] or None,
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
    with (out / "episode_prune_accept.jsonl").open("w", encoding="utf-8") as fh:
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
