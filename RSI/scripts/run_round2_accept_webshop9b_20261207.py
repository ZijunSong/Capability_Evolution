#!/usr/bin/env python3
"""WebShop 9B ROUND-2/3 CAPABILITY-TRAINING DEPLOYMENT ACCEPTANCE (parametric).

Pre-registered (doc webshop_round2_capability_train_9B_20261206.md §三, rule
fixed BEFORE any acceptance run): a training car (21 steps, champion bank
round_b0_w1_only IN-LOOP during training rollouts) produced an adapter
export.  The acceptance asks ONE question on the UNCHANGED champion
deployment (bank round_b0_w1_only 23e1b316 + 8000-char window, weights
upgraded):

    does the trained weights+same-bank deployment beat the frozen
    weights+same-bank champion (B0 formal R arm) on the same panel?

Two arms, paired by (task, seed), bootstrap 10k fixed seed:

    X  : RSI_POLICY_ADAPTER=<--export> + harness=bank +
         bank=round_b0_w1_only (23e1b316)          [trained weights, champion deploy]
    R  : FROZEN B0 formal artifacts REUSED
         (runs/webshop_b0_round_probe_20261205/eval; smoke:
          runs/webshop_b0_smoke_20261205/eval)     [frozen champion]
         reuse validity re-gated every run: eval-chain src byte-diff vs
         cd51c65 verified zero (12-07), bank 23e1b316 + policy 63eea503 +
         n=expected + zero component errors per artifact.

Pre-registered gate: pooled task-level paired bootstrap point estimate
X - R >= +2.0 pp AND positive in BOTH seeds -> GREEN champion candidate
(deploy trained adapter + same bank).  Otherwise RED with shape (军规⑲).

Round-3 generalization (12-07, doc webshop_round3_harnessopd_threearm_9B:
--export / --label make this driver re-runnable for arm B / arm C exports.
--a-rows <prior episode_accept.jsonl> (--a-label, default R2) loads the
round-2 formal accept rows as the A arm for the EXPLORATORY X-A readout
(point + CI reported honestly, NO gate — multiple-comparison discipline).
Defaults reproduce the round-2 invocation byte-for-byte.
Capability axes reported regardless of verdict: purchase rate, bought-wrong
rate, grinding (unpurchased / max_actions), decisions, veto steps, tokens.

Identity discipline (27B adapteval lesson, formula VALIDATED offline 12-07:
sha256(parent_policy_id | adapter_digest) recomputed from the 27B export ==
the adapteval driver's pinned 1c787cb21ec50993): every run_eval call passes
expected_policy_digest (EVAL-WORKER digest = sha256(base|adapter) computed
AT RUNTIME from THIS export's policy_artifact.json) and
expected_bank_digest — hard refusal inside the eval service on mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")
sys.path.insert(0, str(RSI_ROOT / "src"))
sys.path.insert(0, str(RSI_ROOT / "scripts"))

# default for --export (round-2 arm-A export; round-3 passes per-arm paths)
DEFAULT_EXPORT = str(RSI_ROOT / "runs/round2_webshop9b_20261206_r1/train/export")
BANK_REF = str(RSI_ROOT / "banks/webshop_round_20261203/round_b0_w1_only")
BANK_PREFIX = "23e1b316"
BASE_POLICY_PREFIX = "63eea503"   # 9B WebShop base identity (all frozen R rows)

FROZEN_R = {
    "smoke": str(RSI_ROOT / "runs/webshop_b0_smoke_20261205/eval"),
    "formal": str(RSI_ROOT / "runs/webshop_b0_round_probe_20261205/eval"),
}

BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 20261205  # frozen P2 convention (webshop_b0_round_probe), cross-asserted at import


def log(msg: str) -> None:
    print(f"[ws9b-accept {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def worker_identity(export_path: str) -> tuple[str, str, str]:
    """(worker_policy_digest, parent, adapter_digest) computed from THIS export.

    Formula validated offline against the 27B adapteval driver's pinned
    value (see module docstring).  Any missing field = FATAL.
    """
    m = json.load(open(Path(export_path) / "policy_artifact.json"))
    art = m.get("artifact") or {}
    parent = str(art.get("parent_policy_id") or "")
    adig = str(art.get("adapter_digest") or "")
    if not parent or not adig:
        raise SystemExit(f"[FATAL] export manifest missing parent/adapter_digest: {export_path}")
    if not parent.startswith(BASE_POLICY_PREFIX):
        raise SystemExit(
            f"[FATAL] export parent_policy_id {parent[:16]} != {BASE_POLICY_PREFIX} "
            "(the trained adapter must sit on the 9B WebShop base — wrong parent, refuse)")
    worker = hashlib.sha256((parent + "|" + adig).encode()).hexdigest()
    return worker, parent, adig


def run_fresh_cell(cfg, campaign: str, seed: int, expect_n: int | None, worker_id: str,
                   full_digest: str, export_path: str, label: str,
                   split: str | None = None) -> dict:
    # split=None resolves to SPLIT at call time: a module-level default would
    # be evaluated before SPLIT is defined (NameError at import).
    split = split or SPLIT
    from rsi.evaluation.service import run_eval

    os.environ["RSI_PANEL_WORKERS"] = os.environ.get("RSI_PANEL_WORKERS", "7")
    os.environ["RSI_POLICY_ADAPTER"] = export_path
    os.environ.pop("RSI_POLICY_ADAPTER_RANK", None)
    os.environ.pop("RSI_POLICY_ADAPTER_ALPHA", None)
    os.environ.pop("RSI_POLICY_ADAPTER_TARGETS", None)
    log(f"  {label} s{seed}: running panel (n={expect_n or 'full'}), worker id {worker_id[:16]} ...")
    return run_eval(
        cfg,
        harness="bank",
        bank_ref=BANK_REF,
        split=split,
        seed=seed,
        max_per_domain=expect_n,
        expected_policy_digest=worker_id,
        expected_bank_digest=full_digest,
        write=True,
    )


# R-arm frozen reuse + row collection reuse the FROZEN P2 machinery
from webshop_b0_round_probe import (  # noqa: E402
    BOOTSTRAP_N as _P2_N,
    BOOTSTRAP_SEED as _P2_SEED,
    _collect_rows,
    _find_artifact,
    _load_eval_artifact,
    _paired_bootstrap,
    _task_level_diffs,
)

SPLIT = "decision_dev"
SPLIT_SMOKE = "decision_dev_smoke"

assert _P2_N == BOOTSTRAP_N and _P2_SEED == BOOTSTRAP_SEED, (
    "frozen P2 bootstrap constants drifted — refuse to mix conventions")


def load_prior_rows(path: str, arm: str) -> list[dict]:
    """Rows of ONE arm from a prior accept run's episode_accept.jsonl (offline)."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("arm") == arm:
                rows.append(r)
    if not rows:
        raise SystemExit(f"[FATAL] no arm={arm} rows in {path}")
    return rows


def frozen_r_rows(seed: int, mode: str, expect_n: int, problems: list[str],
                  full_digest: str) -> list[dict]:
    ref_dir = FROZEN_R[mode]
    split = SPLIT_SMOKE if mode == "smoke" else SPLIT
    try:
        fp = _find_artifact(ref_dir, int(seed), full_digest, split)
    except SystemExit as e:
        problems.append(f"R s{seed}: frozen artifact lookup failed: {e}")
        return []
    art = _load_eval_artifact(fp)
    pol = (art.get("policy_digest") or "")[:8]
    if pol != BASE_POLICY_PREFIX:
        problems.append(f"R s{seed}: frozen policy {pol} != {BASE_POLICY_PREFIX}")
    rows, probs = _collect_rows(art, int(seed), "R", full_digest)
    problems.extend(probs)
    if expect_n and len(rows) != expect_n:
        problems.append(f"R s{seed}: n={len(rows)} != {expect_n}")
    errs = sum(len((e or {}).get("component_errors") or [])
               for e in (art.get("result", {}).get("per_task") or {}).values()
               if isinstance(e, dict))
    if errs:
        problems.append(f"R s{seed}: frozen artifact carries {errs} component_errors")
    log(f"  R s{seed}: frozen reuse {Path(fp).name} n={len(rows)} policy={pol}")
    return rows


def summary(rows: list[dict], tpt: float | None = None) -> dict:
    # Capability axes = the two B0-adjudicated gaps (doc §一):
    #   bought-wrong = purchased AND not harsh (frozen R: 44.3pp)
    #   grinding     = unpurchased, ends via max_actions (frozen R: 27.1pp)
    # (unpurchased_finish_end — finish-action ending without purchase —
    #  measured 0.0 on frozen R; the real grinding shape is max_actions,
    #  so the live axes below replace that dead one.)
    return {
        "n_episodes": len(rows),
        "success_rate": round(statistics.fmean([r["harsh_success"] for r in rows]), 4),
        "purchase_rate": round(statistics.fmean([r["purchased"] for r in rows]), 4),
        "bought_wrong_rate": round(statistics.fmean(
            [1.0 if (r["purchased"] and not r["harsh_success"]) else 0.0 for r in rows]), 4),
        "unpurchased_rate": round(statistics.fmean(
            [0.0 if r["purchased"] else 1.0 for r in rows]), 4),
        "terminated_max_actions": sum(1 for r in rows if r["terminated_reason"] == "max_actions"),
        "mean_n_decisions": round(statistics.fmean([r["n_decisions"] or 0 for r in rows]), 2),
        "total_veto_steps": sum(r["n_veto_steps"] for r in rows),
        "mean_wall_ms": round(statistics.fmean([r["wall_ms"] or 0 for r in rows]), 0),
        "actor_output_tokens_per_task": round(tpt, 1) if tpt else None,
    }


def paired_effect(pairs_by_task: dict, seeds: list[int], name: str) -> dict:
    task_diffs = _task_level_diffs(pairs_by_task)
    boot = _paired_bootstrap(task_diffs, BOOTSTRAP_N, BOOTSTRAP_SEED)
    per_seed = {}
    for seed in seeds:
        ds = [b - a for by in pairs_by_task.values() for (a, b) in [by[int(seed)]]
              if int(seed) in by]
        per_seed[str(seed)] = round(statistics.fmean(ds) * 100, 2) if ds else None
    recovered = sum(1 for by in pairs_by_task.values() for a, b in by.values() if b > a)
    degraded = sum(1 for by in pairs_by_task.values() for a, b in by.values() if b < a)
    return {
        "comparison": name,
        "point_estimate_pp": round((boot["point_estimate"] or 0) * 100, 2),
        "ci_low_pp": round(boot["ci_low"] * 100, 2),
        "ci_high_pp": round(boot["ci_high"] * 100, 2),
        "per_seed_estimate_pp": per_seed,
        "n_pairs": len(pairs_by_task) * len(seeds),
        "recovered_episodes": recovered,
        "degraded_episodes": degraded,
    }


def build_pairs(rows_b: list[dict], rows_a: list[dict], seeds: list[int]) -> dict:
    """{task_id: {seed: (a_success, b_success)}} on the (seed, task_id) intersection."""
    idx_a = {(int(r["seed"]), str(r["task_id"])): (1.0 if r["harsh_success"] else 0.0)
             for r in rows_a}
    idx_b = {(int(r["seed"]), str(r["task_id"])): (1.0 if r["harsh_success"] else 0.0)
             for r in rows_b}
    pairs_by_task: dict = {}
    for tid in sorted({t for (_, t) in idx_a.keys() & idx_b.keys()}):
        by_seed = {}
        ok = True
        for seed in seeds:
            a = idx_a.get((int(seed), tid))
            b = idx_b.get((int(seed), tid))
            if a is None or b is None:
                ok = False
                break
            by_seed[int(seed)] = (a, b)
        if ok:
            pairs_by_task[tid] = by_seed
    return pairs_by_task


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["smoke", "formal"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--export", default=DEFAULT_EXPORT,
                    help="trained-adapter export dir (round-3: per-arm)")
    ap.add_argument("--label", default="R2", help="fresh-arm label in report/jsonl")
    ap.add_argument("--a-rows", default="",
                    help="prior accept episode_accept.jsonl -> exploratory X-A readout")
    ap.add_argument("--a-label", default="R2", help="arm name inside --a-rows file")
    args = ap.parse_args()

    from rsi.config import load_config
    from rsi.harness.loader import load_bank_ref

    cfg = load_config(args.config)
    campaign = str(cfg.raw.get("campaign_id"))
    seeds = [42, 123]
    expect_n = args.max_tasks or None  # None = full role (96 / 12 smoke)

    full = load_bank_ref(BANK_REF).bank_digest
    assert full.startswith(BANK_PREFIX), (
        f"champion bank digest {full[:16]} != pinned {BANK_PREFIX}")
    log(f"champion bank: {full[:16]} (pinned {BANK_PREFIX} ok)")

    worker_id, parent, adig = worker_identity(args.export)
    log(f"{args.label} identity: worker={worker_id[:16]} parent={parent[:16]} adapter={adig[:16]}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []

    # ---- fresh arm (both seeds); split matches the frozen-R artifacts ----
    x_split = SPLIT_SMOKE if args.mode == "smoke" else SPLIT
    arts = {}
    for seed in seeds:
        arts[seed] = run_fresh_cell(cfg, campaign, seed, expect_n, worker_id, full,
                                    args.export, args.label, x_split)

    # ---- fresh-arm artifact identity gates ----
    for seed in seeds:
        d = arts[seed]
        r = d.get("result", d)
        got_bank = (d.get("bank_digest") or "")[:8]
        got_pol = (d.get("policy_digest") or "")[:16]
        if got_bank != BANK_PREFIX:
            problems.append(f"{args.label} s{seed}: bank {got_bank} != {BANK_PREFIX}")
        if got_pol != worker_id[:16]:
            problems.append(f"{args.label} s{seed}: policy {got_pol} != worker {worker_id[:16]}")
        n = len(r.get("per_task", {}))
        if expect_n and n != expect_n:
            problems.append(f"{args.label} s{seed}: n={n} != {expect_n}")
        errs = sum(len((e or {}).get("component_errors") or [])
                   for e in r.get("per_task", {}).values() if isinstance(e, dict))
        if errs:
            problems.append(f"{args.label} s{seed}: {errs} component_errors")
        cr = r.get("costs", {})
        if cr.get("infra_failures") or cr.get("model_failures"):
            problems.append(f"{args.label} s{seed}: infra/model failures")
        log(f"  {args.label} s{seed}: score={r['suite']['domains'][0].get('score'):.4f} n={n}")

    # ---- rows + cost axes ----
    x_rows: list[dict] = []
    r_rows: list[dict] = []
    arm_costs = {"X": {"tok": 0.0, "n": 0}, "R": {"tok": 0.0, "n": 0}}
    for seed in seeds:
        d = arts[seed]
        rows, probs = _collect_rows(d, int(seed), args.label, full)
        problems.extend(probs)
        x_rows.extend(rows)
        cr = (d.get("result", d).get("costs") or {})
        arm_costs["X"]["tok"] += cr.get("actor_output_tokens") or 0.0
        arm_costs["X"]["n"] += len(rows)
        f_rows = frozen_r_rows(seed, args.mode, expect_n or 0, problems, full)
        r_rows.extend(f_rows)
        f_art_dir = FROZEN_R[args.mode]
        try:
            f_fp = _find_artifact(f_art_dir, int(seed), full,
                                  SPLIT_SMOKE if args.mode == "smoke" else SPLIT)
            f_cr = (_load_eval_artifact(f_fp).get("result") or {}).get("costs") or {}
            arm_costs["R"]["tok"] += f_cr.get("actor_output_tokens") or 0.0
            arm_costs["R"]["n"] += len(f_rows)
        except SystemExit:
            pass

    if problems:
        print(json.dumps({"ok": False, "problems": problems}, indent=2, ensure_ascii=False))
        Path(out / "accept_report.json").write_text(
            json.dumps({"ok": False, "problems": problems}, indent=1), encoding="utf-8")
        return 1

    # ---- arm summaries (capability axes included) ----
    x_tpt = arm_costs["X"]["tok"] / max(1, arm_costs["X"]["n"]) if arm_costs["X"]["n"] else None
    r_tpt = arm_costs["R"]["tok"] / max(1, arm_costs["R"]["n"]) if arm_costs["R"]["n"] else None
    report: dict = {
        "schema": "webshop_round2_accept_report_v1",  # v1 contract kept: entry asserts it
        "fresh_label": args.label,
        "pre_registered": {
            "rule": f"{args.label} - R >= +2.0pp task-level paired bootstrap AND positive in BOTH seeds "
                    "-> GREEN champion candidate (trained adapter + champion bank unchanged)",
            "panel": f"{SPLIT if args.mode == 'formal' else SPLIT_SMOKE} x seeds {seeds}",
            "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
            "identity": {"worker": worker_id, "parent": parent, "adapter": adig,
                         "bank_prefix": BANK_PREFIX, "frozen_policy_prefix": BASE_POLICY_PREFIX},
        },
        "arm_summary": {
            args.label: summary(x_rows, x_tpt),
            "R": summary(r_rows, r_tpt),
        },
        "problems": [],
    }

    # ---- paired task-level bootstrap (frozen P2 machinery): X - R (THE gate) ----
    by_seed_rows: dict = {}
    for r in x_rows:
        by_seed_rows.setdefault(("X", r["seed"]), {})[r["task_id"]] = r
    for r in r_rows:
        by_seed_rows.setdefault(("R", r["seed"]), {})[r["task_id"]] = r
    pairs_by_task: dict = {}
    for tid in sorted(by_seed_rows[("X", seeds[0])]):
        by_seed = {}
        ok = True
        for seed in seeds:
            a = by_seed_rows[("R", seed)].get(tid)
            b = by_seed_rows[("X", seed)].get(tid)
            if a is None or b is None:
                ok = False
                break
            by_seed[int(seed)] = (1.0 if a["harsh_success"] else 0.0,
                                  1.0 if b["harsh_success"] else 0.0)
        if ok:
            pairs_by_task[tid] = by_seed
    if not pairs_by_task:
        problems.append("no paired tasks — aborting before gate")
    eff = paired_effect(pairs_by_task, seeds, f"{args.label} - R")
    report["comparison"] = eff

    gate = (eff["point_estimate_pp"] >= 2.0
            and all(v is not None and v > 0 for v in eff["per_seed_estimate_pp"].values()))
    report["verdict"] = ("GREEN_champion_candidate" if gate else
                         "RED_not_passed — shape per 军规⑲: keep frozen champion, "
                         "record capability-axis shifts honestly")

    # ---- EXPLORATORY X - A readout (no gate; doc round3 §三) ----
    a_summary = None
    a_cmp = None
    if args.a_rows:
        a_rows = load_prior_rows(args.a_rows, args.a_label)
        pairs_a = build_pairs(x_rows, a_rows, seeds)
        if not pairs_a:
            problems.append(f"X-A: no paired tasks vs {args.a_rows}")
        else:
            a_cmp = paired_effect(pairs_a, seeds, f"{args.label} - A")
            a_cmp["note"] = ("exploratory readout, NO gate (round3 doc §三 multiple-comparison "
                             "discipline); A = round-2 arm-A formal accept rows")
            a_cmp["a_source"] = args.a_rows
            a_cmp["a_label"] = args.a_label
        a_summary = summary([dict(r) for r in a_rows])  # prior rows carry no token costs

    report["comparison_vs_A"] = a_cmp
    if a_summary is not None:
        report["arm_summary"]["A"] = a_summary

    if problems:
        # gate machinery ran but pairing problems surfaced — refuse verdict trust
        report["problems"] = problems
        print(json.dumps({"ok": False, "problems": problems}, indent=2, ensure_ascii=False))
        Path(out / "accept_report.json").write_text(
            json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        return 1

    print(json.dumps({
        "ok": True,
        "fresh": args.label,
        "X_minus_R_pp": eff["point_estimate_pp"],
        "ci": [eff["ci_low_pp"], eff["ci_high_pp"]],
        "per_seed": eff["per_seed_estimate_pp"],
        "recovered": eff["recovered_episodes"], "degraded": eff["degraded_episodes"],
        "verdict": report["verdict"],
        **({"X_minus_A_pp": a_cmp["point_estimate_pp"],
            "A_ci": [a_cmp["ci_low_pp"], a_cmp["ci_high_pp"]]} if a_cmp else {}),
        "summary": report["arm_summary"],
    }, indent=2, ensure_ascii=False))

    (out / "accept_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    with (out / "episode_accept.jsonl").open("w", encoding="utf-8") as fh:
        for r in x_rows + r_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"report -> {out}/accept_report.json")
    return 0  # report always written; the ENTRY gates on the verdict field


if __name__ == "__main__":
    sys.exit(main())
