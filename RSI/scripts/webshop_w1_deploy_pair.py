#!/usr/bin/env python3
"""WebShop W1 deployment-retention pair: min vs R (and min vs R_old).

(plan v2 §4.1 "W1 整体部署效果 … 或预算内单独配对的两臂估计"; §1 third
evidence type "同 checkpoint 开关组件决定部署时是否值得保留";
doc webshop_b0_round_probe_20261205.md §五 iteration 30)

B0's three arms (R / R_old / R_new) ALL contain W1 — the no-bank arm (min)
was never measured on the frozen decision_dev panel.  This tool pairs a NEW
min run (banks/empty) against the FROZEN B0 formal artifacts (same model,
panel, seeds, protocol; policy digest asserted equal) and reports:

- ``R - min``       = W1 runtime deployment effect (primary)
- ``R_old - min``   = full champion harness deployment effect (secondary)

NO training gate is attached — this is a deployment-retention estimate.
Paired task-level 10k bootstrap, per-seed direction, coverage and identity
gates fail-closed, all reused from the frozen P2 machinery
(webshop_b0_round_probe.py) — that script itself is NOT modified.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "scripts"))
sys.path.insert(0, str(RSI_ROOT / "src"))

from webshop_b0_round_probe import (  # noqa: E402  (frozen machinery, reused read-only)
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    _collect_rows,
    _find_artifact,
    _load_eval_artifact,
    _paired_bootstrap,
    _task_level_diffs,
)

PRE_REGISTERED = {
    "purpose": "deployment-retention estimate (plan §1 evidence type 3); no training gate",
    "comparisons": [
        ["R", "min", "w1_runtime_deployment_effect"],
        ["R_old", "min", "full_champion_harness_deployment_effect"],
    ],
    "panel": "decision_dev 96 tasks x seeds {42,123}; min run fresh, R/R_old reused frozen B0 artifacts",
    "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-dirs", required=True,
                    help="json {arm: eval_dir} — min: fresh run dir; R/R_old: frozen B0 dir")
    ap.add_argument("--banks", required=True, help="json {arm: bank_dir} for digest identity")
    ap.add_argument("--expected-tasks", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--split", default="decision_dev")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    arm_dirs = json.loads(Path(args.arm_dirs).read_text())
    banks = json.loads(Path(args.banks).read_text())
    arms = ["min", "R", "R_old"]
    missing = [a for a in arms if a not in arm_dirs or a not in banks]
    if missing:
        raise SystemExit(f"FATAL: missing arms in --arm-dirs/--banks: {missing}")
    seeds = json.loads(Path(args.seeds).read_text()) if Path(args.seeds).is_file() else json.loads(args.seeds)
    tasks_payload = json.loads(Path(args.expected_tasks).read_text())
    task_ids = tasks_payload["task_ids"] if isinstance(tasks_payload, dict) else list(task_ids_safe(tasks_payload))
    task_set = set(task_ids)

    from rsi.harness.loader import load_bank_ref

    bank_digests = {a: load_bank_ref(str(Path(b))).bank_digest for a, b in banks.items()}

    problems: list[str] = []
    policy_digests = set()
    per_arm_seed_rows: dict = {}
    arm_costs: dict = {}
    all_rows: list[dict] = []
    for arm in arms:
        for seed in seeds:
            fp = _find_artifact(arm_dirs[arm], int(seed), bank_digests[arm], args.split)
            art = _load_eval_artifact(fp)
            if art.get("policy_digest"):
                policy_digests.add(art["policy_digest"])
            rows, probs = _collect_rows(art, int(seed), arm, bank_digests[arm])
            problems.extend(probs)
            covered = {r["task_id"] for r in rows}
            hole = sorted(task_set - covered)
            extra = sorted(covered - task_set)
            if hole:
                problems.append(f"{arm} s{seed}: {len(hole)} tasks missing (e.g. {hole[:3]})")
            if extra:
                problems.append(f"{arm} s{seed}: {len(extra)} tasks outside the frozen panel")
            all_rows.extend(rows)
            per_arm_seed_rows[(arm, int(seed))] = {r["task_id"]: r for r in rows}
            costs = (art.get("result") or {}).get("costs") or {}
            arm_costs[(arm, int(seed))] = {
                "actor_output_tokens": costs.get("actor_output_tokens"),
                "n_tasks": len(rows),
            }

    if len(policy_digests) != 1:
        problems.append(f"policy identity mismatch across arms (incl. frozen refs): {sorted(policy_digests)}")
    if problems:
        print(json.dumps({"ok": False, "problems": problems}, indent=2, ensure_ascii=False))
        return 2

    report = {
        "schema": "webshop_w1_deploy_pair_report_v1",
        "pre_registered": PRE_REGISTERED,
        "identity": {
            "bank_digests16": {a: bank_digests[a][:16] for a in arms},
            "policy_digest": sorted(policy_digests)[0],
            "expected_tasks": len(task_ids),
            "seeds": seeds,
            "arm_eval_dirs": arm_dirs,
        },
        "arm_summary": {},
        "comparisons": {},
        "problems": [],
    }
    for arm in arms:
        rows = [r for r in all_rows if r["arm"] == arm]
        report["arm_summary"][arm] = {
            "n_episodes": len(rows),
            "success_rate": round(statistics.fmean([r["harsh_success"] for r in rows]), 4),
            "purchase_rate": round(statistics.fmean([r["purchased"] for r in rows]), 4),
            "unpurchased_finish_end_rate": round(statistics.fmean([r["unpurchased_finish_end"] for r in rows]), 4),
            "mean_n_decisions": round(statistics.fmean([r["n_decisions"] or 0 for r in rows]), 2),
            "total_veto_steps": sum(r["n_veto_steps"] for r in rows),
            "mean_wall_ms": round(statistics.fmean([r["wall_ms"] or 0 for r in rows]), 0),
            "actor_output_tokens_per_task": round(
                sum(arm_costs[(arm, int(s))]["actor_output_tokens"] or 0 for s in seeds)
                / max(1, sum(arm_costs[(arm, int(s))]["n_tasks"] for s in seeds)), 1),
        }

    for hi_arm, lo_arm, label in PRE_REGISTERED["comparisons"]:
        pairs_by_task: dict = {}
        for tid in task_ids:
            by_seed = {}
            ok = True
            for seed in seeds:
                r_hi = per_arm_seed_rows[(hi_arm, int(seed))].get(tid)
                r_lo = per_arm_seed_rows[(lo_arm, int(seed))].get(tid)
                if r_hi is None or r_lo is None:
                    ok = False
                    break
                by_seed[int(seed)] = (1.0 if r_lo["harsh_success"] else 0.0,
                                      1.0 if r_hi["harsh_success"] else 0.0)
            if ok:
                pairs_by_task[tid] = by_seed
        task_diffs = _task_level_diffs(pairs_by_task)
        boot = _paired_bootstrap(task_diffs, BOOTSTRAP_N, BOOTSTRAP_SEED)
        per_seed = {}
        for seed in seeds:
            ds = [b - a for by in pairs_by_task.values() for (a, b) in [by[int(seed)]]]
            per_seed[str(seed)] = round(statistics.fmean(ds), 4) if ds else None
        recovered = sum(1 for by in pairs_by_task.values() for a, b in by.values() if b > a)
        degraded = sum(1 for by in pairs_by_task.values() for a, b in by.values() if b < a)
        report["comparisons"][label] = {
            "comparison": f"{hi_arm} - {lo_arm}",
            "point_estimate_pp": round((boot["point_estimate"] or 0) * 100, 2) if boot["point_estimate"] is not None else None,
            "ci_low_pp": round(boot["ci_low"] * 100, 2) if boot["ci_low"] is not None else None,
            "ci_high_pp": round(boot["ci_high"] * 100, 2) if boot["ci_high"] is not None else None,
            "per_seed_estimate_pp": per_seed,
            "n_pairs": len(pairs_by_task) * len(seeds),
            "recovered_episodes": recovered,
            "degraded_episodes": degraded,
        }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_fp = out_dir / "episode_min_pair.jsonl"
    with ep_fp.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep_fp = out_dir / "w1_deploy_pair_report.json"
    rep_fp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    w1 = report["comparisons"]["w1_runtime_deployment_effect"]
    full = report["comparisons"]["full_champion_harness_deployment_effect"]
    print(json.dumps({
        "ok": True,
        "R_minus_min_pp": w1["point_estimate_pp"],
        "R_minus_min_ci": [w1["ci_low_pp"], w1["ci_high_pp"]],
        "R_minus_min_per_seed": w1["per_seed_estimate_pp"],
        "Rold_minus_min_pp": full["point_estimate_pp"],
        "Rold_minus_min_ci": [full["ci_low_pp"], full["ci_high_pp"]],
        "episodes": len(all_rows),
        "report": str(rep_fp),
    }, indent=2, ensure_ascii=False))
    return 0


def task_ids_safe(payload):
    if isinstance(payload, dict):
        return payload["task_ids"]
    return payload


if __name__ == "__main__":
    sys.exit(main())
