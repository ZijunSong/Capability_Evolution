#!/usr/bin/env python3
"""WebShop view-budget pair: R_big (runtime.max_chars=16000) vs R (8000).

(doc webshop_viewlayer_ledger_probe_20261206.md §迭代 4, pre-registered)

R_big = fresh eval, EVERYTHING identical to the frozen R arm except
runtime.max_chars=16000 (bank held at round_b0_w1_only 23e1b316).  R
artifacts are reused frozen B0 formal products.

Identity semantics (DIFFERENT from the bank-variable probes): max_chars is
part of the protocol identity hash (context.py policy_identity_digest), so
the two arms MUST have different policy digests — that difference IS the
manipulation marker.  Gates here:
  - bank digest equal across arms (both 23e1b316…),
  - per-arm policy-digest consistency (1 distinct value per arm),
  - cross-arm policy digests DIFFERENT (--digest-relation different),
  - model/panel/seeds held fixed by construction (entry + frozen panel).
Pass --digest-relation equal for the stand-in self-test (both arms pointing
at the same frozen dir, which validates the pairing machinery only).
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
    "purpose": "view-budget deployment estimate (runtime.max_chars 8000->16000); no training gate",
    "comparisons": [
        ["R_big", "R", "view_budget_effect"],
    ],
    "panel": "decision_dev 96 tasks x seeds {42,123}; R_big fresh (max_chars=16000), R reused frozen B0 artifacts (8000)",
    "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-dirs", required=True, help="json {arm: eval_dir}")
    ap.add_argument("--banks", required=True, help="json {arm: bank_dir}")
    ap.add_argument("--expected-tasks", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--split", default="decision_dev")
    ap.add_argument("--digest-relation", choices=["different", "equal"], default="different",
                    help="expected cross-arm policy-digest relation (different=formal, equal=stand-in self-test)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    arm_dirs = json.loads(Path(args.arm_dirs).read_text())
    banks = json.loads(Path(args.banks).read_text())
    arms = ["R_big", "R"]
    missing = [a for a in arms if a not in arm_dirs or a not in banks]
    if missing:
        raise SystemExit(f"FATAL: missing arms in --arm-dirs/--banks: {missing}")
    seeds = json.loads(Path(args.seeds).read_text()) if Path(args.seeds).is_file() else json.loads(args.seeds)
    tasks_payload = json.loads(Path(args.expected_tasks).read_text())
    task_ids = tasks_payload["task_ids"]
    task_set = set(task_ids)

    from rsi.harness.loader import load_bank_ref

    bank_digests = {a: load_bank_ref(str(Path(b))).bank_digest for a, b in banks.items()}
    if len(set(bank_digests.values())) != 1:
        problems = [f"bank digests must be EQUAL in the budget probe (single variable = window), got {bank_digests}"]
        print(json.dumps({"ok": False, "problems": problems}, indent=2, ensure_ascii=False))
        return 2

    problems: list[str] = []
    arm_policy: dict = {}
    per_arm_seed_rows: dict = {}
    arm_costs: dict = {}
    all_rows: list[dict] = []
    for arm in arms:
        arm_policy[arm] = set()
        for seed in seeds:
            fp = _find_artifact(arm_dirs[arm], int(seed), bank_digests[arm], args.split)
            art = _load_eval_artifact(fp)
            if art.get("policy_digest"):
                arm_policy[arm].add(art["policy_digest"])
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

    for arm in arms:
        if len(arm_policy[arm]) != 1:
            problems.append(f"{arm}: policy digest not consistent across seeds: {sorted(arm_policy[arm])}")
    same = arm_policy.get("R_big", set()) == arm_policy.get("R", set())
    if args.digest_relation == "different" and (same or not arm_policy.get("R_big")):
        problems.append(
            "cross-arm policy digests must DIFFER (max_chars is part of the protocol identity; "
            f"identical digests mean the window manipulation did not happen): R_big={sorted(arm_policy.get('R_big', set()))} "
            f"R={sorted(arm_policy.get('R', set()))}")
    if args.digest_relation == "equal" and not same:
        problems.append("stand-in mode expects equal digests")
    if problems:
        print(json.dumps({"ok": False, "problems": problems}, indent=2, ensure_ascii=False))
        return 2

    report = {
        "schema": "webshop_budget_pair_report_v1",
        "pre_registered": PRE_REGISTERED,
        "identity": {
            "bank_digest16": sorted(set(bank_digests.values()))[0][:16],
            "policy_digests16": {a: sorted(arm_policy[a])[0][:16] for a in arms},
            "digest_relation": args.digest_relation,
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
    ep_fp = out_dir / "episode_budget_pair.jsonl"
    with ep_fp.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep_fp = out_dir / "budget_pair_report.json"
    rep_fp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    eff = report["comparisons"]["view_budget_effect"]
    print(json.dumps({
        "ok": True,
        "Rbig_minus_R_pp": eff["point_estimate_pp"],
        "Rbig_minus_R_ci": [eff["ci_low_pp"], eff["ci_high_pp"]],
        "per_seed": eff["per_seed_estimate_pp"],
        "recovered": eff["recovered_episodes"],
        "degraded": eff["degraded_episodes"],
        "episodes": len(all_rows),
        "report": str(rep_fp),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
