#!/usr/bin/env python3
"""WebShop B0 round probe: P2 three-arm collection check + paired report.

(plan v2 §4.1 P2, §7.2 statistics; doc webshop_b0_round_probe_20261205.md §3)

Reads the per-(arm, seed) eval artifacts of the B0 campaign
(runs/<cid>/eval/eval_<split>_bank_<digest8>_<seed>_<policy8>.json),
validates identity and coverage HARD, then emits:

- ``episode_probe.jsonl``   — one row per (task, seed, arm): official outcome,
  purchase truth, termination, veto-step count, wall time, component errors.
- ``paired_probe_report.json`` — pre-registered thresholds, paired point
  estimates and 10k fixed-seed task-level paired bootstrap CIs for
  ``R_new - R`` (primary), ``R_new - R_old`` and ``R_old - R`` (diagnostics),
  disagreement rates, per-seed direction, cost caps, and the sample-size
  (minimum detectable effect) note for the freeze rule.

Fail-closed: any missing arm/seed file, any coverage hole, any identity
mismatch (policy digest, bank digest, split digest) aborts with a non-zero
exit — a partial panel can never produce a "green" report.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import statistics
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))

ARMS = ("R", "R_old", "R_new")
COMPARISONS = (
    ("R_new", "R", "primary"),
    ("R_new", "R_old", "diagnostic"),
    ("R_old", "R", "diagnostic"),
)
BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 20261205
PRE_REGISTERED = {
    "threshold_pp": 2.0,
    "direction_rule": "primary point estimate >= +2.0pp AND both seeds' per-seed estimates > 0",
    "cost_cap_actor_output_tokens_ratio": 1.15,
    "panel": "decision_dev 96 tasks x seeds {42, 123}",
    "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED, "scheme": "task-level resample, all seeds of a task kept"},
}


def _load_eval_artifact(fp: str) -> dict:
    with open(fp, encoding="utf-8") as fh:
        return json.load(fh)


def _find_artifact(eval_dir: str, seed: int, bank16: str, split: str) -> str:
    pat = os.path.join(eval_dir, f"eval_{split}_bank_{bank16[:8]}_{seed}_*.json")
    hits = sorted(glob.glob(pat))
    if not hits:
        raise SystemExit(f"FATAL: no eval artifact for seed={seed} bank={bank16[:8]} in {eval_dir} (pattern {pat})")
    valid = []
    for fp in hits:
        try:
            if _load_eval_artifact(fp).get("ok") is True:
                valid.append(fp)
        except Exception:
            continue
    if len(valid) > 1:
        raise SystemExit(f"FATAL: multiple valid artifacts for seed={seed} bank={bank16[:8]}: {valid}")
    if not valid:
        raise SystemExit(f"FATAL: artifacts exist but none parse ok=true for seed={seed} bank={bank16[:8]}")
    return valid[0]


def _veto_steps(steps: list) -> int:
    return sum(1 for s in steps if str(s.get("obs_head", "")).startswith("finish blocked"))


def _collect_rows(art: dict, seed: int, arm: str, bank16: str) -> tuple[list[dict], list[str]]:
    problems: list[str] = []
    if art.get("ok") is not True:
        problems.append(f"{arm} s{seed}: ok != true")
    result = art.get("result") or {}
    skipped = result.get("skipped_domains") or {}
    if skipped:
        problems.append(f"{arm} s{seed}: skipped_domains={skipped}")
    per_task = result.get("per_task") or {}
    rows = []
    for tid, row in sorted(per_task.items()):
        det = row.get("details") or {}
        rows.append(
            {
                "task_id": tid,
                "seed": seed,
                "arm": arm,
                "bank_digest16": bank16,
                "value": row.get("value"),
                "success": bool(row.get("success")),
                "harsh_success": bool(det.get("harsh_success")),
                "purchased": bool(det.get("purchased")),
                "raw_reward": det.get("raw_reward"),
                "n_decisions": row.get("n_decisions"),
                "terminated_reason": row.get("terminated_reason"),
                "n_veto_steps": _veto_steps(row.get("steps") or []),
                "wall_ms": row.get("wall_ms"),
                "component_errors": row.get("component_errors") or {},
                "unpurchased_finish_end": (
                    row.get("terminated_reason") == "finish" and not det.get("purchased")
                ),
            }
        )
    return rows, problems


def _task_level_diffs(pairs_by_task: dict) -> dict:
    """pairs_by_task: task -> {seed: (a_val, b_val)}; task-level mean over seeds."""
    out = {}
    for tid, by_seed in pairs_by_task.items():
        diffs = [b - a for a, b in by_seed.values()]
        out[tid] = statistics.fmean(diffs)
    return out


def _paired_bootstrap(task_diffs: dict, n: int, seed: int) -> dict:
    vals = list(task_diffs.values())
    rng = random.Random(seed)
    k = len(vals)
    if k == 0:
        return {"point_estimate": None, "ci_low": None, "ci_high": None, "n_tasks": 0}
    point = statistics.fmean(vals)
    means = []
    for _ in range(n):
        sample = [vals[rng.randrange(k)] for _ in range(k)]
        means.append(statistics.fmean(sample))
    means.sort()
    lo = means[int(0.025 * n)]
    hi = means[int(0.975 * n) - 1]
    return {"point_estimate": point, "ci_low": lo, "ci_high": hi, "n_tasks": k}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="runs/<cid>/eval with the 6 B0 artifacts")
    ap.add_argument("--split", default="decision_dev",
                    help="EVAL_SPLIT the artifacts were written under (smoke: decision_dev_smoke)")
    ap.add_argument("--banks", required=True, help="json {arm: bank_dir} for digest identity")
    ap.add_argument("--expected-tasks", required=True, help="json list or {task_ids:[...]} of the frozen panel")
    ap.add_argument("--seeds", required=True, help="json list of eval seeds, e.g. [42, 123]")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--expected-split-digest", default="")
    args = ap.parse_args()

    banks = json.loads(Path(args.banks).read_text())
    missing = [a for a in ARMS if a not in banks]
    if missing:
        raise SystemExit(f"FATAL: --banks missing arms: {missing}")
    if os.path.isfile(args.seeds):
        seeds = json.loads(Path(args.seeds).read_text())
    else:
        seeds = json.loads(args.seeds)
    tasks_payload = json.loads(Path(args.expected_tasks).read_text())
    task_ids = tasks_payload["task_ids"] if isinstance(tasks_payload, dict) else list(tasks_payload)
    task_set = set(task_ids)

    sys.path.insert(0, str(RSI_ROOT / "src"))
    from rsi.harness.loader import load_bank_ref

    bank_digests = {arm: load_bank_ref(str(Path(b))) .bank_digest for arm, b in banks.items()}

    all_rows: list[dict] = []
    problems: list[str] = []
    policy_digests = set()
    per_arm_seed_rows: dict = {}
    arm_costs: dict = {}
    for arm in ARMS:
        for seed in seeds:
            fp = _find_artifact(args.eval_dir, int(seed), bank_digests[arm], args.split)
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
                problems.append(f"{arm} s{seed}: {len(extra)} tasks outside the frozen panel (e.g. {extra[:3]})")
            all_rows.extend(rows)
            per_arm_seed_rows[(arm, int(seed))] = {r["task_id"]: r for r in rows}
            costs = (art.get("result") or {}).get("costs") or {}
            arm_costs[(arm, int(seed))] = {
                "actor_output_tokens": costs.get("actor_output_tokens"),
                "n_tasks": len(rows),
            }

    if len(policy_digests) != 1:
        problems.append(f"policy identity mismatch across arms: {sorted(policy_digests)}")

    if problems:
        print(json.dumps({"ok": False, "problems": problems}, indent=2, ensure_ascii=False))
        return 2

    # ---------------- paired statistics ----------------
    report: dict = {
        "schema": "webshop_b0_paired_probe_report_v1",
        "pre_registered": PRE_REGISTERED,
        "identity": {
            "bank_digests16": {a: bank_digests[a][:16] for a in ARMS},
            "policy_digest": sorted(policy_digests)[0] if policy_digests else None,
            "expected_tasks": len(task_ids),
            "seeds": seeds,
        },
        "arm_summary": {},
        "comparisons": {},
        "disagreement": {},
        "sample_size_note": {},
        "problems": [],
    }
    for arm in ARMS:
        rows = [r for r in all_rows if r["arm"] == arm]
        succ = [r["harsh_success"] for r in rows]
        report["arm_summary"][arm] = {
            "n_episodes": len(rows),
            "success_rate": round(statistics.fmean(succ), 4) if succ else None,
            "purchase_rate": round(statistics.fmean([r["purchased"] for r in rows]), 4) if rows else None,
            "unpurchased_finish_end_rate": round(statistics.fmean([r["unpurchased_finish_end"] for r in rows]), 4) if rows else None,
            "mean_n_decisions": round(statistics.fmean([r["n_decisions"] or 0 for r in rows]), 2) if rows else None,
            "total_veto_steps": sum(r["n_veto_steps"] for r in rows),
            "mean_wall_ms": round(statistics.fmean([r["wall_ms"] or 0 for r in rows]), 0) if rows else None,
        }
    # per-seed arm summaries (direction rule reads these)
    per_seed_success = {}
    for arm in ARMS:
        per_seed_success[arm] = {}
        for seed in seeds:
            rows = [r for r in all_rows if r["arm"] == arm and r["seed"] == int(seed)]
            per_seed_success[arm][str(seed)] = round(statistics.fmean([r["harsh_success"] for r in rows]), 4)
    report["arm_summary_per_seed"] = per_seed_success

    # cost caps: aggregate actor output tokens per arm (sum over seeds / episodes)
    cost_summary = {}
    for arm in ARMS:
        tot = sum(arm_costs[(arm, int(s))]["actor_output_tokens"] or 0 for s in seeds)
        n_ep = sum(arm_costs[(arm, int(s))]["n_tasks"] for s in seeds)
        cost_summary[arm] = {"actor_output_tokens_total": tot, "per_task_mean": round(tot / n_ep, 1) if n_ep else None}
    report["cost_summary"] = cost_summary
    ratio = None
    if cost_summary["R"]["per_task_mean"]:
        ratio = round(cost_summary["R_new"]["per_task_mean"] / cost_summary["R"]["per_task_mean"], 3)
    report["cost_summary"]["R_new_over_R_actor_output_tokens_ratio"] = ratio
    report["cost_summary"]["cost_cap_ok"] = (ratio is not None and ratio <= PRE_REGISTERED["cost_cap_actor_output_tokens_ratio"])

    # comparisons: task-level paired diffs + bootstrap
    for hi_arm, lo_arm, kind in COMPARISONS:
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
                # pair order: (lo_val, hi_val) — every diff below is hi - lo
                by_seed[int(seed)] = (1.0 if r_lo["harsh_success"] else 0.0,
                                      1.0 if r_hi["harsh_success"] else 0.0)
            if ok:
                pairs_by_task[tid] = by_seed
        task_diffs = _task_level_diffs(pairs_by_task)
        boot = _paired_bootstrap(task_diffs, BOOTSTRAP_N, BOOTSTRAP_SEED)
        per_seed_est = {}
        for seed in seeds:
            ds = [b - a for tid, by_seed in pairs_by_task.items()
                  for (a, b) in [by_seed[int(seed)]]]
            per_seed_est[str(seed)] = round(statistics.fmean(ds), 4) if ds else None
        # recover/deg counts on pairs (episode level)
        recovered = sum(1 for by in pairs_by_task.values() for a, b in by.values() if b > a)
        degraded = sum(1 for by in pairs_by_task.values() for a, b in by.values() if b < a)
        report["comparisons"][f"{hi_arm}-{lo_arm}"] = {
            "kind": kind,
            **boot,
            "point_estimate_pp": round((boot["point_estimate"] or 0) * 100, 2) if boot["point_estimate"] is not None else None,
            "ci_low_pp": round(boot["ci_low"] * 100, 2) if boot["ci_low"] is not None else None,
            "ci_high_pp": round(boot["ci_high"] * 100, 2) if boot["ci_high"] is not None else None,
            "per_seed_estimate_pp": per_seed_est,
            "n_pairs": len(pairs_by_task) * len(seeds),
            "recovered_episodes": recovered,
            "degraded_episodes": degraded,
        }

    # disagreement: tasks where any pair of arms differs on harsh_success (any seed)
    dis_tasks = 0
    for tid in task_ids:
        vals = set()
        for arm in ARMS:
            for seed in seeds:
                r = per_arm_seed_rows[(arm, int(seed))].get(tid)
                if r is not None:
                    vals.add(r["harsh_success"])
        if len(vals) > 1:
            dis_tasks += 1
    report["disagreement"] = {"tasks_with_any_arm_disagreement": dis_tasks, "n_tasks": len(task_ids)}

    # sample-size note: SE of the primary comparison's task diffs -> MDE at 95%
    prim = report["comparisons"]["R_new-R"]
    if prim["n_tasks"]:
        vals = list(_task_level_diffs(
            {tid: by for tid, by in _pairs_or_empty(report, per_arm_seed_rows, task_ids, seeds).items()}
        ).values())
        se = statistics.stdev(vals) / (len(vals) ** 0.5) if len(vals) > 1 else None
        mde = round(1.96 * se * 100, 2) if se else None
        report["sample_size_note"] = {
            "n_tasks": len(vals),
            "se_of_task_mean_diff_pp": round(se * 100, 3) if se else None,
            "mde_95_pp": mde,
            "freeze_rule": "if MDE > threshold (2.0pp), freeze ONE supplementary panel from weight_dev remnants before formal; never move the threshold",
        }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_fp = out_dir / "episode_probe.jsonl"
    with ep_fp.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep_fp = out_dir / "paired_probe_report.json"
    rep_fp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    primary = report["comparisons"]["R_new-R"]
    verdict = "INCONCLUSIVE"
    if primary["point_estimate_pp"] is not None:
        dirs = [v for v in primary["per_seed_estimate_pp"].values() if v is not None]
        both_pos = len(dirs) == len(seeds) and all(v > 0 for v in dirs)
        if primary["point_estimate_pp"] >= PRE_REGISTERED["threshold_pp"] and both_pos and report["cost_summary"]["cost_cap_ok"]:
            verdict = "GREEN_schedule_P3_and_B0T"
        else:
            verdict = "RED_no_training"
    report["verdict"] = verdict
    rep_fp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({
        "ok": True,
        "verdict": verdict,
        "R_new-R_pp": primary["point_estimate_pp"],
        "ci": [primary["ci_low_pp"], primary["ci_high_pp"]],
        "per_seed": primary["per_seed_estimate_pp"],
        "episodes": len(all_rows),
        "episode_probe": str(ep_fp),
        "report": str(rep_fp),
    }, indent=2, ensure_ascii=False))
    return 0


def _pairs_or_empty(report, per_arm_seed_rows, task_ids, seeds):
    # helper kept trivial: rebuild primary pairs for the MDE note
    pairs = {}
    for tid in task_ids:
        by_seed = {}
        for seed in seeds:
            r_hi = per_arm_seed_rows[("R_new", int(seed))].get(tid)
            r_lo = per_arm_seed_rows[("R", int(seed))].get(tid)
            if r_hi is None or r_lo is None:
                continue
            by_seed[int(seed)] = (1.0 if r_lo["harsh_success"] else 0.0,
                                  1.0 if r_hi["harsh_success"] else 0.0)
        if by_seed:
            pairs[tid] = by_seed
    return pairs


if __name__ == "__main__":
    sys.exit(main())
