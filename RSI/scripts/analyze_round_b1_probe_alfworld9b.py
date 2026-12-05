#!/usr/bin/env python3
"""Round B1 probe paired analysis — ALFWorld 9B (plan v2 §4.2/§7.2/§7.3).

Reads the probe's eval result JSONs (3 arms x N seeds on the frozen
decision_dev panel), verifies identity end to end, and emits:

- ``episode_probe.jsonl``     — one row per (task, seed, arm): official
  outcome, cost (tokens / extra-LLM verifier calls), finish-gate telemetry
  (invoked / veto counts), validity status.
- ``paired_probe_report.json`` — pre-registered paired differences with
  10,000-resample task-level paired bootstrap 95% two-sided intervals
  (per plan §7.2: resample TASKS, keep all seeds of a task), engagement
  diagnostics (finish-gate vetoes, verifier spend), primary-failure
  breakdown, and the identity fingerprints.

Identity hard gates (exit 1 on any violation — plan §2.1 "校验实际加载的
任务集合"):
- exactly the expected arms x seeds present, no duplicates, no missing;
- one policy digest across ALL arms (same M_0 base, no adapter);
- one config digest across all runs (one runtime config);
- residual/full bank digests match the expected compiled products;
- identical task sets across arms and seeds (paired denominator intact).

Pre-registered reading (doc iteration 1): primary = E − R (full runtime
champion delegate minus residual, i.e. the finish_clear_pending scope's
round-level value on M_0).  Schedule the B1 three-arm training when the
pooled point estimate is >= +2.0 pp AND both seeds agree in direction.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
from pathlib import Path

ARMS = ("min", "R", "E")  # minimal floor / residual R / full runtime E=R+q


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def load_runs(eval_dir: Path) -> list[dict]:
    rows = []
    for fp in sorted(glob.glob(str(eval_dir / "eval_*.json"))):
        d = json.loads(Path(fp).read_text(encoding="utf-8"))
        d["_file"] = os.path.basename(fp)
        rows.append(d)
    return rows


def classify_arm(d: dict, residual_digest: str, full_digest: str) -> str:
    if d.get("harness") == "minimal":
        return "min"
    bd = str(d.get("bank_digest", ""))
    if residual_digest and bd.startswith(residual_digest[:8]):
        return "R"
    if full_digest and bd.startswith(full_digest[:8]):
        return "E"
    return "?"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--residual-digest", required=True, help="expected full sha256 of round_b1_residual manifest digest")
    ap.add_argument("--full-digest", required=True, help="expected full sha256 of round_b1_full manifest digest")
    ap.add_argument("--panel-digest", default="", help="expected frozen panel digest (fe6d3b76...) — recorded, soft-checked")
    ap.add_argument("--expected-tasks", type=int, default=96, help="expected decision_dev task count (formal)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    runs = load_runs(eval_dir)
    if not runs:
        print(f"FATAL: no eval_*.json under {eval_dir}", file=sys.stderr)
        return 1

    # ---- classify and validate identity --------------------------------
    keyed: dict[tuple[str, int], dict] = {}
    problems: list[str] = []
    policy_digests: set[str] = set()
    config_digests: set[str] = set()
    for d in runs:
        arm = classify_arm(d, args.residual_digest, args.full_digest)
        seed = int(d.get("seed", -1))
        if d.get("split") != "decision_dev":
            problems.append(f"{d['_file']}: split={d.get('split')} != decision_dev")
        if arm not in ARMS:
            problems.append(f"{d['_file']}: bank_digest={d.get('bank_digest')} matches no expected arm")
            continue
        if seed not in args.seeds:
            problems.append(f"{d['_file']}: seed={seed} not in {args.seeds}")
        key = (arm, seed)
        if key in keyed:
            problems.append(f"duplicate run for {key}: {d['_file']} vs {keyed[key]['_file']}")
        keyed[key] = d
        policy_digests.add(str(d.get("policy_digest", "")))
        config_digests.add(str(d.get("config_digest", "")))
        if args.residual_digest and arm == "R" and str(d.get("bank_digest", "")) != args.residual_digest:
            problems.append(f"{d['_file']}: residual bank digest mismatch: {d.get('bank_digest')}")
        if args.full_digest and arm == "E" and str(d.get("bank_digest", "")) != args.full_digest:
            problems.append(f"{d['_file']}: full bank digest mismatch: {d.get('bank_digest')}")

    if len(policy_digests) != 1:
        problems.append(f"policy digests differ across arms: {policy_digests}")
    if len(config_digests) != 1:
        problems.append(f"config digests differ across arms: {config_digests}")
    missing = [(a, s) for a in ARMS for s in args.seeds if (a, s) not in keyed]
    if missing:
        problems.append(f"missing arm/seed runs: {missing}")

    per_task_sets: dict[tuple[str, int], set[str]] = {}
    for (arm, seed), d in keyed.items():
        pt = (d.get("result") or {}).get("per_task") or {}
        per_task_sets[(arm, seed)] = {tid for tid, v in pt.items() if v.get("metric_name") != "skipped"}
    all_sets = list(per_task_sets.values())
    if all_sets and len({frozenset(s) for s in all_sets}) != 1:
        problems.append("task sets differ across arms/seeds — paired denominator broken")
    if all_sets and len(next(iter(all_sets))) != args.expected_tasks:
        problems.append(
            f"panel size {len(next(iter(all_sets)))} != expected {args.expected_tasks}"
        )

    # ---- episode_probe.jsonl -------------------------------------------
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_rows = []
    for (arm, seed), d in sorted(keyed.items()):
        pt = (d.get("result") or {}).get("per_task") or {}
        for tid, v in pt.items():
            eff = (v.get("component_effects") or {}).get("finish_owner_gate", {}) or {}
            ep_rows.append(
                {
                    "domain": "alfworld",
                    "task_id": tid,
                    "seed": seed,
                    "arm": arm,
                    "harness": d.get("harness"),
                    "bank_digest": d.get("bank_digest"),
                    "policy_digest": d.get("policy_digest"),
                    "config_digest": d.get("config_digest"),
                    "success": bool(v.get("success")),
                    "value": v.get("value"),
                    "metric_name": v.get("metric_name"),
                    "terminated_reason": v.get("terminated_reason"),
                    "n_decisions": v.get("n_decisions"),
                    "wall_ms": v.get("wall_ms"),
                    "cost": v.get("cost") or {},
                    "budget": v.get("budget") or {},
                    "gate_invoked": eff.get("invoked", 0),
                    "gate_veto": eff.get("changed_action", 0),
                    "component_errors": v.get("component_errors") or {},
                }
            )
    ep_path = out_dir / "episode_probe.jsonl"
    with ep_path.open("w", encoding="utf-8") as f:
        for r in ep_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if problems:
        report = {
            "ok": False,
            "problems": problems,
            "runs_seen": [d["_file"] for d in runs],
            "panel_digest_expected": args.panel_digest,
        }
        (out_dir / "paired_probe_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("FATAL: identity gates failed:", *problems, sep="\n  ", file=sys.stderr)
        return 1

    # ---- paired diffs ---------------------------------------------------
    # task -> seed -> success per arm
    succ: dict[str, dict[int, dict[str, bool]]] = {}
    extra_llm: dict[str, dict[int, dict[str, int]]] = {}
    veto: dict[str, dict[int, dict[str, int]]] = {}
    term_reason: dict[str, dict[int, dict[str, str]]] = {}
    for (arm, seed), d in keyed.items():
        pt = (d.get("result") or {}).get("per_task") or {}
        for tid, v in pt.items():
            succ.setdefault(tid, {}).setdefault(seed, {})[arm] = bool(v.get("success"))
            c = v.get("cost") or {}
            extra_llm.setdefault(tid, {}).setdefault(seed, {})[arm] = int(c.get("extra_llm_calls", 0) or 0)
            eff = (v.get("component_effects") or {}).get("finish_owner_gate", {}) or {}
            veto.setdefault(tid, {}).setdefault(seed, {})[arm] = int(eff.get("changed_action", 0) or 0)
            term_reason.setdefault(tid, {}).setdefault(seed, {})[arm] = str(v.get("terminated_reason"))

    task_ids = sorted(succ.keys())

    def paired_diff(arm_a: str, arm_b: str) -> tuple[list[int], float, dict[int, float]]:
        """Per-seed paired diffs (a - b) over tasks, in percentage points."""
        per_seed: dict[int, float] = {}
        flat: list[int] = []
        for seed in args.seeds:
            diffs = [
                int(succ[t][seed][arm_a]) - int(succ[t][seed][arm_b])
                for t in task_ids
            ]
            per_seed[seed] = 100.0 * sum(diffs) / len(diffs)
            flat.extend(diffs)
        pooled = 100.0 * sum(flat) / len(flat)
        return flat, pooled, per_seed

    def bootstrap_ci(flat_by_task: dict[str, list[int]], n_boot: int, seed0: int = 20261205) -> tuple[float, float]:
        rng = random.Random(seed0)
        tasks = sorted(flat_by_task.keys())
        if not tasks:
            return (0.0, 0.0)
        means = []
        for _ in range(n_boot):
            sample = [flat_by_task[t] for t in rng.choices(tasks, k=len(tasks))]
            flat = [x for xs in sample for x in xs]
            means.append(100.0 * sum(flat) / len(flat))
        means.sort()
        lo = means[int(0.025 * (len(means) - 1))]
        hi = means[int(0.975 * (len(means) - 1))]
        return (lo, hi)

    comparisons = {}
    for a, b in (("E", "R"), ("R", "min"), ("E", "min")):
        flat, pooled, per_seed = paired_diff(a, b)
        by_task: dict[str, list[int]] = {}
        for t in task_ids:
            by_task[t] = [int(succ[t][s][a]) - int(succ[t][s][b]) for s in args.seeds]
        lo, hi = bootstrap_ci(by_task, args.bootstrap)
        good_to_bad = sum(1 for t in task_ids for s in args.seeds if succ[t][s][b] and not succ[t][s][a])
        bad_to_good = sum(1 for t in task_ids for s in args.seeds if succ[t][s][a] and not succ[t][s][b])
        comparisons[f"{a}-{b}"] = {
            "point_estimate_pp": round(pooled, 3),
            "per_seed_pp": {str(s): round(v, 3) for s, v in per_seed.items()},
            "ci95_two_sided_pp": [round(lo, 3), round(hi, 3)],
            "bootstrap_resamples": args.bootstrap,
            "bad_to_good": bad_to_good,
            "good_to_bad": good_to_bad,
            "n_paired": len(flat),
            "n_tasks": len(task_ids),
        }

    primary = comparisons["E-R"]
    seeds_agree = all(v >= 0 for v in primary["per_seed_pp"].values())
    gate_pass = (primary["point_estimate_pp"] >= 2.0) and seeds_agree

    # ---- engagement / verifier diagnostics ------------------------------
    def arm_totals(arm: str) -> dict:
        inv = veto_n = xllm = actor_out = 0
        n_eps = 0
        veto_eps = 0
        for (a, s), d in keyed.items():
            if a != arm:
                continue
            pt = (d.get("result") or {}).get("per_task") or {}
            for tid, v in pt.items():
                n_eps += 1
                eff = (v.get("component_effects") or {}).get("finish_owner_gate", {}) or {}
                inv += int(eff.get("invoked", 0) or 0)
                veto_n += int(eff.get("changed_action", 0) or 0)
                if int(eff.get("changed_action", 0) or 0) > 0:
                    veto_eps += 1
                c = v.get("cost") or {}
                xllm += int(c.get("extra_llm_calls", 0) or 0)
                actor_out += int(c.get("actor_output_tokens", 0) or 0)
        return {
            "episodes": n_eps,
            "gate_before_finish_invoked": inv,
            "gate_vetoes": veto_n,
            "episodes_with_veto": veto_eps,
            "extra_llm_calls_total": xllm,
            "extra_llm_calls_per_episode": round(xllm / max(n_eps, 1), 3),
            "actor_output_tokens_total": actor_out,
            "actor_output_tokens_per_episode": round(actor_out / max(n_eps, 1), 1),
        }

    # ---- primary failure breakdown --------------------------------------
    fail_breakdown: dict[str, dict[str, int]] = {}
    for arm in ARMS:
        b: dict[str, int] = {}
        for (a, s), d in keyed.items():
            if a != arm:
                continue
            pt = (d.get("result") or {}).get("per_task") or {}
            for tid, v in pt.items():
                if not v.get("success"):
                    r = str(v.get("terminated_reason"))
                    b[r] = b.get(r, 0) + 1
        fail_breakdown[arm] = b

    # ---- arm means -------------------------------------------------------
    means = {}
    for arm in ARMS:
        vals = [int(succ[t][s][arm]) for t in task_ids for s in args.seeds]
        means[arm] = round(100.0 * sum(vals) / len(vals), 3)

    one = next(iter(keyed.values()))
    report = {
        "ok": True,
        "pre_registration": {
            "primary": "E - R (finish_clear_pending scope round-level value on M_0, paired decision_dev)",
            "gate_to_b1_training": "point estimate >= +2.0 pp AND both seeds direction-consistent (>= 0)",
            "bootstrap": "10000 task-level paired resamples, all seeds of a task kept together, 95% two-sided",
        },
        "identity": {
            "panel": "runs/round_20261202/panels/round_20261202_panels.json (decision_dev 96)",
            "panel_digest_expected": args.panel_digest,
            "split_manifest": "data/splits/round_20261202_alfworld_split.json (digest fe6d3b76bc36348f)",
            "config_digest": next(iter(config_digests)) if len(config_digests) == 1 else sorted(config_digests),
            "policy_digest": next(iter(policy_digests)) if len(policy_digests) == 1 else sorted(policy_digests),
            "banks": {
                "R": args.residual_digest,
                "E": args.full_digest,
            },
            "seeds": args.seeds,
            "n_tasks": len(task_ids),
        },
        "arm_success_pp": means,
        "comparisons": comparisons,
        "engagement": {arm: arm_totals(arm) for arm in ARMS},
        "failure_breakdown": fail_breakdown,
        "verifier_note": (
            "extra_llm_calls = aux verifier calls charged by the finish gate "
            "(9B runtime contract caps max_extra_llm_calls=2 per episode)"
        ),
        "decision": {
            "primary_point_pp": primary["point_estimate_pp"],
            "seeds_agree": seeds_agree,
            "gate_pass": gate_pass,
            "verdict": "GREEN — schedule ALFWorld 9B B1 three-arm training"
            if gate_pass
            else "RED — B1 training not scheduled by the pre-registered gate",
        },
    }
    (out_dir / "paired_probe_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in ("arm_success_pp", "comparisons", "decision")}, indent=2))
    print(f"episode rows: {len(ep_rows)} -> {ep_path}")
    print(f"report -> {out_dir / 'paired_probe_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
