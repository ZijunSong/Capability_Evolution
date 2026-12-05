#!/usr/bin/env python3
"""ALFWorld 27B round-B1 paired runtime probe (plan v2 §4.2, §7.3).

Fixed round-start model M_0 (base 27B, NO adapter) + compiled B1 runtime
banks, paired by (task, seed) on a frozen dev panel:

  R   = banks/round_20261202/round_b1_residual   (finish_clear_pending scope
        REMOVED — before_finish returns the runtime-neutral pass there)
  R+q = banks/round_20261202/round_b1_full       (champion delegate on BOTH
        scopes — the capability's runtime duty is the champion's original
        gate behavior, copied verbatim by the bank builder)

smoke additionally runs the E1 champion bank itself (parity arm).  Plan
§4.2 requires that with both owners enabled the gate's pass/intercept/
verifier behavior matches the champion; with identical state init and
verbatim-identical logic plus identical per-episode RNG (same panel seed
namespace, same worker partition) the parity claim is EXACT per-task
equality — value, won, final_reward, n_commands, n_decisions and the whole
action/kind step sequence.  component_errors must be empty on every arm
(a swallowed hook error silently changes behavior — round-line rule #1).

Outputs (plan v2 §7.3, limited to what bank-mode eval JSONs honestly carry):
  <out>/episode_probe.jsonl       one row per (task, seed, arm)
  <out>/paired_probe_report.json  fingerprints + paired stats + parity + audit

Known metering blind spots (recorded, not hidden):
  * the gate's auxiliary verification "YES" (allowed) path emits NO event, so
    per-episode aux counts are a LOWER bound: "Auxiliary verification
    indicates task is not complete." block reasons are visible, aux-YES
    passes are not; extra_llm_calls in eval JSONs comes from trace events
    (shadow/teacher calls), NOT from component call_model metering.
  * capability_applies() per-decision trigger density is a training-side
    (teacher) instrument; this round probe reports episode-level outcomes
    only (plan §4.4 keeps the single-step replay separate).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")

BANKS = {
    "residual": RSI_ROOT / "banks/round_20261202/round_b1_residual",
    "full": RSI_ROOT / "banks/round_20261202/round_b1_full",
    "champion": RSI_ROOT
    / "runs/e1_alfworld_27b_r5/candidates/"
    / "83ae9fdf670c70bd7cfbcc8a908d6a67309574d5735cc645f7a1d7b8e5d94bf8/bank",
}

PANELS_JSON = RSI_ROOT / "runs/round_20261202/panels/round_20261202_panels.json"

BASE_POLICY_DIGEST_PREFIX = "944c658d"  # base 27B policy identity (M_0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def step_seq(steps: list) -> list:
    """(kind, action-or-obs-head) sequence used for exact trace comparison."""
    out = []
    for st in steps or []:
        out.append(
            [
                st.get("kind"),
                st.get("action") if st.get("action") is not None else st.get("obs_head"),
                st.get("order"),
            ]
        )
    return out


def finish_block_reasons(steps: list) -> list:
    reasons = []
    for st in steps or []:
        if st.get("kind") != "error":
            continue
        head = str(st.get("obs_head") or "")
        if head.startswith("finish blocked:"):
            reasons.append(head.split("finish blocked:", 1)[1].strip())
    return reasons


def per_task_rows(arm: str, seed: int, res: dict) -> list:
    rows = []
    inner = res["result"]
    for tid, tv in inner["per_task"].items():
        det = tv.get("details", {}) or {}
        rows.append(
            {
                "task_id": tid,
                "seed": seed,
                "arm": arm,
                "bank_digest": res.get("bank_digest"),
                "policy_digest": tv.get("policy_digest") or res.get("policy_digest"),
                "value": tv.get("value"),
                "won": det.get("won"),
                "final_reward": det.get("final_reward"),
                "n_commands": det.get("n_commands"),
                "n_decisions": tv.get("n_decisions"),
                "component_errors": tv.get("component_errors") or {},
                "finish_block_reasons": finish_block_reasons(tv.get("steps")),
                "n_steps": len(tv.get("steps") or []),
            }
        )
    return rows


def block_reason_hist(rows: list) -> dict:
    hist: dict[str, int] = {}
    for r in rows:
        for reason in r["finish_block_reasons"]:
            key = reason[:120]
            hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: -kv[1]))


def paired_stats(rows_by_key: dict, arm_a: str, arm_b: str, seed: int) -> dict:
    """Paired delta arm_b − arm_a over shared task ids (plan §4.2)."""
    a = {r["task_id"]: r for r in rows_by_key[(arm_a, seed)]}
    b = {r["task_id"]: r for r in rows_by_key[(arm_b, seed)]}
    shared = sorted(set(a) & set(b))
    deltas = []
    bad_to_good, good_to_bad, ties = [], [], 0
    for tid in shared:
        d = (b[tid]["value"] or 0.0) - (a[tid]["value"] or 0.0)
        deltas.append({"task_id": tid, "delta": d,
                       "cmd_delta": (b[tid]["n_commands"] or 0) - (a[tid]["n_commands"] or 0)})
        if d > 0:
            bad_to_good.append(tid)
        elif d < 0:
            good_to_bad.append(tid)
        else:
            ties += 1
    vals = [d["delta"] for d in deltas]
    return {
        "seed": seed,
        "arm_baseline": arm_a,
        "arm_treatment": arm_b,
        "n_paired": len(shared),
        "mean_delta_pp": round(100.0 * statistics.fmean(vals), 3) if vals else None,
        "n_bad_to_good": len(bad_to_good),
        "n_good_to_bad": len(good_to_bad),
        "n_tie": ties,
        "bad_to_good_tasks": bad_to_good,
        "good_to_bad_tasks": good_to_bad,
        "per_task": deltas,
    }


def parity_check(rows_by_key: dict, seeds: list) -> dict:
    """champion vs full EXACT equality (smoke only; champion arm required)."""
    mismatches = []
    checked = 0
    for seed in seeds:
        ch = {r["task_id"]: r for r in rows_by_key.get(("champion", seed), [])}
        fu = {r["task_id"]: r for r in rows_by_key.get(("full", seed), [])}
        for tid in sorted(set(ch) & set(fu)):
            checked += 1
            c, f = ch[tid], fu[tid]
            diffs = []
            for field in ("value", "won", "final_reward", "n_commands", "n_decisions"):
                if c.get(field) != f.get(field):
                    diffs.append(f"{field}: champion={c.get(field)} full={f.get(field)}")
            if c.get("_steps_seq") != f.get("_steps_seq"):
                diffs.append("step sequence differs")
            if diffs:
                mismatches.append({"task_id": tid, "seed": seed, "diffs": diffs})
    return {"checked_pairs": checked, "mismatches": mismatches,
            "verdict": "PASS" if (checked > 0 and not mismatches) else
                       ("FAIL" if mismatches else "NOT_RUN")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="runtime eval cfg yaml")
    ap.add_argument("--mode", choices=("smoke", "formal"), required=True)
    ap.add_argument("--panel", default=None,
                    help="dev panel role (default: probe_dev smoke / decision_dev formal)")
    ap.add_argument("--max-tasks", type=int, default=0, help="0 = full panel")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--arms", nargs="+", choices=sorted(BANKS), default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mode = args.mode
    panel = args.panel or ("probe_dev" if mode == "smoke" else "decision_dev")
    seeds = args.seeds or ([42] if mode == "smoke" else [42, 123])
    arms = args.arms or (["residual", "full", "champion"] if mode == "smoke"
                         else ["residual", "full"])
    cap = args.max_tasks or 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from rsi.config import load_config
    from rsi.evaluation.service import run_eval

    cfg = load_config(str(args.config))

    panels = json.load(open(PANELS_JSON))
    panel_ids = list(panels["panels"][panel]["task_ids"])
    if cap:
        panel_ids = panel_ids[:cap]
    print(f"[probe] mode={mode} panel={panel} expected_tasks={len(panel_ids)} "
          f"seeds={seeds} arms={arms}", flush=True)

    rows_by_key: dict = {}
    eval_files: dict = {}
    for seed in seeds:
        for arm in arms:
            bank = BANKS[arm]
            assert bank.is_dir(), f"bank missing: {bank}"
            t0 = time.time()
            res = run_eval(
                cfg,
                harness="bank",
                bank_ref=str(bank),
                split=panel,
                seed=seed,
                max_per_domain=(cap or None),
                expected_task_ids=set(panel_ids),
                write=True,
            )
            if not res.get("ok"):
                print(f"FATAL: eval arm={arm} seed={seed} not ok: "
                      f"{json.dumps(res, default=str)[:800]}", file=sys.stderr)
                return 2
            rows = per_task_rows(arm, seed, res)
            for r in rows:
                tv = res["result"]["per_task"][r["task_id"]]
                r["_steps_seq"] = step_seq(tv.get("steps"))
            rows_by_key[(arm, seed)] = rows
            inner = res["result"]
            c = inner["costs"]
            print(f"[probe] arm={arm} seed={seed} n={c['n_tasks']} "
                  f"success={c['task_success']} "
                  f"macro={inner['suite']['macro_score']:.4f} "
                  f"extra_llm={c['extra_llm_calls']} "
                  f"bank={str(res.get('bank_digest'))[:8]} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    # ---- hard identity gates -------------------------------------------------
    problems = []
    for (arm, seed), rows in rows_by_key.items():
        got = {r["task_id"] for r in rows}
        if got != set(panel_ids):
            problems.append(f"coverage mismatch arm={arm} seed={seed}: "
                            f"missing={sorted(set(panel_ids) - got)[:4]} "
                            f"extra={sorted(got - set(panel_ids))[:4]}")
        for r in rows:
            if r["component_errors"]:
                problems.append(f"component_errors arm={arm} seed={seed} "
                                f"task={r['task_id']}: {r['component_errors']}")
            pd = str(r["policy_digest"] or "")
            if pd and not pd.startswith(BASE_POLICY_DIGEST_PREFIX):
                problems.append(f"policy identity arm={arm} seed={seed} "
                                f"task={r['task_id']}: {pd} != base {BASE_POLICY_DIGEST_PREFIX}")
    if problems:
        print("FATAL: identity gates failed:", *problems, sep="\n  ", file=sys.stderr)
        report_failed = {"ok": False, "problems": problems,
                         "mode": mode, "panel": panel, "seeds": seeds, "arms": arms}
        (out / "paired_probe_report.json").write_text(
            json.dumps(report_failed, indent=1, ensure_ascii=False))
        return 2

    # ---- episode_probe.jsonl -------------------------------------------------
    probe_rows = []
    for (arm, seed) in sorted(rows_by_key, key=lambda k: (k[1], k[0])):
        for r in rows_by_key[(arm, seed)]:
            row = {k: v for k, v in r.items() if k != "_steps_seq"}
            probe_rows.append(row)
    probe_fp = out / "episode_probe.jsonl"
    with open(probe_fp, "w") as f:
        for row in probe_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- paired stats --------------------------------------------------------
    per_seed = []
    for seed in seeds:
        per_seed.append(paired_stats(rows_by_key, "residual", "full", seed))

    # pooled across seeds (task-seed pairs are the unit)
    pooled_deltas = []
    for s in per_seed:
        pooled_deltas.extend(d["delta"] for d in s["per_task"])
    pooled = {
        "n_pairs": len(pooled_deltas),
        "mean_delta_pp": round(100.0 * statistics.fmean(pooled_deltas), 3)
        if pooled_deltas else None,
        "n_bad_to_good": sum(s["n_bad_to_good"] for s in per_seed),
        "n_good_to_bad": sum(s["n_good_to_bad"] for s in per_seed),
    }

    # ---- overhead / audit ----------------------------------------------------
    overhead = {}
    for arm in arms:
        arm_rows = [r for (a, _), rows in rows_by_key.items() if a == arm for r in rows]
        cmds = [r["n_commands"] or 0 for r in arm_rows]
        overhead[arm] = {
            "n_episodes": len(arm_rows),
            "task_success": sum(1 for r in arm_rows if (r["value"] or 0) > 0),
            "n_commands_mean": round(statistics.fmean(cmds), 2) if cmds else None,
            "n_commands_median": statistics.median(cmds) if cmds else None,
            "finish_block_reason_hist": block_reason_hist(arm_rows),
        }

    eval_table = []
    for seed in seeds:
        for arm in arms:
            rows = rows_by_key[(arm, seed)]
            eval_table.append({
                "arm": arm, "seed": seed,
                "n": len(rows),
                "success": sum(1 for r in rows if (r["value"] or 0) > 0),
                "success_rate_pp": round(100.0 * sum(1 for r in rows if (r["value"] or 0) > 0)
                                         / max(len(rows), 1), 2),
            })

    # ---- parity --------------------------------------------------------------
    parity = parity_check(rows_by_key, seeds) if "champion" in arms else \
        {"checked_pairs": 0, "mismatches": [],
         "verdict": "NOT_RUN (no champion arm; established in smoke r1)"}

    # ---- fingerprints --------------------------------------------------------
    fingerprints = {
        "panels_json_sha256": sha256_file(PANELS_JSON),
        "panels_digest": panels.get("digest"),
        "panel_role": panel,
        "panel_expected_tasks": len(panel_ids),
        "seeds": seeds,
        "arms": arms,
        "banks": {a: {"path": str(BANKS[a]),
                      "manifest_sha256": sha256_file(BANKS[a] / "manifest.json")}
                  for a in arms},
        "cfg_path": str(args.config),
        "mode": mode,
    }

    report = {
        "ok": True,
        "mode": mode,
        "panel": panel,
        "seeds": seeds,
        "arms": arms,
        "pre_registration": {
            "source": "HarnessOPD_RSI_Code_and_Experiment_Plan_v2.md §4.2",
            "question": ("does the finish_clear_pending runtime scope (champion "
                         "delegate) carry explainable full-episode value on the "
                         "round-start model M_0, at acceptable verifier overhead?"),
            "training_entry_rule": ("paired direction consistent across seeds AND "
                                    "pooled delta >= 0 AND no pathological overhead "
                                    "amplification (finish-block / n_commands blowup) "
                                    "-> candidate qualifies for the B1 three-arm "
                                    "training queue; otherwise record the negative "
                                    "with episode-level forensics"),
            "main_metric": "official task_success, paired by (task, seed)",
        },
        "eval_table": eval_table,
        "paired_per_seed": per_seed,
        "paired_pooled": pooled,
        "overhead": overhead,
        "parity": parity,
        "metering_notes": [
            "aux-YES (allowed) gate calls emit no event: visible block reasons "
            "are a LOWER bound of aux usage",
            "extra_llm_calls in eval JSONs meters trace-event LLM calls "
            "(shadow/teacher), NOT component call_model — recorded for "
            "completeness, not used as the verifier readout",
        ],
        "fingerprints": fingerprints,
        "artifacts": {"episode_probe": str(probe_fp),
                      "report": str(out / "paired_probe_report.json")},
    }
    (out / "paired_probe_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False))

    print(json.dumps({"ok": True, "pooled": pooled,
                      "parity": parity["verdict"],
                      "report": str(out / "paired_probe_report.json"),
                      "episode_probe": str(probe_fp)}, indent=2), flush=True)
    if mode == "smoke" and parity["verdict"] != "PASS":
        print("FATAL: smoke requires champion≡full parity PASS", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
