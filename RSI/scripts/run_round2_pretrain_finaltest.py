#!/usr/bin/env python3
"""ALFWorld 27B round-B2 PRE-TRAINING final_test (iter2 teacher role) — driver.

工作流 B of docs/alfworld_round2_harness_evolution_27B_20261208.md: the iter2
BEFORE-training physical on the SAME panel as round-B1's final-test alignment
line, so the numbers sit side-by-side with the round-1 table:

  S2_MIN  : iter2 student-before = M_1 (C adapter) + minimal  — NOT re-run;
            REUSED from the formal C_MIN artifacts of the 12-08 alignment line
            (same stack songzijun-cto:3050749, same seeds 42/123/2024), with
            identity re-gates on load (worker face 0d6e646c / bank 1beba6d6 /
            n=134 / per-task rows present).  Rationale: the residual bank is
            PROVEN inert for M_1 (0/134 x 3 seeds bit-identical), so the
            deployment face adds no information over S2_MIN.
  T2_E2   : iter2 teacher-before = M_1 + E_2 bank — NEW evals (3 seeds).

Paired reading: T2_E2 − S2_MIN per seed + pooled 10k task-level bootstrap
(seed 20261207 convention).  No §7.1 gates here — this is a physical, not a
promotion decision; §4.3.3 adoption was already decided inside the evolution.

Panel byte-comparability: split manifest = data/splits/e1_alfworld_v2_confirm
.json (THE alignment manifest), final_test 134 × seeds 42/123/2024.

Identity (fail-loud before any episode):
  base face 944c658d… / C worker face 0d6e646c… (reload-verified) /
  C adapter 905cf2b7… / minimal 1beba6d6… ; E_2 digest discovered at load
  and recorded (no frozen prefix — it is the NEW artifact of this round).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")

C_EXPORT = RSI_ROOT / "runs/round_b1_27b_20261202_r1_armc/train/export"
S2MIN_GLOBS = [
    # canonical merged namespace first, per-seed split namespaces as fallback
    "runs/eval_round_b1_finaltest_align_27b_formal/eval/"
    "eval_final_test_minimal_1beba6d6_*_0d6e646c1548ea4a.json",
    "runs/eval_round_b1_finaltest_align_27b_formal_s*/eval/"
    "eval_final_test_minimal_1beba6d6_*_0d6e646c1548ea4a.json",
]
FROZEN = {
    "base": "944c658d",
    "C_worker": "0d6e646c",
    "C_adapter": "905cf2b7",
    "minimal": "1beba6d6",
}
S2MIN_SEEDS = [42, 123, 2024]

BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 20261207


def finish_block_reasons(steps: list) -> list:
    reasons = []
    for st in steps or []:
        if st.get("kind") != "error":
            continue
        head = str(st.get("obs_head") or "")
        if head.startswith("finish blocked:"):
            reasons.append(head.split("finish blocked:", 1)[1].strip())
    return reasons


def per_task_rows(cell: str, seed: int, res: dict, bank_digest: str | None = None) -> list:
    rows = []
    inner = res["result"]
    for tid, tv in inner["per_task"].items():
        det = tv.get("details", {}) or {}
        rows.append({
            "task_id": tid,
            "seed": seed,
            "cell": cell,
            "bank_digest": bank_digest if bank_digest is not None else res.get("bank_digest"),
            "policy_digest": tv.get("policy_digest") or res.get("policy_digest"),
            "value": tv.get("value"),
            "won": det.get("won"),
            "final_reward": det.get("final_reward"),
            "n_commands": det.get("n_commands"),
            "n_decisions": tv.get("n_decisions"),
            "component_errors": tv.get("component_errors") or {},
            "finish_block_reasons": finish_block_reasons(tv.get("steps")),
            "n_steps": len(tv.get("steps") or []),
        })
    return rows


def paired_delta(base_rows: list, treat_rows: list) -> dict:
    b = {r["task_id"]: r for r in base_rows}
    t = {r["task_id"]: r for r in treat_rows}
    shared = sorted(set(b) & set(t))
    per_task, b2g, g2b, ties = [], [], [], 0
    for tid in shared:
        d = (t[tid]["value"] or 0.0) - (b[tid]["value"] or 0.0)
        per_task.append({"task_id": tid, "delta": d,
                         "cmd_delta": (t[tid].get("n_commands") or 0)
                                      - (b[tid].get("n_commands") or 0)})
        if d > 0:
            b2g.append(tid)
        elif d < 0:
            g2b.append(tid)
        else:
            ties += 1
    return {"per_task": per_task, "n_paired": len(shared),
            "n_bad_to_good": len(b2g), "n_good_to_bad": len(g2b), "n_tie": ties}


def bootstrap_ci(per_task: list, n: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict:
    vals = [d["delta"] for d in per_task]
    if not vals:
        return {"lo_pp": None, "hi_pp": None}
    rng = random.Random(seed)
    m = len(vals)
    means = []
    for _ in range(n):
        means.append(statistics.fmean(vals[rng.randrange(m)] for _ in range(m)))
    means.sort()
    lo = means[int(0.025 * (n - 1))]
    hi = means[int(0.975 * (n - 1))]
    return {"lo_pp": round(100.0 * lo, 3), "hi_pp": round(100.0 * hi, 3)}


def comparison(rows_by_key: dict, seeds: list) -> dict:
    """T2_E2 − S2_MIN per seed + pooled (fixed pre-registered bootstrap RNG)."""
    per_seed = []
    for s in seeds:
        pr = paired_delta(rows_by_key[("S2_MIN", s)], rows_by_key[("T2_E2", s)])
        vals = [d["delta"] for d in pr["per_task"]]
        per_seed.append({
            "seed": s, **{k: pr[k] for k in ("n_paired", "n_bad_to_good", "n_good_to_bad", "n_tie")},
            "mean_delta_pp": round(100.0 * statistics.fmean(vals), 3) if vals else None,
            "bootstrap": bootstrap_ci(pr["per_task"], seed=BOOTSTRAP_SEED + s),
            "per_task": pr["per_task"],
        })
    pooled_pt = [d for s in per_seed for d in s["per_task"]]
    vals = [d["delta"] for d in pooled_pt]
    return {
        "baseline": "S2_MIN", "treatment": "T2_E2",
        "per_seed": per_seed,
        "pooled": {
            "n_pairs": len(pooled_pt),
            "mean_delta_pp": round(100.0 * statistics.fmean(vals), 3) if vals else None,
            "n_bad_to_good": sum(s["n_bad_to_good"] for s in per_seed),
            "n_good_to_bad": sum(s["n_good_to_bad"] for s in per_seed),
            "bootstrap": bootstrap_ci(pooled_pt, seed=BOOTSTRAP_SEED),
        },
    }


def _load_s2min_reference(seeds: list, panel: str) -> dict:
    """Load + re-gate the S2_MIN formal artifacts (identity must STILL hold)."""
    rows_by_seed: dict = {}
    stats_by_seed: dict = {}
    used_files: dict = {}
    for s in seeds:
        found = None
        for g in S2MIN_GLOBS:
            for f in sorted(RSI_ROOT.glob(g)):
                art = json.load(open(f))
                if art.get("seed") != s:
                    continue
                found = (f, art)
                break
            if found:
                break
        if not found:
            raise SystemExit(f"FATAL: S2_MIN reference artifact missing for seed {s} "
                             f"(searched {S2MIN_GLOBS})")
        f, art = found
        # identity re-gates
        assert str(art.get("policy_digest") or "").startswith(FROZEN["C_worker"]), \
            f"S2_MIN ref s{s}: policy face {str(art.get('policy_digest'))[:8]} != {FROZEN['C_worker']}"
        assert str(art.get("bank_digest") or "").startswith(FROZEN["minimal"]), \
            f"S2_MIN ref s{s}: bank face mismatch"
        assert art.get("split") == panel, f"S2_MIN ref s{s}: split {art.get('split')} != {panel}"
        inner = art["result"]
        n = inner["costs"]["n_tasks"]
        if n != 134:
            raise SystemExit(f"FATAL: S2_MIN ref s{s}: n_tasks {n} != 134")
        rows = per_task_rows("S2_MIN", s, art, bank_digest=str(art.get("bank_digest")))
        if len(rows) != 134:
            raise SystemExit(f"FATAL: S2_MIN ref s{s}: per-task rows {len(rows)} != 134")
        rows_by_seed[s] = rows
        stats_by_seed[s] = {
            "seed": s,
            "macro_score": inner["suite"]["macro_score"],
            "n_tasks": n,
            "resumed_from": str(f),
        }
        used_files[s] = str(f)
    m = [stats_by_seed[s]["macro_score"] for s in seeds]
    stats = {
        "harness": "minimal",
        "bank_digest": FROZEN["minimal"],
        "policy_digest": FROZEN["C_worker"],
        "reused": True,
        "per_seed": [stats_by_seed[s] for s in seeds],
        "mean": statistics.fmean(m),
        "std_sample": statistics.stdev(m) if len(m) > 1 else 0.0,
        "std_population": statistics.pstdev(m) if len(m) > 1 else 0.0,
    }
    return {"rows": rows_by_seed, "stats": stats, "used_files": used_files}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=("smoke", "formal"), required=True)
    ap.add_argument("--panel", default="final_test")
    ap.add_argument("--max-tasks", type=int, default=0, help="smoke cap (0 = no cap)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--e2-bank", required=True,
                    help="E_2 bank ref (bank dir or champion JSON with bank_dir)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    mode = args.mode
    panel = args.panel
    seeds = args.seeds or ([42] if mode == "smoke" else list(S2MIN_SEEDS))
    cap = args.max_tasks or 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from rsi.config import load_config
    from rsi.evaluation.service import resolve_bank, run_eval

    cfg = load_config(str(args.config))

    # ---- identity sources (fail-loud BEFORE any eval) ----
    from rsi.providers.factory import policy_identity_digest
    base_id = str(policy_identity_digest(cfg))
    assert base_id.startswith(FROZEN["base"]), \
        f"base policy {base_id[:8]} != frozen M_0 {FROZEN['base']}"
    print(f"[r2final] base face …{base_id[:8]} (M_0) ok", flush=True)

    import torch

    from rsi.training.lora import adapter_digest
    art = json.load(open(C_EXPORT / "policy_artifact.json"))
    inner = art.get("artifact", art)
    c_export_adig = str(inner.get("adapter_digest") or art.get("adapter_digest") or "")
    assert (C_EXPORT / "adapter.pt").is_file(), f"C adapter missing: {C_EXPORT}"
    assert str(inner.get("parent_policy_id") or "").startswith(FROZEN["base"]), \
        f"C export parent != M_0"
    state = torch.load(C_EXPORT / "adapter.pt", map_location="cpu", weights_only=False)
    c_adig = str(adapter_digest(state))
    assert c_adig == c_export_adig and c_adig.startswith(FROZEN["C_adapter"]), \
        f"C adapter reload {c_adig[:8]} broken"
    c_worker_id = hashlib.sha256(f"{base_id}|{c_adig}".encode()).hexdigest()
    assert c_worker_id.startswith(FROZEN["C_worker"]), \
        f"C worker face {c_worker_id[:8]} != frozen {FROZEN['C_worker']}"
    print(f"[r2final] C worker face …{c_worker_id[:8]} ok (adapter …{c_adig[:8]})", flush=True)

    # E_2 bank — discovered identity, recorded (the round's NEW artifact)
    e2 = resolve_bank("bank", str(args.e2_bank))
    e2_id = str(e2.bank_digest)
    n_e2_components = len(e2.components)
    print(f"[r2final] E_2 bank …{e2_id[:8]} components={n_e2_components}", flush=True)

    # S2_MIN reference (reuse, re-gated)
    ref = _load_s2min_reference(seeds, panel)
    print(f"[r2final] S2_MIN reference loaded: "
          + " ".join(f"s{s}={100 * ref['stats']['per_seed'][i]['macro_score']:.2f}"
                     for i, s in enumerate(seeds)), flush=True)

    # ---- freshness / resume pre-flight (T2_E2 only) ----
    runs_root = Path(str(cfg.resolve_path(str(cfg.section("execution").get("runs_root", "runs")))))
    eval_dir = runs_root / cfg.campaign_id / "eval"
    stale = []
    resumed_rows: dict = {}
    resumed_stats: dict = {}
    for s in seeds:
        tag = f"{panel}_bank_{e2_id[:8]}_{s}_{c_worker_id[:16]}"
        fp = eval_dir / f"eval_{tag}.json"
        if not fp.exists():
            continue
        if not args.resume:
            stale.append(str(fp))
            continue
        a = json.load(open(fp))
        assert str(a.get("policy_digest") or "").startswith(FROZEN["C_worker"]), \
            f"resume T2_E2/s{s}: policy face mismatch in {fp.name}"
        assert str(a.get("bank_digest") or "").startswith(e2_id[:8]), \
            f"resume T2_E2/s{s}: bank face mismatch in {fp.name}"
        assert a.get("seed") == s and a.get("split") == panel, \
            f"resume T2_E2/s{s}: seed/split mismatch"
        resumed_rows[("T2_E2", s)] = per_task_rows("T2_E2", s, a, bank_digest=e2_id)
        resumed_stats[("T2_E2", s)] = {
            "seed": s,
            "macro_score": a["result"]["suite"]["macro_score"],
            "n_tasks": a["result"]["costs"]["n_tasks"],
            "resumed_from": fp.name,
        }
    if stale:
        print("FATAL: stale T2_E2 outputs — archive the namespace or rerun with --resume:",
              *stale, sep="\n  ", file=sys.stderr)
        return 2
    if resumed_rows:
        print(f"[r2final] RESUME: {len(resumed_rows)} T2_E2 pairs restored", flush=True)

    if args.dry_run:
        pf = {"ok": True, "dry_run": True, "panel": panel, "seeds": seeds,
              "cap_per_domain": cap, "base_face": base_id,
              "c_worker_face": c_worker_id, "c_adapter": c_adig,
              "e2_bank_digest": e2_id, "e2_components": n_e2_components,
              "s2min_used_files": ref["used_files"],
              "eval_dir": str(eval_dir), "stale": stale}
        (out / "preflight.json").write_text(json.dumps(pf, indent=1))
        print("[r2final] DRY-RUN pre-flight PASS — no episodes run", flush=True)
        return 0

    # ---- eval: T2_E2 over seeds ----
    rows_by_key: dict = {("S2_MIN", s): ref["rows"][s] for s in seeds}
    rows_by_key.update(resumed_rows)
    cell_stats: dict = {}
    t_start = time.time()
    st = {"harness": "bank", "bank_digest": e2_id, "policy_digest": c_worker_id,
          "per_seed": list(resumed_stats.values())}
    for seed in seeds:
        if ("T2_E2", seed) in resumed_rows:
            print(f"[r2final] T2_E2 seed={seed} RESUMED "
                  f"macro={resumed_stats[('T2_E2', seed)]['macro_score']:.4f}", flush=True)
            continue
        os.environ["RSI_POLICY_ADAPTER"] = str(C_EXPORT)
        t0 = time.time()
        res = run_eval(
            cfg,
            harness="bank",
            bank_ref=str(args.e2_bank),
            split=panel,
            seed=seed,
            max_per_domain=(cap or None),
            expected_policy_digest=c_worker_id,
            expected_bank_digest=e2_id,
            write=True,
        )
        os.environ.pop("RSI_POLICY_ADAPTER", None)
        if not res.get("ok"):
            print(f"FATAL: T2_E2 seed={seed} not ok: "
                  f"{json.dumps(res, default=str)[:800]}", file=sys.stderr)
            return 2
        rows_by_key[("T2_E2", seed)] = per_task_rows("T2_E2", seed, res, bank_digest=e2_id)
        c = res["result"]["costs"]
        st["per_seed"].append({
            "seed": seed,
            "macro_score": res["result"]["suite"]["macro_score"],
            "n_tasks": c["n_tasks"],
            "extra_llm_calls": c.get("extra_llm_calls"),
            "elapsed_s": round(time.time() - t0),
        })
        print(f"[r2final] T2_E2 seed={seed} n={c['n_tasks']} "
              f"success={c['task_success']} "
              f"macro={res['result']['suite']['macro_score']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    m = [r["macro_score"] for r in st["per_seed"]]
    st["mean"] = statistics.fmean(m)
    st["std_sample"] = statistics.stdev(m) if len(m) > 1 else 0.0
    st["std_population"] = statistics.pstdev(m) if len(m) > 1 else 0.0
    cell_stats["T2_E2"] = st
    cell_stats["S2_MIN"] = ref["stats"]

    # ---- identity gates ----
    problems = []
    task_sets = {}
    for (cell, seed), rows in rows_by_key.items():
        expect_prefix = c_worker_id[:8]  # both cells carry M_1
        task_sets[(cell, seed)] = {r["task_id"] for r in rows}
        for r in rows:
            if r["component_errors"]:
                problems.append(f"component_errors cell={cell} seed={seed} task={r['task_id']}")
            pd = str(r["policy_digest"] or "")
            if pd and not pd.startswith(expect_prefix):
                problems.append(f"policy identity cell={cell} seed={seed} "
                                f"task={r['task_id']}: {pd[:8]} != {expect_prefix}")
        if mode == "formal" and len(rows) != 134:
            problems.append(f"n_tasks cell={cell} seed={seed}: {len(rows)} != 134")
    ref_set = task_sets.get(("S2_MIN", seeds[0]))
    if mode == "formal":
        for k, ts in task_sets.items():
            if ref_set is not None and ts != ref_set:
                problems.append(f"task coverage {k}: differs from S2_MIN reference "
                                f"(missing={sorted(ref_set - ts)[:4]} extra={sorted(ts - ref_set)[:4]})")
    if problems:
        print("FATAL: identity gates failed:", *problems[:20], sep="\n  ", file=sys.stderr)

    # ---- artifacts ----
    ep_fp = out / "episode_round2_pretrain_finaltest.jsonl"
    with open(ep_fp, "w") as f:
        for (cell, seed) in sorted(rows_by_key, key=lambda k: (k[1], k[0])):
            for r in rows_by_key[(cell, seed)]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    paired = {"T2_E2_vs_S2_MIN": comparison(rows_by_key, seeds)}

    rep = {
        "ok": not problems,
        "problems": problems[:50],
        "mode": mode,
        "panel": panel,
        "n_tasks_per_cell": 134 if mode == "formal" else (cap or None),
        "seeds": seeds,
        "cap_per_domain": cap,
        "cell_stats": cell_stats,
        "paired": paired,
        "fingerprints": {
            "base_policy_face": base_id,
            "c_worker_face": c_worker_id,
            "c_adapter_digest": c_adig,
            "c_export": str(C_EXPORT),
            "e2_bank_digest": e2_id,
            "e2_bank_ref": str(args.e2_bank),
            "e2_components": n_e2_components,
            "s2min_source_files": ref["used_files"],
            "split_manifest": str(cfg.section("suite").get("split_manifest")),
            "runtime_cfg": str(args.config),
            "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
            "episode_rows": str(ep_fp),
        },
    }
    rp = out / "round2_pretrain_finaltest_report.json"
    rp.write_text(json.dumps(rep, indent=1, ensure_ascii=False))

    print(f"[r2final] done in {(time.time() - t_start) / 60:.0f}min, ok={rep['ok']}", flush=True)
    for c, s in cell_stats.items():
        print(f"  {c}: mean={100 * s['mean']:.2f}% +- {100 * s['std_sample']:.2f}% ("
              + " ".join(f"s{r['seed']}={100 * r['macro_score']:.2f}" for r in s["per_seed"])
              + ")", flush=True)
    p = paired["T2_E2_vs_S2_MIN"]["pooled"]
    print(f"  T2_E2 - S2_MIN: {p['mean_delta_pp']}pp "
          f"CI[{p['bootstrap']['lo_pp']},{p['bootstrap']['hi_pp']}] "
          f"b2g/g2b={p['n_bad_to_good']}/{p['n_good_to_bad']}", flush=True)
    print(f"report -> {rp}")
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
