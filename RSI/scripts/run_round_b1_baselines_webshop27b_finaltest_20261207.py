#!/usr/bin/env python3
"""WebShop 27B round-B1 baseline cells on the FINAL TEST panel (500 tasks).

User ask (2026-12-07 evening): "训练前的student和teacher在final test上的
测评结果有吗？没有就补一下" — the pre-training identities had never been
measured on the line's final_test role (all prior artifacts — adapteval
o5e2c acceptance, the four-cell baselines run — are decision_dev 96).

Two cells on the SAME frozen final_test panel (role `final_test`, 500 tasks,
manifest round_20261203_webshop_split.json), same official scorer, paired by
(task, seed), seeds {42, 123, 2024} (plan v2 line 38: "新的 final 评测使用
42/123/2024"):

    M_0    : no adapter + round_b1_residual (eba4106e), base 944c658d
             -> student BEFORE training (B1 parent)
    E_full : no adapter + residual+27bcal merged bank (5bccafbd)
             -> teacher BEFORE training, the FULL runtime harness E = R + q
                (plan v2 §7.0 line 113)

No cross-campaign adoption: no final_test artifacts exist for either
identity anywhere in this line (verified 2026-12-07 — the only final_test
artifacts under runs/ belong to the ALFWorld 1ep threearm campaign).
Own-campaign adopt (re-gated) is kept so platform retries resume instead
of re-paying finished panels.

This is a BASELINE readout — no pass/fail release rule.  Paired delta
(bootstrap 10k, seed 20261206, same instrument as the acceptance):

    E_full - M_0   full-harness gain over student-before on final_test

Hard gates carried over from the decision_dev baselines driver:
expected_policy_digest / expected_bank_digest identity refusal inside
run_eval; per-artifact component_errors must be zero; formal n=500.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")
sys.path.insert(0, str(RSI_ROOT / "src"))

BASE_POLICY = "944c658da474facea07e4ec3b89811cc6d028afcbdb9aee16d0f8823a2f622a9"

BANKS = {
    "M_0": {
        "ref": str(RSI_ROOT / "banks/webshop_round_20261203/round_b1_residual"),
        "digest": "eba4106e32d8631c",
        "adapter": None,
        "policy_worker": BASE_POLICY,
        "meaning": "student BEFORE training (parent, residual bank only)",
    },
    "E_full": {
        "ref": str(RSI_ROOT / "banks/webshop_round_20261203/round_b1_residual_plus_27bcal_20261207"),
        "digest": "5bccafbdac37c42d",
        "adapter": None,
        "policy_worker": BASE_POLICY,
        "meaning": "teacher BEFORE training (full runtime harness E = R + q)",
    },
    "T_R": {
        "ref": str(RSI_ROOT / "banks/webshop_round_20261203/round_b1_residual"),
        "digest": "eba4106e32d8631c",
        "adapter": str(RSI_ROOT / "runs/round_b2_webshop27b_20261207_r1/train/export"),
        "policy_worker": "d45e1e26ac52faf6aeb59021e4ffd4a3a46f2bfcb7172f63bfec44bae6f4682d",
        "meaning": "student AFTER B2 training (B2 export d257b2fd, pruned deploy: "
                   "adapter + residual bank; worker digest sha256(base|adapter_content) "
                   "= d45e1e26..., byte-verified formula, same identity as yvjzz)",
    },
}
CELL_ORDER = ("E_full", "M_0", "T_R")  # new merged bank first: fail fast
SPLIT = "final_test"
FORMAL_N = 500
BOOTSTRAP_SEED = 20261206
BOOTSTRAP_N = 10000

# Parallel-split support: FBASE_CELLS env restricts the cells this process
# runs (comma-separated subset of CELL_ORDER, e.g. "M_0").  Default (unset
# or "all") = both cells, the original single-job behavior.  Each split job
# MUST use its own campaign namespace (entry derives the suffix) — adopt is
# per-campaign, so split jobs never touch each other's artifacts.
_cell_filter = str(os.environ.get("FBASE_CELLS", "all")).strip()
if _cell_filter and _cell_filter.lower() != "all":
    _want = tuple(x.strip() for x in _cell_filter.split(",") if x.strip())
    assert _want, "FBASE_CELLS set but empty after parsing"
    assert set(_want) <= set(CELL_ORDER), f"FBASE_CELLS unknown cells: {_want}"
    CELL_ORDER = tuple(c for c in CELL_ORDER if c in _want)
    assert CELL_ORDER, "FBASE_CELLS filter selected no cells"

# Parallel-seed support: FBASE_SEEDS env restricts the seeds this process
# runs (comma-separated subset of 42,123,2024, e.g. "42").  Default (unset
# or "all") = all three seeds.  Seed-split jobs MUST use their own campaign
# namespace (entry derives the suffix) — same rule as FBASE_CELLS: adopt is
# per-campaign and the fresh-namespace archive guard must never see another
# split job's artifacts.  Smoke mode still forces [42] regardless.
ALL_SEEDS = (42, 123, 2024)
_seed_filter = str(os.environ.get("FBASE_SEEDS", "all")).strip()
if _seed_filter and _seed_filter.lower() != "all":
    _want_seeds = tuple(int(x.strip()) for x in _seed_filter.split(",") if x.strip())
    assert _want_seeds, "FBASE_SEEDS set but empty after parsing"
    assert set(_want_seeds) <= set(ALL_SEEDS), f"FBASE_SEEDS unknown seeds: {_want_seeds}"
    SEEDS = tuple(s for s in ALL_SEEDS if s in _want_seeds)
    assert SEEDS, "FBASE_SEEDS filter selected no seeds"
else:
    SEEDS = ALL_SEEDS

PAIRS = [
    ("E_full", "M_0", "full-harness gain over student-before on final_test"),
    ("T_R", "M_0", "B2 pruned-deploy gain over student-before on final_test"),
]


def log(msg: str) -> None:
    print(f"[ftbaselines {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def artifact_name(cell: str, seed: int) -> str:
    d = BANKS[cell]
    return f"eval_{SPLIT}_bank_{d['digest'][:8]}_{seed}_{d['policy_worker'][:16]}.json"


def re_gate(d: dict, cell: str, expect_n: int) -> str | None:
    """Return a rejection reason, or None when identity re-gates pass."""
    r = d.get("result", d)
    b = str(d.get("bank_digest", ""))
    p = str(d.get("policy_digest", ""))
    if not b.startswith(BANKS[cell]["digest"][:8]):
        return f"bank mismatch {b[:8]}"
    if not p.startswith(BANKS[cell]["policy_worker"][:16]):
        return f"policy mismatch {p[:8]}"
    rich = r.get("per_task") or {}
    if expect_n and len(rich) != expect_n:
        return f"n={len(rich)} != {expect_n}"
    errs = sum(len(v.get("component_errors") or []) for v in rich.values()
               if isinstance(v, dict))
    if errs:
        return f"component_errors={errs}"
    return None


def _archive(path: Path) -> None:
    ts = time.strftime("%Y%m%d_%H%M%S")
    dst = path.with_name(path.name.replace(".json", f"_stale_{ts}.json"))
    path.rename(dst)
    log(f"    archived -> {dst.name}")


def adopt_or_archive(path: Path, cell: str, seed: int, expect_n: int) -> dict | None:
    if not path.is_file():
        return None
    try:
        d = json.load(open(path))
    except Exception as e:
        log(f"  {cell} s{seed}: artifact unreadable ({e!r}) -> archive")
        _archive(path)
        return None
    reason = re_gate(d, cell, expect_n)
    if reason:
        log(f"  {cell} s{seed}: REJECT {reason} -> archive")
        _archive(path)
        return None
    log(f"  {cell} s{seed}: ADOPT existing artifact {path.name}")
    return d


def run_cell(cfg, campaign: str, cell: str, seed: int, expect_n: int) -> dict:
    from rsi.evaluation.service import run_eval

    d = BANKS[cell]
    # adopt: own campaign only (retry resume); NO cross-campaign adoption on
    # final_test — no prior artifacts exist for these identities.
    expected = RSI_ROOT / "runs" / campaign / "eval" / artifact_name(cell, seed)
    got = adopt_or_archive(expected, cell, seed, expect_n)
    if got is not None:
        return got

    log(f"  {cell} s{seed}: running panel (n={expect_n or 'full'}) ...")
    os.environ["RSI_PANEL_WORKERS"] = os.environ.get("RSI_PANEL_WORKERS", "8")
    if d["adapter"]:
        os.environ["RSI_POLICY_ADAPTER"] = d["adapter"]
        os.environ.pop("RSI_POLICY_ADAPTER_RANK", None)
        os.environ.pop("RSI_POLICY_ADAPTER_ALPHA", None)
        os.environ.pop("RSI_POLICY_ADAPTER_TARGETS", None)
    else:
        os.environ.pop("RSI_POLICY_ADAPTER", None)

    res = run_eval(
        cfg,
        harness="bank",
        bank_ref=d["ref"],
        split=SPLIT,
        seed=seed,
        max_per_domain=expect_n,
        expected_policy_digest=d["policy_worker"],
        expected_bank_digest=d["full_digest"],
        write=True,
    )
    return res


def cell_rows(d: dict) -> dict:
    r = d.get("result", d)
    out = {}
    for tid, e in r["per_task"].items():
        v = e.get("value") if isinstance(e, dict) else e
        out[tid] = float(v) if v is not None else 0.0
    return out


def wasted(d: dict) -> tuple[int, int]:
    r = d.get("result", d)
    w = t = 0
    for e in r["per_task"].values():
        if not isinstance(e, dict):
            continue
        t += e.get("n_decisions", 0)
        for s in e.get("steps") or []:
            if s.get("kind") == "error" and not s.get("action"):
                obs = (s.get("obs_head") or "") + (s.get("obs_tail") or "")
                if "invalid action format" in obs:
                    w += 1
    return w, t


def bootstrap_ci(deltas: list[float]) -> dict:
    mean = statistics.mean(deltas)
    rng = random.Random(BOOTSTRAP_SEED)
    means = []
    for _ in range(BOOTSTRAP_N):
        s = [deltas[rng.randrange(len(deltas))] for _ in deltas]
        means.append(statistics.mean(s))
    means.sort()
    lo = means[int(0.025 * (BOOTSTRAP_N - 1))]
    hi = means[int(0.975 * (BOOTSTRAP_N - 1))]
    return {
        "n_pairs": len(deltas),
        "mean_delta_pp": round(mean * 100, 3),
        "ci95_pp": [round(lo * 100, 3), round(hi * 100, 3)],
        "tasks_up": sum(1 for x in deltas if x > 0),
        "tasks_down": sum(1 for x in deltas if x < 0),
        "tasks_same": sum(1 for x in deltas if x == 0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["smoke", "formal"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tasks", type=int, default=0)
    args = ap.parse_args()

    from rsi.config import load_config

    cfg = load_config(args.config)
    campaign = str(cfg.raw.get("campaign_id"))
    seeds = [42] if args.mode == "smoke" else list(SEEDS)
    expect_n = args.max_tasks or None  # None = full role (500)

    # full-digest hard gate via the SAME loader the service uses
    from rsi.harness.loader import load_bank_ref

    for c in CELL_ORDER:
        full = load_bank_ref(BANKS[c]["ref"]).bank_digest
        assert full.startswith(BANKS[c]["digest"][:8]), (
            f"bank {c}: loader digest {full[:16]} != pinned {BANKS[c]['digest']}")
        BANKS[c]["full_digest"] = full
        log(f"bank {c}: {full[:16]} (pinned {BANKS[c]['digest']} ok)")
    eval_dir = RSI_ROOT / "runs" / campaign / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    log(f"ftbaselines {args.mode} campaign={campaign} split={SPLIT} seeds={seeds}")
    arts: dict[tuple[str, int], dict] = {}
    for cell in CELL_ORDER:
        for seed in seeds:
            arts[(cell, seed)] = run_cell(cfg, campaign, cell, seed, expect_n)

    # ---- per-artifact sanity + per-cell 3-run mean±std ----
    problems: list[str] = []
    rows = []
    summary: dict[str, dict] = {}
    for (cell, seed), d in sorted(arts.items()):
        r = d.get("result", d)
        dom = r["suite"]["domains"][0]
        rich = r.get("per_task", {})
        cr = r.get("costs", {})
        w, t = wasted(d)
        rows.append({
            "cell": cell, "seed": seed,
            "n": dom.get("n"), "score": dom.get("score"),
            "wasted": w, "decisions": t,
            "infra_failures": cr.get("infra_failures"),
            "model_failures": cr.get("model_failures"),
            "terminated": {},
        })
        for e in rich.values():
            if isinstance(e, dict):
                tr = e.get("terminated_reason")
                rows[-1]["terminated"][tr] = rows[-1]["terminated"].get(tr, 0) + 1
        if args.mode == "formal" and dom.get("n") != FORMAL_N:
            problems.append(f"{cell} s{seed}: n={dom.get('n')} != {FORMAL_N}")
        if cr.get("infra_failures") or cr.get("model_failures"):
            problems.append(f"{cell} s{seed}: infra/model failures")
        # pre-registered zero-tolerance gate (was only enforced on the adopt
        # path via re_gate — fresh runs with task_error@0 slipped through to
        # "succeed" dirty; TR s42/s123 on 2026-12-08 exposed the gap)
        errs = sum(len(v.get("component_errors") or []) for v in rich.values()
                   if isinstance(v, dict))
        if errs:
            problems.append(f"{cell} s{seed}: component_errors={errs}")
        log(f"  {cell} s{seed}: score={dom.get('score'):.4f} n={dom.get('n')} "
            f"wasted={w}/{t} term={rows[-1]['terminated']}")
    for cell in CELL_ORDER:
        sel = [r for r in rows if r["cell"] == cell]
        scores = [r["score"] for r in sel]
        if len(scores) >= 2:
            summary[cell] = {
                "scores_by_seed": {str(r["seed"]): round(r["score"], 4) for r in sel},
                "mean": round(statistics.mean(scores), 4),
                "std_ddof1": round(statistics.stdev(scores), 4),
                "n_runs": len(scores),
            }
            log(f"[SUMMARY] {cell}: mean={summary[cell]['mean']:.4f} "
                f"std={summary[cell]['std_ddof1']:.4f} over {len(scores)} seeds "
                f"({BANKS[cell]['meaning']})")

    # ---- paired attribution delta (no pass/fail rule) ----
    paired = []
    for win, lose, meaning in PAIRS:
        deltas: list[float] = []
        for seed in seeds:
            if (win, seed) not in arts or (lose, seed) not in arts:
                continue
            t = cell_rows(arts[(win, seed)])
            m = cell_rows(arts[(lose, seed)])
            if set(t) != set(m):
                problems.append(f"seed {seed}: task-set mismatch {win} vs {lose} "
                                f"({len(set(t) ^ set(m))} tasks differ)")
                continue
            deltas.extend(t[tid] - m[tid] for tid in t)
        if not deltas:
            continue
        b = bootstrap_ci(deltas)
        entry = {"pair": f"{win}-{lose}", "meaning": meaning, **b}
        paired.append(entry)
        log(f"[PAIRED] {win}-{lose} ({meaning}): mean={b['mean_delta_pp']:+.2f}pp "
            f"CI[{b['ci95_pp'][0]:+.2f},{b['ci95_pp'][1]:+.2f}] "
            f"up/down/same={b['tasks_up']}/{b['tasks_down']}/{b['tasks_same']} "
            f"(n={b['n_pairs']})")

    report: dict = {
        "mode": args.mode, "seeds": seeds, "split": SPLIT,
        "note": "baseline readout on final_test - no pass/fail release rule",
        "cells": {c: {"ref": BANKS[c]["ref"], "bank_digest": BANKS[c]["digest"],
                      "adapter": BANKS[c]["adapter"], "policy_worker": BANKS[c]["policy_worker"],
                      "meaning": BANKS[c]["meaning"]} for c in CELL_ORDER},
        "rows": rows, "summary": summary, "paired": paired,
    }
    report["ok"] = not problems
    report["problems"] = problems
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "baselines_report.json", "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    with open(out / "episode_baselines.jsonl", "w") as f:
        for (cell, seed), d in sorted(arts.items()):
            r = d.get("result", d)
            for tid, e in r["per_task"].items():
                v = e.get("value") if isinstance(e, dict) else e
                rec = {"cell": cell, "seed": seed, "task_id": tid,
                       "value": v, "policy_digest": d.get("policy_digest"),
                       "bank_digest": d.get("bank_digest"),
                       "config_digest": d.get("config_digest")}
                if isinstance(e, dict):
                    rec.update({
                        "n_decisions": e.get("n_decisions"),
                        "terminated_reason": e.get("terminated_reason"),
                        "success": e.get("success"),
                    })
                f.write(json.dumps(rec, sort_keys=True) + "\n")
    log(f"report -> {out}/baselines_report.json "
        f"(rows={sum(1 for _ in open(out / 'episode_baselines.jsonl'))})")
    if problems:
        log(f"PROBLEMS: {problems}")
        return 1
    log("ftbaselines OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
