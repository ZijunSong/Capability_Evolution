#!/usr/bin/env python3
"""WebShop 27B round-B1 (calibrated-overlay recipe) ADAPTER DEPLOYMENT ACCEPTANCE.

Pre-registered acceptance (main line doc §7, webshop_roundB doc §7 + this
line's doc iteration 32): the training car round_b1_webshop27b_20261204_r1
(21 steps, mean_r 0.42-0.70, health OK) produced adapter export
    policy_id  2be0edc337c2304a...   parent 944c658da474face... (= M_0)
    adapter    f551853df7dd6f42...
The §7 deployment acceptance asks ONE question:

    can the PRUNED deployment (trained adapter + residual bank, no runtime
    overlay) deliver episode performance non-inferior to the runtime
    harness it is meant to replace (parent + calibrated overlay bank)?

Two cells on the SAME panel (decision_dev 96, frozen manifest
round_20261203_webshop_split.json), same official scorer, paired by
(task, seed):

    T_R : RSI_POLICY_ADAPTER=train/export + harness=bank +
          bank=round_b1_residual (eba4106e...)          [pruned deploy]
    M_E : no adapter + harness=bank +
          bank=round_b1_overlay_27bcal_20261205 (8f5b7a4d...)  [runtime harness]

Acceptance rule (pre-registered): pooled paired delta T_R - M_E >= -2.0 pp
(bootstrap 10k fixed seed, 95% two-sided) -> PASS -> release H_1 = R_1
(pruned deploy); FAIL -> keep the runtime harness, record honestly.

Identity discipline (ALFWorld adapteval lesson): every run_eval call passes
expected_policy_digest (the EVAL-WORKER digest = sha256(base|adapter) for
the adapter cell, base id for M_E) and expected_bank_digest — hard refusal
inside the eval service on any mismatch.  Artifacts are adopted (not
re-run) across CloudML retries when identity re-gates pass, mirroring the
prose-eval r4 fix.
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

TRAIN_EXPORT = str(
    RSI_ROOT / "runs/round_b1_webshop27b_20261204_r1/train/export"
)
BANKS = {
    "T_R": {
        "ref": str(RSI_ROOT / "banks/webshop_round_20261203/round_b1_residual"),
        "digest": "eba4106e32d8631c",  # prefix; full digest enforced by service
        "adapter": TRAIN_EXPORT,
        "policy_worker": "1c787cb21ec50993aa058671569e44a466723059b8dec21a7fd5d1b6a4bdb5c0",
        "policy_export": "2be0edc337c2304a928a19d0d0fbb9293dfd7432e963047f30c74138dd683c22",
    },
    "M_E": {
        "ref": str(RSI_ROOT / "banks/webshop_round_20261203/round_b1_overlay_27bcal_20261205"),
        "digest": "8f5b7a4d37d1180e",
        "adapter": None,
        "policy_worker": "944c658da474facea07e4ec3b89811cc6d028afcbdb9aee16d0f8823a2f622a9",
        "policy_export": None,
    },
}
SPLIT = "decision_dev"
BOOTSTRAP_SEED = 20261206
BOOTSTRAP_N = 10000


def log(msg: str) -> None:
    print(f"[adapteval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def artifact_path(campaign: str, cell: str, seed: int) -> Path:
    """Deterministic artifact path for (cell, seed) — run_eval's own naming:
    eval_<split>_bank_<bank8>_<seed>_<policy16>.json."""
    d = BANKS[cell]
    name = (
        f"eval_{SPLIT}_bank_{d['digest'][:8]}_{seed}_{d['policy_worker'][:16]}.json"
    )
    return RSI_ROOT / "runs" / campaign / "eval" / name


def adopt_or_archive(path: Path, cell: str, seed: int, expect_n: int) -> dict | None:
    """Adopt an existing artifact only if its identity re-gates pass."""
    if not path.is_file():
        return None
    try:
        d = json.load(open(path))
    except Exception as e:
        log(f"  {cell} s{seed}: artifact unreadable ({e!r}) -> archive")
        return _archive(path)
    r = d.get("result", d)
    b = d.get("bank_digest", "")
    p = d.get("policy_digest", "")
    if not str(b).startswith(BANKS[cell]["digest"][:8]):
        log(f"  {cell} s{seed}: bank mismatch {str(b)[:8]} -> archive")
        return _archive(path)
    if not str(p).startswith(BANKS[cell]["policy_worker"][:16]):
        log(f"  {cell} s{seed}: policy mismatch {str(p)[:8]} -> archive")
        return _archive(path)
    pt = r.get("per_task", {})
    rich = r.get("per_task") or {}
    if expect_n and len(rich) not in (expect_n,):
        log(f"  {cell} s{seed}: n={len(rich)} != {expect_n} -> archive")
        return _archive(path)
    errs = sum(len(v.get("component_errors") or []) for v in rich.values()
               if isinstance(v, dict))
    if errs:
        log(f"  {cell} s{seed}: component_errors={errs} -> archive")
        return _archive(path)
    log(f"  {cell} s{seed}: ADOPT existing artifact {path.name}")
    return d


def _archive(path: Path) -> None:
    ts = time.strftime("%Y%m%d_%H%M%S")
    dst = path.with_name(path.name.replace(".json", f"_stale_{ts}.json"))
    path.rename(dst)
    log(f"    archived -> {dst.name}")


def run_cell(cfg, campaign: str, cell: str, seed: int, expect_n: int) -> dict:
    from rsi.evaluation.service import run_eval

    d = BANKS[cell]
    os.environ["RSI_PANEL_WORKERS"] = os.environ.get("RSI_PANEL_WORKERS", "8")
    if d["adapter"]:
        os.environ["RSI_POLICY_ADAPTER"] = d["adapter"]
        os.environ.pop("RSI_POLICY_ADAPTER_RANK", None)
        os.environ.pop("RSI_POLICY_ADAPTER_ALPHA", None)
        os.environ.pop("RSI_POLICY_ADAPTER_TARGETS", None)
    else:
        os.environ.pop("RSI_POLICY_ADAPTER", None)

    expected = artifact_path(campaign, cell, seed)
    got = adopt_or_archive(expected, cell, seed, expect_n)
    if got is not None:
        return got

    log(f"  {cell} s{seed}: running panel (n={expect_n or 'full'}) ...")
    res = run_eval(
        cfg,
        harness="bank",
        bank_ref=d["ref"],
        split=SPLIT,
        seed=seed,
        max_per_domain=expect_n,
        expected_policy_digest=d["policy_worker"],
        expected_bank_digest=d["full_digest"],  # type: ignore[typeddict-item]
        write=True,
    )
    return res


def cell_rows(d: dict) -> dict:
    """(task_id -> value) per-task official scores from an artifact."""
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
    seeds = [42] if args.mode == "smoke" else [42, 123]
    expect_n = args.max_tasks or None  # None = full role (96)
    # full-digest hard gate: compute via the SAME loader the service uses,
    # cross-checked against the pinned prefixes (mismatch = refuse to start).
    from rsi.harness.loader import load_bank_ref

    for c in BANKS:
        full = load_bank_ref(BANKS[c]["ref"]).bank_digest
        assert full.startswith(BANKS[c]["digest"][:8]), (
            f"bank {c}: loader digest {full[:16]} != pinned {BANKS[c]['digest']}")
        BANKS[c]["full_digest"] = full  # type: ignore[typeddict-item]
        log(f"bank {c}: {full[:16]} (pinned {BANKS[c]['digest']} ok)")
    eval_dir = RSI_ROOT / "runs" / campaign / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    log(f"adapteval {args.mode} campaign={campaign} split={SPLIT} seeds={seeds}")
    arts: dict[tuple[str, int], dict] = {}
    for cell in ("T_R", "M_E"):
        for seed in seeds:
            arts[(cell, seed)] = run_cell(cfg, campaign, cell, seed, expect_n)

    # ---- per-artifact sanity ----
    problems: list[str] = []
    rows = []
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
        if args.mode == "formal" and dom.get("n") != 96:
            problems.append(f"{cell} s{seed}: n={dom.get('n')} != 96")
        if cr.get("infra_failures") or cr.get("model_failures"):
            problems.append(f"{cell} s{seed}: infra/model failures")
        log(f"  {cell} s{seed}: score={dom.get('score'):.4f} n={dom.get('n')} "
            f"wasted={w}/{t} term={rows[-1]['terminated']}")

    # ---- paired acceptance (T_R - M_E per (task, seed)) ----
    report: dict = {"mode": args.mode, "seeds": seeds, "rows": rows,
                    "rule": "release H_1=R_1 (pruned deploy) <=> pooled paired "
                            "delta T_R - M_E >= -2.0pp (bootstrap 10k, 95% 2-sided)"}
    deltas: list[float] = []
    for seed in seeds:
        t = cell_rows(arts[("T_R", seed)])
        m = cell_rows(arts[("M_E", seed)])
        if set(t) != set(m):
            problems.append(f"seed {seed}: task-set mismatch "
                            f"({len(set(t) ^ set(m))} tasks differ)")
            continue
        for tid in t:
            deltas.append(t[tid] - m[tid])
    if deltas:
        mean = statistics.mean(deltas)
        rng = random.Random(BOOTSTRAP_SEED)
        means = []
        for _ in range(BOOTSTRAP_N):
            s = [deltas[rng.randrange(len(deltas))] for _ in deltas]
            means.append(statistics.mean(s))
        means.sort()
        lo = means[int(0.025 * (BOOTSTRAP_N - 1))]
        hi = means[int(0.975 * (BOOTSTRAP_N - 1))]
        mean_pp, lo_pp, hi_pp = mean * 100, lo * 100, hi * 100
        passed = mean_pp >= -2.0
        report["paired"] = {
            "n_pairs": len(deltas),
            "mean_delta_pp": round(mean_pp, 3),
            "ci95_pp": [round(lo_pp, 3), round(hi_pp, 3)],
            "tasks_up": sum(1 for x in deltas if x > 0),
            "tasks_down": sum(1 for x in deltas if x < 0),
            "tasks_same": sum(1 for x in deltas if x == 0),
            "verdict": "PASS_release_pruned_deploy" if passed else "FAIL_keep_runtime_harness",
        }
        log(f"[PAIRED] T_R - M_E: mean={mean_pp:+.2f}pp CI[{lo_pp:+.2f},{hi_pp:+.2f}] "
            f"up/down/same={report['paired']['tasks_up']}/{report['paired']['tasks_down']}"
            f"/{report['paired']['tasks_same']} -> {report['paired']['verdict']}")

    report["ok"] = not problems
    report["problems"] = problems
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "adapteval_report.json", "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    with open(out / "episode_adapteval.jsonl", "w") as f:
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
    log(f"report -> {out}/adapteval_report.json "
        f"(rows={sum(1 for _ in open(out / 'episode_adapteval.jsonl'))})")
    if problems:
        log(f"PROBLEMS: {problems}")
        return 1
    log("adapteval OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
