#!/usr/bin/env python3
"""WebShop 27B round-B2 (second half-epoch continuation) ADAPTER DEPLOYMENT
ACCEPTANCE — pre-registered rerun after B2 formal training went green.

Pre-registration (line doc iterations 35/37/40): B2 formal (ehjxl, 21 steps,
batches 21-41 continuing from the B1-accepted export, d_bank nonzero 21/21)
produced adapter export
    policy_id  d257b2fd384db80e...   parent 944c658da474face... (= M_0 base)
    adapter    b430acb7b92f158c...
    eval-worker digest (sha256(base|adapter_content)) = d45e1e26ac52faf6...
      (formula byte-verified against the B1 pinned worker digest 1c787cb2...)

The acceptance asks the SAME question as B1 (§7): can the PRUNED deployment
(trained adapter + residual bank, no runtime overlay) deliver episode
performance non-inferior to the runtime harness it is meant to replace?

    T_R : RSI_POLICY_ADAPTER=B2 export + harness=bank + bank=round_b1_residual
          (eba4106e...)                                   [B2 pruned deploy]
    M_E : no adapter + harness=bank +
          bank=round_b1_overlay_27bcal_20261205 (8f5b7a4d...)  [runtime harness]

Acceptance rule (pre-registered, identical to B1's): pooled paired delta
T_R - M_E >= -2.0 pp (bootstrap 10k fixed seed, 95% two-sided) -> PASS ->
release H_2 = R_2 (B2 pruned deploy); FAIL -> keep the runtime harness,
record honestly.

Cross-campaign adoption: M_E seeds 42,123 exist as formal artifacts of the
o5e2c B1 acceptance run (runs/eval_round_b1_adapteval_27b_webshop_formal/)
with the IDENTICAL cell identity (base 944c658d + overlay 8f5b7a4d,
decision_dev 96).  They are adopted (byte-copied into this campaign) only
when identity re-gates pass.  Smoke mode never adopts (n=8 != 96 rejects ->
fresh 8-task panels).

Extra readout (no pass/fail rule): B2 vs B1 head-to-head — B1's T_R
artifacts (same panel, same seeds, worker 1c787cb2...) are loaded read-only
from the o5e2c dir for a paired delta B2_T_R - B1_T_R, answering whether the
second half-epoch continued the internalization gain (B1 was +28.05pp over
the runtime harness).

Identity discipline (ALFWorld adapteval lesson, unchanged): every run_eval
call passes expected_policy_digest / expected_bank_digest — hard refusal
inside the eval service on any mismatch; per-artifact component_errors must
be zero; formal n=96.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")
sys.path.insert(0, str(RSI_ROOT / "src"))

TRAIN_EXPORT = str(RSI_ROOT / "runs/round_b2_webshop27b_20261207_r1/train/export")
BANKS = {
    "T_R": {
        "ref": str(RSI_ROOT / "banks/webshop_round_20261203/round_b1_residual"),
        "digest": "eba4106e32d8631c",  # prefix; full digest enforced by service
        "adapter": TRAIN_EXPORT,
        "policy_worker": "d45e1e26ac52faf6aeb59021e4ffd4a3a46f2bfcb7172f63bfec44bae6f4682d",
        "policy_export": "d257b2fd384db80e2932baf5638fa2bd307c16fa6074657543953f1410f8177e",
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
CROSS_ADOPT_DIR = RSI_ROOT / "runs/eval_round_b1_adapteval_27b_webshop_formal/eval"


def log(msg: str) -> None:
    print(f"[b2adapteval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def artifact_path(campaign: str, cell: str, seed: int) -> Path:
    """Deterministic artifact path for (cell, seed) — run_eval's own naming:
    eval_<split>_bank_<bank8>_<seed>_<policy16>.json."""
    d = BANKS[cell]
    name = f"eval_{SPLIT}_bank_{d['digest'][:8]}_{seed}_{d['policy_worker'][:16]}.json"
    return RSI_ROOT / "runs" / campaign / "eval" / name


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


def cross_adopt(cell: str, seed: int, expect_n: int, campaign: str) -> dict | None:
    """Adopt an o5e2c formal artifact (M_E s42/s123) after re-gating."""
    src = CROSS_ADOPT_DIR / artifact_path("x", cell, seed).name
    if not src.is_file():
        return None
    try:
        d = json.load(open(src))
    except Exception as e:
        log(f"  {cell} s{seed}: cross artifact unreadable ({e!r}) -> run fresh")
        return None
    reason = re_gate(d, cell, expect_n)
    if reason:
        log(f"  {cell} s{seed}: cross-adopt REJECT {reason} -> run fresh")
        return None
    dst_dir = RSI_ROOT / "runs" / campaign / "eval"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / artifact_path("x", cell, seed).name
    shutil.copyfile(src, dst)
    log(f"  {cell} s{seed}: CROSS-ADOPT from o5e2c formal dir {src.name} -> copied")
    return d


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
    if got is None and cell == "M_E":
        got = cross_adopt(cell, seed, expect_n, campaign)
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


def re_gate_b1_tr(d: dict) -> str | None:
    """Re-gate a B1 T_R artifact (o5e2c formal dir) against the B1 identity.

    NOT BANKS["T_R"] (that is the B2 cell) — the B1 worker digest is
    1c787cb2..., the export-face policy is 2be0edc3...; this driver's BANKS
    pins the B2 identities, so reusing re_gate here would mis-reject every
    B1 artifact (y7sjv postmortem: exactly that bug failed the formal job
    AFTER the acceptance verdict had already been computed).
    """
    r = d.get("result", d)
    b = str(d.get("bank_digest", ""))
    p = str(d.get("policy_digest", ""))
    if not b.startswith("eba4106e32d8631c"):
        return f"bank mismatch {b[:8]}"
    if not p.startswith("1c787cb21ec50993"):
        return f"policy mismatch {p[:8]}"
    rich = r.get("per_task") or {}
    if len(rich) != 96:
        return f"n={len(rich)} != 96"
    errs = sum(len(v.get("component_errors") or []) for v in rich.values()
               if isinstance(v, dict))
    if errs:
        return f"component_errors={errs}"
    return None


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


def bootstrap(deltas: list[float]) -> dict:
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

    log(f"b2adapteval {args.mode} campaign={campaign} split={SPLIT} seeds={seeds}")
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
                    "rule": "release H_2=R_2 (B2 pruned deploy) <=> pooled paired "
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
        b = bootstrap(deltas)
        passed = b["mean_delta_pp"] >= -2.0
        b["verdict"] = "PASS_release_pruned_deploy" if passed else "FAIL_keep_runtime_harness"
        report["paired"] = b
        log(f"[PAIRED] T_R - M_E: mean={b['mean_delta_pp']:+.2f}pp "
            f"CI[{b['ci95_pp'][0]:+.2f},{b['ci95_pp'][1]:+.2f}] "
            f"up/down/same={b['tasks_up']}/{b['tasks_down']}/{b['tasks_same']} "
            f"-> {b['verdict']}")

    # ---- extra readout (no pass/fail rule): B2 vs B1 head-to-head ----
    # B1 T_R artifacts live in the o5e2c formal dir (same panel, same seeds,
    # worker 1c787cb2...); read-only comparison, never re-run.
    if args.mode == "formal":
        b1_deltas: list[float] = []
        b1_missing = []
        for seed in seeds:
            src = CROSS_ADOPT_DIR / (
                f"eval_{SPLIT}_bank_eba4106e_{seed}_1c787cb21ec50993.json")
            if not src.is_file():
                b1_missing.append(seed)
                continue
            d1 = json.load(open(src))
            r1 = re_gate_b1_tr(d1)
            if r1:
                problems.append(f"B1 cross-read s{seed}: re-gate reject {r1}")
                continue
            t2 = cell_rows(arts[("T_R", seed)])
            t1 = cell_rows(d1)
            if set(t2) != set(t1):
                problems.append(f"B2-vs-B1 s{seed}: task-set mismatch "
                                f"({len(set(t2) ^ set(t1))} tasks differ)")
                continue
            b1_deltas.extend(t2[tid] - t1[tid] for tid in t2)
        if b1_deltas:
            hb = bootstrap(b1_deltas)
            report["b2_vs_b1_head_to_head"] = {
                "meaning": "B2 pruned deploy vs B1 pruned deploy (same panel/seeds; "
                           "did the second half-epoch continue the gain?)",
                **hb,
            }
            log(f"[B2vB1] T_R(B2) - T_R(B1): mean={hb['mean_delta_pp']:+.2f}pp "
                f"CI[{hb['ci95_pp'][0]:+.2f},{hb['ci95_pp'][1]:+.2f}] "
                f"up/down/same={hb['tasks_up']}/{hb['tasks_down']}/{hb['tasks_same']}")
        elif b1_missing:
            log(f"[B2vB1] B1 artifacts missing for seeds {b1_missing} — head-to-head skipped")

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
    log("b2adapteval OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
