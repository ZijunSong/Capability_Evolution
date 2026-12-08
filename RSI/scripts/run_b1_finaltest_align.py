#!/usr/bin/env python3
"""ALFWorld 27B round-B1 FINAL-TEST alignment eval (2026-12-07, user order).

把 B1 线的工件放到与 /mnt/songzijun/HarnessOPD_results.md 完全同款的评测面板上
(134-task final_test × seeds 42/123/2024 × minimal/bank harness, split manifest
= e1_alfworld_v2_confirm.json — 1ep-threearm 表格用的同一份 manifest),使数字
可以并排对齐。五格:

  BASE_MIN : base M_0 + minimal             复测旧表 student-before(61.94±1.49)
                                             — 同协议确定性锚点
  C_MIN    : arm C adapter + minimal        B1 训后学生,对齐旧表 trained
                                             HarnessOPD 行(72.89±1.55)
  BASE_E   : base M_0 + full bank E_1       B1 teacher-before,对齐旧表
                                             teacher-before 行(69.15±0.86,
                                             旧表 bank 为 1ep champion 7e1ee5ec,
                                             本行 bank 是 B1 full E_1 a8107d83)
  C_R      : arm C adapter + residual bank  B1 部署面(pruned)
  BASE_R   : base M_0 + residual bank       harness 效应隔离:同面板同 base,
                                             minimal vs bank

Identity(2026-12-07 离线逐位预检全部通过):
  base face 944c658d… / C worker face 0d6e646c… / C adapter 905cf2b7…
  banks: minimal 1beba6d6 / residual 60495c0c / full a8107d83

与 run_round_b1_adapteval.py 同一套机器(run_eval 严格身份门、per-task 行、
配对 bootstrap),差异:panel=final_test(134 题)、cells 如上、无 §7.1 矩阵、
无 baseline 复用(B1 行全部现测);新增 BASE_MIN 的 evalfill 锚点复检
(同 seed macro 是否逐位一致 → 判定全链确定性/可比性)。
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

BANKS = {
    "residual": RSI_ROOT / "banks/round_20261202/round_b1_residual",
    "full": RSI_ROOT / "banks/round_20261202/round_b1_full",
}
# Identity freeze (offline pre-flight 2026-12-07 verified byte-exact;
# evalfill 27b artifacts verify the base face and minimal bank face).
FROZEN = {
    "base": "944c658d",
    "C_worker": "0d6e646c",
    "C_adapter": "905cf2b7",
    "minimal": "1beba6d6",
    "residual": "60495c0c",
    "full": "a8107d83",
}
C_EXPORT = RSI_ROOT / "runs/round_b1_27b_20261202_r1_armc/train/export"
M_PARENT_POLICY_PREFIX = "944c658d"

CELLS = {
    "BASE_MIN": {"harness": "minimal", "bank": None, "arm": None},
    "C_MIN": {"harness": "minimal", "bank": None, "arm": "C"},
    "BASE_E": {"harness": "bank", "bank": "full", "arm": None},
    "C_R": {"harness": "bank", "bank": "residual", "arm": "C"},
    "BASE_R": {"harness": "bank", "bank": "residual", "arm": None},
}
CELL_ORDER = ["BASE_MIN", "C_MIN", "BASE_E", "C_R", "BASE_R"]

# Alignment reference rows, COMPUTED from the formal artifacts themselves
# (not hand-copied) — see _alignment_reference() below.
EVALFILL_MIN_GLOB = (
    "runs/eval_evalfill_alfworld_27b_minimal/eval/"
    "eval_final_test_minimal_1beba6d6_*_944c658da474face.json"
)
EVALFILL_BANK_GLOB = (
    "runs/eval_evalfill_alfworld_27b_bank/eval/"
    "eval_final_test_bank_7e1ee5ec_*_944c658da474face.json"
)
TRAINED_REPORT = RSI_ROOT / "runs/1ep_threearm_27b_harnessopd_report.json"

BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 20261207  # pre-registered fixed RNG for intervals


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finish_block_reasons(steps: list) -> list:
    reasons = []
    for st in steps or []:
        if st.get("kind") != "error":
            continue
        head = str(st.get("obs_head") or "")
        if head.startswith("finish blocked:"):
            reasons.append(head.split("finish blocked:", 1)[1].strip())
    return reasons


def per_task_rows(cell: str, seed: int, res: dict) -> list:
    rows = []
    inner = res["result"]
    for tid, tv in inner["per_task"].items():
        det = tv.get("details", {}) or {}
        rows.append({
            "task_id": tid,
            "seed": seed,
            "cell": cell,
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
        })
    return rows


def paired_delta(base_rows: list, treat_rows: list) -> dict:
    """Paired delta treatment − baseline over shared task ids."""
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


def comparison(base_key: str, treat_key: str, rows_by_key: dict, seeds: list) -> dict:
    per_seed = []
    for s in seeds:
        pr = paired_delta(rows_by_key[(base_key, s)], rows_by_key[(treat_key, s)])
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
        "baseline": base_key, "treatment": treat_key,
        "per_seed": per_seed,
        "pooled": {
            "n_pairs": len(pooled_pt),
            "mean_delta_pp": round(100.0 * statistics.fmean(vals), 3) if vals else None,
            "n_bad_to_good": sum(s["n_bad_to_good"] for s in per_seed),
            "n_good_to_bad": sum(s["n_good_to_bad"] for s in per_seed),
            "bootstrap": bootstrap_ci(pooled_pt, seed=BOOTSTRAP_SEED),
        },
    }


def _macro_of(path: Path) -> dict:
    d = json.load(open(path))
    return {"file": str(path), "seed": d["seed"],
            "macro": d["result"]["suite"]["macro_score"],
            "n": d["result"]["costs"]["n_tasks"]}


def _alignment_reference() -> dict:
    """1ep-threearm 表格行,从正式工件现算(不手抄)。"""
    ref = {}
    mins = sorted(RSI_ROOT.glob(EVALFILL_MIN_GLOB))
    banks = sorted(RSI_ROOT.glob(EVALFILL_BANK_GLOB))
    for key, files in [("student_before_min", mins), ("teacher_before_bank_7e1ee5ec", banks)]:
        vals = [_macro_of(f) for f in files]
        m = [v["macro"] for v in vals]
        ref[key] = {
            "per_seed": vals,
            "mean": round(100.0 * statistics.fmean(m), 4) if m else None,
            "std_sample": round(100.0 * statistics.stdev(m), 4) if len(m) > 1 else None,
            "n": vals[0]["n"] if vals else None,
            "source": "runs/eval_evalfill_alfworld_27b_{minimal,bank}/eval (formal artifacts)",
        }
    if TRAINED_REPORT.is_file():
        d = json.load(open(TRAINED_REPORT))
        e = d["eval"]
        ref["trained_harnessopd_min_1ep"] = {
            "mean": round(100.0 * e["mean"], 4), "std_sample": round(100.0 * e["std_sample"], 4),
            "n": e["n_tasks"], "seeds": e["seeds"],
            "source": "runs/1ep_threearm_27b_harnessopd_report.json (formal artifact)",
        }
    ref["note"] = ("unpaired reference rows: same panel(134 final_test), same seeds "
                   "(42/123/2024), same scorer, same split manifest; different training "
                   "line (1ep-threearm vs round-B1) and, for the teacher row, different "
                   "bank lineage (1ep champion 7e1ee5ec vs B1 full E_1 a8107d83)")
    return ref


def _anchor_check(cell_stats: dict, mode: str) -> dict:
    """BASE_MIN vs the evalfill formal artifacts, per seed — determinism probe."""
    out = {"present": False}
    if mode != "formal":
        out["note"] = "formal-only (smoke cap makes per-seed macros incomparable)"
        return out
    if "BASE_MIN" not in cell_stats:
        return out
    out["present"] = True
    per_seed = {}
    mine = {r["seed"]: r for r in cell_stats["BASE_MIN"]["per_seed"]}
    for f in sorted(RSI_ROOT.glob(EVALFILL_MIN_GLOB)):
        v = _macro_of(Path(f))
        got = mine.get(v["seed"])
        if got is None:
            continue
        per_seed[str(v["seed"])] = {
            "evalfill_macro": round(v["macro"], 6),
            "this_macro": round(got["macro_score"], 6),
            "bit_equal": abs(v["macro"] - got["macro_score"]) < 1e-12,
        }
    out["per_seed"] = per_seed
    out["determinism_ok"] = bool(per_seed) and all(p["bit_equal"] for p in per_seed.values())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=("smoke", "formal"), required=True)
    ap.add_argument("--panel", default="final_test")
    ap.add_argument("--max-tasks", type=int, default=0,
                    help="smoke cap: max episodes per domain (0 = no cap)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--cells", nargs="+", choices=sorted(CELLS), default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="run identity/stale pre-flight only, no episodes")
    ap.add_argument("--resume", action="store_true",
                    help="resume: reuse existing eval artifacts for completed "
                         "(cell,seed) pairs instead of failing on them (r1 "
                         "an2kz was externally stopped mid-BASE_E)")
    args = ap.parse_args()

    mode = args.mode
    panel = args.panel
    seeds = args.seeds or ([42] if mode == "smoke" else [42, 123, 2024])
    cells = args.cells or list(CELL_ORDER)
    cap = args.max_tasks or 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from rsi.config import load_config
    from rsi.evaluation.service import resolve_bank, run_eval

    cfg = load_config(str(args.config))

    # ---- identity sources (fail-loud BEFORE any eval) ------------------------
    # base face — must be the frozen M_0 (944c658d; evalfill 27b artifacts carry
    # the same face, so this also pins cross-line comparability).
    from rsi.providers.factory import policy_identity_digest
    base_id = str(policy_identity_digest(cfg))
    assert base_id.startswith(FROZEN["base"]), \
        f"base policy {base_id[:8]} != frozen M_0 {FROZEN['base']}"
    print(f"[align] base face …{base_id[:8]} (M_0) ok", flush=True)

    # C worker face = sha256(base|adapter_digest) — reload-verified, not the
    # export-face hash (adapteval smoke qz5tb lesson: wrong face = hard
    # ProtocolViolation AFTER a full cell ran).
    import torch

    from rsi.training.lora import adapter_digest
    art = json.load(open(C_EXPORT / "policy_artifact.json"))
    inner = art.get("artifact", art)
    c_export_adig = str(inner.get("adapter_digest") or art.get("adapter_digest") or "")
    assert (C_EXPORT / "adapter.pt").is_file(), f"C adapter missing: {C_EXPORT}"
    assert str(inner.get("parent_policy_id") or "").startswith(FROZEN["base"]), \
        f"C export parent {str(inner.get('parent_policy_id'))[:8]} != M_0"
    state = torch.load(C_EXPORT / "adapter.pt", map_location="cpu", weights_only=False)
    c_adig = str(adapter_digest(state))
    assert c_adig == c_export_adig, \
        f"C reload digest {c_adig[:8]} != export digest {c_export_adig[:8]} — chain broken"
    assert c_adig.startswith(FROZEN["C_adapter"]), \
        f"C adapter {c_adig[:8]} != frozen {FROZEN['C_adapter']}"
    c_worker_id = hashlib.sha256(f"{base_id}|{c_adig}".encode()).hexdigest()
    assert c_worker_id.startswith(FROZEN["C_worker"]), \
        f"C worker face {c_worker_id[:8]} != frozen {FROZEN['C_worker']}"
    print(f"[align] C worker face …{c_worker_id[:8]} ok (adapter …{c_adig[:8]})", flush=True)

    # bank faces
    bank_ids = {}
    for bk in sorted({CELLS[c]["bank"] for c in cells if CELLS[c]["bank"]}):
        dig = str(resolve_bank("bank", str(BANKS[bk])).bank_digest)
        assert dig.startswith(FROZEN[bk]), \
            f"bank {bk}: digest {dig[:8]} != frozen {FROZEN[bk]}"
        bank_ids[bk] = dig
    min_bank_id = ""
    if any(CELLS[c]["harness"] == "minimal" for c in cells):
        min_bank_id = str(resolve_bank("minimal", None).bank_digest)
        assert min_bank_id.startswith(FROZEN["minimal"]), \
            f"minimal bank {min_bank_id[:8]} != frozen {FROZEN['minimal']}"
    print("[align] bank faces ok:", {**bank_ids, "minimal": min_bank_id[:8]}, flush=True)

    # ---- freshness pre-flight / resume pre-flight (BEFORE any episode) -------
    runs_root = Path(str(cfg.resolve_path(str(cfg.section("execution").get("runs_root", "runs")))))
    eval_dir = runs_root / cfg.campaign_id / "eval"
    stale = []
    resumed_rows: dict = {}
    resumed_stats: dict = {}
    for s in seeds:
        for c in cells:
            sp = CELLS[c]
            bank8 = (min_bank_id if sp["harness"] == "minimal"
                     else bank_ids[sp["bank"]])[:8]
            pol16 = (c_worker_id if sp["arm"] else base_id)[:16]
            tag = f"{panel}_{sp['harness']}_{bank8}_{s}_{pol16}"
            fp = eval_dir / f"eval_{tag}.json"
            if not fp.exists():
                continue
            if not args.resume:
                stale.append(str(fp))
                continue
            art = json.load(open(fp))
            # face re-gate on the loaded artifact (identity must still hold)
            assert str(art.get("policy_digest") or "").startswith(
                (c_worker_id if sp["arm"] else base_id)[:8]), \
                f"resume {c}/s{s}: policy face mismatch in {fp.name}"
            assert str(art.get("bank_digest") or "").startswith(
                (bank_ids[sp["bank"]] if sp["bank"] else min_bank_id)[:8]), \
                f"resume {c}/s{s}: bank face mismatch in {fp.name}"
            assert art.get("seed") == s and art.get("split") == panel, \
                f"resume {c}/s{s}: seed/split mismatch in {fp.name}"
            resumed_rows[(c, s)] = per_task_rows(c, s, art)
            resumed_stats[(c, s)] = {
                "seed": s,
                "macro_score": art["result"]["suite"]["macro_score"],
                "n_tasks": art["result"]["costs"]["n_tasks"],
                "extra_llm_calls": art["result"]["costs"].get("extra_llm_calls"),
                "elapsed_s": None,
                "resumed_from": fp.name,
            }
    if stale:
        print("FATAL: stale eval outputs from a previous attempt — archive the "
              "namespace first (or rerun with --resume):", *stale, sep="\n  ",
              file=sys.stderr)
        return 2
    if resumed_rows:
        print(f"[align] RESUME: {len(resumed_rows)}/{len(cells) * len(seeds)} "
              f"(cell,seed) pairs restored from disk: "
              + " ".join(f"{c}/s{s}" for (c, s) in sorted(resumed_rows)), flush=True)

    if args.dry_run:
        pf = {"ok": True, "dry_run": True, "panel": panel, "seeds": seeds,
              "cells": cells, "cap_per_domain": cap,
              "base_face": base_id, "c_worker_face": c_worker_id,
              "c_adapter": c_adig, "bank_digests": {**bank_ids, "minimal": min_bank_id},
              "eval_dir": str(eval_dir), "stale": stale}
        (out / "preflight.json").write_text(json.dumps(pf, indent=1))
        print("[align] DRY-RUN pre-flight PASS — no episodes run", flush=True)
        return 0

    # ---- eval cells (cells-outer: each cell completes before the next) -------
    rows_by_key: dict = dict(resumed_rows)
    cell_stats: dict = {}
    t_start = time.time()
    for cell in cells:
        sp = CELLS[cell]
        st = {"harness": sp["harness"],
              "bank_digest": (bank_ids[sp["bank"]] if sp["bank"] else min_bank_id),
              "policy_digest": (c_worker_id if sp["arm"] else base_id),
              "per_seed": []}
        for seed in seeds:
            if (cell, seed) in resumed_rows:
                st["per_seed"].append(resumed_stats[(cell, seed)])
                print(f"[align] cell={cell} seed={seed} RESUMED "
                      f"macro={resumed_stats[(cell, seed)]['macro_score']:.4f}",
                      flush=True)
                continue
            if sp["arm"]:
                os.environ["RSI_POLICY_ADAPTER"] = str(C_EXPORT)
            else:
                os.environ.pop("RSI_POLICY_ADAPTER", None)
            t0 = time.time()
            res = run_eval(
                cfg,
                harness=sp["harness"],
                bank_ref=(str(BANKS[sp["bank"]]) if sp["bank"] else None),
                split=panel,
                seed=seed,
                max_per_domain=(cap or None),
                expected_policy_digest=(c_worker_id if sp["arm"] else base_id),
                expected_bank_digest=(bank_ids[sp["bank"]] if sp["bank"] else min_bank_id),
                write=True,
            )
            os.environ.pop("RSI_POLICY_ADAPTER", None)
            if not res.get("ok"):
                print(f"FATAL: eval cell={cell} seed={seed} not ok: "
                      f"{json.dumps(res, default=str)[:800]}", file=sys.stderr)
                return 2
            rows_by_key[(cell, seed)] = per_task_rows(cell, seed, res)
            c = res["result"]["costs"]
            st["per_seed"].append({
                "seed": seed,
                "macro_score": res["result"]["suite"]["macro_score"],
                "n_tasks": c["n_tasks"],
                "extra_llm_calls": c.get("extra_llm_calls"),
                "elapsed_s": round(time.time() - t0),
            })
            print(f"[align] cell={cell} seed={seed} n={c['n_tasks']} "
                  f"success={c['task_success']} "
                  f"macro={res['result']['suite']['macro_score']:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        m = [r["macro_score"] for r in st["per_seed"]]
        st["mean"] = statistics.fmean(m)
        st["std_sample"] = statistics.stdev(m) if len(m) > 1 else 0.0
        st["std_population"] = statistics.pstdev(m) if len(m) > 1 else 0.0
        cell_stats[cell] = st

    # ---- identity gates ------------------------------------------------------
    problems = []
    task_sets = {}
    for (cell, seed), rows in rows_by_key.items():
        sp = CELLS[cell]
        expect_prefix = (c_worker_id if sp["arm"] else base_id)[:8]
        task_sets[(cell, seed)] = {r["task_id"] for r in rows}
        for r in rows:
            if r["component_errors"]:
                problems.append(f"component_errors cell={cell} seed={seed} "
                                f"task={r['task_id']}")
            pd = str(r["policy_digest"] or "")
            if pd and not pd.startswith(expect_prefix):
                problems.append(f"policy identity cell={cell} seed={seed} "
                                f"task={r['task_id']}: {pd[:8]} != {expect_prefix}")
        if mode == "formal" and len(rows) != 134:
            problems.append(f"n_tasks cell={cell} seed={seed}: {len(rows)} != 134")
    ref_set = next(iter(task_sets.values()), None)
    for k, ts in task_sets.items():
        if ref_set is not None and ts != ref_set:
            problems.append(f"task coverage {k}: differs from first cell "
                            f"(missing={sorted(ref_set - ts)[:4]} extra={sorted(ts - ref_set)[:4]})")
    if problems:
        print("FATAL: identity gates failed:", *problems[:20], sep="\n  ", file=sys.stderr)

    # ---- artifacts -----------------------------------------------------------
    ep_fp = out / "episode_finaltest_align.jsonl"
    with open(ep_fp, "w") as f:
        for (cell, seed) in sorted(rows_by_key, key=lambda k: (k[1], k[0])):
            for r in rows_by_key[(cell, seed)]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- paired comparisons --------------------------------------------------
    paired = {}
    for base_c, treat_c, label in [
        ("BASE_MIN", "C_MIN", "trained_student_vs_base_min"),
        ("BASE_R", "C_R", "deployment_face_vs_base_residual"),
        ("BASE_E", "C_MIN", "trained_student_vs_b1_teacher"),
    ]:
        if base_c in cells and treat_c in cells:
            paired[label] = comparison(base_c, treat_c, rows_by_key, seeds)

    rep = {
        "ok": not problems,
        "problems": problems[:50],
        "mode": mode,
        "panel": panel,
        "n_tasks_per_cell": len(ref_set) if ref_set else None,
        "seeds": seeds,
        "cells": cells,
        "cap_per_domain": cap,
        "resumed_pairs": sorted(f"{c}/s{s}" for (c, s) in resumed_rows),
        "cell_stats": {c: {**{k: v for k, v in st.items() if k != "per_seed"},
                           "per_seed": st["per_seed"]}
                       for c, st in cell_stats.items()},
        "paired": paired,
        "anchor_check_evalfill_base_min": _anchor_check(
            {c: {**st, "per_seed": st["per_seed"]} for c, st in cell_stats.items()}, mode),
        "alignment_reference": _alignment_reference(),
        "fingerprints": {
            "base_policy_face": base_id,
            "c_worker_face": c_worker_id,
            "c_adapter_digest": c_adig,
            "c_export": str(C_EXPORT),
            "bank_digests": {**bank_ids, "minimal": min_bank_id},
            "split_manifest": str(cfg.section("suite").get("split_manifest")),
            "runtime_cfg": str(args.config),
            "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
            "episode_rows": str(ep_fp),
        },
    }
    rp = out / "finaltest_align_report.json"
    rp.write_text(json.dumps(rep, indent=1, ensure_ascii=False))

    print(f"[align] done in {(time.time() - t_start) / 60:.0f}min, ok={rep['ok']}",
          flush=True)
    for c, st in cell_stats.items():
        print(f"  {c}: mean={100 * st['mean']:.2f}% "
              f"+-{100 * st['std_sample']:.2f}% (per-seed "
              + " ".join(f"s{r['seed']}={100 * r['macro_score']:.2f}" for r in st["per_seed"])
              + ")", flush=True)
    for label, cmp_ in paired.items():
        p = cmp_["pooled"]
        print(f"  {label}: {p['mean_delta_pp']}pp "
              f"CI[{p['bootstrap']['lo_pp']},{p['bootstrap']['hi_pp']}] "
              f"b2g/g2b={p['n_bad_to_good']}/{p['n_good_to_bad']}", flush=True)
    ac = rep["anchor_check_evalfill_base_min"]
    if ac.get("present"):
        print(f"  anchor determinism vs evalfill: "
              f"{'BIT-EXACT' if ac.get('determinism_ok') else 'DRIFT — see report'}",
              flush=True)
    print(f"report -> {rp}")
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
