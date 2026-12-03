#!/usr/bin/env python3
"""27B vs 9B WebShop baseline (zero vs bank) 对照表生成器。

用法:
  python3 scripts/summarize_baseline_27b_vs_9b.py

读入两份 baseline_summary.json（ckwo9 9B + 27B r1），输出:
  - 每 domain 每 arm 每 seed 分数
  - zero/all 各 seed 均值 + 样本 std
  - 同 seed paired delta（all - zero）
  - 9B/27B 跨模型对照
口径与 webshop_t3am_trained_eval_baseline_20261126.md 完全一致:
score = 每臂 500 题 mean task reward（官方口径）跨 seed mean±样本std。
"""
from __future__ import annotations

import glob
import json
import os
import re
import statistics
import sys

SUMMARIES = {
    "9B (ckwo9)": "/mnt/songzijun/Capability_Evolution/RSI/runs/eval_baseline_webshop_9b_20261125/baseline_summary.json",
    "27B (icxb8)": "/mnt/songzijun/Capability_Evolution/RSI/runs/eval_baseline_webshop_27b_20261127/baseline_summary.json",
}


def load_rows(path: str) -> list[dict]:
    rows = json.load(open(path))
    # dedupe defensive: keep one row per (harness, seed)
    seen = {}
    for r in rows:
        key = (r["harness"], r["seed"])
        seen[key] = r
    return [seen[k] for k in sorted(seen, key=lambda k: (k[0], k[1] or 0))]


def load_rows_from_evals(eval_dir: str) -> list[dict]:
    """20261128 fallback: icxb8 因 ProtocolViolation rc=1 提前退出，未写
    baseline_summary.json（8 份原始 eval JSON 全部在盘且已独立复算验证）。
    直接从原始产物复算行——不手工合成 summary 文件，保持 provenance 干净。"""
    rows = []
    for f in sorted(glob.glob(os.path.join(eval_dir, "eval_final_test_*.json"))):
        base = os.path.basename(f)
        d = json.load(open(f))
        vals = [float(x["value"]) for x in d["result"]["records"]
                if x["metric_name"] == "task_reward"]
        harness = "bank" if "_bank_" in base else "minimal"
        m = re.search(r"_(17|42|123|2024)_", base)
        if not m or len(vals) != 500 or not d.get("ok"):
            print(f"[warn] {base}: seed 解析失败 / n={len(vals)}!=500 / ok={d.get('ok')} — 跳过")
            continue
        rows.append({"harness": harness, "seed": int(m.group(1)),
                     "score": sum(vals) / len(vals),
                     "nonzero": sum(1 for v in vals if v > 0),
                     "source_file": base})
    return rows


def arm_stats(rows: list[dict], harness: str) -> dict:
    pts = [r["score"] for r in rows if r["harness"] == harness]
    seeds = {r["seed"]: r["score"] for r in rows if r["harness"] == harness}
    nz = {r["seed"]: r["nonzero"] for r in rows if r["harness"] == harness}
    return {
        "per_seed": seeds,
        "nonzero": nz,
        "mean": statistics.mean(pts) if pts else None,
        "std_pp": statistics.stdev(pts) * 100 if len(pts) > 1 else 0.0,
    }


def main() -> int:
    tables = {}
    for label, path in SUMMARIES.items():
        try:
            rows = load_rows(path)
        except FileNotFoundError:
            if "27B" in label:
                rows = load_rows_from_evals(os.path.join(os.path.dirname(path), "eval"))
                if not rows:
                    print(f"[skip] {label}: summary 缺失且原始 eval JSON 不可复算")
                    continue
                print(f"[note] {label}: baseline_summary.json 缺失（icxb8 rc=1 提前退出）"
                      f"— 从 {len(rows)} 份原始 eval JSON 复算")
            else:
                print(f"[skip] {label}: {path} 不存在")
                continue
        z = arm_stats(rows, "minimal")
        b = arm_stats(rows, "bank")
        paired = {
            s: b["per_seed"][s] - z["per_seed"][s]
            for s in sorted(set(z["per_seed"]) & set(b["per_seed"]))
        }
        tables[label] = {"zero": z, "bank": b, "paired": paired}
        print(f"\n=== {label} ===")
        print(f"  zero (minimal): mean={z['mean']:.4f} ±{z['std_pp']:.2f}pp  per-seed=" +
              ", ".join(f"s{s}={v:.4f}(nz={z['nonzero'][s]})" for s, v in sorted(z["per_seed"].items(), key=lambda x: str(x[0]))))
        print(f"  all  (bank):    mean={b['mean']:.4f} ±{b['std_pp']:.2f}pp  per-seed=" +
              ", ".join(f"s{s}={v:.4f}(nz={b['nonzero'][s]})" for s, v in sorted(b["per_seed"].items(), key=lambda x: str(x[0]))))
        print(f"  paired ΔH (all−zero): " +
              ", ".join(f"s{s}={d:+.4f}" for s, d in paired.items()) +
              f"  | mean {statistics.mean(paired.values()):+.4f}" if paired else "  paired ΔH: n/a")

    if len(tables) == 2:
        z9, b9 = tables["9B (ckwo9)"]["zero"], tables["9B (ckwo9)"]["bank"]
        z27, b27 = tables["27B (icxb8)"]["zero"], tables["27B (icxb8)"]["bank"]
        print("\n=== 9B vs 27B 对照（Harness 自进化 A/B，final_test 500 官方面板）===")
        print(f"  zero:  9B {z9['mean']:.4f} → 27B {z27['mean']:.4f}  (Δ={z27['mean']-z9['mean']:+.4f})")
        print(f"  bank:  9B {b9['mean']:.4f} → 27B {b27['mean']:.4f}  (Δ={b27['mean']-b9['mean']:+.4f})")
        d9 = statistics.mean(tables["9B (ckwo9)"]["paired"].values())
        d27 = statistics.mean(tables["27B (icxb8)"]["paired"].values())
        print(f"  ΔH (bank−zero): 9B {d9:+.4f} | 27B {d27:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
