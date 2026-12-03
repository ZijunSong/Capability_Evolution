#!/usr/bin/env python3
"""Generate the round-A evolution configs — E1-identical protocol (2026-12-03 用户指示).

用户决策（2026-12-03，覆盖计划 §3.1 的预算映射偏离）：第二轮进化**回 E1 完全相同
的方式**推进（连贯 RSI 迭代），只换两样东西——

1. policy_adapter = M_F export（第二轮的本质：进化对象从基座换成第一轮训练产物）
2. proposer_policy = base（忠实复刻 E1 的 proposer_policy: current 在"无 adapter"
   时的实际状态 = 基座权重做提议者；M_F 口径已被三辆 smoke 车证实格式退化）

其余全部与 E1 母配置一致：evolution_role=work_train（analysis pass ON，packet
带真实失败证据）、selection_role=harness_select 全面板、
max_generations=8、candidates_per_generation=2、max_candidate_evaluations=16、
max_unique_full_evaluations=24、plateau_patience=3、seed_mode=empty_each_round、
editable_scope=bank_only、archive_code_search。split_manifest 沿用轮次冻结面板
（plan §2.2：search_dev/probe_dev/decision_dev 角色保留供下游，harness_select/
work_train 任务集与 E1 完全一致）。seed 42（plan §2.2 轮次种子，协议不变量不受
影响）。

**证据契约时间线证据（2026-12-03，r5 双 attempt 0 候选后定性）**：E1 跑完于
11-05 19:53（runs/e1_alfworld_27b_r5 mtime），PR-04 证据契约落地于 11-07
17:55（0c6830f）——**E1 从未面对过契约**；coercion 漏斗（11-03 dc4b2c9）把它的
裸 flat-file 信封打捞成 hypothesis="" 的合法候选直接评测。E1-way smoke r5 的
两次 attempt 在 analysis ON + few-shot + base 口径下仍 12/12 裸信封被契约拒收
——契约拒绝的正是第一轮接受过的输出形态。故 E1-way 配置同时设
``evolution.evidence_contract: e1_salvage``（漏斗打捞 + provenance 盖章
evidence_contract=e1_salvage/salvage_problems，不捏造任何字段，经验面板门=
唯一质量过滤，与 E1 完全一致）；默认值 enforce 不变（其他线不受影响）。

E1 实测画像（runs/e1_alfworld_27b_r5）：4 代 plateau 收敛、8 次候选评测、
champion 首代产出 → 预算 ≈ parent 662 + analysis 664 + ≤16×662（E1 实际
~6.6k episode，一夜级）。

smoke 变体：selection_role=search_dev_smoke（4 题）、evolution_role=search_dev_smoke
（analysis pass 同路径但 4 题，2-3 分钟级）、1 代 × 1 候选、caps=1、短 episode。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

RSI_ROOT = Path(__file__).resolve().parent.parent
MOTHER = RSI_ROOT / "configs" / "rsi_alfworld_react_27b_v3.yaml"
# NOTE: runtime configs live at the configs/ TOP level (E1 convention): the
# loader resolves relative paths against config_dir.parent only when
# config_dir.name == "configs" — a configs/round_20261202/ copy would resolve
# data/splits/... against configs/round_20261202/ and break every relative ref.
OUT_DIR = RSI_ROOT / "configs"
M_F_ADAPTER = "runs/harnessopd_adv_alfworld_1ep27b_harnessopd_r1/train/export"


def _set(d: dict, path: tuple, value) -> None:
    cur = d
    for k in path[:-1]:
        cur = cur.setdefault(k, {})
    cur[path[-1]] = value


def make_formal(mother: dict) -> dict:
    """E1-identical protocol; the ONLY semantic deltas are the adapter (M_F —
    round 2's essence) and proposer_policy=base (recreates E1's base-weights
    proposer on an adapter-carrying policy)."""
    cfg = copy.deepcopy(mother)
    _set(cfg, ("campaign_id",), "round_a_evolve_27b_20261203_e1way_r1")
    _set(cfg, ("seed",), 42)
    _set(cfg, ("suite", "split_manifest"), "data/splits/round_20261202_alfworld_split.json")
    # E1 way: analysis pass ON (work_train packet carries real failure
    # windows — the condition under which the E1 proposer complied) and
    # candidate evaluation on the FULL harness_select panel.
    _set(cfg, ("suite", "selection_role"), "harness_select")
    _set(cfg, ("suite", "evolution_role"), "work_train")
    _set(cfg, ("evolution", "policy_adapter"), M_F_ADAPTER)
    _set(cfg, ("evolution", "parent_bank"), "banks/empty")  # seed_mode empty_each_round
    _set(cfg, ("evolution", "proposer_policy"), "base")
    # E1's actual mechanism (timeline evidence: contract landed 11-07, E1 ran
    # 11-05) — funnel salvage with provenance stamp, panel gate as the only
    # quality filter.  See the module docstring for the full evidence chain.
    _set(cfg, ("evolution", "evidence_contract"), "e1_salvage")
    return cfg


def make_smoke(mother: dict) -> dict:
    """Same E1-way mechanisms on tiny panels: selection 4 tasks, analysis
    role = the 4-task smoke role (E1-way formal uses the full 664-task
    work_train — far too heavy for a smoke)."""
    cfg = copy.deepcopy(mother)
    _set(cfg, ("campaign_id",), "round_a_evolve_smoke_20261203_e1way_r1")
    _set(cfg, ("seed",), 42)
    _set(cfg, ("suite", "split_manifest"), "data/splits/round_20261202_alfworld_smoke.json")
    _set(cfg, ("suite", "selection_role"), "search_dev_smoke")
    _set(cfg, ("suite", "evolution_role"), "search_dev_smoke")  # analysis ON, 4 tasks
    _set(cfg, ("evolution", "max_generations"), 1)
    _set(cfg, ("evolution", "candidates_per_generation"), 1)
    _set(cfg, ("evolution", "max_candidate_evaluations"), 1)
    _set(cfg, ("evolution", "max_unique_full_evaluations"), 1)
    _set(cfg, ("evolution", "policy_adapter"), M_F_ADAPTER)
    _set(cfg, ("evolution", "parent_bank"), "banks/empty")
    _set(cfg, ("evolution", "proposer_policy"), "base")  # same rationale as formal
    _set(cfg, ("evolution", "evidence_contract"), "e1_salvage")  # same rationale as formal
    # bound smoke wall time: 4 tasks x (parent + analysis + 1 candidate), short episodes
    _set(cfg, ("runtime", "max_actions"), 12)
    _set(cfg, ("runtime", "max_tool_calls"), 8)
    _set(cfg, ("runtime", "max_wall_ms"), 300000)
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mother", default=str(MOTHER))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    mother = yaml.safe_load(Path(args.mother).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    summary = {}
    for name, maker in (("formal", make_formal), ("smoke", make_smoke)):
        cfg = maker(mother)
        out = out_dir / (f"evolve_round_a_{name}_20261203.yaml")
        if not args.check:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        evo = cfg["evolution"]
        summary[name] = {
            "campaign_id": cfg["campaign_id"],
            "seed": cfg["seed"],
            "selection_role": cfg["suite"]["selection_role"],
            "evolution_role": repr(cfg["suite"]["evolution_role"]),
            "split_manifest": cfg["suite"]["split_manifest"],
            "max_generations": evo["max_generations"],
            "candidates_per_generation": evo["candidates_per_generation"],
            "max_candidate_evaluations": evo["max_candidate_evaluations"],
            "policy_adapter": evo["policy_adapter"],
            "parent_bank": evo["parent_bank"],
            "proposer_policy": evo.get("proposer_policy", "current"),
            "episode_budget": (
                "E1-way: parent 662 + analysis 664 + <=16x662 (E1 actual ~6.6k, plateau ~4 gens)"
                if name == "formal"
                else "smoke: parent 4 + analysis 4 + 1x4 = 12"
            ),
            "out": str(out),
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
