#!/usr/bin/env python3
"""Generate the round-A evolution configs for the (9B,27B)x(ALFWorld,WebShop)
matrix — E1-identical protocol per combo (2026-12-03 用户指示: 并行发起四组).

用户决策（2026-12-03，覆盖计划 §3.1 的预算映射偏离）：第二轮进化**回 E1 完全相同
的方式**推进（连贯 RSI 迭代），每组合只换两样东西——

1. policy_adapter = 该组合的 M_F export（第二轮的本质：进化对象从基座换成
   第一轮训练产物）
2. proposer_policy = base（忠实复刻 E1 的 proposer_policy: current 在"无
   adapter"时的实际状态 = 基座权重做提议者；M_F 口径已被 smoke 车证实格式退化）

其余全部与该组合的 E1 母配置一致：evolution_role=work_train（analysis pass
ON，packet 带真实失败证据）、selection_role=harness_select 全面板、
max_generations=8、candidates_per_generation=2、max_candidate_evaluations=16、
max_unique_full_evaluations=24、plateau_patience=3、seed_mode=empty_each_round、
editable_scope=bank_only、archive_code_search。

**每组合的面板/种子按"该组合自己的 E1 实况"取**（E1-way 的定义）：

- ALFWorld（27B/9B）：轮次冻结面板 round_20261202_alfworld_split.json
  （harness_select 662 / work_train 664 与 E1 完全一致；probe_dev/decision_dev
  角色保留供下游门槛）+ seed 42（plan §2.2 轮次种子；面板与模型无关，9B 与
  27B 用同一冻结面板保证跨尺度可比）。E1 实测画像（runs/e1_alfworld_27b_r5）：
  4 代 plateau、8 次候选评测、champion 首代产出 → parent 662 + analysis 664 +
  ≤16×662 ≈ 6.6k episode，一夜级。
- WebShop（27B/9B）：E1 webshop 面板 = data/splits/e1_webshop_9b.json
  （12 work_train + 12 harness_select 官方门禁冻结目标；母配置里的
  webshop_v3_frozen.json 引用是死的——文件不存在，E1 入口脚本当年就是
  override 成 e1_webshop_9b.json 跑的，r12 27B 同款）+ seed 17（E1 webshop
  实况，runs 名 s17；plan §2.2 的面板只覆盖 ALFWorld，WebShop 无轮次种子
  条款，E1-way 按组合自己的 E1 协议取母配置 seed）。预算 = parent 12 +
  analysis 12 + ≤16×12，小时级而非一夜级。

**证据契约时间线证据（2026-12-03，r5 双 attempt 0 候选后定性）**：E1 跑完于
11-05 19:53（runs/e1_alfworld_27b_r5 mtime），PR-04 证据契约落地于 11-07
17:55（0c6830f）——**E1 从未面对过契约**；coercion 漏斗（11-03 dc4b2c9）把它的
裸 flat-file 信封打捞成 hypothesis="" 的合法候选直接评测。E1-way smoke r5 的
两次 attempt 在 analysis ON + few-shot + base 口径下仍 12/12 裸信封被契约拒收
——契约拒绝的正是第一轮接受过的输出形态。故全部 E1-way 配置同时设
``evolution.evidence_contract: e1_salvage``（漏斗打捞 + provenance 盖章
evidence_contract=e1_salvage/salvage_problems，不捏造任何字段，经验面板门=
唯一质量过滤，与 E1 完全一致）；默认值 enforce 不变（其他线不受影响）。

smoke 变体：1 代 × 1 候选、caps=1。ALFWorld smoke 换 4 题 search_dev_smoke
面板 + 短 episode；WebShop smoke 沿用同一 12+12 面板（本来就小，36 episode
≈ 分钟级）且**不缩 runtime**（E1 way，不扭曲 episode 形态）。

NOTE: runtime configs live at the configs/ TOP level (E1 convention): the
loader resolves relative paths against config_dir.parent only when
config_dir.name == "configs" — a configs/round_20261202/ copy would resolve
data/splits/... against configs/round_20261202/ and break every relative ref.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

RSI_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = RSI_ROOT / "configs"

# Per-combo E1 facts (mother config, round-1 M_F adapter export, panel/seed
# provenance).  All four M_F exports verified 2026-12-03 (adapter.pt present;
# 94MB = 9B LoRA, 247MB = 27B LoRA; train_result ok=True + bank_ref champion).
COMBOS: dict[str, dict] = {
    "alfworld27b": {
        "mother": "configs/rsi_alfworld_react_27b_v3.yaml",
        "adapter": "runs/harnessopd_adv_alfworld_1ep27b_harnessopd_r1/train/export",
        "seed": 42,  # plan §2.2 round seed (ALFWorld panels are in-scope)
        "split_formal": "data/splits/round_20261202_alfworld_split.json",
        "split_smoke": "data/splits/round_20261202_alfworld_smoke.json",
        "roles_formal": ("harness_select", "work_train"),
        "roles_smoke": ("search_dev_smoke", "search_dev_smoke"),
        "cid": "round_a_evolve_27b_20261203_e1way_r1",
        "smoke_cid": "round_a_evolve_smoke_20261203_e1way_r1",
        "file_infix": "",  # legacy filenames (dk53w formal reads these)
        "shrink_smoke_runtime": True,
        "budget": "parent 662 + analysis 664 + <=16x662 (E1 actual ~6.6k, overnight-class)",
    },
    "alfworld9b": {
        "mother": "configs/rsi_alfworld_react_9b_v3.yaml",
        "adapter": "runs/harnessopd_adv_alfworld_1ep9b_harnessopd_r1/train/export",
        "seed": 42,  # same frozen round panels as 27B (model-independent §2.2)
        "split_formal": "data/splits/round_20261202_alfworld_split.json",
        "split_smoke": "data/splits/round_20261202_alfworld_smoke.json",
        "roles_formal": ("harness_select", "work_train"),
        "roles_smoke": ("search_dev_smoke", "search_dev_smoke"),
        "cid": "round_a_evolve_alfworld9b_20261203_e1way_r1",
        "smoke_cid": "round_a_evolve_smoke_alfworld9b_20261203_e1way_r1",
        "file_infix": "_alfworld9b",
        "shrink_smoke_runtime": True,
        "budget": "parent 662 + analysis 664 + <=16x662 (E1 panels; 9B faster per episode)",
    },
    "webshop9b": {
        "mother": "configs/rsi_webshop_react_9b_v3.yaml",
        "adapter": "runs/harnessopd_adv_webshop_v1_s17_t3am_1ep_fresh/train/export",
        "seed": 17,  # E1 webshop actual (s17 runs; no plan §2.2 webshop panels)
        "split_formal": "data/splits/e1_webshop_9b.json",  # dead mother ref replaced, as E1 entries did
        "split_smoke": "data/splits/e1_webshop_9b.json",  # 12+12 already tiny; same panel both modes
        "roles_formal": ("harness_select", "work_train"),
        "roles_smoke": ("harness_select", "work_train"),
        "cid": "round_a_evolve_webshop9b_20261203_e1way_r1",
        "smoke_cid": "round_a_evolve_smoke_webshop9b_20261203_e1way_r1",
        "file_infix": "_webshop9b",
        "shrink_smoke_runtime": False,  # keep E1 episode shape; webshop episodes are short
        "budget": "parent 12 + analysis 12 + <=16x12 (E1 webshop 12+12 official-gated panel, hours)",
    },
    "webshop27b": {
        "mother": "configs/rsi_webshop_react_27b_v3.yaml",
        "adapter": "runs/harnessopd_adv_webshop_27b_s17_t3am_1ep/train/export",
        "seed": 17,
        "split_formal": "data/splits/e1_webshop_9b.json",  # E1 r12 used exactly this file (model-independent)
        "split_smoke": "data/splits/e1_webshop_9b.json",
        "roles_formal": ("harness_select", "work_train"),
        "roles_smoke": ("harness_select", "work_train"),
        "cid": "round_a_evolve_webshop27b_20261203_e1way_r1",
        "smoke_cid": "round_a_evolve_smoke_webshop27b_20261203_e1way_r1",
        "file_infix": "_webshop27b",
        "shrink_smoke_runtime": False,
        "budget": "parent 12 + analysis 12 + <=16x12 (E1 webshop 12+12 official-gated panel, hours)",
    },
}


def _set(d: dict, path: tuple, value) -> None:
    cur = d
    for k in path[:-1]:
        cur = cur.setdefault(k, {})
    cur[path[-1]] = value


def make_formal(combo: str, mother: dict) -> dict:
    """E1-identical protocol for this combo; the ONLY semantic deltas are the
    adapter (M_F — round 2's essence) and proposer_policy=base (recreates E1's
    base-weights proposer on an adapter-carrying policy)."""
    spec = COMBOS[combo]
    cfg = copy.deepcopy(mother)
    _set(cfg, ("campaign_id",), spec["cid"])
    _set(cfg, ("seed",), spec["seed"])
    _set(cfg, ("suite", "split_manifest"), spec["split_formal"])
    # E1 way: analysis pass ON (work_train packet carries real failure
    # windows) and candidate evaluation on the FULL harness_select panel.
    _set(cfg, ("suite", "selection_role"), spec["roles_formal"][0])
    _set(cfg, ("suite", "evolution_role"), spec["roles_formal"][1])
    _set(cfg, ("evolution", "policy_adapter"), spec["adapter"])
    _set(cfg, ("evolution", "parent_bank"), "banks/empty")  # seed_mode empty_each_round
    _set(cfg, ("evolution", "proposer_policy"), "base")
    # E1's actual mechanism (timeline evidence: contract landed 11-07, E1 ran
    # 11-05) — funnel salvage with provenance stamp, panel gate as the only
    # quality filter.  See the module docstring for the full evidence chain.
    _set(cfg, ("evolution", "evidence_contract"), "e1_salvage")
    return cfg


def make_smoke(combo: str, mother: dict) -> dict:
    """Same E1-way mechanisms on tiny panels: 1 generation x 1 candidate,
    caps=1.  ALFWorld swaps to the 4-task smoke role and short episodes;
    WebShop keeps its (already tiny) 12+12 E1 panel and full episode shape."""
    spec = COMBOS[combo]
    cfg = copy.deepcopy(mother)
    _set(cfg, ("campaign_id",), spec["smoke_cid"])
    _set(cfg, ("seed",), spec["seed"])
    _set(cfg, ("suite", "split_manifest"), spec["split_smoke"])
    _set(cfg, ("suite", "selection_role"), spec["roles_smoke"][0])
    _set(cfg, ("suite", "evolution_role"), spec["roles_smoke"][1])
    _set(cfg, ("evolution", "max_generations"), 1)
    _set(cfg, ("evolution", "candidates_per_generation"), 1)
    _set(cfg, ("evolution", "max_candidate_evaluations"), 1)
    _set(cfg, ("evolution", "max_unique_full_evaluations"), 1)
    _set(cfg, ("evolution", "policy_adapter"), spec["adapter"])
    _set(cfg, ("evolution", "parent_bank"), "banks/empty")
    _set(cfg, ("evolution", "proposer_policy"), "base")  # same rationale as formal
    _set(cfg, ("evolution", "evidence_contract"), "e1_salvage")  # same rationale as formal
    if spec["shrink_smoke_runtime"]:
        # bound smoke wall time: 4 tasks x (parent + analysis + 1 candidate), short episodes
        _set(cfg, ("runtime", "max_actions"), 12)
        _set(cfg, ("runtime", "max_tool_calls"), 8)
        _set(cfg, ("runtime", "max_wall_ms"), 300000)
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combo", choices=(*COMBOS,), action="append",
                    help="repeatable; default = all four combos")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    combos = list(args.combo) if args.combo else list(COMBOS)
    out_dir = Path(args.out_dir)
    summary = {}
    for combo in combos:
        spec = COMBOS[combo]
        mother = yaml.safe_load((RSI_ROOT / spec["mother"]).read_text(encoding="utf-8"))
        for mode, maker in (("formal", make_formal), ("smoke", make_smoke)):
            cfg = maker(combo, mother)
            out = out_dir / (f"evolve_round_a{spec['file_infix']}_{mode}_20261203.yaml")
            if not args.check:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
            evo = cfg["evolution"]
            summary[f"{combo}/{mode}"] = {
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
                "evidence_contract": evo.get("evidence_contract", "enforce"),
                "episode_budget": spec["budget"] if mode == "formal" else "smoke: 1 gen x 1 cand, caps=1",
                "out": str(out),
            }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
