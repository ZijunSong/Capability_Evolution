#!/usr/bin/env python3
"""Generate the round-A evolution configs (plan 20261202 §3.1 / §9.2).

Mother: configs/rsi_alfworld_react_27b_v3.yaml (the E1 27B evolution runtime
template).  Outputs under configs/round_20261202/:

- evolve_round_a_20261203.yaml       — formal A-line evolution
- evolve_round_a_smoke_20261203.yaml — full-path smoke (4-task panel)

Budget mapping (§3.1: "筛选上限 4 个候选 … 最多 144 个搜索 episode … 复用相同
身份 rollout"):
- The runtime has NO same-identity rollout reuse across panel runs
  (evolution.exact_cache is an unconsumed legacy doc key), so the 16→48
  two-stage screen cannot reuse stage-1 episodes in stage 2.  The budget-exact
  mapping is ONE generation on the FULL frozen 48-task search_dev panel:
  parent 48 + 2 candidates × 48 = 144 episodes exactly, with the parent
  measured on the SAME 48 tasks (§3.1's paired selection metric).  The
  4-candidate cap stays a cap (2 ≤ 4); the screen-at-16 triage stage is
  replaced by the candidate cap itself.  Deviation recorded in the experiment
  doc.
- suite.evolution_role is set EMPTY: the separate analysis pass would re-roll
  the parent on a second panel (+48 episodes → 192 > 144).  The packet still
  carries REAL action/observation steps from the panel's per-task telemetry
  (evolution/service.py analysis gate).
- seed 42 per plan §2.2 ("search_dev，seed 42").
- policy_adapter = M_F export (plan §3.1 "加载实评的 M_F adapter"); parent
  bank = banks/empty; archive_code_search + bank_only unchanged.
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
    cfg = copy.deepcopy(mother)
    _set(cfg, ("campaign_id",), "round_a_evolve_27b_20261203_r1")
    _set(cfg, ("seed",), 42)
    _set(cfg, ("suite", "split_manifest"), "data/splits/round_20261202_alfworld_split.json")
    _set(cfg, ("suite", "selection_role"), "search_dev")
    _set(cfg, ("suite", "evolution_role"), "")  # analysis pass OFF (144 budget)
    _set(cfg, ("evolution", "max_generations"), 1)
    _set(cfg, ("evolution", "candidates_per_generation"), 2)
    _set(cfg, ("evolution", "max_candidate_evaluations"), 2)
    _set(cfg, ("evolution", "max_unique_full_evaluations"), 2)
    _set(cfg, ("evolution", "policy_adapter"), M_F_ADAPTER)
    _set(cfg, ("evolution", "parent_bank"), "banks/empty")
    # Proposer edits in BASE-model voice: the M_F adapter is RL-tuned for
    # ALFWorld actions and its proposer-format output degenerates (2026-12-03
    # smoke: 3/3 attempts emitted a bare flat-file envelope, failing the
    # §4.3 evidence contract).  E1's proven proposer was the base 27B.
    _set(cfg, ("evolution", "proposer_policy"), "base")
    return cfg


def make_smoke(mother: dict) -> dict:
    cfg = copy.deepcopy(mother)
    _set(cfg, ("campaign_id",), "round_a_evolve_smoke_20261203_r1")
    _set(cfg, ("seed",), 42)
    _set(cfg, ("suite", "split_manifest"), "data/splits/round_20261202_alfworld_smoke.json")
    _set(cfg, ("suite", "selection_role"), "search_dev_smoke")
    _set(cfg, ("suite", "evolution_role"), "")  # same gate path exercised
    _set(cfg, ("evolution", "max_generations"), 1)
    _set(cfg, ("evolution", "candidates_per_generation"), 1)
    _set(cfg, ("evolution", "max_candidate_evaluations"), 1)
    _set(cfg, ("evolution", "max_unique_full_evaluations"), 1)
    _set(cfg, ("evolution", "policy_adapter"), M_F_ADAPTER)
    _set(cfg, ("evolution", "parent_bank"), "banks/empty")
    _set(cfg, ("evolution", "proposer_policy"), "base")  # same rationale as formal
    # bound smoke wall time: 4 tasks x (rollout + 1 candidate), short episodes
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
            "episode_budget": "parent 48 + 2x48 = 144" if name == "formal" else "parent 4 + 1x4 = 8",
            "out": str(out),
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
