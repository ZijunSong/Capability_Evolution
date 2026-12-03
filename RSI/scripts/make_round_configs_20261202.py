#!/usr/bin/env python3
"""Generate the three round configs from the validated mother config (plan §6).

Mother: configs/adv_pilot_20261122/alfworld_1ep27b_harnessopd.yaml
Outputs: configs/round_20261202/alfworld_27b_round{A,B1,B2}.yaml

Paths the round driver resolves at launch carry PLACEHOLDER tokens:

    ``ROUND_INIT_ADAPTER``   — the round-start parent adapter (A: M_F export;
                               B2: the B1-accepted adapter; B1: REMOVED)
    ``ROUND_TRAIN_BANK``     — the CLI --bank (A: the T_A projection; B1/B2:
                               the residual product — must match
                               harness_plan.student_bank)
    ``ROUND_OVERLAY_BANK``   — harness_plan.teacher_overlay_bank (B only)
    ``ROUND_SCHEDULE``       — the frozen episode_schedule.jsonl

``scripts/run_round_pipeline.py prepare-launch`` substitutes them into a
launch copy under runs/round_20261202/launch/ — the frozen source configs are
never edited.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

RSI_ROOT = Path(__file__).resolve().parent.parent
MOTHER = RSI_ROOT / "configs" / "adv_pilot_20261122" / "alfworld_1ep27b_harnessopd.yaml"
OUT_DIR = RSI_ROOT / "configs" / "round_20261202"


def _set(d: dict, path: tuple, value) -> None:
    cur = d
    for k in path[:-1]:
        cur = cur.setdefault(k, {})
    cur[path[-1]] = value


def _pop(d: dict, path: tuple) -> None:
    cur = d
    for k in path[:-1]:
        cur = cur.get(k, {})
    cur.pop(path[-1], None)


def make_role(mother: dict, role: str) -> dict:
    cfg = copy.deepcopy(mother)
    if role == "A":
        _set(cfg, ("campaign_id",), "round_a_27b_20261202_r1")
        _set(cfg, ("training", "target_optimizer_steps"), 42)
        _set(cfg, ("training", "max_rollout_batches"), 42)
        _set(cfg, ("training", "batch_start"), 0)
        _set(cfg, ("training", "init_adapter"), "ROUND_INIT_ADAPTER")
        _set(cfg, ("training", "episode_schedule"), "ROUND_SCHEDULE")
        _set(cfg, ("policy", "teacher_sync"), "frozen_round_start")
        _set(cfg, ("training", "aux_capability_gated"), False)
        _pop(cfg, ("training", "harness_plan"))
        # A keeps the legacy CLI bank injection — the T_A projection replaces
        # the old training bank path (plan §6: "把已有训练 bank 路径换成 T_A")
        _set(cfg, ("training", "cli_bank"), "banks/alfworld_bank_adv_v1_27b")
    elif role == "B1":
        _set(cfg, ("campaign_id",), "round_b1_27b_20261202_r1")
        _set(cfg, ("training", "target_optimizer_steps"), 21)
        _set(cfg, ("training", "max_rollout_batches"), 21)
        _set(cfg, ("training", "batch_start"), 0)
        _set(cfg, ("training", "episode_schedule"), "ROUND_SCHEDULE")
        _set(cfg, ("policy", "teacher_sync"), "frozen_round_start")
        _set(cfg, ("training", "aux_capability_gated"), True)
        _pop(cfg, ("training", "init_adapter"))  # B1 = base round, empty snapshot
        _set(
            cfg,
            ("training", "harness_plan"),
            {
                "student_bank": "ROUND_TRAIN_BANK",
                "teacher_overlay_bank": "ROUND_OVERLAY_BANK",
                "selected_capability_id": "finish_clear_pending",
            },
        )
    elif role == "B2":
        _set(cfg, ("campaign_id",), "round_b2_27b_20261202_r1")
        _set(cfg, ("training", "target_optimizer_steps"), 21)
        _set(cfg, ("training", "max_rollout_batches"), 21)
        _set(cfg, ("training", "batch_start"), 21)  # continue B1's global numbering
        _set(cfg, ("training", "init_adapter"), "ROUND_INIT_ADAPTER")
        _set(cfg, ("training", "episode_schedule"), "ROUND_SCHEDULE")
        _set(cfg, ("policy", "teacher_sync"), "frozen_round_start")
        _set(cfg, ("training", "aux_capability_gated"), True)
        _set(
            cfg,
            ("training", "harness_plan"),
            {
                "student_bank": "ROUND_TRAIN_BANK",
                "teacher_overlay_bank": "ROUND_OVERLAY_BANK",
                "selected_capability_id": "ROUND_CAPABILITY_ID",
            },
        )
    else:
        raise ValueError(f"unknown role {role}")
    # opd.lambda stays 0 (no double counting) — inherited from the mother
    _set(cfg, ("execution", "round_id"), f"round_{role.lower()}_20261202")
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mother", default=str(MOTHER))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--check", action="store_true", help="validate placeholders only, print summary")
    args = ap.parse_args()

    mother = yaml.safe_load(Path(args.mother).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    summary = {}
    for role in ("A", "B1", "B2"):
        cfg = make_role(mother, role)
        out = out_dir / f"alfworld_27b_round{role}.yaml"
        if not args.check:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        summary[role] = {
            "campaign_id": cfg["campaign_id"],
            "target_optimizer_steps": cfg["training"]["target_optimizer_steps"],
            "batch_start": cfg["training"]["batch_start"],
            "teacher_sync": cfg["policy"]["teacher_sync"],
            "harness_plan": cfg["training"].get("harness_plan"),
            "init_adapter": cfg["training"].get("init_adapter", "(absent)"),
            "out": str(out),
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
