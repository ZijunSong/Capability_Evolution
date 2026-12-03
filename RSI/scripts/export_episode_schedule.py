#!/usr/bin/env python3
"""Export the frozen episode schedule — thin CLI over rsi.rounds.schedule."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))


def main() -> int:
    from rsi.config import load_config
    from rsi.rounds.schedule import export_episode_schedule

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(RSI_ROOT / "runs/round_20261202/schedule/episode_schedule.jsonl"))
    ap.add_argument("--total-batches", type=int, default=42)
    ap.add_argument("--episodes-per-step", type=int, default=16)
    args = ap.parse_args()

    cfg = load_config(args.config)
    stats = export_episode_schedule(
        cfg,
        total_batches=args.total_batches,
        episodes_per_step=args.episodes_per_step,
        out_path=args.out,
    )
    print(json.dumps({"out": args.out, **stats}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
