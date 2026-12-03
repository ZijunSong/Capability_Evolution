#!/usr/bin/env python3
"""Freeze the round panels — thin CLI over rsi.rounds.panels (plan §2.2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))


def main() -> int:
    from rsi.evaluation.data_prep import load_split_manifests
    from rsi.config import load_config
    from rsi.rounds.panels import freeze_round_panels

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(RSI_ROOT / "data/splits/frozen_panels/round_20261202_panels.json"))
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--domain", default="alfworld")
    args = ap.parse_args()

    cfg = load_config(args.config)
    manifests = load_split_manifests(cfg)
    payload = freeze_round_panels(
        manifests=manifests, out_path=args.out, exclude_task_ids=tuple(args.exclude), domain=args.domain
    )
    print(json.dumps({k: payload[k] for k in ("digest", "source_pool_size", "total_frozen_tasks", "group_intact")}, indent=2))
    for name, panel in payload["panels"].items():
        print(f"  {name}: n={panel['size']} groups={len(panel['groups'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
