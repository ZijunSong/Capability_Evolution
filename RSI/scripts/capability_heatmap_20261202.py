#!/usr/bin/env python3
"""Capability trigger-rate heatmap, text form (plan §8).

Reads a shadow-replay matrix JSON (scripts/shadow_replay_banks.py output) and
renders the version × feature table plus, per evolution step, the three
features that moved MOST (the plan's "增减最大的三项").  The evolution vs
removal directions are distinguishable by row order (parent → E_r → H_r).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--evolution-versions", nargs="*", default=[], help="row names produced by EVOLUTION (vs removal)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    data = json.loads(Path(args.matrix).read_text(encoding="utf-8"))
    matrix = data["matrix"]
    features = list(next(iter(matrix.values())).keys())
    versions = list(matrix.keys())

    lines = ["# capability trigger-rate heatmap (text form)", ""]
    header = "| version | " + " | ".join(features) + " |"
    lines += [header, "|" + "---|" * (len(features) + 1)]
    for v in versions:
        rows = [f"{matrix[v][f]:.3f}" for f in features]
        lines.append(f"| {v} | " + " | ".join(rows) + " |")
    lines.append("")
    lines.append("## top movers per step (parent = first row)")
    for name, movers in (data.get("top_movers") or {}).items():
        kind = "evolution" if name in set(args.evolution_versions) else "removal/internalization"
        lines.append(f"- **{name}** ({kind}): " + ", ".join(f"{f} {d:+.3f}" for f, d in movers))
    lines.append("")
    lines.append("## read-out")
    lines.append(
        "- guidance_injection/aux_verifier_request rising on an evolution row while "
        "falling on the internalization row = the 'end-verification → failure-recovery' shift."
    )
    lines.append("- premature_finish_block falling to 0 on H_r rows = the deleted duty is really gone.")

    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
