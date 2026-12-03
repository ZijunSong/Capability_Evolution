"""E2 dev panel (plan §6.1: "固定 96 题，按任务家族抽样并保存 task IDs").

Stratified sample of 96 tasks from the FROZEN weight_dev split (788 tasks),
proportional to the 6 ALFWorld game-type families, deterministic under the
fixed seed.  Writes a panel file with a digest so every E2 arm and the paired
comparison reference the identical task set.

Usage:
    python3 scripts/make_e2_dev_panel.py \
        --manifest data/splits/e1_alfworld_v2_confirm.json \
        --out data/splits/e2_dev_panel_96.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsi.contracts.common import digest_of


def game_type(task_id: str) -> str:
    parts = task_id.split("/")
    return parts[3].split("-")[0] if len(parts) > 3 else "?"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/splits/e1_alfworld_v2_confirm.json")
    ap.add_argument("--role", default="weight_dev")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", default="data/splits/e2_dev_panel_96.json")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    domain_manifest = manifest["manifests"]["alfworld"]
    assignment = next(a for a in domain_manifest["assignments"] if a["role"] == args.role)
    tasks = sorted(assignment["task_ids"])  # freeze order before sampling

    by_family: dict[str, list[str]] = defaultdict(list)
    for t in tasks:
        by_family[game_type(t)].append(t)

    total = len(tasks)
    counts = {f: len(v) for f, v in by_family.items()}
    # largest-remainder apportionment of --size proportional to family counts
    raw = {f: args.size * n / total for f, n in counts.items()}
    base = {f: int(raw[f]) for f in counts}
    remainder = args.size - sum(base.values())
    order = sorted(counts, key=lambda f: (raw[f] - base[f], f), reverse=True)
    for f in order[:remainder]:
        base[f] += 1

    rng = random.Random(args.seed)
    panel: list[str] = []
    for f in sorted(by_family):
        k = base[f]
        panel.extend(sorted(rng.sample(by_family[f], k)))

    payload = {
        "schema_version": "rsi_dev_panel_v1",
        "source_manifest": args.manifest,
        "source_manifest_digest": domain_manifest.get("digest", ""),
        "source_role": args.role,
        "source_task_count": total,
        "panel_size": len(panel),
        "seed": args.seed,
        "family_counts": dict(sorted(Counter(game_type(t) for t in panel).items())),
        "task_ids": panel,
    }
    payload["digest"] = digest_of(payload["task_ids"])
    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"panel: {len(panel)} tasks -> {out}")
    print(f"digest: {payload['digest']}")
    for f, n in payload["family_counts"].items():
        print(f"  {n:3d}  {f}")

    # ---- derived EVAL manifest: the panel as a standalone weight_dev role ----
    # The panel shares task GROUPS with the original weight_dev, so it cannot
    # live in the same manifest (group-disjointness is group-level).  This
    # standalone manifest passes check_group_disjoint on its own and keeps the
    # `weight_dev` role name so eval configs use the standard --split.
    groups_all = domain_manifest["groups"]
    panel_groups = {
        g: list(members)
        for g, members in groups_all.items()
        if any(t in members for t in panel)
    }
    covered = {t for members in panel_groups.values() for t in members}
    missing = [t for t in panel if t not in covered]
    if missing:
        raise SystemExit(f"FATAL: panel tasks not covered by any group: {missing[:3]}")
    eval_manifest = {
        "schema_version": "rsi_split_v1",
        "campaign_id": "e2_dev_panel",
        "provenance": {
            "derived_from": args.manifest,
            "panel_digest": payload["digest"],
            "seed": args.seed,
            "note": "E2 dev panel (plan §6.1): 96-task family-stratified subsample "
            "of the frozen weight_dev split; eval-only manifest",
        },
        "manifests": {
            "alfworld": {
                "manifest_id": f"e2_dev_panel_{payload['digest'][:8]}:alfworld",
                "domain": "alfworld",
                "assignments": [
                    {"role": "weight_dev", "round_index": None, "task_ids": panel}
                ],
                "groups": panel_groups,
            }
        },
    }
    eval_manifest["manifests"]["alfworld"]["digest"] = digest_of(
        {
            "manifest_id": eval_manifest["manifests"]["alfworld"]["manifest_id"],
            "domain": "alfworld",
            "assignments": [{"role": "weight_dev", "task_ids": panel, "round_index": None}],
            "groups": {k: list(v) for k, v in sorted(panel_groups.items())},
        }
    )
    eval_out = out.with_name(out.stem + "_manifest.json")
    eval_out.write_text(json.dumps(eval_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"eval manifest: {len(panel_groups)} groups -> {eval_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
