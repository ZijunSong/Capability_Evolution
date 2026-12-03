#!/usr/bin/env python3
"""Freeze the WebShop scout task list (probe v2, pre-registered in
docs/webshop_roundB_probe_partial_internalization_20261203.md iteration 9).

The v1 probe sampled NO finish-prone states (32/32 probe_dev episodes ended
purchased under the residual harness) — the uniformly frozen panel never
touched the hard tasks where premature finish actually lives.  v2 therefore
scouts weight_dev with the MINIMAL bank and probes the finish-prone subset.

Scout pool: weight_dev MINUS all three frozen round panels (probe_dev /
decision_dev / search_dev must stay untouched by scouting) — the next 64
task ids in fixed sha256 group-hash order, groups kept intact (a group is
never partially scouted).

Deterministic: no RNG, fixed-hash ordering only.  Output carries provenance
+ digest; the collector and the hard-set freeze both consume this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))


def _fixed_key(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--panels", required=True, help="frozen round panels JSON")
    ap.add_argument("--role", default="weight_dev",
                    help="split role to scout (weight_dev | harness_select | ...)")
    ap.add_argument("--hash-salt", default="scout20261204",
                    help="fixed-hash salt; different pools use distinct salts")
    ap.add_argument("--n-tasks", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from rsi.config import load_config
    from rsi.evaluation.data_prep import load_split_manifests

    cfg = load_config(args.config)
    manifest = load_split_manifests(cfg)["webshop"]
    weight_dev = set(manifest.role_tasks(args.role))

    panels = json.loads(Path(args.panels).read_text(encoding="utf-8"))
    reserved: set[str] = set()
    for p in panels["panels"].values():
        reserved.update(p["task_ids"])

    pool = sorted(weight_dev - reserved)
    if len(pool) < args.n_tasks:
        raise SystemExit(
            f"FATAL: scout pool too small after panel exclusion: {len(pool)} < {args.n_tasks}"
        )

    # group-intact selection in fixed-hash group order
    task_to_group = {}
    for gid, members in (manifest.groups or {}).items():
        for t in members:
            task_to_group[t] = gid
    groups: dict[str, list[str]] = {}
    for t in pool:
        groups.setdefault(task_to_group.get(t, t), []).append(t)
    for gid in groups:
        groups[gid] = sorted(groups[gid])

    picked: list[str] = []
    for gid in sorted(groups, key=lambda g: _fixed_key(args.hash_salt + ":" + g)):
        members = groups[gid]
        if len(picked) + len(members) > args.n_tasks and picked:
            continue
        picked.extend(members)
        if len(picked) >= args.n_tasks:
            break
    picked = sorted(picked[: args.n_tasks])

    payload = {
        "schema": "webshop_scout_tasks_v1",
        "purpose": "probe v2 finish-prone scouting (minimal bank), pre-registered iteration 9/13",
        "source_manifest_digest": manifest.digest(),
        "scout_role": args.role,
        "excluded_panels": ["probe_dev", "decision_dev", "search_dev"],
        "pool_size": len(pool),
        "task_ids": picked,
        "n_tasks": len(picked),
    }
    payload["digest"] = hashlib.sha256(
        json.dumps({k: v for k, v in payload.items() if k != "digest"},
                   sort_keys=True, default=str).encode()
    ).hexdigest()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"digest": payload["digest"][:16], "n_tasks": len(picked), "out": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
