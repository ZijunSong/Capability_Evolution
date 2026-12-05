#!/usr/bin/env python3
"""Build the WebShop B0 round split manifest from the frozen panels.

Mirrors scripts/build_round_split_manifest.py (the ALFWorld round-A builder)
for the WebShop line (plan v2 §2.2):

- source: data/splits/e1_webshop_v2_confirm.json  (weight_dev 2153 tasks)
- panels: data/splits/frozen_panels/round_webshop_20261203_panels.json
  (search_dev 48 / probe_dev 32 / decision_dev 96, group-intact, carved from
  weight_dev — the panels file's source_manifest_digest must equal the source
  manifest's digest, asserted).

Outputs (one file per mode, self-digested so `data prepare` freezes them):
- data/splits/round_20261203_webshop_split.json         (formal: the 3 roles)
- data/splits/round_20261203_webshop_smoke.json         (smoke: decision_dev_smoke
  = the first 12 frozen decision_dev tasks; smoke never touches formal roles)

Construction rules (asserted, not conventions) — identical to the ALFWorld
builder: panels overlap ONLY weight_dev; carved tasks are REMOVED from
weight_dev; groups stays the FULL original mapping; only assignments change.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))

from rsi.contracts.task import DATA_ROLES, SplitAssignment, SplitManifest  # noqa: E402

SOURCE_MANIFEST = RSI_ROOT / "data/splits/e1_webshop_v2_confirm.json"
PANELS_JSON = RSI_ROOT / "data/splits/frozen_panels/round_webshop_20261203_panels.json"
OUT_FORMAL = RSI_ROOT / "data/splits/round_20261203_webshop_split.json"
OUT_SMOKE = RSI_ROOT / "data/splits/round_20261203_webshop_smoke.json"
SMOKE_N = 12

PANEL_ROLES = ("search_dev", "probe_dev", "decision_dev")
UNTOUCHABLE_ROLES = ("work_train", "harness_select", "confirm_h", "confirm_w", "final_test", "transfer_test")
DOMAIN = "webshop"

for _r in (*PANEL_ROLES, "decision_dev_smoke"):
    assert _r in DATA_ROLES, f"role {_r!r} not registered in DATA_ROLES (contracts/task.py)"


def _assignments_to_json(assignments: tuple[SplitAssignment, ...]) -> list[dict]:
    return [
        {"role": a.role, "task_ids": list(a.task_ids), "round_index": a.round_index}
        for a in assignments
    ]


def _validate(manifest: SplitManifest) -> list[str]:
    problems: list[str] = []
    try:
        manifest.check_group_disjoint()
    except ValueError as e:
        problems.append(f"group-disjoint: {e}")
    seen: dict[str, str] = {}
    for a in manifest.assignments:
        for tid in a.task_ids:
            if tid in seen and seen[tid] != a.role:
                problems.append(f"task {tid} in both {seen[tid]} and {a.role}")
            seen[tid] = a.role
    covered = {tid for members in manifest.groups.values() for tid in members}
    for a in manifest.assignments:
        uncovered = [tid for tid in a.task_ids if tid not in covered]
        if uncovered:
            problems.append(f"role {a.role}: {len(uncovered)} tasks not covered by any group (e.g. {uncovered[0]})")
    return problems


def build(out_path: Path, manifest_id: str, campaign_id: str, *, smoke: bool) -> dict:
    src = json.loads(SOURCE_MANIFEST.read_text("utf-8"))
    dom = src["manifests"][DOMAIN]
    panels = json.loads(PANELS_JSON.read_text("utf-8"))

    if panels["source_manifest_digest"] != dom["digest"]:
        raise SystemExit(
            f"FATAL: panels source digest {panels['source_manifest_digest'][:16]} "
            f"!= source manifest digest {dom['digest'][:16]}"
        )

    orig_assign = {
        str(a["role"]): (list(a["task_ids"]), a.get("round_index"))
        for a in dom["assignments"]
    }
    for role in PANEL_ROLES:
        assert role not in orig_assign, f"source manifest already has role {role}"

    panel_ids: dict[str, list[str]] = {}
    for role in PANEL_ROLES:
        p = panels["panels"][role]
        ids = list(p["task_ids"])
        assert len(ids) == int(p["size"]), f"{role} size mismatch: {len(ids)} != {p['size']}"
        panel_ids[role] = ids

    # Identity check: panels overlap ONLY weight_dev.
    for role, ids in panel_ids.items():
        for other in UNTOUCHABLE_ROLES:
            other_ids = set(orig_assign[other][0])
            clash = sorted(set(ids) & other_ids)
            assert not clash, f"panel {role} overlaps {other}: {clash[:3]}"
    all_panel = set().union(*panel_ids.values())
    wd_ids, wd_round = orig_assign["weight_dev"]
    missing = sorted(all_panel - set(wd_ids))
    assert not missing, f"panel tasks absent from weight_dev: {missing[:3]}"

    # Re-home: weight_dev loses the carved tasks.
    wd_kept = [t for t in wd_ids if t not in all_panel]
    new_assign: dict[str, tuple[list[str], int | None]] = {}
    for role, (ids, rnd) in orig_assign.items():
        new_assign[role] = (wd_kept, rnd) if role == "weight_dev" else (ids, rnd)
    if smoke:
        smoke_ids = panel_ids["decision_dev"][:SMOKE_N]
        new_assign["decision_dev_smoke"] = (smoke_ids, None)
        tail = ["decision_dev_smoke"]
    else:
        new_assign["search_dev"] = (panel_ids["search_dev"], None)
        new_assign["probe_dev"] = (panel_ids["probe_dev"], None)
        new_assign["decision_dev"] = (panel_ids["decision_dev"], None)
        tail = list(PANEL_ROLES)

    ordered_roles = ["work_train", "harness_select", "weight_dev"] + [
        r for r in orig_assign if r not in ("work_train", "harness_select", "weight_dev")
    ]
    ordered_roles += [r for r in tail if r in new_assign]

    assignments = tuple(
        SplitAssignment(role=r, task_ids=tuple(new_assign[r][0]), round_index=new_assign[r][1])
        for r in ordered_roles
    )
    manifest = SplitManifest(
        manifest_id=manifest_id,
        domain=DOMAIN,
        assignments=assignments,
        groups={k: tuple(v) for k, v in dom["groups"].items()},
    )
    problems = _validate(manifest)
    assert not problems, f"validation failed for {manifest_id}: {problems[:5]}"

    payload = {
        "campaign_id": campaign_id,
        "schema_version": src.get("schema_version", "split_manifest_v2"),
        "manifests": {
            DOMAIN: {
                "manifest_id": manifest.manifest_id,
                "domain": manifest.domain,
                "assignments": _assignments_to_json(manifest.assignments),
                "groups": {k: list(v) for k, v in manifest.groups.items()},
                "digest": manifest.digest(),
            }
        },
        "source_manifest_digest": panels.get("source_manifest_digest", dom.get("digest", "")),
        "panels_digest": panels.get("digest", ""),
        "weight_dev_size_before": len(wd_ids),
        "weight_dev_size_after": len(wd_kept),
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
    return {
        "out": str(out_path),
        "manifest_id": manifest_id,
        "digest": manifest.digest(),
        "roles": {a.role: len(a.task_ids) for a in assignments if a.role in tail or a.role == "weight_dev"},
        "weight_dev": f"{len(wd_ids)} -> {len(wd_kept)}",
    }


def main() -> int:
    global SOURCE_MANIFEST, PANELS_JSON  # noqa: PLW0603
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(SOURCE_MANIFEST))
    ap.add_argument("--panels", default=str(PANELS_JSON))
    args = ap.parse_args()
    SOURCE_MANIFEST = Path(args.source)
    PANELS_JSON = Path(args.panels)
    formal = build(OUT_FORMAL, "round_20261203_webshop_panels_v1", "webshop_b0_round_probe_20261205", smoke=False)
    smoke = build(OUT_SMOKE, "round_20261203_webshop_panels_smoke_v1", "webshop_b0_round_probe_20261205", smoke=True)
    print(json.dumps({"formal": formal, "smoke": smoke}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
