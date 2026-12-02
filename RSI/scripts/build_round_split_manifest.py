#!/usr/bin/env python3
"""Build the round 20261202 ALFWorld split manifest from the frozen panels.

Round plan 20261202 §2.2 froze three panels out of weight_dev (search_dev 48 /
probe_dev 32 / decision_dev 96, type-stratified, group-intact) into
runs/round_20261202/panels/round_20261202_panels.json.  The evolution/eval
runtime reads tasks through the MANIFEST (manifest_is_authoritative), so the
frozen panels must be registered as roles in a split manifest.

Outputs (one file per mode, both self-digested so `data prepare` freezes them
instead of regenerating):

- data/splits/round_20261202_alfworld_split.json   (formal: search_dev 48)
- data/splits/round_20261202_alfworld_smoke.json   (smoke: search_dev_smoke =
  the first 4 of the frozen 48; smoke never touches the formal roles)

Construction rules (both enforced as assertions, not conventions):
- The panel task sets may overlap ONLY weight_dev (they were carved from it);
  any overlap with work_train / harness_select / confirm_* / final_test /
  transfer_test is a hard error (plan §2.2 identity check).
- The carved tasks are REMOVED from weight_dev in the new manifest: the
  strict validate_data rules ("a task in two roles" / "a group in two roles")
  stay in force — the panels re-home their tasks, they are not a second copy.
- groups stays the FULL original mapping; only assignments change.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))

from rsi.contracts.task import DATA_ROLES, SplitAssignment, SplitManifest  # noqa: E402

SOURCE_MANIFEST = RSI_ROOT / "data/splits/e1_alfworld_v2_confirm.json"
PANELS_JSON = RSI_ROOT / "runs/round_20261202/panels/round_20261202_panels.json"
OUT_FORMAL = RSI_ROOT / "data/splits/round_20261202_alfworld_split.json"
OUT_SMOKE = RSI_ROOT / "data/splits/round_20261202_alfworld_smoke.json"

PANEL_ROLES = ("search_dev", "probe_dev", "decision_dev")
UNTOUCHABLE_ROLES = ("work_train", "harness_select", "confirm_h", "confirm_w", "final_test", "transfer_test")

for _r in (*PANEL_ROLES, "search_dev_smoke"):
    assert _r in DATA_ROLES, f"role {_r!r} not registered in DATA_ROLES (contracts/task.py)"


def _assignments_to_json(assignments: tuple[SplitAssignment, ...]) -> list[dict]:
    return [
        {"role": a.role, "task_ids": list(a.task_ids), "round_index": a.round_index}
        for a in assignments
    ]


def _validate(manifest: SplitManifest) -> list[str]:
    """Mirror evaluation.data_prep.validate_data's strictness locally (the
    formal `data validate` will re-run it on the written file)."""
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


def build(out_path: Path, manifest_id: str, *, smoke: bool) -> dict:
    src = json.loads(SOURCE_MANIFEST.read_text("utf-8"))
    dom = src["manifests"]["alfworld"]
    panels = json.loads(PANELS_JSON.read_text("utf-8"))

    orig_assign = {
        str(a["role"]): (list(a["task_ids"]), a.get("round_index"))
        for a in dom["assignments"]
    }
    for role in PANEL_ROLES:
        assert role in orig_assign or role not in orig_assign  # noqa: PLW0127 — readability
        assert role not in orig_assign, f"source manifest already has role {role}"

    panel_ids: dict[str, list[str]] = {}
    for role in PANEL_ROLES:
        p = panels["panels"][role]
        ids = list(p["task_ids"])
        assert len(ids) == int(p["size"]), f"{role} size mismatch: {len(ids)} != {p['size']}"
        panel_ids[role] = ids

    # Identity check (plan §2.2): panels overlap ONLY weight_dev.
    for role, ids in panel_ids.items():
        for other in UNTOUCHABLE_ROLES:
            other_ids = set(orig_assign[other][0])
            clash = sorted(set(ids) & other_ids)
            assert not clash, f"panel {role} overlaps {other}: {clash[:3]}"
    all_panel = set().union(*panel_ids.values())  # type: ignore[arg-type]
    wd_ids, wd_round = orig_assign["weight_dev"]
    missing = sorted(all_panel - set(wd_ids))
    assert not missing, f"panel tasks absent from weight_dev: {missing[:3]}"

    # Re-home: weight_dev loses the carved tasks.
    wd_kept = [t for t in wd_ids if t not in all_panel]
    new_assign: dict[str, tuple[list[str], int | None]] = {}
    for role, (ids, rnd) in orig_assign.items():
        if role == "weight_dev":
            new_assign[role] = (wd_kept, rnd)
        else:
            new_assign[role] = (ids, rnd)
    if smoke:
        smoke_ids = panel_ids["search_dev"][:4]
        new_assign["search_dev_smoke"] = (smoke_ids, None)
    else:
        new_assign["search_dev"] = (panel_ids["search_dev"], None)
        new_assign["probe_dev"] = (panel_ids["probe_dev"], None)
        new_assign["decision_dev"] = (panel_ids["decision_dev"], None)

    # Role order: original order first, then the panel roles (or the smoke
    # substitute) in canonical order.
    ordered_roles = [r for r in orig_assign if r != "weight_dev"]
    ordered_roles = ["work_train", "harness_select", "weight_dev"] + [
        r for r in ordered_roles if r not in ("work_train", "harness_select", "weight_dev")
    ]
    tail = ["search_dev_smoke"] if smoke else list(PANEL_ROLES)
    ordered_roles += [r for r in tail if r in new_assign]

    assignments = tuple(
        SplitAssignment(role=r, task_ids=tuple(new_assign[r][0]), round_index=new_assign[r][1])
        for r in ordered_roles
    )
    manifest = SplitManifest(
        manifest_id=manifest_id,
        domain="alfworld",
        assignments=assignments,
        groups={k: tuple(v) for k, v in dom["groups"].items()},
    )
    problems = _validate(manifest)
    assert not problems, f"validation failed for {manifest_id}: {problems[:5]}"

    payload = {
        "campaign_id": "round_a_evolve_smoke_20261203_r1" if smoke else "round_a_evolve_27b_20261203_r1",
        "schema_version": src.get("schema_version", "split_manifest_v2"),
        "manifests": {
            "alfworld": {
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
        "roles": {a.role: len(a.task_ids) for a in assignments},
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
    formal = build(OUT_FORMAL, "round_20261202_alfworld_panels_v1", smoke=False)
    smoke = build(OUT_SMOKE, "round_20261202_alfworld_panels_smoke_v1", smoke=True)
    print(json.dumps({"formal": formal, "smoke": smoke}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
