"""Freeze the round panels (plan §2.2).

From the FROZEN split manifest, pre-freeze three non-final read panels:

- ``search_dev``  48  — A and B2 fixed-budget evolution
- ``probe_dev``   32  — B pre-decision probe prefixes
- ``decision_dev`` 96 — A triage (seeds 42/123), B per-round acceptance

Rules pinned by the plan:
- prefer ``weight_dev`` as the source pool;
- stratify by ALFWorld task TYPE, fixed sha256 order;
- all variants of one underlying game instance (a split ``group``) stay in
  ONE panel — a group is never split across panels;
- groups overlapping ``work_train`` / ``final_test`` are structurally
  impossible (SplitManifest group-disjointness), but overlaps with EXISTING
  panel artifacts (e.g. e2_dev_panel_96) are recorded and excluded when
  possible;
- the output lands in an INDEPENDENT absolute path with its own digest.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from rsi.contracts.errors import ProtocolViolation

PANEL_SIZES = {"search_dev": 48, "probe_dev": 32, "decision_dev": 96}
PANEL_ORDER = ("search_dev", "probe_dev", "decision_dev")


def alfworld_task_type(task_id: str) -> str:
    """The task template embedded in an ALFWorld task id (stratification key).

    ``alfworld:train/json_2.1.1/train/look_at_obj_in_light-AlarmClock-...-31``
    → ``look_at_obj_in_light``.  Unknown shapes fall back to a stable prefix.
    """
    m = re.match(r"alfworld:[^/]*/[^/]*/[^/]+/([a-z_]+)-", task_id)
    if m:
        return m.group(1)
    return "other:" + task_id.rsplit("/", 1)[-1].split("-")[0]


def webshop_task_type(task_id: str) -> str:
    """Stratification key for WebShop task ids.

    WebShop has no task templates — the split manifest already groups tasks
    by asin family (``webshop:B00004RDMR`` → its goal ids), and family
    integrity across panels is enforced by the group machinery itself.  The
    stratification key is therefore the constant ``"webshop"`` (proportional
    allocation degenerates to fixed-hash order over groups).
    """
    return "webshop"


_TASK_TYPE_BY_DOMAIN = {"alfworld": alfworld_task_type, "webshop": webshop_task_type}


def _fixed_key(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def freeze_round_panels(
    *,
    manifests: Mapping[str, Any],
    out_path: str | Path,
    sizes: Mapping[str, int] | None = None,
    source_role: str = "weight_dev",
    exclude_task_ids: tuple[str, ...] = (),
    domain: str = "alfworld",
) -> dict[str, Any]:
    """Freeze the three panels and write the panel artifact.

    ``manifests`` is what :func:`rsi.evaluation.data_prep.load_split_manifests`
    returns (domain → SplitManifest).  Deterministic: no RNG, only fixed-hash
    ordering.  Returns the written payload.
    """
    sizes = dict(sizes or PANEL_SIZES)
    manifest = manifests.get(domain)
    if manifest is None:
        raise ProtocolViolation(f"no frozen split manifest for domain {domain!r}")

    source_ids = list(manifest.role_tasks(source_role))
    if not source_ids:
        raise ProtocolViolation(f"source role {source_role!r} is empty in the frozen manifest")

    # group membership: every variant of one game instance shares a group id
    task_to_group: dict[str, str] = {}
    for gid, members in (manifest.groups or {}).items():
        for t in members:
            task_to_group[t] = gid

    excluded = set(exclude_task_ids)
    # group-intact candidate pool, keyed by group (ungrouped tasks form
    # singleton groups from their own id)
    groups: dict[str, list[str]] = defaultdict(list)
    for t in source_ids:
        if t in excluded:
            continue
        groups[task_to_group.get(t, t)].append(t)
    for gid in list(groups):
        groups[gid] = sorted(groups[gid])

    # overlap accounting against existing panel artifacts is done by the
    # CALLER (it knows which artifacts exist); here we record what we saw.
    _type_fn = _TASK_TYPE_BY_DOMAIN.get(domain, alfworld_task_type)
    type_of = {t: _type_fn(t) for gid, members in groups.items() for t in members}
    type_counts = Counter(type_of.values())

    # fixed-hash group order; stratification walks the order and fills each
    # type's quota round-robin so panels spread across task types
    group_order = sorted(groups, key=lambda g: _fixed_key(g))

    panels: dict[str, dict[str, Any]] = {}
    remaining = {p: dict(sizes) for p in PANEL_ORDER}
    chosen_groups: dict[str, set[str]] = {p: set() for p in PANEL_ORDER}

    def _group_type(gid: str) -> str:
        return type_of[groups[gid][0]]

    # per-type queue in fixed-hash order
    by_type: dict[str, list[str]] = defaultdict(list)
    for gid in group_order:
        by_type[_group_type(gid)].append(gid)

    # global quota per panel: exact sizes; stratified proportionally to the
    # source type mix (largest-remainder), groups consumed whole.
    total_groups = len(group_order)
    alloc: dict[str, dict[str, int]] = {}
    for p in PANEL_ORDER:
        target = int(sizes[p])
        # proportional share per type, largest-remainder rounding
        raw = {ty: target * c / max(1, sum(type_counts.values())) for ty, c in type_counts.items()}
        base = {ty: int(v) for ty, v in raw.items()}
        # distribute the remainder by fractional part desc, fixed-hash tiebreak
        rema = target - sum(base.values())
        frac_order = sorted(raw, key=lambda ty: (-(raw[ty] - base[ty]), _fixed_key(p + ty)))
        for ty in frac_order[:rema]:
            base[ty] += 1
        alloc[p] = base

    taken: set[str] = set()
    for p in PANEL_ORDER:
        # walk types in fixed order; inside a type walk groups in fixed order
        for ty in sorted(alloc[p], key=lambda t: _fixed_key(p + ":" + t)):
            want = alloc[p][ty]
            got = 0
            for gid in by_type.get(ty, []):
                if got >= want:
                    break
                if gid in taken:
                    continue
                members = groups[gid]
                # panels are counted in TASKS; a group may exceed the slot
                # only when it is the last one that can fill the type quota
                if got + len(members) > want and got > 0:
                    continue
                panels.setdefault(p, {"task_ids": [], "groups": []})
                panels[p]["task_ids"].extend(members)
                panels[p]["groups"].append(gid)
                chosen_groups[p].add(gid)
                taken.add(gid)
                got += len(members)

    # fill any shortfall round-robin from still-free groups (fixed-hash order)
    for p in PANEL_ORDER:
        shortfall = int(sizes[p]) - len(panels.get(p, {}).get("task_ids", []))
        while shortfall > 0:
            gid = next((g for g in group_order if g not in taken), None)
            if gid is None:
                break
            members = groups[gid]
            panels.setdefault(p, {"task_ids": [], "groups": []})
            panels[p]["task_ids"].extend(members)
            panels[p]["groups"].append(gid)
            taken.add(gid)
            shortfall -= len(members)

    for p in PANEL_ORDER:
        got_n = len(panels.get(p, {}).get("task_ids", []))
        if got_n < int(sizes[p]):
            raise ProtocolViolation(
                f"panel {p} undershoots its frozen size: {got_n} < {sizes[p]} "
                f"(source pool too small after exclusions)"
            )
        panels[p]["task_ids"].sort()
        panels[p]["groups"].sort()
        panels[p]["size"] = len(panels[p]["task_ids"])
        panels[p]["type_counts"] = dict(sorted(Counter(type_of[t] for t in panels[p]["task_ids"]).items()))

    # panel-level disjointness is mandatory
    seen: dict[str, str] = {}
    for p in PANEL_ORDER:
        for t in panels[p]["task_ids"]:
            if t in seen and seen[t] != p:
                raise ProtocolViolation(f"task {t} frozen into two panels ({seen[t]} and {p})")
            seen[t] = p

    payload = {
        "schema": "round_panels_v1",
        "source_manifest_digest": manifest.digest(),
        "source_role": source_role,
        "source_pool_size": len(source_ids),
        "excluded_task_ids": sorted(excluded),
        "panels": {p: panels[p] for p in PANEL_ORDER},
        "total_frozen_tasks": sum(len(panels[p]["task_ids"]) for p in PANEL_ORDER),
        "group_intact": True,
    }
    payload["digest"] = hashlib.sha256(
        json.dumps({k: v for k, v in payload.items() if k != "digest"}, sort_keys=True).encode()
    ).hexdigest()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
