"""Export the frozen episode schedule (plan §2.3).

One JSONL line per GLOBAL batch:

    {"step": i, "episodes": [{"slot": s, "domain": ..., "task_id": ..., "seed": ...}]}

- reuses the trainer's deterministic ``_build_episode_specs`` so the schedule
  matches exactly what a fresh run of the mother config would sample;
- 42 global batches × 16 episodes/rank-world = 672 slots (§2.4: 16 cards,
  1 episode per rank per step);
- A consumes the full list; B1 the batches 0..20 and B2 the batches 21..41
  (B2 starts seed/cursor numbering at global batch 21 via
  ``training.batch_start``);
- records the deduplicated coverage (unique tasks) and repeat counts.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from rsi.contracts.errors import ProtocolViolation


def export_episode_schedule(
    cfg: Any,
    *,
    total_batches: int = 42,
    episodes_per_step: int = 16,
    out_path: str | Path,
) -> dict[str, Any]:
    """Write the schedule JSONL and return coverage stats."""
    from rsi.training.service import _build_episode_specs

    lines: list[str] = []
    coverage: Counter[str] = Counter()
    per_step: list[int] = []
    for step in range(total_batches):
        specs = _build_episode_specs(cfg, step, episodes_per_step)
        if not specs:
            raise ProtocolViolation(
                f"episode schedule: step {step} produced 0 specs — check suite.domains"
            )
        per_step.append(len(specs))
        eps = []
        for slot, sp in enumerate(specs):
            coverage[sp["task_id"]] += 1
            eps.append(
                {
                    "slot": slot,
                    "domain": sp["domain"],
                    "task_id": sp["task_id"],
                    "seed": int(sp["seed"]),
                }
            )
        lines.append(json.dumps({"step": step, "episodes": eps}, ensure_ascii=False))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    repeats = {t: c for t, c in coverage.items() if c > 1}
    stats = {
        "total_batches": total_batches,
        "episodes_per_step": per_step[0],
        "total_slots": sum(per_step),
        "unique_tasks": len(coverage),
        "repeat_tasks": len(repeats),
        "max_repeats_per_task": max(coverage.values()) if coverage else 0,
        "seed_rule": "cfg.seed + 1000*step + slot_index",
        "b1_batches": [0, min(20, total_batches - 1)],
        "b2_batches": [21, total_batches - 1] if total_batches > 21 else None,
    }
    sidecar = out.with_suffix(".stats.json")
    sidecar.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def load_episode_schedule(path: str | Path) -> dict[int, list[dict[str, Any]]]:
    """Load a schedule JSONL into {step: [episode specs]} (service.py format)."""
    p = Path(path)
    if not p.is_file():
        raise ProtocolViolation(f"episode schedule missing: {p}")
    schedule: dict[int, list[dict[str, Any]]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        schedule.setdefault(int(rec["step"]), []).extend(
            {
                "domain": str(e["domain"]),
                "task_id": str(e["task_id"]),
                "seed": int(e["seed"]),
            }
            for e in (rec.get("episodes") or [])
        )
    return schedule


def require_step(schedule: dict[int, list[dict[str, Any]]], step: int) -> list[dict[str, Any]]:
    """Frozen-schedule access with a hard failure on coverage holes (plan §4).

    A frozen schedule must cover EVERY batch of the run: a hole means the
    paired rounds would silently fall back to seed-derived episodes and the
    B1/B2 batch identity would break — refuse instead.
    """
    try:
        return schedule[int(step)]
    except (KeyError, TypeError):
        known = sorted(schedule.keys()) if hasattr(schedule, "keys") else []
        span = f"{min(known)}..{max(known)}" if known else "empty"
        raise ProtocolViolation(
            f"episode_schedule has no entry for step {step} (covers "
            f"{span}) — a frozen schedule must "
            "cover every batch of the run (plan §4)"
        ) from None
