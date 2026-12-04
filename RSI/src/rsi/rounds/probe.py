"""Pre-decision behavior probe (plan §4.1).

Answers three questions about a candidate capability, BEFORE training:

1. Can the capability be judged from pre-decision public information?
   (the trigger predicate is pure and evaluates on the frozen prefix)
2. Does it provide training signal? (plain vs guided first proposals differ
   on fixed prefixes, and ``d_bank`` shows the same in the consumption path)
3. Can the runtime behavior be deleted after learning? (post-training replay
   of the same prefixes — §7.1 acceptance)

Counts over a fixed prefix set (~48: 32 trigger + 16 control, ≥8 tasks):

    good_plain, good_guided, bad_to_good, good_to_bad

The probe consumes RECORDED pre_sample_v1 prefixes whenever available and
falls back to probe_dev episodes; the actual first-proposal sampling is
injected via a ``sample_fn(prompt_plain, prompt_guided) -> proposal`` callable
so this module stays testable without GPUs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping

from rsi.contracts.errors import ProtocolViolation


def select_probe_prefixes(
    *,
    trigger_fn: Callable[[Any], bool],
    candidates: list[Mapping[str, Any]],
    n_trigger: int = 32,
    n_control: int = 16,
    min_tasks: int = 8,
    trigger_frame_filter: Callable[[Any], bool] | None = None,
    trigger_frame_label: str = "capability",
) -> dict[str, Any]:
    """Pick trigger + control prefixes from recorded decisions.

    Each candidate carries at least ``task_id`` and ``view`` (the frozen
    pre-decision public view).  Selection: all trigger candidates first,
    spread across tasks (round-robin by task), then controls matched as
    closely as possible by task; the report states the true denominators.

    ``trigger_frame_filter`` (probe v3, doc iteration 22): when set, the
    trigger half is restricted to the frame ``trigger_fn(c) AND filter(c)`` —
    e.g. states where the plain side's RECORDED sampled action is a Finish
    (the capability's target states, which a uniform trigger sample
    under-catches at ~9% prevalence).  Controls are ALWAYS selected from the
    full capability-false pool regardless of the frame.  The denominator note
    reports the frame size inside the trigger pool so the sampling power is
    auditable.
    """
    pool_triggers = [c for c in candidates if trigger_fn(c["view"])]
    if trigger_frame_filter is not None:
        triggers = [c for c in pool_triggers if trigger_frame_filter(c)]
    else:
        triggers = pool_triggers
    controls = [c for c in candidates if not trigger_fn(c["view"])]

    def _spread(pool: list[Mapping[str, Any]], n: int) -> list[Mapping[str, Any]]:
        by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for c in pool:
            by_task[str(c["task_id"])].append(c)
        # round-robin across tasks, fixed order within task
        ordered: list[Mapping[str, Any]] = []
        queues = [by_task[t] for t in sorted(by_task)]
        while len(ordered) < n and any(queues):
            for q in queues:
                if q and len(ordered) < n:
                    ordered.append(q.pop(0))
        return ordered

    picked_trigger = _spread(triggers, n_trigger)
    picked_control = _spread(controls, n_control)
    picked = picked_trigger + picked_control
    tasks_covered = sorted({str(c["task_id"]) for c in picked})
    if len(tasks_covered) < min_tasks and picked:
        raise ProtocolViolation(
            f"probe prefix set covers {len(tasks_covered)} tasks < {min_tasks} "
            "(plan §4.1) — widen the candidate pool before freezing"
        )
    return {
        "trigger": [dict(c) for c in picked_trigger],
        "control": [dict(c) for c in picked_control],
        "n_trigger_available": len(triggers),
        "n_control_available": len(controls),
        "trigger_pool_available": len(pool_triggers),
        "trigger_frame": trigger_frame_label,
        "tasks_covered": tasks_covered,
        "denominator_note": (
            f"{len(picked_trigger)}/{len(triggers)} trigger candidates used "
            f"({trigger_frame_label} frame"
            + (
                f": {len(triggers)} of {len(pool_triggers)} trigger-pool states"
                if trigger_frame_filter is not None
                else ""
            )
            + f"); {len(picked_control)}/{len(controls)} controls used"
        ),
    }


def run_probe(
    *,
    selected: Mapping[str, Any],
    sample_fn: Callable[[Mapping[str, Any], bool], str],
    judge_fn: Callable[[Mapping[str, Any], str, bool], bool],
) -> dict[str, Any]:
    """Run the plain/guided first-proposal probe and produce the counts.

    ``sample_fn(candidate, guided)`` returns the FIRST raw proposal under the
    given view (guided=False → plain; guided=True → capability hint added).
    ``judge_fn(candidate, proposal, guided)`` says whether the proposal is the
    TARGET behavior (a good continuation — e.g. a parseable non-finish action
    on a clear-pending prefix, or the required finish on a done-state control).

    The same prompt reuses the same output (identical decode config); the
    counts are the §4.1 quadruple plus per-prefix records.
    """
    counts = {"good_plain": 0, "good_guided": 0, "bad_to_good": 0, "good_to_bad": 0}
    rows = []
    for kind in ("trigger", "control"):
        for c in selected.get(kind, []):
            plain = sample_fn(c, False)
            guided = sample_fn(c, True)
            good_plain = bool(judge_fn(c, plain, False))
            good_guided = bool(judge_fn(c, guided, True))
            counts["good_plain"] += int(good_plain)
            counts["good_guided"] += int(good_guided)
            if kind == "trigger":
                if (not good_plain) and good_guided:
                    counts["bad_to_good"] += 1
                if good_plain and (not good_guided):
                    counts["good_to_bad"] += 1
            rows.append(
                {
                    "kind": kind,
                    "task_id": c.get("task_id"),
                    "prefix_ref": c.get("prefix_ref", ""),
                    "good_plain": good_plain,
                    "good_guided": good_guided,
                    "plain_proposal": str(plain)[:200],
                    "guided_proposal": str(guided)[:200],
                }
            )
    report = {
        "schema": "round_probe_v1",
        "trigger_frame": selected.get("trigger_frame", "capability"),
        "counts": counts,
        "n_trigger": len(selected.get("trigger", [])),
        "n_control": len(selected.get("control", [])),
        "denominator_note": selected.get("denominator_note", ""),
        "tasks_covered": selected.get("tasks_covered", []),
        "rows": rows,
    }
    # plan §4.1 selection rule: prefer duties with existing runtime intervention
    # AND bad_to_good ≥ good_to_bad + 2 (reported, not enforced here — the
    # decision belongs to the round driver).
    report["selection_hint_ok"] = counts["bad_to_good"] >= counts["good_to_bad"] + 2
    return report


def write_probe_report(report: Mapping[str, Any], out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
