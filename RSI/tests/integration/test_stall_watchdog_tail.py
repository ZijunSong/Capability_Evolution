"""Stall-watchdog tail-wait regression (duohi 3× postmortem, 2026-12-07).

All three duohi formal attempts died identically: the round-robin-fastest
worker exhausted its 12 assignments, sat in the result-return path while
slower workers ground their own lists, and the 30min stall watchdog — which
never disarmed — killed the HEALTHY finished worker ~30min after its last
completion.  BrokenProcessPool → whole panel lost at 94-96/96 of cell 1,
three runs in a row, each at ~107min (the cell's natural end time).

Fix under test: ``_assignments_done`` disarm flag — the watchdog stays armed
DURING the assignment loop (real wedges still die loud) and is disarmed once
the worker's list is exhausted (tail wait is legitimate, not a wedge).

Mechanism via the toy env's env-gated slow-task hook
(``RSI_TOY_SLOW_TASK_IDS`` + ``RSI_TOY_SLOW_TASK_SLEEP_S``, inert when unset):
per-task sleep happens inside ``reset`` ⇒ inside the episode timer, the same
layer as the production wedge.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rsi.config import load_config
from rsi.contracts.errors import InfraError
from rsi.evaluation.parallel import run_panel_mp

CFG_PATH = Path(__file__).resolve().parents[2] / "configs" / "toy_smoke.yaml"

SLOW_S = 15.0  # build(~5s)+first task and in-list gaps stay under the limit
STALL_MIN = 0.5  # 30s limit = production default, scaled down for CI speed


def _slow_ids(cfg, scenario: str) -> list[str]:
    """Round-robin plan introspection: pick worker-1's ids (tail) or all (wedge)."""
    from rsi.evaluation.parallel import _build_assignments

    assignments = _build_assignments(
        domains=["toy_file", "toy_kv"],
        role="harness_select",
        round_index=None,
        max_per_domain=6,
        gpu_ids=[None, None],
        cfg=cfg,
    )
    ids = [a.task_id for a in assignments]
    if scenario == "tail":
        # worker w gets assignment i where i % 2 == w; slow down worker 1 only
        return [tid for i, tid in enumerate(ids) if i % 2 == 1]
    return ids


@pytest.fixture()
def stall_env():
    saved = {k: os.environ.get(k) for k in (
        "RSI_PANEL_WORKER_STALL_MINUTES",
        "RSI_TOY_SLOW_TASK_IDS",
        "RSI_TOY_SLOW_TASK_SLEEP_S",
    )}
    os.environ["RSI_PANEL_WORKER_STALL_MINUTES"] = str(STALL_MIN)
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _cfg(tmp_path):
    cfg = load_config(str(CFG_PATH))
    cfg.raw = dict(cfg.raw)
    cfg.raw["execution"] = {**cfg.section("execution"), "runs_root": str(tmp_path / "runs")}
    return cfg


def test_finished_worker_survives_tail_wait(tmp_path, stall_env):
    cfg = _cfg(tmp_path)
    slow = _slow_ids(cfg, "tail")
    assert slow, "round-robin plan must give worker 1 a non-empty list"
    os.environ["RSI_TOY_SLOW_TASK_IDS"] = ",".join(slow)
    os.environ["RSI_TOY_SLOW_TASK_SLEEP_S"] = str(SLOW_S)
    res = run_panel_mp(
        cfg,
        bank_ref=None,
        role="harness_select",
        seed=17,
        max_per_domain=6,
        workers=2,
        gpu_ids=[None, None],
        require_gpu=False,
    )
    # worker 0 (fast list) exhausts its assignments in seconds and then waits
    # ~6×SLOW_S for worker 1 — far past the stall limit.  Pre-fix this killed
    # the finished worker and the whole panel; post-fix all tasks come back.
    assert len(res.per_task) == 12


def test_mid_assignment_still_fails_loud(tmp_path, stall_env):
    cfg = _cfg(tmp_path)
    slow = _slow_ids(cfg, "wedge")
    os.environ["RSI_TOY_SLOW_TASK_IDS"] = ",".join(slow)
    os.environ["RSI_TOY_SLOW_TASK_SLEEP_S"] = str(SLOW_S * 5)  # 75s: first gap > limit
    with pytest.raises(InfraError):
        run_panel_mp(
            cfg,
            bank_ref=None,
            role="harness_select",
            seed=17,
            max_per_domain=6,
            workers=2,
            gpu_ids=[None, None],
            require_gpu=False,
        )
