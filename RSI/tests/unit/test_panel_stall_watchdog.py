"""Panel stall watchdog knobs (2026-12-03 dk53w/xiofa hang postmortem).

Both round-A ALFWorld formals froze BETWEEN episodes — in the unwatched
provider-load / env-build / policy-build gaps — and the master's ex.map then
hung silently for 4-5h with zero output.  Two watchdogs now bound the panel:

- worker level (``_worker_stall_minutes``): a daemon thread hard-exits the
  worker after ``RSI_PANEL_WORKER_STALL_MINUTES`` (default 30, 0=off) without
  any assignment completing;
- master level (``_payload_timeout_minutes``): the panel future-wait aborts
  after ``RSI_PANEL_PAYLOAD_TIMEOUT_MINUTES`` (default 480).

These tests pin the knob parsing; the runtime behavior is exercised by the
real smoke/formal cars (the STALL lines are entry-filter visible on purpose).
"""

from __future__ import annotations

import pytest

from rsi.evaluation.parallel import _payload_timeout_minutes, _worker_stall_minutes
from rsi.evaluation.service import (
    _arm_serial_task_watchdog,
    _serial_task_watchdog_minutes,
)


def test_worker_stall_default_is_30min(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RSI_PANEL_WORKER_STALL_MINUTES", raising=False)
    assert _worker_stall_minutes() == 30.0


def test_worker_stall_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RSI_PANEL_WORKER_STALL_MINUTES", "45")
    assert _worker_stall_minutes() == 45.0


def test_worker_stall_zero_disables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RSI_PANEL_WORKER_STALL_MINUTES", "0")
    assert _worker_stall_minutes() == 0.0


def test_payload_timeout_default_is_480min(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RSI_PANEL_PAYLOAD_TIMEOUT_MINUTES", raising=False)
    assert _payload_timeout_minutes() == 480.0


def test_payload_timeout_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RSI_PANEL_PAYLOAD_TIMEOUT_MINUTES", "600")
    assert _payload_timeout_minutes() == 600.0


# --- rj7qp postmortem (2026-12-04): the SERIAL path had no watchdog at all ---


def test_serial_task_watchdog_default_is_100min(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RSI_PANEL_TASK_WATCHDOG_MINUTES", raising=False)
    assert _serial_task_watchdog_minutes() == 100.0


def test_serial_task_watchdog_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RSI_PANEL_TASK_WATCHDOG_MINUTES", "150")
    assert _serial_task_watchdog_minutes() == 150.0


def test_serial_task_watchdog_zero_disables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RSI_PANEL_TASK_WATCHDOG_MINUTES", "0")
    assert _serial_task_watchdog_minutes() == 0.0


def test_serial_task_watchdog_disarm_event_no_thread_when_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    monkeypatch.setenv("RSI_PANEL_TASK_WATCHDOG_MINUTES", "0")
    fired = _arm_serial_task_watchdog(task_id="t", domain="d", role="r")
    assert isinstance(fired, threading.Event) and not fired.is_set()


def test_episode_watchdog_arms_before_env_build_source() -> None:
    """loop.py run_episode: the watchdog must be armed BEFORE tool_catalog/
    env.reset — the env-build region is where the round-A analysis panel
    wedged (xiofa/rj7qp), and arming after reset left it unwatched."""
    import inspect

    from rsi.runtime.loop import MinimalLoop

    src = inspect.getsource(MinimalLoop.run_episode)
    arm_pos = src.find('name="episode-watchdog"')
    reset_pos = src.find("self.env.reset(task, seed)")
    catalog_pos = src.find("self.env.tool_catalog()")
    assert 0 < arm_pos < catalog_pos < reset_pos, (
        "episode watchdog must be armed before tool_catalog()/env.reset()"
    )


def test_serial_run_panel_watchdog_covers_adapter_build_source() -> None:
    """run_panel's per-task watchdog must arm BEFORE adapter_factory (the
    wedge region), not only around run_episode."""
    import inspect

    import rsi.evaluation.service as S

    src = inspect.getsource(S.run_panel)
    arm_pos = src.find("_arm_serial_task_watchdog(")
    adapter_pos = src.find("bundle.adapter_factory()")
    assert 0 < arm_pos < adapter_pos, (
        "serial task watchdog must arm before the adapter/env build"
    )


def test_analysis_runner_capped_to_e1_geometry_source() -> None:
    """analysis_runner must bound the analysis panel (RSI_ANALYSIS_MAX_TASKS,
    default 64 = E1's dev_pool[:64] slice) — the unbounded frozen 664-task
    serial analysis pass ground SILENTLY for ~11h per generation (xiofa:
    parent panel done 18:38 → gen0 proposal 05:42), looking like a hard hang
    and getting the healthy run killed; 8 gens of it is also infeasible."""
    import inspect

    import rsi.evolution.service as E

    src = inspect.getsource(E.run_evolve)
    assert "RSI_ANALYSIS_MAX_TASKS" in src
    assert "or 64)" in src
    runner_pos = src.find("def analysis_runner")
    max_pos = src.find("max_per_domain=analysis_max", runner_pos)
    assert max_pos > runner_pos >= 0, (
        "analysis_runner must pass max_per_domain=analysis_max"
    )


def test_worker_watchdog_covers_wedge_regions_source() -> None:
    """The stall watchdog must be armed in the spawned worker BEFORE the heavy
    imports/policy build (the wedge region), and every assignment-completion
    path must refresh the deadline — otherwise the wedge gap is unwatched
    again.  Source-level pin: the watchdog block sits after the device env
    setup and before the first heavy import, and ``_bump_progress`` appears on
    the skipped / success / error paths alike."""
    import inspect

    import rsi.evaluation.parallel as P

    src = inspect.getsource(P._panel_worker)
    watchdog_pos = src.find("panel-stall-watchdog")
    first_heavy_import = src.find("from rsi.providers.factory import build_policy")
    assert 0 < watchdog_pos < first_heavy_import, (
        "worker stall watchdog must be armed before the heavy imports/policy build"
    )
    assert src.count("_bump_progress()") >= 3, (
        "skipped / success / error completion paths must all refresh the stall deadline"
    )


# --- qk2il OOM postmortem (2026-12-05, third strike): the serial analysis and
# the proposer share cuda:7; 64 alloc/free cycles left the card at
# 72.5GiB allocated + 5.5GiB reserved-but-unallocated and the proposer prefill
# OOMed on its first 1.06GiB allocation ---


def test_serial_run_panel_drops_cuda_cache_per_task_source() -> None:
    """run_panel's serial body must call torch.cuda.empty_cache() after each
    episode (env.close()) so the next task and the post-panel proposer start
    with fragmentation dropped."""
    import inspect

    import rsi.evaluation.service as S

    src = inspect.getsource(S.run_panel)
    close_pos = src.find("env.close()")
    cache_pos = src.find("torch.cuda.empty_cache()", close_pos)
    assert 0 < close_pos < cache_pos, (
        "serial panel must drop the CUDA cache after env.close() per task"
    )


def test_proposer_drops_cuda_cache_before_generate_source() -> None:
    """SelfProposer.propose must call torch.cuda.empty_cache() BEFORE the
    prompt encode / generate — the analysis panel leaves the shared device
    fragmented and the first prefill allocation is the one that dies."""
    import inspect

    import rsi.evolution.proposer as P

    src = inspect.getsource(P.SelfProposer.propose)
    encode_pos = src.find("self.policy.encode(prompt)")
    cache_pos = src.find("torch.cuda.empty_cache()")
    assert 0 < cache_pos < encode_pos, (
        "propose must empty the CUDA cache before encode/generate"
    )
