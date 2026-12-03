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
