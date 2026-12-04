"""Regression guard: the v2 formal probe crash (t-20261204052539-6o1nw).

The plain side used to hard-assert rebuilt == recorded student prompt tokens.
Residual's STATEFUL before_model hints (loop/error guidance) depend on
component state built across the episode's earlier decisions — a fresh-state
rebuild from the dumped events cannot reproduce those injections, so the
assertion fired on hard-task decision points (g02086#15: 2103 rebuilt vs 2134
recorded) while probe_dev/smoke (easy tasks, hints rarely fire) never saw it.

Contract now: the plain side samples the RECORDED student prompt ids (the
runtime truth the recorded action was sampled from); the rebuild divergence
is reported as a soft drift metric via plain_rebuild_drift().
"""

import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import webshop_probe_sample_fn as wsf

_MODULE_SRC = Path(wsf.__file__).read_text(encoding="utf-8")


def test_no_hard_plain_identity_assertion() -> None:
    # The crash message must never come back as a hard failure.
    assert "plain render mismatch" not in _MODULE_SRC


def test_plain_side_samples_recorded_ids() -> None:
    assert "return prompt, recorded" in _MODULE_SRC


def test_plain_rebuild_drift_helper_contract() -> None:
    drift = wsf.plain_rebuild_drift()
    assert isinstance(drift, list)
    assert drift is not wsf._PLAIN_REBUILD_DRIFT  # copy, not the live ledger


def test_drift_persisted_into_probe_report_in_process() -> None:
    # v2 t-xqprv lesson: the entry summary block imported the sample_fn module
    # in a FRESH process, so its drift ledger was always empty and the printed
    # "0/48" measured nothing.  cmd_probe must attach the ledger (same process
    # that sampled) into the report before write_probe_report.
    src = (Path(__file__).resolve().parents[2] / "scripts" / "run_round_pipeline.py").read_text(encoding="utf-8")
    assert 'report["plain_rebuild_drift_n"]' in src
    assert 'report["plain_rebuild_drift"]' in src
    assert src.index("report = run_probe(") < src.index('report["plain_rebuild_drift_n"]')
