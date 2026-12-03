"""HarnessOPD: teacher forks, alignment, realizability, scoring, losses."""

from __future__ import annotations

from rsi.opd.alignment import AlignmentContext, align_decision
from rsi.opd.records import OPDRow, RLRow, build_opd_row, build_rl_row
from rsi.opd.teacher import TeacherBranch, TeacherForkRunner

# ``losses`` imports torch at module scope; the eager re-export made the
# WHOLE package unimportable without torch — including the torch-free
# contract modules (records / decision_scoring) that unit tests of the
# pre-sample boundary and the paired scoring entry need.  PEP 562 lazy
# re-export keeps ``from rsi.opd import joint_loss`` working.
_LOSSES_ATTRS = frozenset({"cispo_token_loss", "gated_projected_gap_loss", "joint_loss"})


def __getattr__(name: str):
    if name in _LOSSES_ATTRS:
        from rsi.opd import losses as _losses

        return getattr(_losses, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AlignmentContext",
    "align_decision",
    "cispo_token_loss",
    "gated_projected_gap_loss",
    "joint_loss",
    "OPDRow",
    "RLRow",
    "build_opd_row",
    "build_rl_row",
    "TeacherBranch",
    "TeacherForkRunner",
]
