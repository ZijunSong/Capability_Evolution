"""Shared decision-time teacher scoring (P0 §3.2 — ONE entry for train + audit).

The single path every teacher-side consumer must use:

1.  Rebuild the DECISION-PRE public view from the verified trace slice
    ``events[:decision.public_event_end]`` (boundary semantics
    ``pre_sample_v1`` — the scored action's own execution event is NOT in the
    history; legacy records are accepted only when the empty-bank rebuild
    reproduces the student prompt token-for-token).
2.  Build TWO prefixes on that SAME view:
    ``plain``  — H0 base + the EMPTY bank (the student's own harness);
    ``guided`` — H0 base + the guidance bank rendered through ISOLATED
    component instances (same code, private state; never pollutes or reads
    runtime component state).
3.  Teacher-force the student's EXACT sampled action ids on BOTH prefixes
    under the FROZEN teacher (the caller is responsible for freezing — see
    ``training/lora.set_lora_residual_enabled``; this module never touches
    adapter state itself).

Outputs the pair (guided, plain) logprobs + prefix hashes + failure status.
Downstream math uses ``d_bank = guided - plain`` (the pure bank effect) and
``d_base = plain - behavior`` (frozen-base vs student numerics) — §3.3's
decomposition.  Nothing downstream of the decision (outcomes, final answers)
is read; nothing private enters any prompt.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rsi.contracts.common import digest_of
from rsi.contracts.errors import InfraError, ProtocolViolation
from rsi.contracts.events import Event
from rsi.contracts.task import PublicTask
from rsi.contracts.trace import DecisionRecord
from rsi.harness.component import PublicView
from rsi.harness.loader import LoadedBank
from rsi.runtime.context import ContextPolicy

# Boundary semantics this module accepts without additional verification.
BOUNDARY_VERSION = "pre_sample_v1"
# Legacy records carry no version marker; they are accepted ONLY when the
# empty-bank rebuild reproduces the student prompt exactly (the rebuild then
# PROVES the slice was decision-pre for that record).
BOUNDARY_VERSION_LEGACY_VERIFIED = "verified_by_reconstruction"
SCORING_VERSION = "decision_scoring_paired_v1"


@dataclass(frozen=True)
class DecisionPrefixes:
    """Both teacher-side prefixes for one decision + reconstruction evidence."""

    decision_id: str
    plain_prefix_token_ids: tuple[int, ...]
    guided_prefix_token_ids: tuple[int, ...]
    plain_prefix_hash: str
    guided_prefix_hash: str
    # component ids whose before_model actually CHANGED the guided view
    guidance_component_ids: tuple[str, ...]
    guidance_changed_view: bool
    # None = not checkable (plain bank is not the empty bank AND the record
    # carries no student_prompt_hash); True/False = rebuild matched /
    # mismatched the recorded student actor input.
    reconstruction_ok: bool | None
    boundary_version: str
    n_events_in_prefix: int
    # Round-plan §5.1/§5.2: capability gating metadata.  None = no capability
    # probe was supplied (legacy paired runs); True/False = the selected
    # capability's trigger evaluated on the DECISION-PRE public view.
    capability_applies: bool | None = None
    capability_id: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _boundary_version_of(decision: DecisionRecord) -> str:
    try:
        v = decision.extra.get("public_prefix_boundary_version", "")
    except Exception:  # noqa: BLE001 - extra may be any mapping-ish
        v = ""
    return str(v or "")


def _apply_bank_to_view(
    view: PublicView, bank: LoadedBank, decision_index: int, episode_id: str = "prefix-rebuild"
) -> tuple[PublicView, tuple[str, ...]]:
    """Render a bank's before_model guidance over ISOLATED component instances.

    Fresh instances per call: every guidance rule in the converted banks
    derives from the PUBLIC view (history text / catalog / lengths); private
    counters are not consulted.  Fresh-per-decision also makes the rebuild
    independent of evaluation order — an audit can score decisions in any
    order and still get the runtime prefix.  ``initialize`` is still invoked
    (components may set internal attributes there) with a synthetic episode
    context bound to THIS decision.
    """
    from rsi.harness.composition import HarnessComposition
    from rsi.harness.component import EpisodeContext
    from rsi.opd.teacher import _isolate_bank

    composition = HarnessComposition(_isolate_bank(bank), _NoopAPI())
    ctx = EpisodeContext(
        episode_id=f"{episode_id}-{decision_index}",
        task=view.task,
        tool_catalog=view.tool_catalog,
        rng_seed=0,
        extra_llm_call_budget=0,
    )
    composition.initialize_all(ctx)
    composition.state.decision_counter = decision_index
    patched = composition.apply_before_model(view)
    changed_ids = tuple(
        e.component_id
        for e in composition.state.effects
        if e.hook == "before_model" and e.changed_view
    )
    return patched, changed_ids


class _NoopAPI:
    """RuntimeAPI stand-in: guidance components get no tool/LLM budget during
    prefix construction (guidance must be computable from the view alone)."""

    def call_tool(self, call: Any) -> Any:
        from rsi.contracts.observation import Observation

        return Observation(content="guidance budget exhausted", ok=False, error_kind="api_budget")

    def call_model(self, prompt: str, *, max_new_tokens: int = 32) -> str:
        return ""

    def get_state(self) -> Mapping[str, Any]:
        return {}

    def set_state(self, patch: Mapping[str, Any]) -> None:
        return None

    def budget(self) -> Mapping[str, int]:
        return {}

    def log(self, message: str, **fields: Any) -> None:
        return None


def build_decision_prefixes(
    *,
    decision: DecisionRecord,
    events: Sequence[Event],
    task: PublicTask,
    tool_catalog: Sequence[Any],
    plain_bank: LoadedBank,
    guided_bank: LoadedBank,
    context_policy: ContextPolicy,
    encode_fn: Any,
    remaining_actions_at_decision: int | None = None,
    capability_probe: Any = None,
    capability_id: str = "",
) -> DecisionPrefixes:
    """Build the (plain, guided) prefix pair for ONE decision.

    ``plain_bank`` is the STUDENT's own rollout bank — the empty bank for the
    legacy minimal-student runs, the residual bank under ``harness_plan``
    (round plan §5.1).  The rebuild is checked against the recorded actor
    input either way: new records carry ``extra.student_prompt_hash`` and the
    rebuild MUST reproduce ``student_prompt_token_ids`` token-for-token
    (exact actor-input identity) — a mismatch invalidates the pair instead of
    silently scoring a prefix the student never saw.

    ``capability_probe`` (optional): ``callable(PublicView) -> bool`` deciding
    whether the SELECTED capability applies to this decision's pre-sampling
    public view (the g_i prefix gate).  Evaluated on the UNPATCHED view —
    never on a bank-patched one.
    """
    t0 = time.perf_counter()
    decision_id = decision.record_id()

    def _fail(reason: str, boundary_version: str = "", cap_applies: bool | None = None) -> DecisionPrefixes:
        return DecisionPrefixes(
            decision_id=decision_id,
            plain_prefix_token_ids=(),
            guided_prefix_token_ids=(),
            plain_prefix_hash="",
            guided_prefix_hash="",
            guidance_component_ids=(),
            guidance_changed_view=False,
            reconstruction_ok=None,
            boundary_version=boundary_version,
            n_events_in_prefix=0,
            capability_applies=cap_applies,
            capability_id=capability_id,
            error=reason,
        )

    end = int(decision.public_event_end)
    if end < 0:
        return _fail("no_public_event_end")
    if end > len(events):
        return _fail("boundary_beyond_trace")
    version = _boundary_version_of(decision)
    events_slice = tuple(events[:end])

    remaining = remaining_actions_at_decision
    if remaining is None or int(remaining) < 0:
        remaining = int(
            (decision.extra or {}).get("remaining_actions_at_decision", -1)
        )
    view = PublicView(
        task=task,
        tool_catalog=tuple(tool_catalog),
        history=events_slice,
        remaining_action_budget=int(remaining) if int(remaining) >= 0 else 0,
    )

    # Round plan §5.2: g_i is evaluated BEFORE any bank patching, on the raw
    # decision-pre public view.  A probe failure is a capability-contract
    # failure (missing-key class), recorded — never silently False.
    cap_applies: bool | None = None
    if capability_probe is not None:
        try:
            cap_applies = bool(capability_probe(view))
        except Exception as e:  # noqa: BLE001
            return _fail(f"capability_probe_failed:{type(e).__name__}", version)

    try:
        plain_view, _ = _apply_bank_to_view(
            view, plain_bank, decision.decision_index,
            episode_id=f"prefix-rebuild-{decision.record_id()[:16]}",
        )
        plain_prompt = context_policy.render(plain_view)
        plain_ids = tuple(int(i) for i in encode_fn(plain_prompt))
    except Exception as e:  # noqa: BLE001 - recorded, never faked
        return _fail(f"plain_render_failed:{type(e).__name__}", version, cap_applies)

    # Actor-input identity: with the empty plain bank OR whenever the record
    # carries ``student_prompt_hash`` (new records always do — this covers
    # NON-EMPTY residual plain banks), the rebuild MUST equal the student's
    # recorded prompt ids.
    reconstruction_ok: bool | None = None
    is_empty_plain = _bank_is_empty(plain_bank)
    _recorded_hash = str((decision.extra or {}).get("student_prompt_hash", "") or "")
    if is_empty_plain or _recorded_hash:
        reconstruction_ok = tuple(decision.student_prompt_token_ids) == plain_ids
        if not reconstruction_ok:
            # label by record lineage: a NEW record (version marker or
            # recorded hash present) failed the actor-input proof; a LEGACY
            # record (no marker, no hash) failed the legacy acceptance route
            # and keeps the P0 §3.2 label
            _is_legacy = not version and not _recorded_hash
            return _fail(
                "legacy_boundary_unverified" if _is_legacy else "student_prompt_mismatch",
                version,
                cap_applies,
            )
        if not version and is_empty_plain:
            # legacy record: accept ONLY via this reconstruction proof
            version = BOUNDARY_VERSION_LEGACY_VERIFIED
    elif not version:
        return _fail("legacy_boundary_unverified", version, cap_applies)

    try:
        guided_view, changed_ids = _apply_bank_to_view(
            view, guided_bank, decision.decision_index,
            episode_id=f"prefix-rebuild-{decision.record_id()[:16]}",
        )
        guided_prompt = context_policy.render(guided_view)
        guided_ids = tuple(int(i) for i in encode_fn(guided_prompt))
    except Exception as e:  # noqa: BLE001
        return _fail(f"guided_render_failed:{type(e).__name__}", version, cap_applies)

    if not guided_ids or not plain_ids:
        return _fail("empty_prefix", version, cap_applies)

    # Round plan §5.1: the guided view may ONLY add the capability hint —
    # if the hint squeezed public history out of the render window the whole
    # pair is invalid (preserves_public_context contract).
    if guided_ids != plain_ids and not preserves_public_context(plain_prompt, guided_prompt):
        return _fail("public_context_changed", version, cap_applies)

    return DecisionPrefixes(
        decision_id=decision_id,
        plain_prefix_token_ids=plain_ids,
        guided_prefix_token_ids=guided_ids,
        plain_prefix_hash=digest_of({"prefix_ids": list(plain_ids)})[:16],
        guided_prefix_hash=digest_of({"prefix_ids": list(guided_ids)})[:16],
        guidance_component_ids=changed_ids,
        guidance_changed_view=guided_ids != plain_ids,
        reconstruction_ok=reconstruction_ok,
        boundary_version=version or BOUNDARY_VERSION,
        n_events_in_prefix=end,
        capability_applies=cap_applies,
        capability_id=capability_id,
        error=None,
    )


def _bank_is_empty(bank: LoadedBank) -> bool:
    """The empty bank = no components; digest identity alone is not enough
    (a guidance bank could theoretically be re-digested) — component count
    is the operational definition of 'nothing to apply'."""
    return not list(getattr(bank, "components", ()) or ())


def capability_applies_for(overlay_bank: LoadedBank, view: Any, expected_capability_id: str = "") -> bool:
    """Evaluate the selected capability's trigger on a decision-pre public view.

    Contract (round plan §6 item 3): the overlay bank's component source MUST
    expose module-level ``CAPABILITY_ID`` and ``capability_applies(view)`` —
    a pure function of the PUBLIC view.  A overlay bank without them is a
    missing-key contract failure (the WebShop 'config key silently absent →
    dead signal' class): raise, never default to False.

    Components are isolated instances; the trigger is read from the LOADED
    MODULE code (state-free), so evaluation order and instance state cannot
    influence it.
    """
    import sys as _sys

    comps = list(getattr(overlay_bank, "components", ()) or ())
    if not comps:
        raise ProtocolViolation(
            "teacher_overlay_bank has no components — a capability-gated run "
            "requires an overlay bank that exposes CAPABILITY_ID + capability_applies"
        )
    resolved: bool | None = None
    resolved_id = ""
    for comp in comps:
        module = _sys.modules.get(getattr(comp, "module_name", ""))
        cap_id = str(getattr(module, "CAPABILITY_ID", "") or "")
        fn = getattr(module, "capability_applies", None)
        if fn is None or not callable(fn):
            continue
        applies = bool(fn(view))
        if resolved is None:
            resolved = applies
            resolved_id = cap_id
        elif bool(applies) != bool(resolved) or (cap_id and cap_id != resolved_id):
            raise ProtocolViolation(
                f"overlay bank declares multiple capability modules with disagreeing "
                f"triggers ({resolved_id}={resolved} vs {cap_id}={applies}) — one "
                "capability per round"
            )
    if resolved is None:
        raise ProtocolViolation(
            "teacher_overlay_bank component(s) expose no module-level "
            "CAPABILITY_ID/capability_applies — capability-gated runs refuse to "
            "silently train with an unknown-scope teacher signal "
            "(missing-key preflight, WebShop incident class)"
        )
    if expected_capability_id and resolved_id and resolved_id != expected_capability_id:
        raise ProtocolViolation(
            f"selected_capability_id {expected_capability_id!r} != overlay bank's "
            f"CAPABILITY_ID {resolved_id!r} — round identity mismatch"
        )
    return resolved


# ---------------------------------------------------------------------------
# Round plan §5.1: preserves_public_context — the guided render may ONLY add
# the capability hint.  Guidance text shares the header budget
# (render_view: budget = max_chars - len(header) - 64), so a long hint CAN
# squeeze older history out of the window — the "指导挤掉公共历史" failure
# the round plan explicitly calls out.  The check: every history event order
# rendered in the plain prompt must survive in the guided prompt.
# ---------------------------------------------------------------------------

_HISTORY_MARK = "\nHistory:\n"
_NEXT_MARK = "\n\nNext action:"


def _history_event_orders(prompt: str) -> set[int]:
    """Event order numbers present in the rendered History section."""
    import re as _re

    i = prompt.find(_HISTORY_MARK)
    j = prompt.find(_NEXT_MARK)
    if i < 0 or j <= i:
        return set()
    body = prompt[i + len(_HISTORY_MARK) : j]
    return {int(m) for m in _re.findall(r"\[(\d+)\]", body)}


def preserves_public_context(plain_prompt: str, guided_prompt: str) -> bool:
    """True iff the guided render keeps every public history event the plain
    render showed (plus the same newest-observation guarantees)."""
    return _history_event_orders(plain_prompt) <= _history_event_orders(guided_prompt)


@dataclass(frozen=True)
class PairedDecisionScore:
    """Frozen-teacher scores of the student's sampled ids on BOTH prefixes."""

    decision_id: str
    guided_logprobs: tuple[float, ...]
    guided_valid_mask: tuple[int, ...]
    plain_logprobs: tuple[float, ...]
    plain_valid_mask: tuple[int, ...]
    guided_prefix_hash: str
    plain_prefix_hash: str
    teacher_status: str  # ok | <failure reason>
    teacher_snapshot_digest: str
    scoring_version: str = SCORING_VERSION
    latency_ms: float = 0.0
    # Round-plan §5.2 capability gating (copied from the prefixes result).
    capability_applies: bool | None = None
    capability_id: str = ""

    @property
    def paired_ok(self) -> bool:
        return self.teacher_status == "ok" and bool(self.guided_valid_mask) and bool(self.plain_valid_mask)


def _score_one_prefix(teacher_policy: Any, prefix_ids: Sequence[int], action_ids: Sequence[int]) -> tuple[list[float], str | None]:
    try:
        lp = list(teacher_policy.teacher_force_logprobs(list(prefix_ids), list(action_ids)))
    except InfraError:
        raise
    except Exception as e:  # noqa: BLE001 - scoring failure masks the row
        return [], f"teacher_scoring_failed:{type(e).__name__}"
    if len(lp) != len(action_ids):
        return [], "teacher_logprob_length_mismatch"
    import math as _math

    if not all(_math.isfinite(x) for x in lp):
        return [], "teacher_nonfinite_logprobs"
    return [float(x) for x in lp], None


def score_decision_pair(
    *,
    decision: DecisionRecord,
    prefixes: DecisionPrefixes,
    teacher_policy: Any,
    teacher_policy_hash: str = "",
    teacher_snapshot_digest: str = "",
) -> PairedDecisionScore:
    """Teacher-force the SAME sampled action ids on both prefixes.

    No replacement action is generated; no outcome/outcome-adjacent state is
    read.  Failure on EITHER prefix yields a non-ok status — the caller then
    zeroes the row's auxiliary contribution (RL/outcome rows stay valid).
    """
    t0 = time.perf_counter()
    action_ids = tuple(int(t) for t in decision.sampled_action_token_ids)
    if prefixes.error:
        return PairedDecisionScore(
            decision_id=decision.record_id(),
            guided_logprobs=(),
            guided_valid_mask=(),
            plain_logprobs=(),
            plain_valid_mask=(),
            guided_prefix_hash=prefixes.guided_prefix_hash,
            plain_prefix_hash=prefixes.plain_prefix_hash,
            teacher_status=f"prefix_build_failed:{prefixes.error}",
            teacher_snapshot_digest=teacher_snapshot_digest,
            capability_applies=prefixes.capability_applies,
            capability_id=prefixes.capability_id,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    if not action_ids:
        return PairedDecisionScore(
            decision_id=decision.record_id(),
            guided_logprobs=(),
            guided_valid_mask=(),
            plain_logprobs=(),
            plain_valid_mask=(),
            guided_prefix_hash=prefixes.guided_prefix_hash,
            plain_prefix_hash=prefixes.plain_prefix_hash,
            teacher_status="empty_action",
            teacher_snapshot_digest=teacher_snapshot_digest,
            capability_applies=prefixes.capability_applies,
            capability_id=prefixes.capability_id,
        )

    import math as _math

    guided_lp, guided_err = _score_one_prefix(teacher_policy, prefixes.guided_prefix_token_ids, action_ids)
    if guided_err:
        return PairedDecisionScore(
            decision_id=decision.record_id(),
            guided_logprobs=(),
            guided_valid_mask=tuple(0 for _ in action_ids),
            plain_logprobs=(),
            plain_valid_mask=tuple(0 for _ in action_ids),
            guided_prefix_hash=prefixes.guided_prefix_hash,
            plain_prefix_hash=prefixes.plain_prefix_hash,
            teacher_status=guided_err,
            teacher_snapshot_digest=teacher_snapshot_digest,
            capability_applies=prefixes.capability_applies,
            capability_id=prefixes.capability_id,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    plain_lp, plain_err = _score_one_prefix(teacher_policy, prefixes.plain_prefix_token_ids, action_ids)
    if plain_err:
        return PairedDecisionScore(
            decision_id=decision.record_id(),
            guided_logprobs=tuple(guided_lp),
            guided_valid_mask=tuple(1 if _math.isfinite(x) else 0 for x in guided_lp),
            plain_logprobs=(),
            plain_valid_mask=tuple(0 for _ in action_ids),
            guided_prefix_hash=prefixes.guided_prefix_hash,
            plain_prefix_hash=prefixes.plain_prefix_hash,
            teacher_status=plain_err,
            teacher_snapshot_digest=teacher_snapshot_digest,
            capability_applies=prefixes.capability_applies,
            capability_id=prefixes.capability_id,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    return PairedDecisionScore(
        decision_id=decision.record_id(),
        guided_logprobs=tuple(guided_lp),
        guided_valid_mask=tuple(1 for _ in guided_lp),
        plain_logprobs=tuple(plain_lp),
        plain_valid_mask=tuple(1 for _ in plain_lp),
        guided_prefix_hash=prefixes.guided_prefix_hash,
        plain_prefix_hash=prefixes.plain_prefix_hash,
        teacher_status="ok",
        teacher_snapshot_digest=teacher_snapshot_digest,
        capability_applies=prefixes.capability_applies,
        capability_id=prefixes.capability_id,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


def paired_gap_stats(
    score: PairedDecisionScore, old_logprobs: Sequence[float]
) -> dict[str, float]:
    """§3.3 decomposition diagnostics over the valid pair slots.

    ``d_bank`` = guided - plain (the bank effect; the training signal);
    ``d_base`` = plain - behavior logprob (frozen-base vs student numerics).
    """
    n = min(
        len(score.guided_logprobs),
        len(score.plain_logprobs),
        len(old_logprobs),
    )
    d_bank: list[float] = []
    d_base: list[float] = []
    for i in range(n):
        if score.guided_valid_mask[i] and score.plain_valid_mask[i]:
            d_bank.append(score.guided_logprobs[i] - score.plain_logprobs[i])
            d_base.append(score.plain_logprobs[i] - float(old_logprobs[i]))

    def _stats(v: list[float]) -> dict[str, float]:
        if not v:
            return {"n": 0, "mean": 0.0, "abs_mean": 0.0, "pos_frac": 0.0, "neg_frac": 0.0}
        return {
            "n": float(len(v)),
            "mean": sum(v) / len(v),
            "abs_mean": sum(abs(x) for x in v) / len(v),
            "pos_frac": sum(1 for x in v if x > 1e-6) / len(v),
            "neg_frac": sum(1 for x in v if x < -1e-6) / len(v),
        }

    return {"d_bank": _stats(d_bank), "d_base": _stats(d_base)}
