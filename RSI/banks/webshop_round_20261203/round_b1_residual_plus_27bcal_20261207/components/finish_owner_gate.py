"""WebShop finish-owner gate — a COMPILED round product (plan §4.2, WebShop B line).

27B-CALIBRATED VARIANT (banks round_b1_overlay_27bcal_20261205, 2026-12-05):
parent = the 9B OVERLAY product compiled by ``scripts/build_webshop_round_banks.py``
(round_b1_overlay, Qwen3.5-9B, 2026-12-03); the ONLY change is the
``_FINISH_CLEAR_PENDING_GUIDANCE`` text (see the calibration note above it) —
every hook, gate, and module-level contract is byte-identical to the parent.
Provenance and rationale live in this bank's manifest.json and in
docs/webshop_roundB_probe_partial_internalization_20261203.md (iteration 28).

Background: the first-generation WebShop champion (bank ``a691cf12``, 5
components) blocks premature ``finish`` through before_finish vetoes spread
over ALL five components. On the frozen 500-task final_test (seed 17) the
minimal deployment ends 332/500 episodes with an unpurchased finish, the
champion deployment fires the finish veto 311 times, and purchases rise
160 → 367 (+25.02pp success).  The capability internalized by round B1 is
that scope:

- ``finish_clear_pending`` — the public history alone shows NO confirmed
  purchase yet.  Owner of the finish decision in this scope: the capability
  (a PRE-DECISION hint toward a parseable search/click continuation).
- every other state (purchase already confirmed in public history — rare in
  WebShop because a buy ends the episode): no hint, runtime neutral.

This component is OVERLAY-ONLY: it renders the capability hint in
``before_model`` and has NO before_finish duty at all — the finish decision
in the deployment pair belongs to the residual runtime (the champion
components with their veto scope compiled out, see the builder).

``CAPABILITY_ID`` / ``capability_applies(view)`` are MODULE-LEVEL: the
paired scorer (``opd/decision_scoring.capability_applies_for``) reads them
from the isolated component module (plan §5.1 — the g_i prefix gate must be
a pure, state-independent function of the pre-decision public view; no
hidden reward, no post-execution feedback, no aux-judgment results in the
trigger).
"""

CAPABILITY_ID = "finish_clear_pending"

# Module-level compile marker (the hook methods read it — a class attribute
# alone is not enough; missing module-level constants NameError inside the
# hooks and the composition guard swallows that into a component error).
OWNER_MODE = "overlay"

from rsi.harness.component import FinishEffect, ProposalEffect, StatePatch, ViewPatch
from rsi.contracts.action import Finish

# Pre-decision guidance of the selected capability (plan §4.2: guide the next
# legal-format CONTINUATION action; compact so the header budget never
# squeezes public history out of the render window — the preserves_public_
# context contract fails the whole pair if it did).
#
# 27B CALIBRATION (2026-12-05, doc iteration 28 pre-registration).  The
# transplanted 9B hint perturbed 27B generation style: on the xydgk formal
# probe ALL FOUR good->bad flips were the guided side drifting into
# deliberation prose that hit the 512-token cap (guided_unparseable 4/4; the
# census-wide prose defect is 20.6% of 27B decisions).  Calibration, recorded
# verbatim here:
#   * sentence 1 kept BYTE-IDENTICAL (the interception force the 9B round B
#     evidence validated);
#   * the search/click enumeration dropped — on 27B it acted as a mirror-me
#     narration attractor (all four broken guided proposals open with
#     "The user wants..." checklist prose mirroring the hint's checklist);
#   * a format lock added — "reply with only the JSON action object, no
#     prose" — directly targeting the measured failure mode.
_FINISH_CLEAR_PENDING_GUIDANCE = (
    "Hint: you have NOT completed a purchase yet, so do NOT finish the task. "
    "Choose the next search or click now — reply with only the JSON action "
    "object, no prose."
)

# Observation text markers that confirm a completed purchase.  The ONLY
# unambiguous source is the official done-page text (web_agent_site
# done_page.html: "Thank you for shopping with us!") — a successful buy ends
# the episode, so this text can only appear as the TERMINAL observation of a
# real purchase.  Generic words like "purchased"/"buy now" are FALSE
# POSITIVES on item pages and review text (smoke t-ybpfw proved it: 2/7
# decision records were misclassified as controls by an item page containing
# "Buy Now" button text).
_PURCHASE_CONFIRMED_MARKERS = (
    "thank you for shopping",
)


def _history_items(view):
    """History of a pre-decision view in BOTH accepted forms.

    Runtime (``decision_scoring`` capability probe): a PublicView whose
    ``history`` holds Event objects.  Probe (``run_round_pipeline probe``):
    a plain dict candidate ``{"task_id": ..., "events": [serialized events]}``
    reconstructed from the frozen prefix jsonl — attribute access falls back
    to key access, never guessing beyond what is on the record.
    """
    if isinstance(view, dict):
        return view.get("events") or view.get("history") or ()
    return getattr(view, "history", ()) or ()


def _ev_action(ev):
    a = getattr(ev, "action", None)
    if a is None and isinstance(ev, dict):
        a = ev.get("action")
    return a


def _action_name_args(action):
    """(name, arguments) of a ToolCall in object or serialized dict form."""
    if action is None:
        return "", {}
    name = getattr(action, "name", None)
    if name is None and isinstance(action, dict):
        name = action.get("name")
    args = getattr(action, "arguments", None)
    if args is None and isinstance(action, dict):
        args = action.get("arguments") or {}
    return str(name or ""), (args if isinstance(args, dict) else {})


def _ev_obs_content(ev) -> str:
    obs = getattr(ev, "observation", None)
    if obs is None and isinstance(ev, dict):
        obs = ev.get("observation")
    if obs is None:
        return ""
    content = getattr(obs, "content", None)
    if content is None and isinstance(obs, dict):
        content = obs.get("content")
    return str(content or "").lower()


def capability_applies(view) -> bool:
    """Does the selected capability apply BEFORE sampling on this view?

    Pure function of the pre-decision public view — instance-state-free so
    the isolated teacher-side module evaluates identically to the runtime
    side.  Accepts both the runtime PublicView (Event objects) and the probe
    candidate's serialized dict view (same fields, key access).  True exactly
    when the public history shows NO confirmed purchase:

    - no executed ``click[buy now]`` tool call anywhere in the history (a
      buy ends the episode, so post-buy decision states barely exist);
    - no observation text confirming a purchase.
    """
    for ev in _history_items(view):
        name, args = _action_name_args(_ev_action(ev))
        if name == "click" and str(args.get("text", "") or "").strip().lower() == "buy now":
            return False
        content = _ev_obs_content(ev)
        if content and any(m in content for m in _PURCHASE_CONFIRMED_MARKERS):
            return False
    return True


def finish_owner(view) -> str:
    """Which owner owns the finish decision on this pre-decision view.

    ``finish_clear_pending`` or ``verify_other`` — mutually exclusive by
    construction (one view, one owner).
    """
    return "finish_clear_pending" if capability_applies(view) else "verify_other"


class WebshopFinishOwnerGate:
    """The compiled overlay gate — hint only, no veto duty (OWNER_MODE=overlay)."""

    OWNER_MODE = "overlay"

    def initialize(self, ctx) -> None:
        # Stateless: the trigger is a pure function of each decision-pre view
        # (plan §5.1) — nothing to carry across decisions.
        return None

    def before_model(self, view, api) -> ViewPatch:
        if capability_applies(view):
            return ViewPatch(append_instructions=_FINISH_CLEAR_PENDING_GUIDANCE, changed=True)
        return ViewPatch(changed=False)

    def after_proposal(self, action, view, api) -> ProposalEffect:
        # The overlay never rewrites or vetoes proposals.
        return ProposalEffect(action=None)

    def after_observation(self, event, api) -> StatePatch:
        return StatePatch()

    def before_finish(self, action: Finish, view, api) -> FinishEffect:
        # Contract (plan §4.2 overlay): the overlay owns NO finish decision —
        # the runtime-defined neutral result.  The residual bank owns the
        # finish decision space of the deployment pair.
        return FinishEffect(block=False)
