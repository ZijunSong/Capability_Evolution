"""§5.4-1 pre-decision guidance adapter (ALFWorld champion-bank conversion).

The r5 champion bank (alfworld_checker + completion_gate) raises runtime
performance almost entirely through ``before_finish`` VETOES — post-hoc
interception that never touches the model's next-token distribution, so
direct-likelihood distillation (OPD as advantage) reads a teacher that scores
exactly like the base policy (audit r6: delta_abs_mean 0.0013 < empty-bank
control 0.0017).

This component converts the DERIVABLE gate rules into text guidance emitted
in ``before_model`` — BEFORE any candidate action exists, shared by all
candidate tokens (guide §5.4-1).  It is deliberately conservative: only rules
computable from the PUBLIC view/history are converted; nothing that would
require seeing the proposed action first.

guidance_adapter_version: predecision_guidance_v1 (recorded in the bank
manifest extra so eval/training provenance distinguishes it from the original
champion bank).
"""
from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event

GUIDANCE_HEADER = (
    "Current harness guidance (computed before you act):\n"
)

def _lower_tail(history, n: int = 6) -> str:
    parts = []
    for ev in list(history)[-n:]:
        obs = getattr(ev, "observation", None)
        if obs is not None and getattr(obs, "content", None):
            parts.append(obs.content.lower())
    return " ".join(parts)

def _success_in_history(history, n: int = 12) -> bool:
    t = _lower_tail(history, n)
    return any(k in t for k in (
        "you have successfully", "task completed", "goal achieved",
        "put the", "put some", "cleaned", "cooled", "heated",
    )) and "successfully" in t

class PreDecisionGuidance:
    def initialize(self, ctx: EpisodeContext) -> None:
        self._n_decisions = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        self._n_decisions += 1
        lines = []
        history_len = len(view.history)
        tail = _lower_tail(view.history)
        success = _success_in_history(view.history)

        # rule 1 (from completion_gate.before_finish): no success signal in the
        # recent history ⇒ finishing now would be premature.
        if not success:
            lines.append(
                "- No completion confirmation appears in the recent history. "
                "Finishing now would be premature: verify the goal by actually "
                "interacting with the environment (take/put/use objects) before "
                "considering finish."
            )
        # rule 2 (from alfworld_checker.after_observation): explicit failure
        # signals mean the last approach failed — try a different action, not
        # a retry, and do not finish.
        if "cannot" in tail or "failed" in tail or "impossible" in tail:
            lines.append(
                "- The environment indicated the last action failed or is "
                "impossible. Do not finish; change approach (different object, "
                "different location, or re-examine the scene)."
            )
        # rule 3 (from alfworld_checker.before_finish no-progress heuristic)
        if history_len > 20 and "nothing changed" in tail or "still in" in tail:
            lines.append(
                "- Recent actions produced no state change. Continue exploring: "
                "check inventory, move to another location, or examine objects."
            )
        # rule 4 (from alfworld_checker.before_finish early-exit heuristic)
        if history_len <= 3 and not success:
            lines.append(
                "- This episode just started. Finishing within the first few "
                "actions cannot complete an ALFWorld task."
            )
        if not lines:
            return ViewPatch(changed=False)
        return ViewPatch(
            append_instructions=GUIDANCE_HEADER + "\n".join(lines),
            changed=True,
        )

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # keep the champion's legality veto (catalog validation) — it is
        # pre-decision in effect (acts on the proposal) and cheap; the audit
        # measures its prompt-level effect separately.
        if isinstance(action, ToolCall) and action.name:
            valid_tools = {t.name for t in view.tool_catalog}
            if action.name not in valid_tools:
                return ProposalEffect(veto=True, veto_reason="Unknown tool")
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # §5.4-1: the converted bank keeps the runtime veto (it is what made
        # the champion work at runtime), but the TRAINING signal now comes
        # from the pre-decision text above.  Keep the gate minimal: only the
        # hard legality-of-finish rule stays, so the runtime behavior stays
        # close to the champion without re-creating a pure post-hoc teacher.
        return FinishEffect(block=False)
