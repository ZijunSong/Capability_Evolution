from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event
import json


class CompletionGate:
    def initialize(self, ctx: EpisodeContext) -> None:
        # Initialize state to track if we have seen any indication of success.
        self.goal_satisfied = False
        self.last_error = None
        self.error_count = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # No specific model guidance yet, but we can log state if needed.
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # If the agent proposes a Finish action, we might want to block it here
        # but the 'before_finish' hook is more appropriate for blocking based on
        # the final decision. However, we can veto if the action is nonsensical.
        if isinstance(action, Finish):
            # We will handle blocking in before_finish for cleaner logic.
            return ProposalEffect(action=None)
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Analyze the observation to see if the task seems complete.
        obs = event.observation
        if obs is None:
            return StatePatch()

        # Check for explicit success in content
        content_lower = obs.content.lower()
        success_markers = ['success', 'purchased', 'added to cart', 'found', 'item available', 'order placed']
        error_markers = ['error', 'failed', 'not found', 'invalid', 'unable', 'cannot', 'out of stock', 'no results']

        is_success = any(m in content_lower for m in success_markers)
        is_error = any(m in content_lower for m in error_markers)

        if is_success:
            self.goal_satisfied = True
            return StatePatch(set={"goal_status": "satisfied"})
        elif is_error:
            self.error_count += 1
            self.goal_satisfied = False
            # Log the error briefly
            self.last_error = obs.content[:200] if len(obs.content) > 200 else obs.content
            return StatePatch(set={"last_error": self.last_error, "error_count": self.error_count})

        # Heuristic: Did we just find a product that matches price constraints?
        # This is hard to parse generically, so we rely on explicit success markers.
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Block finish if we haven't seen a clear signal of success.
        # This catches the 'terminate=finish' failures seen in the traces.
        
        state = api.get_state()
        current_error_count = state.get("error_count", 0)
        
        # If we have seen multiple errors recently, block to prevent premature exit
        if current_error_count >= 2:
            return FinishEffect(block=True, block_reason="Multiple errors observed; verify task completion before finishing.")

        # If we haven't seen success, block to encourage checking or retrying.
        # We allow finish only if goal_satisfied is True.
        if not self.goal_satisfied:
            # Construct a helpful instruction
            extra_instruction = "Please re-read the last observation or search results to ensure the task requirements (price, attributes) are fully met. If not satisfied, continue searching or verify the current state."
            return FinishEffect(block=True, block_reason="Goal satisfaction not confirmed.")

        return FinishEffect(block=False)


# --- COMPILED RESIDUAL (WebShop B0 residual_w2rev, plan v2 §4.1/§4.2) ---
# The W1 "defer finish while no purchase is confirmed" scope is REMOVED from
# this champion component: every before_finish branch returns the
# runtime-neutral result.  The before_model hints carry the REVISED W2 text
# (abandonment clauses removed, plan v2 §4.1 single-variable patch).
def _residual_neutral_before_finish(self, action, view, api):
    return FinishEffect(block=False)

CompletionGate.before_finish = _residual_neutral_before_finish
del _residual_neutral_before_finish
