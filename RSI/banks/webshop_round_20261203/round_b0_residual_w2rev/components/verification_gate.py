from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event
import json


class VerificationGate:
    """
    Blocks premature 'finish' actions by requiring verification of the current
    task state via tool calls. If the agent is about to finish, this component
    will check if the last relevant tool call (e.g., search, add_to_cart)
    actually returned a success state. If not, it forces a retry.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        # Initialize state to track recent tool calls and their results
        self.last_tool_name = None
        self.last_tool_success = False
        self.last_observation_content = ""

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Optionally provide guidance to the model about the need for verification
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Track the last tool call if it exists
        if isinstance(action, ToolCall):
            self.last_tool_name = action.name
            self.last_tool_success = True  # Assume success until proven otherwise in observation
            # Clear any previous "pending verification" instructions
            return ProposalEffect(action=None)
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()

        self.last_observation_content = obs.content
        self.last_tool_success = obs.ok

        # Store observation content for later use in before_finish
        # We don't need to set it in state if we can access it via event, 
        # but keeping local state is safer across hooks.
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        """
        Gate the finish action. If the last tool call was not explicitly marked
        as successful in the observation, or if the observation content does not
        contain clear success indicators, block the finish.
        """
        # If no tool has been called recently, we can't verify, but allow finish
        # if the agent has reason to believe it's done (e.g., just started and task is trivial).
        # However, to be safe, we require a recent tool call for non-trivial tasks.
        
        if self.last_tool_name is None:
            # No recent tool call. Check if we have any history of success.
            # This is a fallback; usually we want a recent tool call to verify.
            # We'll allow it but log a warning in instructions.
            extra_instruction = "No recent tool call found for verification. Ensure task is complete before finishing."
            return FinishEffect(block=False, extra_instructions=extra_instruction)

        # Check if the last observation was successful
        if not self.last_tool_success:
            # The last tool call failed. Block finish.
            return FinishEffect(
                block=True,
                block_reason="Last tool execution failed or returned error. Retry the failed tool or search."
            )

        # Check observation content for success indicators
        content = self.last_observation_content.lower()
        success_markers = [
            'success', 'purchased', 'added to cart', 'found', 'item available',
            'order placed', 'reserved', 'in stock', 'selected', 'confirmed'
        ]
        error_markers = [
            'error', 'failed', 'not found', 'invalid', 'unable', 'cannot',
            'out of stock', 'no results', 'unavailable', 'oops', 'problem'
        ]

        is_success = any(m in content for m in success_markers)
        is_error = any(m in content for m in error_markers)

        if is_error:
            return FinishEffect(
                block=True,
                block_reason="Observation contains error indicators. Resolve before finishing."
            )

        if not is_success:
            # No explicit success markers. Check if the tool was 'search' and we have results.
            # If the tool was 'add_to_cart', we might not see 'success' but we saw the action.
            # However, the observation text should reflect the result of 'add_to_cart'.
            
            # If the last tool was a search, we might see 'Page 1 (Total results: X)'.
            # If X == 0, that's a problem.
            # We can't easily parse this without more complex logic, so we rely on the heuristic.
            
            # If the agent hasn't seen 'success' markers, block to encourage re-reading or re-trying.
            extra_instruction = "Observation does not explicitly confirm success (e.g., 'added to cart', 'purchased'). Please review the last tool result or try again."
            return FinishEffect(block=True, block_reason="Goal satisfaction not explicitly confirmed.")

        # If we are here, we saw a success marker or the tool was successful.
        return FinishEffect(block=False)


# --- COMPILED RESIDUAL (WebShop B0 residual_w2rev, plan v2 §4.1/§4.2) ---
# The W1 "defer finish while no purchase is confirmed" scope is REMOVED from
# this champion component: every before_finish branch returns the
# runtime-neutral result.  The before_model hints carry the REVISED W2 text
# (abandonment clauses removed, plan v2 §4.1 single-variable patch).
def _residual_neutral_before_finish(self, action, view, api):
    return FinishEffect(block=False)

VerificationGate.before_finish = _residual_neutral_before_finish
del _residual_neutral_before_finish
