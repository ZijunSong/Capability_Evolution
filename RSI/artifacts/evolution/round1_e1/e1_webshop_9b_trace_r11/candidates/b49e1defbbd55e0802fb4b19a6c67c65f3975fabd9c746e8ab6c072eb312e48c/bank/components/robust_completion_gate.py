from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class RobustCompletionGate:
    """
    A robust gatekeeper that combines error tracking, argument validation, and
    context-aware instruction injection to prevent premature finishes and
    unproductive loops.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.error_count = 0
        self.last_obs_content = ""
        self.last_action_name = None

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Inject guidance if we recently saw an error to encourage careful action selection
        if self.error_count > 0:
            return ViewPatch(
                append_instructions="Recent errors detected. Ensure arguments are valid and tool capabilities are checked before acting.",
                changed=True,
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        if isinstance(action, ToolCall):
            # Validate that the tool name exists in the catalog
            tool_names = {t.name for t in view.tool_catalog}
            if action.name not in tool_names:
                return ProposalEffect(veto=True, veto_reason=f"Tool '{action.name}' not found in catalog.")
            
            # Basic argument validation: ensure arguments is a dict-like structure
            # The schema is usually a Mapping in action.arguments
            if not isinstance(action.arguments, dict):
                return ProposalEffect(veto=True, veto_reason="Action arguments must be a mapping/dict.")
            
            self.last_action_name = action.name
            return ProposalEffect(action=None)
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()

        content = obs.content
        self.last_obs_content = content

        # Check for explicit errors
        error_markers = ['error', 'failed', 'not found', 'invalid', 'unable', 'cannot', 'out of stock', 'no results', 'oops', 'problem']
        is_error = any(m in content.lower() for m in error_markers)
        
        if is_error:
            self.error_count += 1
            return StatePatch(set={"error_count": self.error_count})
        
        self.error_count = max(0, self.error_count - 1)  # Decay error count slowly
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Get last observation content
        content = self.last_obs_content
        content_lower = content.lower()

        # Check for explicit success
        success_markers = ['success', 'purchased', 'added to cart', 'found', 'item available', 'order placed', 'reserved', 'in stock', 'selected', 'confirmed', 'completed']
        is_explicit_success = any(m in content_lower for m in success_markers)

        # If we have too many errors, block immediately
        if self.error_count >= 2:
            return FinishEffect(
                block=True,
                block_reason="Multiple errors observed recently. Verify task completion before finishing."
            )

        # If we just saw an explicit success, allow finish
        if is_explicit_success:
            return FinishEffect(block=False)

        # If the last action was a search, we might not have explicit success text,
        # but we shouldn't block unless we are sure we are done. However, blocking on
        # non-success after a search is risky (could be page 1 of 10).
        # We only block on finish if the last action was a DIRECT action (e.g., add_to_cart)
        # and we didn't see success confirmation.
        if self.last_action_name and self.last_action_name != "search":
            return FinishEffect(
                block=True,
                block_reason="Last action was not a search but no success confirmation was observed. Re-verify."
            )

        # Default: allow if we haven't seen explicit errors and haven't just taken a risky action
        # without confirmation. This prevents blocking on trivial tasks or tasks where
        # success is implied but not textually explicit.
        return FinishEffect(block=False)
