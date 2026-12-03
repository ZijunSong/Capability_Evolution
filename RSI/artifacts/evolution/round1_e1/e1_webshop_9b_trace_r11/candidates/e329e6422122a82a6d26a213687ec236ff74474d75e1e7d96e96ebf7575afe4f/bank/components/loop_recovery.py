from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class LoopRecovery:
    """
    Detects repetitive search loops in webshop tasks where the agent finds
    results but fails to narrow down to a purchase. When this is detected,
    it instructs the model to re-read the observation for constraints (price,
    attributes) or to try a broader/different search before retrying.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.search_count = 0
        self.purchase_count = 0
        self.consecutive_clean_results = 0  # Count of non-error observations
        self.last_obs_content = ""

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # If we are looping (searched multiple times with clean results but no purchase),
        # advise the model to be more specific or check constraints.
        if self.search_count >= 2 and self.purchase_count == 0 and self.consecutive_clean_results >= 2:
            # Extract simple guidance based on history if possible, or generic.
            return ViewPatch(
                append_instructions="Agent has found results multiple times without purchasing. Re-read the last observation carefully for price limits, specific attributes (e.g., 'optical zoom', 'organic'), or availability. If constraints are not met, refine the search query or try a different product."
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        if isinstance(action, ToolCall):
            self.search_count += 1
            self.purchase_count = 0  # Reset on new action in case it's a retry
        if isinstance(action, Finish):
            # Allow finish to be blocked by other components, just track state
            pass
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()

        content = obs.content.lower()
        self.last_obs_content = content

        # Check for errors
        error_markers = ['error', 'failed', 'invalid', 'unable', 'cannot', 'not found', 'oops', 'problem', 'unavailable']
        if any(m in content for m in error_markers):
            self.consecutive_clean_results = 0
            self.search_count = 0  # Don't count failed searches
            return StatePatch(set={"error_count": 1, "consecutive_clean_results": 0})

        # Check for success/purchase
        success_markers = ['purchased', 'added to cart', 'bought', 'found', 'in stock', 'available', 'selected']
        is_success = any(m in content for m in success_markers)

        if is_success:
            self.purchase_count += 1
            self.consecutive_clean_results += 1
            # Reset search loop tracking if we actually succeeded
            return StatePatch(set={"purchase_count": self.purchase_count, "consecutive_clean_results": self.consecutive_clean_results})
        else:
            # Clean result but no explicit success (e.g., 'Page 1 of 50')
            self.consecutive_clean_results += 1
            # If we keep getting clean results without success, we are likely looping
            if self.consecutive_clean_results >= 2:
                return StatePatch(set={"consecutive_clean_results": self.consecutive_clean_results})

        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If we have searched multiple times with clean results but no purchase, block to force reflection.
        if self.search_count >= 2 and self.purchase_count == 0 and self.consecutive_clean_results >= 2:
            return FinishEffect(
                block=True,
                block_reason="Repetitive search loop detected (multiple clean results without purchase). Re-evaluate constraints or refine search before finishing."
            )
        return FinishEffect(block=False)
