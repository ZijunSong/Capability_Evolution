from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class LoopDetector:
    """
    Detects repetitive behavior (e.g., multiple searches) and blocks premature
    'finish' actions. It tracks the sequence of tool calls to identify loops
    where the agent searches but never attempts to purchase/interact.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.search_count = 0
        self.last_action_name = ""
        self.has_attempted_purchase = False
        self.consecutive_searches = 0
        self.max_searches_without_purchase = 3  # Threshold for loop detection

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # If we are in a loop, guide the model to change strategy
        if self.consecutive_searches >= self.max_searches_without_purchase:
            return ViewPatch(
                append_instructions=f"You have performed {self.consecutive_searches} consecutive searches without attempting to purchase or interact with a product. The item may not be available or the search terms are incorrect. Please try a different approach or conclude that the task is impossible."
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        if isinstance(action, ToolCall):
            self.last_action_name = action.name
            if action.name == "search":
                self.search_count += 1
                self.consecutive_searches += 1
            elif action.name in {"add_to_cart", "checkout", "buy", "purchase", "click"}:
                self.has_attempted_purchase = True
                self.consecutive_searches = 0
                self.search_count = 0
        elif isinstance(action, Finish):
            # Check for loop before allowing finish (handled in before_finish)
            pass
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()
        # Reset on explicit success if any
        if obs.ok and ("success" in obs.content.lower() or "purchased" in obs.content.lower()):
            self.consecutive_searches = 0
        return StatePatch()

    def before_finish(self, action, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Allow finish if no history or if we are at the very start
        if len(view.history) == 0:
            return FinishEffect(block=False)

        # If we have seen purchases, allow finish
        if self.has_attempted_purchase:
            return FinishEffect(block=False)

        # If we have done too many searches without purchasing, block to prevent infinite loops
        # or premature exit on failure
        if self.search_count >= 3:
            return FinishEffect(
                block=True,
                block_reason="Multiple searches performed without purchase. The item may be unavailable or search terms are incorrect. Re-evaluate strategy."
            )

        # If we are in a consecutive loop, block
        if self.consecutive_searches >= 2:
            return FinishEffect(
                block=True,
                block_reason="Repeated searches detected without progress. Re-evaluate search terms or conclude task failure."
            )

        # If we haven't searched at all but have done other actions, something is wrong
        if self.search_count == 0 and len(view.history) > 1:
            return FinishEffect(
                block=True,
                block_reason="Task appears incomplete. No search action has been performed yet."
            )

        return FinishEffect(block=False)


# --- COMPILED W1-ONLY (WebShop B0, plan v2 §4.1) ---
# This component's before_model hint (the W2 scope) is REMOVED for the R arm
# of the B0 round probe: the method is compiled to the runtime-neutral result.
# The component's before_finish veto branches (the W1 scope) and the state
# machine feeding them are RETAINED byte-identical to the champion.
def _w1_only_neutral_before_model(self, view, api):
    from rsi.harness.component import ViewPatch

    return ViewPatch(changed=False)

LoopDetector.before_model = _w1_only_neutral_before_model
del _w1_only_neutral_before_model
