from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class StatefulCompletionVerifier:
    """
    Verifies task completion by tracking the state machine of the agent's actions.
    Blocks 'finish' if the agent has not reached a terminal state (e.g., purchase)
    or is looping in a search without progress.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        # Initialize state
        self.last_action_name = None
        self.last_action_success = False
        self.search_count = 0
        self.has_performed_search = False
        self.has_completed_purchase = False
        self.error_count = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # If we are looping (multiple searches, no purchase), hint the model to try a different approach
        if self.search_count >= 3 and not self.has_completed_purchase:
            return ViewPatch(
                append_instructions="Agent has performed multiple searches without completing the purchase. Re-evaluate the search terms or consider that the item may not be available."
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Track the last action
        if isinstance(action, ToolCall):
            self.last_action_name = action.name
            self.last_action_success = True  # Assume success until observation says otherwise
            
            # Count searches
            if action.name == "search":
                self.search_count += 1
                self.has_performed_search = True
            elif action.name in {"add_to_cart", "checkout", "buy", "purchase"}:
                self.has_completed_purchase = True
                self.search_count = 0  # Reset search counter on completion
        
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()

        # Check for errors
        if not obs.ok:
            self.error_count += 1
            self.last_action_success = False
            # If we have errors, reset some optimistic state
            if self.error_count >= 2:
                return StatePatch(set={"error_count": self.error_count, "last_action_success": False})
        else:
            self.last_action_success = True
            # If we successfully added to cart or bought, mark purchase done
            # We assume the observation for add_to_cart/buy confirms success if ok=True
            if self.last_action_name in {"add_to_cart", "checkout", "buy", "purchase"}:
                self.has_completed_purchase = True
            
            # Reset error count on success
            if self.error_count > 0:
                return StatePatch(set={"error_count": 0, "last_action_success": True})

        return StatePatch()

    def before_finish(self, action, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If we haven't done any search and haven't purchased, it's likely a trivial task or initialization
        if not self.has_performed_search and not self.has_completed_purchase:
            # Allow finish only if we haven't done any actions (start of task)
            if len(view.history) == 0:
                return FinishEffect(block=False)
            else:
                # Done some actions but not search or purchase -> likely incomplete
                return FinishEffect(
                    block=True,
                    block_reason="Task appears incomplete. A search or purchase action has not been confirmed yet."
                )

        # If we have searched but never purchased (and haven't had errors), block to prevent premature exit on 'found' but not bought
        if self.has_performed_search and not self.has_completed_purchase:
            # Check if we have seen any errors recently that might indicate failure
            # If we have > 2 searches and 0 errors, the item is likely not there
            if self.search_count >= 2 and self.search_count > 0:
                 return FinishEffect(
                    block=True,
                    block_reason="Multiple searches performed without a purchase. The item may be unavailable or search terms are incorrect."
                )
            # If we have seen errors, definitely block
            if self.error_count > 0:
                return FinishEffect(
                    block=True,
                    block_reason="Errors occurred during search or action. Verify task completion before finishing."
                )
            # If we have only 1 search and no purchase, block to ensure they tried to add/buy
            return FinishEffect(
                block=True,
                block_reason="Item found but not purchased. Add to cart or complete purchase before finishing."
            )

        # If we have completed a purchase, allow finish
        if self.has_completed_purchase:
            return FinishEffect(block=False)

        # Fallback: if we are here, state is ambiguous
        return FinishEffect(
            block=True,
            block_reason="Completion state ambiguous. Verify that the task goal (purchase) has been achieved."
        )


# --- COMPILED W1-ONLY (WebShop B0, plan v2 §4.1) ---
# This component's before_model hint (the W2 scope) is REMOVED for the R arm
# of the B0 round probe: the method is compiled to the runtime-neutral result.
# The component's before_finish veto branches (the W1 scope) and the state
# machine feeding them are RETAINED byte-identical to the champion.
def _w1_only_neutral_before_model(self, view, api):
    from rsi.harness.component import ViewPatch

    return ViewPatch(changed=False)

StatefulCompletionVerifier.before_model = _w1_only_neutral_before_model
del _w1_only_neutral_before_model
