from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import ToolCall, Finish
from rsi.contracts.events import Event


class PlanValidator:
    def initialize(self, ctx: EpisodeContext) -> None:
        # No state initialization needed beyond standard setup
        self.last_tool_name: str | None = None

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Check if we need to inject guidance based on history and task
        if not view.history:
            return ViewPatch(changed=False)

        # Get the last action taken
        last_event = view.history[-1]
        if not hasattr(last_event, 'action') or last_event.action is None:
            return ViewPatch(changed=False)
            
        action = last_event.action
        if not isinstance(action, ToolCall):
            return ViewPatch(changed=False)
            
        self.last_tool_name = action.name
        
        # Heuristic: If the last tool was 'search', 'list', or 'visual_search',
        # and the task implies a purchase goal (contains 'buy', 'get', 'find', 'shop'),
        # we often need to transition to 'add_to_cart' or 'view_product_details'.
        # This prevents infinite search loops or getting stuck in search mode.
        
        # Simple heuristic for task intent check (avoiding dataset-specific logic)
        task_text = view.task.lower() if view.task else ""
        purchase_intent_words = ['buy', 'get', 'find', 'shop', 'order', 'purchase', 'need', 'like']
        has_purchase_intent = any(word in task_text for word in purchase_intent_words)
        
        search_tools = ['search', 'visual_search', 'list_products', 'list_categories']
        is_search_action = self.last_tool_name in search_tools
        
        # Also check if we are stuck in a loop of similar actions without progress
        # (simplified: if last tool was search and we are far into history, maybe we need to act)
        if is_search_action and has_purchase_intent and len(view.history) > 2:
            # Inject guidance to move from search to action
            return ViewPatch(
                append_instructions="You have performed a search or listing action. Since the goal involves acquiring a product, ensure you have reviewed specific product details or added an item to the cart before taking further steps. If you have not viewed a specific product, use 'view_product_details' or 'add_to_cart' if the item is already identified. Avoid repeating the search action."
            )
            
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Validation can happen here too, but before_model is sufficient for plan correction
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Update the last tool name based on the action taken in this event
        if event.action is not None and hasattr(event.action, 'name'):
            self.last_tool_name = event.action.name
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Block finish if we are stuck in a loop of searches without an add_to_cart or similar
        if self.last_tool_name and self.last_tool_name in ['search', 'visual_search']:
            # Check if we have any 'add_to_cart' actions in history
            has_cart_action = any(
                hasattr(e, 'action') and 
                e.action is not None and 
                hasattr(e.action, 'name') and 
                e.action.name == 'add_to_cart'
                for e in view.history
            )
            if not has_cart_action:
                return FinishEffect(block=True, block_reason="Task appears to be stuck in search mode without adding items to cart.")
        return FinishEffect(block=False)
