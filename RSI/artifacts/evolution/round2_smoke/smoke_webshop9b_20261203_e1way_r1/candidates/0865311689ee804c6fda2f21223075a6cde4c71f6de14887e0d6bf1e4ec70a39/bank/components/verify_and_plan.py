from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import ToolCall, Finish
from rsi.contracts.events import Event


class VerifyAndPlan:
    def initialize(self, ctx: EpisodeContext) -> None:
        self.max_extra_calls = int(ctx.config.get("max_extra_llm_calls", 5))
        self.call_count = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        """Generic guidance: if we are looping too much, suggest summarizing."""
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        """
        Veto actions that commit to an item without verifying it meets the price constraint.
        This addresses the 'env_done' failures where the agent adds items that are too expensive.
        """
        if not isinstance(action, ToolCall) or action.name not in {"add_to_cart", "add_to_bag", "add_to_wishlist"}:
            return ProposalEffect(action=None)

        # Extract user constraint from the final instruction if available
        # Heuristic: look for "price lower than X" in the last instruction
        last_instruction = view.history[-1].get("instruction", "") if view.history else ""
        
        # Simple regex to extract price constraint
        import re
        price_match = re.search(r"price lower than\s*([\d.]+)", last_instruction, re.IGNORECASE)
        if not price_match:
            # If no price constraint found in text, allow the action (might be implicit or different task)
            return ProposalEffect(action=None)
            
        max_price = float(price_match.group(1))
        
        # Check if the action arguments contain the item and its price
        item_data = action.arguments
        if not isinstance(item_data, dict):
            return ProposalEffect(action=None)
            
        # Common patterns for item price in structured data
        price_value = None
        if "price" in item_data:
            price_value = item_data["price"]
        elif "prices" in item_data and isinstance(item_data["prices"], dict):
            price_value = item_data["prices"].get("value", item_data["prices"].get("price"))
        elif "offerPrice" in item_data:
            price_value = item_data["offerPrice"]
        
        # If we can determine the price and it violates the constraint, veto
        if price_value is not None and price_value >= max_price:
            return ProposalEffect(
                veto=True,
                veto_reason=f"Item price ({price_value}) exceeds maximum allowed ({max_price}).",
                notes=f"Refine selection or search for cheaper alternative. Max price: {max_price}"
            )
            
        # If we can't determine price from arguments, we might need to check history or observe
        # For now, we assume if structure is missing, we can't verify -> allow but log
        # To be safe against hallucinated cheap items, we could require a recent "observe" step
        # that confirmed the price. If no recent observation of this item exists, we could also veto.
        # Here we simply allow if we can't parse the price, as the schema might vary.
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        self.call_count = (self.call_count + 1) % 1000
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        return FinishEffect(block=False)
