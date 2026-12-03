from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class StatefulActionTracker:
    """
    Tracks action history to detect loops and prevents premature finishing.
    
    Mechanisms:
    1. Loop Detection: Tracks recent tool call signatures. If the same action
       is repeated multiple times without a successful observation change,
       it injects instructions to vary the strategy.
    2. Premature Finish Prevention: Before allowing a Finish action, checks
       if the last observation contains evidence of task completion (e.g.,
       'added to cart', 'purchase successful', or matching constraints).
       If not, it blocks the finish and suggests a verification step.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        """Initialize state tracking."""
        self.action_history = []
        self.last_obs_content = ""
        self.loop_threshold = 3
        self.max_history = 10

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        """
        Inject instructions if a loop is detected or if the agent is stuck.
        """
        instructions = []
        
        # Check for loops in the last N actions
        if len(self.action_history) >= self.loop_threshold:
            recent = self.action_history[-self.loop_threshold:]
            # Check if the last 3 actions are identical tool calls
            if len(set(recent)) == 1:
                instructions.append(
                    "WARNING: You appear to be repeating the same action. "
                    "Change your query parameters, try a different filter, "
                    "or navigate to a different page to break the loop."
                )
        
        if instructions:
            return ViewPatch(
                append_instructions="\n".join(instructions),
                changed=True
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        """
        Record the proposed action if it's a ToolCall to track history.
        Does not veto unless the action is clearly invalid (e.g., empty args).
        """
        if isinstance(action, ToolCall):
            # Normalize action for history comparison (name + sorted args)
            # Convert args to a hashable representation
            try:
                args_str = str(sorted(action.arguments.items()))
                signature = (action.name, args_str)
            except Exception:
                signature = (action.name, "unknown")
            
            self.action_history.append(signature)
            if len(self.action_history) > self.max_history:
                self.action_history.pop(0)
        
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        """
        Update last observation content and potentially reset loop counters
        if the observation indicates progress.
        """
        obs = event.observation
        if obs is not None:
            self.last_obs_content = obs.content
            # If the observation indicates success (e.g., "added to cart"),
            # we might clear the loop history to avoid false positives if the
            # agent justifies repeating a confirmation step, but generally
            # we keep history to detect if it gets stuck in a success loop too.
            # For now, just update content.
            
            # Check for error state to potentially trigger early guidance
            if not obs.ok:
                # If error, maybe we should suggest retrying with different params
                pass
        
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        """
        Block finish if the task constraints have not been met in the last observation.
        We look for keywords indicating completion or verify if the answer
        matches the last observation data.
        """
        # If the agent provides no answer, block immediately
        if action.answer is None or action.answer.strip() == "":
            return FinishEffect(block=True, block_reason="No answer provided")
        
        # If we have no observation history, we can't verify, so allow but warn?
        # Better to block if we haven't seen any tool results yet.
        if not self.last_obs_content:
            return FinishEffect(block=True, block_reason="No tool observations recorded; cannot verify completion.")
        
        # Heuristic: Check if the last observation contains success indicators
        # or if the agent's answer seems to be a hallucination without evidence.
        # Common success indicators in WebShop-like envs:
        success_indicators = [
            "added to cart", "purchase", "success", "completed", 
            "total price", "checkout", "item found"
        ]
        
        obs_lower = self.last_obs_content.lower()
        has_success_indicator = any(ind in obs_lower for ind in success_indicators)
        
        # If no success indicator and the history shows many actions but no 'cart' or 'buy',
        # it's likely a premature finish.
        # However, some tasks might be "search" only. But WebShop usually implies buying.
        # Let's be conservative: if the last observation doesn't look like a final state,
        # and the answer is just the item name without price confirmation, block.
        
        # Check if the observation looks like a search result list (indicates not finished)
        search_indicators = ["total results", "page 1", "search results", "back to search"]
        is_search_page = any(ind in obs_lower for ind in search_indicators)
        
        if is_search_page and not has_success_indicator:
            return FinishEffect(
                block=True, 
                block_reason="Still on a search results page. You must select an item and add it to cart before finishing."
            )
        
        # If the observation indicates a product details page but no cart action taken
        product_indicators = ["price", "buy now", "add to cart", "specifications"]
        is_product_page = any(ind in obs_lower for ind in product_indicators)
        
        if is_product_page and not has_success_indicator:
            return FinishEffect(
                block=True,
                block_reason="You are on a product page but have not added the item to the cart or completed the purchase yet."
            )
        
        # If we have a success indicator, allow finish.
        # If we are in a state that is ambiguous but the agent is confident, allow.
        return FinishEffect(block=False)
