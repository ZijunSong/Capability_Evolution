from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class LoopGuard:
    """
    Detects repetitive action patterns (loops) and injects guidance to break them.
    Also validates completion to prevent premature finishing.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        # Track recent action signatures to detect loops
        self.recent_actions: list[str] = []
        self.max_recent_history = 10
        self.loop_threshold = 3  # If 3 recent actions are identical, warn
        self.seen_errors = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Check for loops in recent history
        # We look at the last N actions in view.history
        history_actions = []
        for h in view.history:
            if hasattr(h, 'action') and h.action is not None:
                history_actions.append(self._action_signature(h.action))
        
        # Keep only the most recent ones
        recent = history_actions[-self.max_recent_history:]
        
        loop_detected = False
        if len(recent) >= self.loop_threshold:
            # Check if the last N actions are identical
            last_sig = recent[-1]
            if all(s == last_sig for s in recent[-self.loop_threshold:]):
                loop_detected = True
        
        if loop_detected:
            return ViewPatch(
                append_instructions="WARNING: Repetitive actions detected. You are stuck in a loop. Stop repeating the same search or action. Try to: 1) Refine your search query with more specific terms. 2) Filter results by price or attributes if available. 3) Select a specific item to inspect details. 4) If you have a valid item, proceed to purchase/finish.",
                changed=True,
            )
        
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Basic sanity check: ensure tool exists
        if isinstance(action, ToolCall):
            valid_tools = {t.name for t in view.tool_catalog}
            if action.name not in valid_tools:
                return ProposalEffect(veto=True, veto_reason=f"Unknown tool: {action.name}")
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Track errors
        obs = event.observation
        if obs is not None and not obs.ok:
            self.seen_errors += 1
            return StatePatch(set={"last_error": str(obs.content)[:200]})
        
        # Update recent actions list in state for persistence across calls if needed
        # (Though we mostly use view.history, state helps for cross-episodic learning if allowed)
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Prevent premature finish if no item has been selected or price verified
        # Look for evidence of a successful selection or purchase in history
        # Heuristic: Did we ever call 'add_to_cart', 'purchase', 'buy', or 'select'?
        # Or did we just search repeatedly?
        
        has_completion_action = False
        has_price_verification = False
        
        for h in view.history:
            if hasattr(h, 'action') and h.action is not None:
                if isinstance(h.action, ToolCall):
                    name_lower = h.action.name.lower()
                    if any(k in name_lower for k in ['cart', 'buy', 'purchase', 'select', 'add']):
                        has_completion_action = True
                        break
                    # Check if the last search result contained a price match
                    # This is hard to do without parsing, so we rely on the agent's explicit verification
            
            # Check observation content for price/attribute confirmation if available
            if hasattr(h, 'observation') and h.observation is not None:
                content = h.observation.content.lower()
                # Simple heuristic: if the environment says "added to cart" or similar
                if any(k in content for k in ['added', 'purchased', 'bought', 'success']):
                    has_completion_action = True
                    break
        
        # If the agent is trying to finish without a completion action, block it
        # Unless it's a trivial task where the answer is in the first search (unlikely in webshop)
        if not has_completion_action:
            return FinishEffect(
                block=True,
                block_reason="Premature finish: No item selection, purchase, or verification action detected. You must select an item and verify it meets the price/attribute constraints before finishing."
            )
        
        return FinishEffect(block=False)

    def _action_signature(self, action) -> str:
        """Create a hashable signature for an action to detect repetition."""
        if isinstance(action, ToolCall):
            return f"{action.name}:{str(action.arguments)}"
        return f"{action.__class__.__name__}:{str(action)}"
