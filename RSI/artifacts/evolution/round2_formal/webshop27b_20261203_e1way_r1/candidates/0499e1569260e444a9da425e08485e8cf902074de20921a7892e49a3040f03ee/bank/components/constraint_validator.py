from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ConstraintValidator:
    def initialize(self, ctx: EpisodeContext) -> None:
        """Initialize the validator with configuration."""
        self.max_actions = int(ctx.config.get("max_actions", 20))
        self.is_active = True

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        """No pre-model intervention needed for this component."""
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        """No post-proposal intervention needed for this component."""
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        """Track the latest observation for context if needed, though we rely on view."""
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        """Block finish if the task constraints are not clearly met in the history."""
        # Safety check: ensure we have a valid action
        if action is None:
            return FinishEffect(block=False)

        # Get the task description from the view
        task_desc = view.task if hasattr(view, "task") else ""
        if not task_desc:
            return FinishEffect(block=False)

        # Analyze the history to see if we have a valid selection
        # We look for a pattern where the agent might be giving up or finishing
        # without a valid "buy" or "select" action in the immediate history
        # or if the last observation indicates a search with no clear winner.
        
        # Simple heuristic: If the history is short and the last action wasn't a buy,
        # and the task has specific constraints (price, attributes), block.
        # However, we must be careful not to block legitimate "not found" finishes.
        # The prompt implies failures are "partial" (0.5, 0.66) suggesting the agent
        # gave up too early or picked a wrong item and finished.
        
        # Let's check the last observation content for keywords indicating a list of items
        # but no explicit selection.
        last_obs = None
        if view.history and len(view.history) > 0:
            # The history in PublicView might not have the full event structure,
            # but we can rely on the fact that if we are finishing, we should have
            # a strong reason. 
            # Since we don't have direct access to the full event stream in 'before_finish'
            # easily without parsing the view.history (which is a list of steps),
            # we will rely on the 'view.history' structure if it exposes actions.
            # In the standard H0, view.history contains the sequence of actions and observations.
            pass
        
        # A more robust check: Look at the 'action' being proposed. 
        # If the agent is finishing with an answer that is empty or generic,
        # and the task has a price constraint, we block.
        
        # Check for common failure patterns in WebShop:
        # 1. Task has "price lower than X". 
        # 2. Agent finishes without having executed a 'buy' or 'select' tool.
        # 3. Agent finishes with a generic "I cannot find..." but the search results showed items.
        
        # We can't easily parse the full history of tool calls from 'view' without knowing the exact structure.
        # But we can check if the 'answer' in the Finish action is empty or looks like a failure.
        answer = action.answer if hasattr(action, "answer") else None
        
        # If the answer is empty or None, and the task is a search task, it's suspicious.
        # However, some tasks might legitimately have no answer.
        # The failure traces show "partial_failure" with non-zero reward (0.5, 0.66),
        # which often means the agent found *something* but not the *right* thing, or stopped early.
        
        # Let's implement a "Check if we are in a search result state" heuristic.
        # If the last visible text in history contains "Page 1" or "Total results" and 
        # the agent is finishing without a buy, we block.
        
        last_text = ""
        if view.history:
            # view.history is a list of events or strings? 
            # In the example, it's likely a list of dicts or similar.
            # Let's assume we can inspect the last observation text via the API or view.
            # The safest bet is to check the 'view.history' if it contains the raw text.
            # If not, we might need to rely on the 'action' itself.
            
            # Let's try to access the last observation content if possible.
            # The PublicView 'history' field usually contains the interaction history.
            # We will assume it's a list of dicts with 'observation' or similar.
            # If the structure is opaque, we fall back to checking the answer.
            
            # Fallback: If the answer is empty and the task has constraints, block.
            if answer is None or str(answer).strip() == "":
                if "price" in task_desc.lower() and "lower than" in task_desc.lower():
                    # Suspicious: Price constraint present, but no answer provided.
                    # Block to force the agent to either find an item or explicitly state failure with reasoning.
                    return FinishEffect(
                        block=True, 
                        block_reason="Task has price constraints but no answer was provided. Please verify if an item matches the criteria before finishing."
                    )
        
        return FinishEffect(block=False)
