from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class SearchBudgetEnforcer:
    """
    Monitors the frequency of 'search' tool calls to prevent infinite loops and budget exhaustion.
    If the agent performs too many searches without inspecting an item or finishing, it:
    1. Injects a directive to stop searching and inspect a candidate or finish.
    2. Vets proposals that are redundant searches.
    """

    def __init__(self):
        self.search_count = 0
        self.last_search_query = ""
        self.max_searches_before_pivot = 5
        self.pivot_triggered = False
        self.total_actions = 0

    def initialize(self, ctx: EpisodeContext) -> None:
        self.search_count = 0
        self.last_search_query = ""
        self.max_searches_before_pivot = 5
        self.pivot_triggered = False
        self.total_actions = 0
        # Adjust max_searches based on total budget if available
        max_actions = ctx.config.get("max_actions", 30)
        # Allow ~1/3 of the budget for searching, then force action
        self.max_searches_before_pivot = max(3, max_actions // 3)

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Check if we are in a search loop
        instructions = []
        if self.search_count >= self.max_searches_before_pivot and not self.pivot_triggered:
            self.pivot_triggered = True
            instructions.append(
                "ALERT: You have performed too many searches without inspecting an item. "
                "STOP searching. You must now select the most promising item from your current results "
                "and inspect it, or finish the task if you are certain. Do not search again unless absolutely necessary."
            )
        elif self.search_count >= self.max_searches_before_pivot * 1.5:
            instructions.append(
                "CRITICAL: Budget is running low. You have exceeded the search limit. "
                "You MUST inspect an item or finish immediately. No more searches allowed."
            )
        
        if instructions:
            return ViewPatch(
                append_instructions="\n".join(instructions),
                changed=True
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        if not isinstance(action, ToolCall):
            return ProposalEffect(action=None)
        
        # Veto redundant searches if we are already over the limit
        if action.name == "search":
            self.search_count += 1
            self.total_actions += 1
            
            # Check for exact duplicate query
            current_query = action.arguments.get("query", "")
            if current_query == self.last_search_query:
                return ProposalEffect(
                    veto=True,
                    veto_reason="Redundant search query. You already searched for this."
                )
            
            self.last_search_query = current_query
            
            # Hard veto if we are way over the limit
            if self.search_count > self.max_searches_before_pivot * 1.5:
                return ProposalEffect(
                    veto=True,
                    veto_reason="Search budget exhausted. You must inspect an item or finish."
                )
        else:
            self.total_actions += 1
            # Reset pivot if they take a productive action (like inspect)
            if action.name in ["inspect", "purchase", "add_to_cart"]:
                self.pivot_triggered = False
                # Optional: reset search count slightly to allow refinement after inspection
                # self.search_count = max(0, self.search_count - 2)

        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Log state for debugging/other components
        state_update = {
            "search_count": self.search_count,
            "pivot_triggered": self.pivot_triggered,
            "last_search_query": self.last_search_query
        }
        return StatePatch(set=state_update)

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Allow finish even if we haven't done many searches (maybe the first search was enough)
        # But if we have done many searches and are finishing, ensure the answer is not empty
        if not action.answer:
            return FinishEffect(block=True, block_reason="Finish action must contain an answer.")
        return FinishEffect(block=False)
