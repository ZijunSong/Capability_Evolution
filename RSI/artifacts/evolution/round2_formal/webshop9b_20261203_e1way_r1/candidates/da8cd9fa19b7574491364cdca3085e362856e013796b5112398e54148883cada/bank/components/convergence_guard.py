from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import ToolCall, Finish
from rsi.contracts.events import Event


class ConvergenceGuard:
    def initialize(self, ctx: EpisodeContext) -> None:
        self.last_action_drift = 0.0
        self.drift_threshold = 0.3  # Threshold for considering an action as 'drifted'

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Only act if we have history to analyze
        if not view.history:
            return ViewPatch(changed=False)

        # Check if the last action was a tool call
        last_event = view.history[-1]
        if not hasattr(last_event, 'action') or last_event.action is None:
            return ViewPatch(changed=False)

        action = last_event.action
        if not isinstance(action, ToolCall):
            return ViewPatch(changed=False)

        # Get the original task instruction
        task_instruction = view.task.get("instruction", "")
        if not task_instruction:
            return ViewPatch(changed=False)

        # Heuristic: If the last tool call's arguments or name don't closely match
        # the current observation or the original goal, we might be drifting.
        # Since we can't easily compute semantic similarity without an aux model call
        # (which costs budget), we use a conservative proxy: check if the action
        # name is generic (e.g., 'search') and the result (if any) was not explicitly
        # successful in the immediate prior event.
        
        # Look for the observation following this action in the history
        # (The history in view might be truncated, so we rely on the event stream logic implicitly)
        # For this component, we'll assume if the action name is 'search' and we haven't
        # seen a clear 'success' flag recently, we should double-check.
        
        # Simpler heuristic: If the action is a search and the query is very long/complex,
        # it might be a hallucinated complex query. We check the query length relative to task.
        query = action.arguments.get("query", "")
        task_len = len(task_instruction)
        query_len = len(query)
        
        # If the query is significantly shorter than the task, the model might have dropped constraints
        # Or if the query is significantly longer, it might be hallucinated.
        # However, without a robust semantic metric, we rely on the 'drift' state.
        
        # Refined heuristic: If the last action was a search and we have not seen a 'success' 
        # in the last few steps (we can't easily track step counts here without extra state),
        # we err on the side of caution. Let's use a simpler state: if the task is complex
        # (length > 50) and we are doing a search, ensure we aren't just looping.
        
        # Actually, the most robust zero-cost signal is: Did the observation change recently?
        # We can't see past events in before_model directly. 
        # Let's use a different approach: Check if the action arguments match the task constraints.
        # If the task says "price lower than 200" and the search query doesn't include price,
        # that's a drift.
        
        # Simple string containment check for specific constraints
        constraints_found = 0
        task_lower = task_instruction.lower()
        
        # Look for common constraints
        if "price lower than" in task_lower or "under" in task_lower:
            # Check if query mentions price or dollars
            if "price" not in query.lower() and "dollars" not in query.lower() and "$" not in query:
                # Potential drift: forgot price constraint
                self.last_action_drift = 0.8
            else:
                self.last_action_drift = 0.0
        else:
            self.last_action_drift = 0.0
            
        # If drift is high, instruct the model to reconsider
        if self.last_action_drift > self.drift_threshold:
            return ViewPatch(
                append_instructions=f"Previous action may have missed task constraints. Re-evaluate the query against the full instruction: '{task_instruction[:200]}'.",
                changed=True
            )
        
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Veto if the action is clearly infeasible (e.g., searching for something impossible)
        # This is hard without domain knowledge, so we skip specific vetoes here.
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is not None and obs.ok:
            # If we got a good result, reset drift
            # We can't easily know if it's 'good' without semantic check, but ok=True is a strong signal
            self.last_action_drift = 0.0
        elif obs is not None and not obs.ok:
            # Error occurred, increase drift slightly to encourage retry with different strategy
            self.last_action_drift = min(1.0, self.last_action_drift + 0.2)
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Block finish if drift is high, suggesting the task isn't truly solved
        if self.last_action_drift > 0.6:
            return FinishEffect(block=True, block_reason="High action drift detected; task constraints may not be fully satisfied.")
        return FinishEffect(block=False)
