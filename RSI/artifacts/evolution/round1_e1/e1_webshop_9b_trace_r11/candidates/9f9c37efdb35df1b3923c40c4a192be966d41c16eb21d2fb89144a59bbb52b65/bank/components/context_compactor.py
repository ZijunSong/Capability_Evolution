from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ContextCompactor:
    """
    Mitigates 'max_actions' failures by detecting repetitive or unproductive
    loops (e.g., repeated searches without state progress) and providing
    guidance to the model to summarize, verify, or change strategy.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.recent_tools = []  # Track last few tool names
        self.recent_successes = []  # Track if recent tools resulted in success
        self.max_loop_depth = 8  # Heuristic: 8 repeated non-successful searches is suspicious

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Analyze recent history to decide if we need guidance
        # We look at the last 6 actions (approx)
        history = view.history[-6:] if len(view.history) >= 6 else view.history
        
        # Count recent tool calls
        tool_calls = [h for h in history if hasattr(h, 'action') and h.action is not None and isinstance(h.action, ToolCall)]
        
        if len(tool_calls) < 2:
            return ViewPatch(changed=False)
        
        # Check if recent tools were searches or similar exploration tools (simplified heuristic)
        # and if we haven't seen a 'success' marker in the last 3 observations.
        # We assume the last 3 observations correspond to the last 3 tool calls roughly.
        
        # Heuristic: If the last 4 tools were 'search' (or similar) and we haven't marked success recently,
        # suggest a strategy shift.
        recent_tool_names = [tc.name for tc in tool_calls[-4:]]
        
        # Check state for recent success flag
        state = api.get_state()
        seen_success = state.get('goal_status') == 'satisfied'
        
        # If we are in a deep loop (many recent searches) and haven't seen success:
        if recent_tool_names.count('search') >= 3 and not seen_success:
            return ViewPatch(
                append_instructions="Recent observations suggest repeated searching without finding a match. Please review previous results for hidden matches, try refining the query significantly, or consider if the task requires a different approach. Avoid repeating the same search terms."
            )
        
        # Check for potential loops in specific tool names if available
        if len(set(recent_tool_names)) < 2 and len(recent_tool_names) >= 4:
             return ViewPatch(
                append_instructions="You are repeating the same tool call. Please try a different tool or a modified argument."
            )
        
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        if isinstance(action, ToolCall):
            self.recent_tools.append(action.name)
            if len(self.recent_tools) > 10:
                self.recent_tools.pop(0)
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()
        
        # Update success tracking
        content_lower = obs.content.lower()
        success_markers = ['success', 'purchased', 'added to cart', 'found', 'item available', 'order placed']
        is_success = any(m in content_lower for m in success_markers)
        
        if is_success:
            self.recent_successes.append(True)
            if len(self.recent_successes) > 10:
                self.recent_successes.pop(0)
        else:
            self.recent_successes.append(False)
            if len(self.recent_successes) > 10:
                self.recent_successes.pop(0)
        
        return StatePatch()

    def before_finish(self, action, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Check if we are in a deep loop of failures
        state = api.get_state()
        recent_successes = state.get('recent_successes', [])
        
        # If the last 5 observations were failures, block finish and suggest review
        if len(recent_successes) >= 5 and all(not s for s in recent_successes):
            return FinishEffect(
                block=True,
                block_reason="Last several attempts were unsuccessful. Please re-evaluate your strategy or search terms before finishing."
            )
        
        return FinishEffect(block=False)
}