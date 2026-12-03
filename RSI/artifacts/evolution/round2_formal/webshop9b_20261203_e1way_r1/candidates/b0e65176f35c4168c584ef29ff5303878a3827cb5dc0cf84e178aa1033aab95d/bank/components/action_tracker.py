from rsi.harness.component import EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI, StatePatch, ViewPatch
from rsi.contracts.action import ToolCall, Finish
from rsi.contracts.events import Event

class ActionTracker:
    def __init__(self):
        self.seen_tools = set()
        self.seen_tool_names = set()

    def initialize(self, ctx: EpisodeContext) -> None:
        self.seen_tools = set()
        self.seen_tool_names = set()

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Check if we have seen tools in the current session history
        history = view.history
        if not history:
            return ViewPatch(changed=False)
        
        # Extract tool names from history to build a set of seen tools
        seen_in_history = set()
        for h in history:
            if hasattr(h, 'action') and h.action is not None:
                if isinstance(h.action, ToolCall):
                    seen_in_history.add(h.action.name)
        
        # Combine current state with history
        all_seen = self.seen_tool_names.union(seen_in_history)
        
        # If we have seen many unique tools, advise the model to consolidate or verify
        if len(all_seen) > 2:
            return ViewPatch(
                append_instructions=f"You have used a variety of tools ({len(all_seen)} unique). Review your strategy. Ensure each tool call directly reduces uncertainty or moves towards the goal. Avoid repeating previous tool patterns unless necessary for verification.",
                changed=True,
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Simple veto if we detect an obvious tool reuse loop (basic logic)
        if isinstance(action, ToolCall):
            # Allow the proposal through, state update happens in after_observation
            return ProposalEffect(action=None)
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Update state based on what tools were actually called
        obs = event.observation
        action = event.action
        
        if action is not None and isinstance(action, ToolCall):
            tool_name = action.name
            if tool_name:
                self.seen_tool_names.add(tool_name)
                # Add to seen_tools if it's a structured tool
                if hasattr(action, 'arguments'):
                    self.seen_tools.add(tool_name)
        
        # If observation failed, log it
        if obs is not None and not obs.ok:
            return StatePatch(set={"last_error": str(obs.content)[:100]})
        
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Allow finish unless there are unresolved errors
        state = api.get_state()
        last_error = state.get("last_error")
        if last_error:
            return FinishEffect(block=True, block_reason=f"Unresolved error: {last_error}")
        return FinishEffect(block=False)