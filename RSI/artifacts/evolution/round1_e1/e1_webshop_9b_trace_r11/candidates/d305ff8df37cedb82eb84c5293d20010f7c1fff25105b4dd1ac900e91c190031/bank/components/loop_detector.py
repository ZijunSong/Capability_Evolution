from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event
import json


class LoopDetector:
    def __init__(self):
        self.action_history = []  # List of (tool_name, hash of args)
        self.history_digests = []  # List of recent history text digests
        self.loop_threshold = 3  # Number of repetitions to trigger intervention
        self.max_history_len = 5  # Keep only last N items

    def initialize(self, ctx: EpisodeContext) -> None:
        self.action_history = []
        self.history_digests = []
        self.loop_threshold = int(ctx.config.get("max_actions", 20)) // 3  # Trigger after ~33% of budget

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Check if we are in a loop based on recent action history
        if len(self.action_history) >= self.loop_threshold:
            # Check for repetition in tool names
            recent_tools = [a[0] for a in self.action_history[-self.loop_threshold:]]
            if len(recent_tools) > 0 and len(set(recent_tools)) < len(recent_tools) * 0.9:
                # High repetition detected
                return ViewPatch(
                    append_instructions="You appear to be repeating similar actions without making progress. Stop and reconsider your strategy. Look for a different tool or a different approach to the problem before taking another step.",
                    changed=True
                )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Record the action for loop detection
        if isinstance(action, ToolCall):
            # Create a simple signature: tool_name + hash of arguments (stringified)
            try:
                args_str = json.dumps(action.arguments, sort_keys=True)
                sig = (action.name, args_str)
            except Exception:
                sig = (action.name, "unknown_args")
            
            self.action_history.append(sig)
            
            # Maintain a sliding window of history sizes
            if len(self.action_history) > self.max_history_len:
                self.action_history.pop(0)
                self.history_digests.pop(0)
        
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Update state to track if we are stuck (no success yet and many actions)
        obs = event.observation
        if obs is None:
            return StatePatch()
        
        # If observation is an error, reset some counters to avoid false positives on error recovery
        if not obs.ok:
            return StatePatch()
        
        # Check for stagnation: many actions taken but no clear progress markers
        # This is a soft state update to inform future decisions
        return StatePatch()

    def before_finish(self, action, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If we haven't finished but have done many repetitive actions, block to encourage more exploration
        # This complements the CompletionGate by ensuring we don't finish prematurely due to lack of success signal
        return FinishEffect(block=False)
