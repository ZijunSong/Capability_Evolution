from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class LoopDetector:
    """
    Detects repetitive loops in tool usage (e.g., repeated searches, navigation cycles)
    and injects instructions to break the loop. Targets 'max_actions' failures caused
    by unproductive repetition.
    """

    def __init__(self):
        self.action_history = []
        self.loop_threshold = 2  # Number of repetitions to trigger a warning
        self.last_suggested_change = False

    def initialize(self, ctx: EpisodeContext) -> None:
        self.action_history = []
        self.loop_threshold = 2
        self.last_suggested_change = False

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Check for loops in the recent action history
        if len(self.action_history) < 2:
            return ViewPatch(changed=False)

        # Look for exact repetition of the last N actions
        # We check the last 3 actions for a pattern like A, B, A, B or A, A, A
        # Simple check: is the last action identical to the one 2 steps ago?
        # Or is the last action identical to the one immediately preceding it?
        loop_detected = False
        loop_type = ""

        if len(self.action_history) >= 2:
            last = self.action_history[-1]
            prev = self.action_history[-2]
            if last == prev:
                loop_detected = True
                loop_type = "immediate repetition"
            elif len(self.action_history) >= 4:
                # Check for A, B, A, B pattern
                if self.action_history[-1] == self.action_history[-3] and self.action_history[-2] == self.action_history[-4]:
                    loop_detected = True
                    loop_type = "alternating cycle"

        if loop_detected:
            instruction = (
                "LOOP DETECTED: You are repeating actions (" + loop_type + "). "
                "Immediately change your strategy. If searching, try a different query. "
                "If navigating, try a different option. Do not repeat the last action."
            )
            self.last_suggested_change = True
            return ViewPatch(append_instructions=instruction, changed=True)

        self.last_suggested_change = False
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Record ToolCalls to detect loops. Ignore Finish actions for loop detection logic
        # as we only care about action loops leading to max_actions.
        if isinstance(action, ToolCall):
            # Create a signature for the action: tool name + arguments
            # We normalize arguments to a string representation to detect exact repeats
            args_str = str(sorted(action.arguments.items())) if action.arguments else ""
            signature = f"{action.name}:{args_str}"
            self.action_history.append(signature)
            # Keep history bounded to avoid memory issues, though 30 steps is small
            if len(self.action_history) > 30:
                self.action_history = self.action_history[-30:]
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Optionally log loop detection events for debugging
        # No state update needed for the core logic, but we can track stats if needed
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If we are in a loop state, allow finish? 
        # Usually loops happen before finish. If agent finishes, let it.
        return FinishEffect(block=False)
