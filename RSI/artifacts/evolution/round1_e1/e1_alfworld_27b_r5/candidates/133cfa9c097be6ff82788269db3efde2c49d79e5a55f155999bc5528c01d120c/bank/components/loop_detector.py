from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class LoopDetectorAndPlanner:
    """
    Detects action loops or stagnation and injects replanning instructions.
    Prevents the agent from exhausting the action budget by repeating failed patterns.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        # Track recent observations to detect loops
        self.recent_obs_hashes = []
        self.max_recent_history = 5
        
        # Track consecutive repeated actions (same tool + args)
        self.last_action_key = None
        self.consecutive_repeats = 0
        self.max_repeats_allowed = 3
        
        # Stagnation counter (no change in observation content)
        self.stagnation_count = 0
        self.max_stagnation = 4
        
        # State to store current plan status if needed
        self.state_key = "loop_detector_status"
        self.loop_detected = False

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        """
        If a loop or stagnation is detected, inject a strong instruction to change strategy.
        """
        if self.loop_detected or self.stagnation_count >= self.max_stagnation:
            # Reset counters to prevent infinite instruction injection
            self.stagnation_count = 0
            self.loop_detected = False
            
            msg = (
                "WARNING: You appear to be stuck in a loop or repeating actions without progress. "
                "Stop repeating the same step. "
                "Review the entire history. Identify what went wrong. "
                "Formulate a NEW plan to achieve the goal and execute the next distinct step immediately."
            )
            return ViewPatch(
                append_instructions=msg,
                changed=True,
            )
        
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        """
        Track repeated actions. We don't veto here (let the model try), but we count.
        """
        if isinstance(action, ToolCall):
            action_key = f"{action.name}:{str(action.arguments)}"
            if action_key == self.last_action_key:
                self.consecutive_repeats += 1
            else:
                self.consecutive_repeats = 0
                self.last_action_key = action_key
            
            # If we have repeated too many times, flag for the next turn
            if self.consecutive_repeats >= self.max_repeats_allowed:
                self.loop_detected = True
        elif isinstance(action, Finish):
            # Reset on finish attempts
            self.consecutive_repeats = 0
            self.last_action_key = None
            self.loop_detected = False
        
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        """
        Analyze the observation to detect environmental loops or stagnation.
        """
        obs = event.observation
        if obs is None:
            return StatePatch()
        
        # Simple content-based hash (taking first 200 chars to avoid huge strings)
        content = str(obs.content)
        short_hash = content[:200]
        
        self.recent_obs_hashes.append(short_hash)
        if len(self.recent_obs_hashes) > self.max_recent_history:
            self.recent_obs_hashes.pop(0)
        
        # Check for exact repetition in recent history (loop detection)
        if len(self.recent_obs_hashes) > 1:
            # If the current observation matches the one 2 steps ago, and we have 3 steps
            # This indicates a state cycle (A -> B -> A -> B)
            if len(self.recent_obs_hashes) >= 3:
                if self.recent_obs_hashes[-1] == self.recent_obs_hashes[-3]:
                    self.loop_detected = True
                    self.stagnation_count = self.max_stagnation # Force replan
        
        # Check for stagnation (identical observation to previous)
        if len(self.recent_obs_hashes) >= 2:
            if self.recent_obs_hashes[-1] == self.recent_obs_hashes[-2]:
                self.stagnation_count += 1
            else:
                self.stagnation_count = 0
        
        # Update state for debugging/other components if needed
        status = {
            "loop_detected": self.loop_detected,
            "stagnation_count": self.stagnation_count,
            "consecutive_repeats": self.consecutive_repeats
        }
        
        return StatePatch(set={self.state_key: status})

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        """
        If we are stuck in a loop, do not allow finish even if the model thinks it's done.
        The CompletionGate handles the logic of 'is it done?', we handle 'are you stuck?'
        """
        if self.loop_detected:
            return FinishEffect(
                block=True,
                block_reason="Agent is stuck in a loop. Finish blocked until strategy changes."
            )
        return FinishEffect(block=False)
