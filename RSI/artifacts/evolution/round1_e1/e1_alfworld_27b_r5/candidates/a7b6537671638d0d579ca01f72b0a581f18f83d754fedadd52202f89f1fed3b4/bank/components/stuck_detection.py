from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class StuckDetection:
    """
    Detects loops or lack of progress and injects instructions to break them.
    Monitors action sequences and observation changes.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        # Track history of actions to detect loops
        self.action_history = []
        self.max_history_len = 10
        # Track if we are in a stuck state
        self.stuck_count = 0
        self.stuck_threshold = 3  # Block after 3 consecutive stuck detections
        self.last_obs_content_hash = None
        self.max_stuck_injections = 5
        self.stuck_injections_count = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        if self.stuck_count >= self.stuck_threshold:
            # We are deeply stuck, force a change in strategy
            return ViewPatch(
                append_instructions=(
                    "ALERT: You appear to be stuck in a loop or making no progress. "
                    "Stop repeating the same actions. "
                    "Try a completely different approach: look around, go to a different location, or use a different tool. "
                    "Do not repeat the last action."
                ),
                changed=True,
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # We don't veto actions here, but we record them for loop detection
        if isinstance(action, ToolCall):
            # Store normalized action signature (name + args) for loop detection
            # We use a simple tuple representation
            action_sig = (action.name, tuple(sorted(str(action.arguments).items())))
            self.action_history.append(action_sig)
            if len(self.action_history) > self.max_history_len:
                self.action_history.pop(0)
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        try:
            # Check for loops in the last N actions
            # A simple heuristic: if the last 3 actions are identical, we are likely stuck
            if len(self.action_history) >= 3:
                last_three = self.action_history[-3:]
                if last_three[0] == last_three[1] == last_three[2]:
                    self.stuck_count += 1
                else:
                    # Reset if we see variation, but keep a small buffer
                    if self.stuck_count > 0:
                        self.stuck_count -= 1

            # Also check if the observation content is identical to the previous one
            # (ignoring minor formatting differences)
            obs = event.observation
            if obs is not None and hasattr(obs, 'content'):
                current_content = obs.content.strip().lower()
                # Simple hash or direct comparison
                if self.last_obs_content_hash is not None and current_content == self.last_obs_content_hash:
                    self.stuck_count += 1
                self.last_obs_content_hash = current_content

            # State update to track stuckness for other components if needed
            if self.stuck_count > 0:
                return StatePatch(set={"stuck_count": self.stuck_count})
            
            return StatePatch()
        except Exception:
            # Safety: if detection fails, just return empty patch
            return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If we are stuck, we definitely shouldn't finish
        if self.stuck_count >= self.stuck_threshold:
            return FinishEffect(
                block=True,
                block_reason="Agent is stuck in a loop; task not complete."
            )
        return FinishEffect(block=False)
