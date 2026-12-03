from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class StateTracker:
    """
    Tracks task progress by parsing observations for state-changing events
    and injecting planning guidance to prevent loops and skipped steps.
    
    Addresses: env_done (lost progress), max_actions (loops), premature finish.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        # Initialize state tracking
        self.progress_log = []
        self.current_step = 0
        self.max_steps = 10  # Safety limit for step tracking
        self.loop_counter = 0
        self.last_observation_summary = ""

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # If we detected a loop or are stuck, inject guidance
        guidance = ""
        
        # Check for loops: if the last few observations are identical or similar
        if len(self.progress_log) >= 3:
            recent = self.progress_log[-3:]
            if recent[0] == recent[1] == recent[2]:
                self.loop_counter += 1
                if self.loop_counter > 1:
                    guidance = (
                        "WARNING: You appear to be stuck in a loop. "
                        "The last several actions produced no change. "
                        "Try a different approach or re-read the goal. "
                        "Goal: " + view.task
                    )
        else:
            self.loop_counter = 0

        # If we have tracked progress, remind the agent of the next step
        if self.progress_log:
            last_state = self.progress_log[-1]
            if "completed" in last_state.lower() or "done" in last_state.lower():
                guidance = (
                    "Task appears complete. Verify the final state before finishing. "
                    "If the goal is met, use the 'finish' action."
                )
            elif "pick" in last_state.lower() or "take" in last_state.lower():
                guidance = (
                    "You have an object. Check the goal: do you need to clean it? "
                    "If yes, find a sink or counter to clean it. If no, go to the destination."
                )
            elif "clean" in last_state.lower():
                guidance = (
                    "Object is clean. Proceed to the destination receptable."
                )

        if guidance:
            return ViewPatch(append_instructions=guidance, changed=True)
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # No vetoes here, but we could add logic to block invalid transitions
        # based on tracked state if we detect a clear violation (e.g., placing before picking)
        # For now, rely on guidance in before_model.
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        try:
            obs = event.observation
            if obs is None or not hasattr(obs, 'content'):
                return StatePatch()

            content = obs.content
            self.last_observation_summary = content
            
            # Parse for state changes
            state_change = None
            lower_content = content.lower()
            
            # Detect specific ALFWorld/TextWorld patterns
            if "you pick up" in lower_content or "you take" in lower_content:
                state_change = "pick_up"
            elif "you clean" in lower_content or "nothing happens" in lower_content and "clean" in lower_content:
                # "Nothing happens" often means already clean or invalid action
                if "clean" in lower_content:
                    state_change = "clean_attempt"
                else:
                    state_change = "invalid_action"
            elif "you place" in lower_content or "you put" in lower_content:
                state_change = "place"
            elif "done" in lower_content or "success" in lower_content or "goal" in lower_content and "achieved" in lower_content:
                state_change = "completed"
            elif "nothing happens" in lower_content:
                state_change = "no_change"
            elif "you arrive" in lower_content:
                state_change = "move"
            
            if state_change:
                self.progress_log.append(state_change)
                if len(self.progress_log) > self.max_steps:
                    self.progress_log.pop(0)
                
                # Store in private state for persistence across hooks if needed
                api.set_state({"progress_log": self.progress_log})
                
                # Reset loop counter on state change
                if state_change not in ["no_change", "invalid_action"]:
                    self.loop_counter = 0

            return StatePatch()
        except Exception:
            # Fail silently to avoid crashing the episode
            return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Ensure we don't finish if we haven't seen a completion signal
        # and we have tracked some progress that implies more steps are needed
        try:
            if self.progress_log:
                last_state = self.progress_log[-1]
                if last_state in ["pick_up", "clean_attempt", "move"]:
                    # We are in the middle of a multi-step task
                    return FinishEffect(
                        block=True,
                        block_reason="Task appears incomplete. You have picked up or cleaned an item but not placed it yet."
                    )
            return FinishEffect(block=False)
        except Exception:
            return FinishEffect(block=False)
