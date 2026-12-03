from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class StatefulErrorTracker:
    """
    Tracks error counts and last error details across the episode to prevent
    infinite loops on known failures. State is persisted via RuntimeAPI.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        # Initialize local state
        self._initialized = False

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Persist error count and last error to state
        state = api.get_state()
        current_errors = state.get("error_count", 0)
        last_error = state.get("last_error", "")

        obs = event.observation
        if obs is not None and not obs.ok:
            # Increment error count
            current_errors += 1
            # Truncate content to prevent state bloat
            new_error_msg = obs.content[:200]
            
            # Update state
            new_state = {
                "error_count": current_errors,
                "last_error": new_error_msg
            }
            return StatePatch(set=new_state, notes="Error observed")

        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Only block if we have tracked errors, logic for blocking is in StrictFinishGuard
        state = api.get_state()
        if state.get("error_count", 0) > 0:
            # Log that we are in an error state for the next component to see
            pass 
        return FinishEffect(block=False)
