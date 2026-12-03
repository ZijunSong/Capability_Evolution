from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class GoalAwareGuard:
    """
    A component that enforces goal awareness and verification before termination.
    It tracks recent tool outcomes and observation content to prevent premature
    finishes on errors and to guide the model with state summaries in before_model.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.last_obs_ok = False
        self.last_obs_content = ""
        self.seen_success_indicator = False
        self.seen_error_indicator = False
        self.goal_satisfied = False

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Provide a summary of the last observation state to the model.
        # This helps the model understand if the previous action succeeded or failed.
        state = api.get_state()
        last_ok_str = "success" if self.last_obs_ok else "failure" if self.seen_error_indicator else "neutral"
        
        summary = f"Last tool observation status: {last_ok_str}. "
        if self.seen_error_indicator:
            summary += "Previous observation contained error indicators. "
        if self.seen_success_indicator:
            summary += "Previous observation confirmed success. "
            self.goal_satisfied = True
            
        return ViewPatch(
            append_instructions=f"Context: {summary} Review the last observation carefully before proposing the next action. Ensure the task requirements are met."
        )

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Simple check: if the proposed action is a search and we haven't seen success,
        # we might want to encourage refinement, but we generally let the model decide.
        # We veto if the action is invalid (handled by H0 usually, but good to be safe).
        if isinstance(action, ToolCall):
            # No specific veto unless the tool name is unknown (H0 handles this)
            return ProposalEffect(action=None)
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()

        content = obs.content.lower()
        self.last_obs_content = content
        self.last_obs_ok = obs.ok

        # Heuristic detection of success/error markers
        success_markers = ['success', 'purchased', 'added to cart', 'found', 'item available', 
                           'order placed', 'reserved', 'in stock', 'selected', 'confirmed', 'total=', 'subtotal']
        error_markers = ['error', 'failed', 'not found', 'invalid', 'unable', 'cannot', 
                         'out of stock', 'no results', 'unavailable', 'oops', 'problem', '404', 'not available']

        is_success = any(m in content for m in success_markers)
        is_error = any(m in content for m in error_markers)

        if is_error:
            self.seen_error_indicator = True
            self.goal_satisfied = False
            # Store a truncated error message in state for before_finish to reference if needed
            error_snippet = content[:150] if len(content) > 150 else content
            return StatePatch(set={"last_error_snippet": error_snippet})
        elif is_success:
            self.seen_success_indicator = True
            self.goal_satisfied = True
            return StatePatch(set={"last_success_indicator": True})

        # Neutral: just update the local state, no change to persistent state needed for neutral
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Block if we recently saw an error. This prevents finishing on a failed search.
        if self.seen_error_indicator:
            return FinishEffect(
                block=True,
                block_reason="Last observation indicated an error. Resolve the error before finishing."
            )

        # Block if we haven't seen any positive success indicator AND the last observation wasn't explicitly OK.
        # This prevents finishing on a "no results" page or a page without confirmation.
        if not self.seen_success_indicator and not self.last_obs_ok:
            return FinishEffect(
                block=True,
                block_reason="No explicit success confirmation found in recent observations. Verify task completion."
            )

        # If we are here, we have seen a success marker or the last tool explicitly succeeded.
        # We might still check if goal_satisfied flag is set (though seen_success_indicator should cover it)
        # Allow finish if everything looks good.
        return FinishEffect(block=False)
