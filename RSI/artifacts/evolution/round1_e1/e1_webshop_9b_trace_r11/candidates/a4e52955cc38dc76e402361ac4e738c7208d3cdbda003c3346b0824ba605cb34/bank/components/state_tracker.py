from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class StateTracker:
    """
    Tracks the canonical state of the episode based on tool observations.
    Normalizes success/failure signals to prevent hallucinations and loops.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.last_state = "unknown"
        self.success_count = 0
        self.fail_count = 0
        self.last_obs_content = ""

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Provide guidance based on current state to prevent loops or premature action
        patch = ViewPatch(changed=False)
        if self.last_state == "failed":
            patch.append_instructions = "Previous tool call failed. Do not retry immediately. Analyze the error or try a different approach."
        elif self.last_state == "success":
            patch.append_instructions = "Last action seemed successful. Verify if the task goal is met before proceeding."
        return patch

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Veto if proposing a Finish action while in a failed state
        if isinstance(action, Finish) and self.last_state == "failed":
            return ProposalEffect(veto=True, veto_reason="Cannot finish after last tool call failure.")
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()

        content = obs.content.lower()
        ok = obs.ok

        # Heuristic parsing for robustness
        is_success = any(m in content for m in [
            'success', 'purchased', 'added to cart', 'found', 'item available',
            'order placed', 'reserved', 'in stock', 'selected', 'confirmed',
            'total:', 'subtotal:', 'shipping:','payment processed'
        ])
        is_error = any(m in content for m in [
            'error', 'failed', 'not found', 'invalid', 'unable', 'cannot',
            'out of stock', 'no results', 'unavailable', 'oops', 'problem',
            '404', '500', 'timeout', 'connection failed'
        ])

        if is_error:
            self.last_state = "failed"
            self.fail_count += 1
            self.success_count = 0
        elif is_success:
            self.last_state = "success"
            self.success_count += 1
            self.fail_count = 0
        # If neither, keep previous state or transition to unknown if very early
        elif self.last_state == "unknown":
            self.last_state = "neutral"

        self.last_obs_content = content
        
        # Store state in private state for other components
        api.set_state({
            "tracker_state": self.last_state,
            "tracker_success_count": self.success_count,
            "tracker_fail_count": self.fail_count,
            "last_obs": content[:200]  # Truncate for storage
        })
        
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        state = api.get_state()
        tracker_state = state.get("tracker_state", "unknown")
        
        # Block if we explicitly failed recently
        if tracker_state == "failed":
            return FinishEffect(
                block=True, 
                block_reason="Recent tool execution resulted in failure. Do not finish yet."
            )
        
        # If unknown/neutral, allow but warn
        if tracker_state in ["unknown", "neutral"]:
             return FinishEffect(
                block=False,
                extra_instructions="State tracking indicates uncertainty. Ensure task requirements are met."
            )
        
        # If success, allow
        return FinishEffect(block=False)
