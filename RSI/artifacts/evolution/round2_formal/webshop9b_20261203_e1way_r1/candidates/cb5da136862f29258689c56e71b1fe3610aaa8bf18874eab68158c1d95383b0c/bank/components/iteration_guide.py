from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import ToolCall, Finish
from rsi.contracts.events import Event


class IterationGuide:
    def initialize(self, ctx: EpisodeContext) -> None:
        self.last_obs_content = ""
        self.should_guide_iteration = False

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Check if we have history to analyze
        if len(view.history) < 1:
            return ViewPatch(changed=False)
        
        # We need the most recent observation to check for 'Back to Search'
        # Since we can't access events directly here easily without storing in state,
        # we rely on state updated by after_observation.
        # However, to make this robust without external state dependency for this specific check,
        # we will check the last entry in view.history if it's an observation string.
        # Note: view.history structure depends on the harness, but typically contains strings.
        # A safer approach given constraints: check private state set by after_observation.
        
        if self.should_guide_iteration:
            return ViewPatch(
                append_instructions="Continue searching or checking details. If you have not found the item yet, try a refined search or check the first few results. If you have found it, proceed to add to cart."
            )
        return ViewPatch(changed=False)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Parse the observation content to detect 'Back to Search'
        obs = event.observation
        if obs is None:
            return StatePatch()
        
        content = obs.content
        
        # Check for indicators that we need to iterate/search again
        indicators = [
            "Back to Search",
            "Page 1",
            "(Total results",
            "No results found",
            "Please try again"
        ]
        
        trigger_count = 0
        for indicator in indicators:
            if indicator in content:
                trigger_count += 1
        
        # If we see 'Back to Search', it's a strong signal to guide iteration
        if "Back to Search" in content:
            self.should_guide_iteration = True
            # Store a flag in state for the next before_model call
            api.set_state({"guide_iteration": True})
        else:
            self.should_guide_iteration = False
            api.set_state({"guide_iteration": False})
        
        return StatePatch()

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Optional: Validate that the action is a ToolCall if we expect one
        if not isinstance(action, ToolCall):
            return ProposalEffect(veto=True, veto_reason="Not a valid tool call")
        return ProposalEffect(action=None)

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Ensure we aren't finishing prematurely if we were guided to iterate
        # If the private state says we should have iterated, block finish
        state = api.get_state()
        if state.get("guide_iteration", False):
            return FinishEffect(block=True, block_reason="Guided to continue searching before finishing")
        return FinishEffect(block=False)
