from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class CompletionGate:
    def initialize(self, ctx: EpisodeContext) -> None:
        self.check_count = 0
        self.seen_success = False

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Optional: Inject context if model struggles to recognize completion
        if self.seen_success and view.history:
            return ViewPatch(
                append_instructions="Task appears complete based on previous observations. Ensure final action confirms this.",
                changed=True,
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # No specific veto for proposals, but could add validation here
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Check if the latest observation indicates success
        obs = event.observation
        if obs is not None and obs.ok:
            # Simple heuristic: if the content contains 'success' or 'done' or 'complete'
            content_lower = (obs.content or "").lower()
            if any(kw in content_lower for kw in ["success", "done", "complete", "task done", "goal achieved"]):
                self.seen_success = True
                return StatePatch(set={"completion_flag": True})
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Gate the finish: only allow if we have strong evidence the task is done
        state = api.get_state()
        if state.get("completion_flag"):
            return FinishEffect(block=False)
        
        # Fallback: allow finish if we have no history (start of episode) or if explicitly instructed
        # In a robust version, we might require a specific 'check' tool call result.
        # For now, we block to prevent premature finishes in complex scenarios.
        # However, to avoid blocking legitimate finishes where the observation was ambiguous,
        # we check if the action itself carries an answer or specific completion marker.
        # Since Finish action here is generic, we rely on the state flag.
        # If no flag, we block to force the agent to re-evaluate or provide more proof.
        return FinishEffect(block=True, block_reason="Task completion not yet verified by observations")
