from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class BudgetGuard:
    """Monitors remaining action budget and injects guidance when running low."""

    def initialize(self, ctx: EpisodeContext) -> None:
        # Store the max actions allowed for this episode
        self.max_actions = int(ctx.config.get("max_actions", 20))
        # Critical threshold: if remaining actions <= this, trigger guidance
        self.critical_threshold = 3
        self.seen_budget_warning = False

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        remaining = view.remaining_action_budget
        if remaining is None:
            return ViewPatch(changed=False)

        # If we are in the critical zone and haven't warned yet
        if remaining <= self.critical_threshold and not self.seen_budget_warning:
            self.seen_budget_warning = True
            # Append instructions to prioritize finishing or verifying immediately
            return ViewPatch(
                append_instructions=(
                    "CRITICAL: You have only " + str(remaining) + " actions remaining. "
                    "Do not explore further. "
                    "If you have found the target object or completed the task, "
                    "use the 'finish' tool immediately. "
                    "If you are unsure, verify the current state one last time, then finish."
                ),
                changed=True,
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Optionally log budget state for debugging
        # No state changes needed for this simple logic
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        return FinishEffect(block=False)
