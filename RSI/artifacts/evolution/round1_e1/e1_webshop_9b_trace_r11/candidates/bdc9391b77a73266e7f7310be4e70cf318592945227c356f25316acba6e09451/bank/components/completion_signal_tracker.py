from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class CompletionSignalTracker:
    """
    Tracks aggregated evidence of task success or failure over time.
    Unlike simple keyword matchers, it accumulates signals and blocks 'finish'
    only if there is a clear absence of positive signals after multiple steps.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.success_signals = []
        self.failure_signals = []
        self.freshness = 0  # Count of recent steps observed
        self.max_history = 20
        self.block_finish_on_no_signal = True

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # No specific guidance needed yet
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Reset freshness if a new action is proposed (indicates we are still active)
        self.freshness = 1
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()

        content = obs.content.lower()
        self.freshness += 1

        # Define a broader set of success/failure keywords
        success_keywords = [
            'success', 'purchased', 'added to cart', 'found', 'item available',
            'order placed', 'reserved', 'in stock', 'selected', 'confirmed',
            'completed', 'done', 'ready to ship', 'shipped'
        ]
        failure_keywords = [
            'error', 'failed', 'not found', 'invalid', 'unable', 'cannot',
            'out of stock', 'no results', 'oops', 'problem', 'unavailable',
            'cannot add', 'already in cart', 'price too high', 'out of budget'
        ]

        is_success = any(kw in content for kw in success_keywords)
        is_failure = any(kw in content for kw in failure_keywords)

        if is_success:
            self.success_signals.append(event)
            self.failure_signals.clear()
        elif is_failure:
            self.failure_signals.append(event)
            self.success_signals.clear()

        # Keep history bounded
        if len(self.success_signals) > self.max_history:
            self.success_signals = self.success_signals[-self.max_history:]
        if len(self.failure_signals) > self.max_history:
            self.failure_signals = self.failure_signals[-self.max_history:]

        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If we have seen recent success, allow finish
        if self.success_signals and len(self.success_signals) > 0:
            return FinishEffect(block=False)

        # If we have seen recent failure, block finish (agent is stuck in error loop)
        if self.failure_signals and len(self.failure_signals) > 0:
            return FinishEffect(
                block=True,
                block_reason="Recent observations indicate failure or error conditions. Retry or adjust parameters before finishing."
            )

        # If we have seen no signals at all (uncertain state), block finish to encourage verification
        # unless the history is very short (early in task)
        total_signals = len(self.success_signals) + len(self.failure_signals)
        if total_signals == 0 and self.freshness > 5:
            return FinishEffect(
                block=True,
                block_reason="No clear success or failure signals detected after multiple steps. Verify task requirements or search results before finishing."
            )

        # If we have mixed signals, block to encourage consolidation
        if total_signals > 0 and len(self.success_signals) > 0 and len(self.failure_signals) > 0:
            return FinishEffect(
                block=True,
                block_reason="Mixed signals detected (both success and failure indicators). Resolve ambiguity before finishing."
            )

        # Otherwise, allow finish (e.g., early in task, or clear path)
        return FinishEffect(block=False)
