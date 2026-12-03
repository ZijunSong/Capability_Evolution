from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class StepTracker:
    """
    Tracks step history and environment states to detect loops and stagnation.
    Injects guidance to break loops before max_actions is reached.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        # Track seen unique states (e.g., page IDs, query hashes)
        # and a counter for consecutive similar steps
        self.seen_states = []
        self.consecutive_similar = 0
        self.last_action_type = None
        self.last_query = None

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Check for loop conditions
        instructions = []
        changed = False

        if self.consecutive_similar >= 3:
            instructions.append(
                "WARNING: You have performed similar actions repeatedly without changing the result significantly. "
                "You are likely in a loop. You MUST change your strategy. "
                "Try a different search query, use a different filter, or navigate to a different product. "
                "Do not repeat the last action."
            )
            changed = True

        return ViewPatch(
            append_instructions="\n".join(instructions) if instructions else None,
            changed=changed,
            history_filter=None,
            extra=None
        )

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # No veto logic here, just observation
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        action = event.action

        if obs is None:
            return StatePatch()

        # Extract a 'state signature' from the observation
        # For WebShop, this might be the page title, current query, or result count
        # We use the first 100 chars of content as a simple signature
        content_sig = str(obs.content)[:100] if obs.content else ""

        # Determine if the current step is 'similar' to the previous
        # Similarity heuristic: same action type and similar observation snippet
        is_similar = False
        if self.last_action_type is not None:
            current_type = action.name if isinstance(action, ToolCall) else (None if action is None else action.name)
            if current_type == self.last_action_type:
                # If the observation content is mostly the same (e.g., same search results page)
                if content_sig and self.last_query and content_sig[:50] == self.last_query[:50]:
                    is_similar = True
                elif not content_sig: # Empty or error content might also indicate a stall
                    is_similar = True

        if is_similar:
            self.consecutive_similar += 1
        else:
            self.consecutive_similar = 0

        # Update history
        self.last_action_type = action.name if isinstance(action, ToolCall) else None
        self.last_query = content_sig

        # Update private state for potential debugging or other components
        return StatePatch(
            set={
                "step_tracker_consecutive_similar": self.consecutive_similar,
                "step_tracker_last_sig": content_sig[:20]
            }
        )

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If we are in a deep loop, we might want to block a premature finish
        # However, the primary goal is to prevent max_actions, so we rely on before_model
        return FinishEffect(block=False)
