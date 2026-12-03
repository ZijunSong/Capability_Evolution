from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event
import re


class ConstraintTracker:
    """
    Tracks task constraints and found candidates to prevent budget exhaustion
    without verifying a match. Forces a finish if a valid candidate is found.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.max_price = None
        self.required_attrs = []
        self.current_best = None  # (price, name, details)
        self.seen_candidates = 0
        self.has_valid_match = False

    def _parse_constraints(self, task_str: str):
        """Extract price limit and keyword constraints from the task string."""
        if not task_str:
            return

        # Extract price: "price lower than X", "under X dollars", "max price X"
        price_match = re.search(
            r"(price\s+(?:lower\s+than|under|below|maximum|max)?|budget).*?([\d]+\.?[\d]*)",
            task_str,
            re.IGNORECASE,
        )
        if price_match:
            self.max_price = float(price_match.group(2))

        # Extract keywords (simplified: look for 'and', 'with', or list of adjectives)
        # We'll just store the full task string for a rough check or specific keywords
        # For robustness, we rely on the task string itself for the 'match' check
        # but we can extract specific nouns if needed. For now, we track the task.
        self.task_description = task_str

    def _check_candidate_match(self, text: str) -> bool:
        """Check if the observation text contains a candidate matching constraints."""
        if not text:
            return False

        # 1. Check Price
        # Look for price patterns in the observation (e.g., "$15.99", "15.99")
        price_matches = re.findall(r"\$?([\d]+\.?[\d]*)", text)
        found_valid_price = False
        for p_str in price_matches:
            try:
                p = float(p_str)
                if self.max_price is not None and p <= self.max_price:
                    found_valid_price = True
                    break
            except ValueError:
                continue

        if self.max_price is not None and not found_valid_price:
            return False

        # 2. Check Attributes (Simplified: does the text contain the key search terms?)
        # We assume the agent's search query (or task description) has the keywords.
        # If the observation contains the task keywords, it's likely a match.
        # This is a heuristic to prevent 'finish' on unrelated items.
        if self.task_description:
            # Normalize
            task_words = set(w.lower() for w in self.task_description.split() if len(w) > 3)
            text_words = set(w.lower() for w in text.split() if len(w) > 3)
            # If the observation shares significant words with the task, it's a candidate
            overlap = task_words.intersection(text_words)
            if len(overlap) < 2:  # Heuristic threshold
                return False

        return True

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        if self.has_valid_match:
            # If we have a valid candidate, tell the model to finish NOW.
            # This prevents wasting actions on more searches.
            return ViewPatch(
                append_instructions="A valid candidate matching all constraints (price, attributes) has been found. DO NOT search further. Immediately call the finish tool with the answer.",
                changed=True,
            )
        elif self.seen_candidates > 0 and self.max_price is not None:
            # If we've seen items but none match the price, warn to be careful or stop.
            # However, we don't force finish here unless we are sure.
            return ViewPatch(changed=False)

        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # If the model proposes a finish but we haven't found a valid match, block it.
        # This prevents premature finish on non-matching items.
        if isinstance(action, Finish):
            if not self.has_valid_match and self.seen_candidates == 0:
                # No candidates seen at all? Maybe a fail, but let it pass or block?
                # If we block, we might hang. Let's allow if no candidates seen (maybe first step).
                pass
            elif not self.has_valid_match and self.seen_candidates > 0:
                # We've seen items, but none matched. Blocking a finish here might force a re-search.
                # But if the model is hallucinating a match, we block.
                return ProposalEffect(
                    veto=True,
                    veto_reason="No valid candidate matching constraints found yet. Do not finish."
                )
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None or not obs.ok:
            return StatePatch()

        content = obs.content
        self.seen_candidates += 1

        # Check if this observation contains a valid match
        if self._check_candidate_match(content):
            self.has_valid_match = True
            # Store the content for potential reference, though we just need the flag
            # We could extract the specific item name here if needed for the final answer,
            # but the model will likely re-read the content to format the answer.
            return StatePatch(
                set={
                    "constraint_tracker_match_found": True,
                    "constraint_tracker_last_match_content": content[:500] # Truncate for safety
                }
            )

        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Final safety gate. If we haven't found a match, block the finish.
        # This forces the agent to either re-evaluate or admit failure (if budget allows).
        if not self.has_valid_match and self.seen_candidates > 0:
            return FinishEffect(
                block=True,
                block_reason="No valid candidate matching constraints was identified in the history."
            )
        return FinishEffect(block=False)
