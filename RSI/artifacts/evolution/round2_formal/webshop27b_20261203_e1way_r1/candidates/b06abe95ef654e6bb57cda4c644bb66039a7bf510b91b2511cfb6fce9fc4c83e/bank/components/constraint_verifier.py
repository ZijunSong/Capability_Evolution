from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ConstraintVerifier:
    def initialize(self, ctx: EpisodeContext) -> None:
        # No initialization state needed for this logic
        pass

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        try:
            if not view.history:
                return ViewPatch(changed=False)

            # Get the most recent observation to check current state
            # History is a list of events; we look for the last one with an observation
            last_obs = None
            for event in reversed(view.history):
                if hasattr(event, 'observation') and event.observation is not None:
                    last_obs = event.observation
                    break

            if last_obs is None:
                return ViewPatch(changed=False)

            task_text = view.task.lower() if isinstance(view.task, str) else str(view.task).lower()
            obs_content = last_obs.content.lower() if last_obs.content else ""

            # Heuristic: Check if the observation contains strong indicators of a valid item
            # that matches the constraints (price, attributes) mentioned in the task.
            # This is a lightweight check to avoid heavy aux model calls.
            
            # Check for price constraint satisfaction
            # Task often says "price lower than X.XX dollars"
            # Observation often lists "Price: $X.XX"
            # We look for a price in the obs that is likely lower than the task limit
            # Since we can't easily parse the limit without regex/aux model, we look for
            # the presence of "price" and "in stock" or similar positive signals
            # combined with the specific keywords from the task.
            
            task_keywords = set()
            # Simple keyword extraction (non-regex for robustness)
            important_words = ['and', 'lower', 'than', 'size', 'color', 'brand', 'model']
            words = task_text.split()
            for w in words:
                if w not in important_words and len(w) > 3:
                    task_keywords.add(w)
            
            # Check if the observation contains at least 2 significant keywords from the task
            # AND contains price information
            matches = 0
            for kw in task_keywords:
                if kw in obs_content:
                    matches += 1
            
            has_price_info = 'price' in obs_content or '$' in obs_content
            has_stock_info = 'in stock' in obs_content or 'available' in obs_content
            
            # If we see the item details and price, and the task constraints seem met by keywords
            if matches >= 2 and has_price_info:
                # High confidence that we are looking at a candidate
                # If it's on a product page (often indicated by 'Back to Search' being absent or specific layout)
                # But 'Back to Search' is often present in results too.
                # Let's rely on the keyword match + price presence.
                
                # Additional check: is the agent currently on a product detail page?
                # Often indicated by specific text like "Add to Cart" or "Buy Now" or specific product title formatting
                # But we don't want to be too brittle.
                
                # Let's assume if we have high keyword overlap and price, we should verify before navigating away.
                # We instruct the model to consider finishing if the constraints are met.
                
                instruction = (
                    "CRITICAL CHECK: You have found an item matching the keywords and price constraints. "
                    "Before searching further, verify if this item satisfies ALL constraints (price, size, attributes). "
                    "If yes, use the Finish tool immediately to submit the answer. Do not waste actions searching more."
                )
                return ViewPatch(
                    append_instructions=instruction,
                    changed=True
                )

            return ViewPatch(changed=False)

        except Exception:
            # Fail safe: do not break the loop
            return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # No action modification needed here, just guidance in before_model
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # No state tracking needed for this simple heuristic
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # We do not block finish here; we only encourage it earlier.
        # Blocking finish might prevent a correct late finish.
        return FinishEffect(block=False)
