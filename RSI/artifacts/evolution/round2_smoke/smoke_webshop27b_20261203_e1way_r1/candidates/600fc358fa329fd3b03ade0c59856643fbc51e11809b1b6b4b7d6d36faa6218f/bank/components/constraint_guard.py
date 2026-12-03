from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ConstraintGuard:
    """
    A decision hook that extracts constraints from the task description and
    prevents premature Finish actions that do not satisfy them.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.constraints = []
        self.last_observation_content = ""
        self.max_extra_calls = int(ctx.config.get("max_extra_llm_calls", 5))
        self.extra_calls_used = 0
        self.task_prompt = ""

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # On the first turn, parse the task for constraints
        if not self.task_prompt and view.history:
            self.task_prompt = view.task
            self._extract_constraints(view.task)

        # If we have constraints and are low on actions, remind the model
        remaining = view.remaining_action_budget
        if remaining is not None and remaining <= 3 and self.constraints:
            constraint_summary = "; ".join(self.constraints)
            return ViewPatch(
                append_instructions=f"CRITICAL: You have only {remaining} actions left. Ensure your next action or finish strictly satisfies: {constraint_summary}",
                changed=True,
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # No immediate veto here unless we have strong static proof, which is rare.
        # We rely on before_finish for the heavy lifting.
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        if event.observation:
            self.last_observation_content = str(event.observation.content)
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        if not action.answer:
            # If no answer provided, we might block or let it pass depending on policy.
            # Here, we block if we have constraints and no answer is risky.
            if self.constraints:
                return FinishEffect(block=True, block_reason="Attempted finish with empty answer while constraints remain.")
            return FinishEffect(block=False)

        if not self.constraints:
            return FinishEffect(block=False)

        # We need to verify if the current context + answer satisfies constraints.
        # If we have budget, ask the auxiliary model to verify.
        if self.extra_calls_used < self.max_extra_calls:
            try:
                verification_prompt = f"""Task Constraints: {self.constraints}
Current Observation Context: {self.last_observation_content[:500]}
Proposed Answer: {action.answer}

Does the proposed answer satisfy ALL constraints? Answer ONLY 'YES' or 'NO'.
"""
                result = api.call_model(verification_prompt, max_new_tokens=10)
                self.extra_calls_used += 1
                if "NO" in result.upper():
                    return FinishEffect(
                        block=True,
                        block_reason="Verification failed: Answer does not satisfy all constraints."
                    )
            except Exception:
                # If verification fails, be conservative and block
                return FinishEffect(
                    block=True,
                    block_reason="Verification error: Could not confirm constraints met."
                )

        # If no budget or verification passed (or was skipped), allow finish.
        return FinishEffect(block=False)

    def _extract_constraints(self, task_text: str) -> None:
        """
        Simple heuristic extraction of constraints from task text.
        In a real system, this might use a more robust parser or LLM.
        """
        self.constraints = []
        lower_text = task_text.lower()

        # Price constraints
        if "price lower than" in lower_text or "price less than" in lower_text:
            # Very naive extraction: find the number after the phrase
            # This is a placeholder for a more robust extraction logic
            # For now, we just note the presence of a price constraint
            self.constraints.append("Price limit exists")

        # Attribute constraints (e.g., "sensitive skin", "black", "white")
        # We look for common patterns like "for [attr]" or "[attr] [product]"
        # This is a simplified version to avoid over-engineering in the base
        keywords = ["sensitive", "black", "white", "keto", "fat free", "kosher", "bronze", "glass"]
        found_attrs = [kw for kw in keywords if kw in lower_text]
        if found_attrs:
            self.constraints.append(f"Attributes: {', '.join(found_attrs)}")

        # Size constraints
        if "size" in lower_text:
            self.constraints.append("Size constraint exists")

        # If we found nothing specific, we still keep the list non-empty if the task seems complex
        # But for now, empty list means no specific blocking logic.
