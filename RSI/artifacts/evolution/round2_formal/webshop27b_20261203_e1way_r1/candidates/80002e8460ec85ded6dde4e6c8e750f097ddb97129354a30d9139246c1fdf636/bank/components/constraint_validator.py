from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ConstraintValidator:
    def initialize(self, ctx: EpisodeContext) -> None:
        self.validation_calls = 0
        self.max_extra_calls = int(ctx.config.get("max_extra_llm_calls", 5))

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        return StatePatch()

    def before_finish(self, action, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        if not isinstance(action, Finish):
            return FinishEffect(block=False)

        if action.answer is None:
            return FinishEffect(block=False)

        if self.validation_calls >= self.max_extra_calls:
            return FinishEffect(block=False)

        task_description = view.task
        history = view.history

        if not history:
            return FinishEffect(block=False)

        last_event = history[-1] if history else None
        last_obs = last_event.observation if last_event else None

        context_text = ""
        if last_obs and last_obs.content:
            context_text = last_obs.content

        if not context_text:
            return FinishEffect(block=False)

        prompt = f"""You are a strict constraint checker. 
Task Goal: "{task_description}"
Current Product Context (Last Observation): {context_text}
Proposed Answer: "{action.answer}"

Analyze if the product in the context satisfies ALL constraints in the Task Goal.
Specifically check:
1. Price constraints (e.g., "lower than X dollars", "price < Y")
2. Attribute constraints (e.g., "sensitive skin", "fat free", "white", "size 9")
3. Quantity/Volume constraints (e.g., "16 fl oz")

If the product satisfies ALL constraints, output: "VALID"
If ANY constraint is violated or cannot be confirmed, output: "INVALID" followed by the specific reason.

Respond with ONLY "VALID" or "INVALID: <reason>". """

        try:
            self.validation_calls += 1
            response = api.call_model(prompt, max_new_tokens=100)
            response_clean = response.strip()

            if response_clean.startswith("INVALID"):
                reason = response_clean[8:].strip() if len(response_clean) > 7 else "Constraint mismatch"
                api.log("finish_blocked", reason=reason, constraints=task_description)
                return FinishEffect(
                    block=True,
                    block_reason=f"Constraint validation failed: {reason}"
                )
            
            return FinishEffect(block=False)

        except Exception as e:
            api.log("validation_error", error=str(e))
            return FinishEffect(block=False)
