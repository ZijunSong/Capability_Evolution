from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class CompletionGate:
    """
    Prevents premature 'finish' actions by verifying task completion signals
    in the observation history or via a lightweight auxiliary check.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        # Initialize counters for state tracking
        self.finish_attempts = 0
        self.max_finish_attempts = 3
        # Store success keywords commonly found in ALFWorld/TextWorld
        self.success_keywords = [
            "done",
            "success",
            "completed",
            "finished",
            "task done",
            "goal achieved",
            "you have",
            "picked up",
            "placed",
        ]
        # Budget for auxiliary verification calls
        self.aux_call_count = 0
        self.max_aux_calls = ctx.config.get("max_extra_llm_calls", 5)

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # If we have blocked a finish recently, guide the model to verify state
        if self.finish_attempts >= 1:
            return ViewPatch(
                append_instructions=(
                    "Caution: The task may not be complete. "
                    "Review the last observation carefully. "
                    "If the goal is not explicitly achieved, take an action to verify or complete it. "
                    "Do not use 'finish' until you are certain the task is done."
                ),
                changed=True,
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # No action modifications here; we handle Finish in before_finish
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Log failure attempts if applicable, but primarily track state
        # We don't need to store much here, just ensure we don't crash
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        try:
            self.finish_attempts += 1
            
            # 1. Quick heuristic check: Scan history for success keywords
            # This is cheap and often sufficient for text-based envs
            history_text = ""
            if view.history:
                # History is a list of events; we look at the last few observations
                # We only look at the last 5 events to save time
                recent_events = view.history[-5:]
                for ev in recent_events:
                    if hasattr(ev, 'observation') and ev.observation is not None:
                        if hasattr(ev.observation, 'content'):
                            history_text += ev.observation.content + " "
            
            history_lower = history_text.lower()
            found_success = any(kw in history_lower for kw in self.success_keywords)
            
            if found_success:
                # Looks good, allow finish
                self.finish_attempts = 0  # Reset on success
                return FinishEffect(block=False)

            # 2. If heuristic fails, try an auxiliary model call for deeper verification
            # Only if we haven't exhausted the budget
            if self.aux_call_count < self.max_aux_calls and self.finish_attempts < self.max_finish_attempts:
                try:
                    prompt = (
                        f"Task: {view.task}\n"
                        f"Last Observations: {history_text[-500:]}\n"
                        f"Question: Has the task been successfully completed based on the observations? "
                        f"Answer YES if the goal is met, NO otherwise."
                    )
                    # Call auxiliary model with minimal tokens
                    response = api.call_model(prompt, max_new_tokens=10)
                    self.aux_call_count += 1
                    
                    if "yes" in response.lower():
                        self.finish_attempts = 0
                        return FinishEffect(block=False)
                    else:
                        # Model says no, block
                        return FinishEffect(
                            block=True,
                            block_reason="Auxiliary verification indicates task is not complete."
                        )
                except Exception:
                    # If aux call fails, fall back to blocking to be safe
                    return FinishEffect(
                        block=True,
                        block_reason="Verification failed to execute; assuming task incomplete."
                    )
            
            # 3. If heuristic failed and we can't/don't call aux, block
            # This prevents the loop of "I'm done" -> "No" -> "I'm done"
            return FinishEffect(
                block=True,
                block_reason="Task completion not confirmed in observations. Please verify state before finishing."
            )

        except Exception:
            # Safety net: if anything crashes, block to prevent premature exit
            return FinishEffect(
                block=True,
                block_reason="Completion check error; blocking finish."
            )
