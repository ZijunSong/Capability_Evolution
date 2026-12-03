from rsi.harness.component import (
    EpisodeContext, FinishEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class TaskCompletionGuard:
    """
    Blocks premature finish actions by checking for task completion signals
    in the history before allowing the episode to terminate.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.block_level = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        """
        If we are in a blocked state, append instructions to guide the model
        to perform the required recovery action (e.g., search, filter) instead
        of finishing.
        """
        if self.block_level > 0:
            return ViewPatch(
                append_instructions="TASK NOT COMPLETE: Do not finish. Continue searching or verifying details. You must find a product matching the query and price constraint before finishing."
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> None:
        # No specific veto logic needed here; let the model propose, we catch finish in before_finish
        pass

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        """
        Track the last few observations to detect if we reached a success state.
        We store a flag if we see 'env_done' in the observation or a clear success message.
        """
        obs = event.observation
        if obs is not None:
            # Check for explicit success markers in content or structured data
            content_lower = obs.content.lower()
            # Heuristics for success: explicit confirmation, env_done, or specific success keywords
            success_markers = ["env_done", "confirmation", "success", "found", "in stock"]
            
            # Check structured data if available (e.g., {"status": "success"})
            is_success = False
            if obs.structured:
                # Simple check for common keys indicating success
                if "status" in obs.structured and obs.structured["status"] == "success":
                    is_success = True
                if "found" in obs.structured and obs.structured["found"]:
                    is_success = True
            
            if is_success or any(marker in content_lower for marker in success_markers):
                api.set_state({"last_seen_success": True})
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        """
        CRITICAL HOOK: Inspect the action and history to decide if finishing is safe.
        If the action is a Finish but we haven't seen clear success signals, block it.
        """
        if not isinstance(action, Finish):
            return FinishEffect(block=False)

        # Get state to see if we previously saw success
        state = api.get_state()
        last_seen_success = state.get("last_seen_success", False)

        # Heuristics for blocking premature finish
        # 1. If we haven't seen a success marker recently, block.
        # 2. Check history for 'env_done' event or similar.
        
        block = False
        block_reason = "Premature finish detected without clear success confirmation."
        
        # If we have a success marker, allow (unless there's a specific error in the task goal)
        if last_seen_success:
            # Double check: look at the very last action arguments if available
            # (action is Finish, so no arguments, but view.history might have clues)
            # For now, trust the state flag.
            block = False
        else:
            # Check history for 'env_done' event kind (if recorded in history)
            history = view.history
            if len(history) > 0:
                last_event = history[-1]
                # Assuming history items have an 'event_kind' or similar attribute if available
                # Since we can't invent types, we rely on obs content passed in previous steps or state
                # If no state flag, assume not done unless we see explicit text in recent history
                # (This is a simplification; robust systems track specific event IDs)
                block = True
                block_reason = "Task completion not verified in history or state."
            else:
                block = True
                block_reason = "No history or state to verify task completion."

        if block:
            # Append instructions to recover from the dead end
            return FinishEffect(
                block=True,
                block_reason=block_reason,
                action=Finish(arguments={"note": "retry_task"}) # Dummy action to trigger recovery path in model
            )
        
        return FinishEffect(block=False)
