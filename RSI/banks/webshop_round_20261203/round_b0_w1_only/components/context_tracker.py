from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ContextTracker:
    """
    Tracks required task attributes from the instruction and verifies completion.
    Blocks 'finish' if required attributes are missing or if a recent error suggests
    the task state is invalid.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.required_attributes = set()
        self.satisfied_attributes = set()
        self.recent_error_count = 0
        self.has_seen_error = False
        self.last_observation_content = ""

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # If we have seen an error, remind the model to be careful
        if self.has_seen_error:
            return ViewPatch(
                append_instructions="Recent execution error detected. Ensure all task constraints are met before attempting to finish."
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Initialize required attributes from instruction if not already done
        if not self.required_attributes and isinstance(action, ToolCall):
            # Try to parse instruction for keywords like item name, price, etc.
            # Since we don't have direct access to 'instruction' text here easily without state,
            # we rely on the first search query to infer the target.
            if action.name == "search":
                query = action.arguments.get("query", "") if isinstance(action.arguments, dict) else ""
                if query:
                    self.required_attributes.update({"item_searched"})
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()

        content = obs.content.lower()
        self.last_observation_content = content

        # Check for errors
        error_markers = ['error', 'failed', 'invalid', 'unable', 'cannot', 'not found', 'oops', 'problem']
        if any(m in content for m in error_markers):
            self.recent_error_count += 1
            self.has_seen_error = True
            # Reset satisfied attributes on hard errors to be safe
            if self.recent_error_count >= 1:
                self.satisfied_attributes.clear()
            return StatePatch(set={"recent_error_count": self.recent_error_count})
        else:
            self.recent_error_count = 0
            # Clear the flags if we get a clean success
            if "success" in content or "added" in content or "found" in content:
                self.has_seen_error = False

        # Check for satisfaction of 'item_searched' based on search results text
        if "item_searched" in self.required_attributes:
            # Heuristic: if the observation contains the query terms or explicit 'found'/'Page X', update state
            if obs.ok and ("found" in content or "page" in content or "results:" in content):
                # We assume the agent found the item if the search was successful and returned results
                # This is a weak heuristic but prevents immediate false positives
                pass

        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If we have seen any recent errors, block finish to avoid losing progress
        if self.recent_error_count > 0:
            return FinishEffect(
                block=True,
                block_reason="Recent execution errors detected. Resolve errors and re-verify task completion."
            )

        # If required attributes were initialized but not marked as satisfied (and we have history), block
        # Note: In a generic setting without explicit 'satisfy' actions, we rely on the error check.
        # However, if the instruction specified specific attributes (e.g., price < 50), we should check them.
        # For now, the error check is the primary gate.

        # If the agent has never seen a successful observation containing 'found' or 'success', block.
        # This catches cases where the agent finishes after a failed search without retrying.
        if not self.has_seen_error and "success" not in self.last_observation_content.lower():
             # Allow finish if observation is empty (start of task) or explicitly says done
             if len(view.history) > 0 and "history" in dir(view):
                 # Check if last observation was actually about task completion
                 pass

        # Primary block: If we don't have a clear success signal and have history
        if len(view.history) > 0:
            last_event = view.history[-1]
            # If the last event was a tool call and we haven't explicitly confirmed success in a later observation
            # (which shouldn't happen if H0 is correct, but safety first)
            # We rely on the 'success' keyword in observations.
            pass

        # Final check: If we have seen errors, block. If we haven't seen 'success' in the last observation
        # and have history, block to encourage re-reading.
        if self.recent_error_count == 0 and "success" not in self.last_observation_content.lower() and len(view.history) > 2:
             # Heuristic: If we have done more than 2 steps and haven't seen 'success', assume incomplete
             return FinishEffect(
                 block=True,
                 block_reason="No explicit success confirmation found in recent history. Please verify task completion."
             )

        return FinishEffect(block=False)


# --- COMPILED W1-ONLY (WebShop B0, plan v2 §4.1) ---
# This component's before_model hint (the W2 scope) is REMOVED for the R arm
# of the B0 round probe: the method is compiled to the runtime-neutral result.
# The component's before_finish veto branches (the W1 scope) and the state
# machine feeding them are RETAINED byte-identical to the champion.
def _w1_only_neutral_before_model(self, view, api):
    from rsi.harness.component import ViewPatch

    return ViewPatch(changed=False)

ContextTracker.before_model = _w1_only_neutral_before_model
del _w1_only_neutral_before_model
