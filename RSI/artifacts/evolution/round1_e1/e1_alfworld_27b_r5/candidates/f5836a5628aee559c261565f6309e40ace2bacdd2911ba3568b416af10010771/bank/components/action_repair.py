from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ActionRepair:
    """
    Validates and repairs proposed ToolCall arguments based on the current
    observation history to prevent invalid actions (e.g., picking up items
    not present in the current location).
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.repair_count = 0
        self.max_repairs_per_episode = 5

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # No pre-model guidance needed for this component
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        if not isinstance(action, ToolCall):
            return ProposalEffect(action=None)

        # We only care about 'command' tool calls in text-based environments
        if action.name != "command":
            return ProposalEffect(action=None)

        try:
            text = action.arguments.get("text", "")
            if not isinstance(text, str):
                return ProposalEffect(action=None)

            # Heuristic: Check if the action attempts to take an object from a location
            # where it might not exist. We look at the last observation to see what's there.
            # This is a lightweight check to avoid 'take X from Y' when X is not mentioned.
            if "take" in text.lower() or "pick up" in text.lower():
                # Extract potential object name (simplified heuristic)
                # e.g., "take box 1 from sofa 1" -> object "box 1"
                # This is a naive extraction but effective for ALFWorld patterns
                parts = text.split()
                if len(parts) >= 3 and parts[0].lower() in ["take", "pickup", "pick"]:
                    # Assume object is parts[1] + parts[2] if parts[2] is a number or part of name
                    # ALFWorld usually: "take box 1 from sofa 1"
                    obj_parts = [parts[1]]
                    if len(parts) > 2 and parts[2].isdigit():
                        obj_parts.append(parts[2])
                    obj_name = " ".join(obj_parts)

                    # Check last observation for object presence
                    last_obs = None
                    if view.history:
                        # Get the last event with an observation
                        for ev in reversed(view.history):
                            if hasattr(ev, 'observation') and ev.observation is not None:
                                if hasattr(ev.observation, 'content'):
                                    last_obs = ev.observation.content
                                    break

                    if last_obs and obj_name.lower() not in last_obs.lower():
                        # Object not found in current view. Suggest looking or going to a known location.
                        # However, we cannot easily rewrite the action to "go to somewhere else" without knowing where.
                        # Instead, we can veto this specific action to force the model to re-think.
                        # Or, we can append a note. ProposalEffect allows veto.
                        if self.repair_count < self.max_repairs_per_episode:
                            self.repair_count += 1
                            return ProposalEffect(
                                veto=True,
                                veto_reason=f"Object '{obj_name}' not found in current observation. Try 'look' or 'go to' a different location first."
                            )

        except Exception:
            # If parsing fails, don't block the action
            pass

        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        return FinishEffect(block=False)
