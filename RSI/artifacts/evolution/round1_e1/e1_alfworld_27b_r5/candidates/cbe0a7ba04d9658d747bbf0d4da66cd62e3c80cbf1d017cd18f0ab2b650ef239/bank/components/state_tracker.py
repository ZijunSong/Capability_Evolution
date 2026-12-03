from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event
import re


class StateTracker:
    """
    Maintains a structured representation of the environment state (location, inventory, 
    open containers) to enable precise verification of task completion.
    
    Addresses: 
    - Premature 'finish' when state doesn't match goal.
    - 'env_done' due to loops or inability to verify state changes.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        # Structured state representation
        self.current_location = "unknown"
        self.inventory = set()
        self.open_containers = set()
        self.task_goal = ctx.task if hasattr(ctx, 'task') else ""
        
    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Provide the agent with a summary of its known state to improve planning
        # This helps break loops by reminding the agent of its current context
        state_summary = (
            f"[STATE CHECK] You are at: {self.current_location}. "
            f"Holding: {list(self.inventory) if self.inventory else 'nothing'}. "
            f"Open containers: {list(self.open_containers) if self.open_containers else 'none'}."
        )
        return ViewPatch(
            append_instructions=state_summary,
            changed=True
        )

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # No vetoes here; we rely on the environment to correct invalid actions.
        # We just track state after observations.
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()
        
        content = obs.content if hasattr(obs, 'content') else ""
        if not content:
            return StatePatch()
        
        # Heuristic parsing of ALFWorld/TextWorld style observations
        # 1. Update Location
        # Pattern: "You arrive at <location>" or "You are in the middle of a room."
        loc_match = re.search(r"You arrive at (\w+ \d+|\w+)", content)
        if loc_match:
            self.current_location = loc_match.group(1)
        elif "You are in the middle of a room" in content:
            self.current_location = "middle of a room"
        
        # 2. Update Inventory
        # Pattern: "You pick up <item>" or "You take <item> from <loc>"
        pick_match = re.search(r"You (pick up|take) (\w+ \d+) from? ?(\w+ \d+)?", content)
        if pick_match:
            item = pick_match.group(2)
            self.inventory.add(item)
        
        # Pattern: "You put <item> in/on <loc>" or "You place <item>"
        drop_match = re.search(r"You (put|place) (\w+ \d+) (in|on) (\w+ \d+)", content)
        if drop_match:
            item = drop_match.group(2)
            if item in self.inventory:
                self.inventory.remove(item)
                # The destination might be the new location or a container
                dest = drop_match.group(4)
                # If we just dropped it, it's at 'dest'. If 'dest' is a container, it's inside.
                # We don't need to track exact object locations unless we need to pick them again.
        
        # 3. Update Open Containers
        # Pattern: "You open <container>"
        open_match = re.search(r"You open (\w+ \d+)", content)
        if open_match:
            self.open_containers.add(open_match.group(1))
            
        # Pattern: "You close <container>"
        close_match = re.search(r"You close (\w+ \d+)", content)
        if close_match:
            container = close_match.group(1)
            if container in self.open_containers:
                self.open_containers.remove(container)

        # Return the updated state for other components or future reference
        return StatePatch(
            set={
                "location": self.current_location,
                "inventory": list(self.inventory),
                "open_containers": list(self.open_containers)
            }
        )

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Verify the goal is met based on the structured state
        # This is a more robust check than keyword matching.
        
        goal_text = self.task_goal.lower()
        
        # Heuristic 1: Check if the goal mentions an object and a location
        # e.g., "take the mug to the coffee machine"
        # We need to ensure the object is NOT in inventory (placed) and we are at the target location?
        # Actually, in ALFWorld, "put X in Y" usually results in "You put X in Y" and then the task is done.
        # The agent might finish immediately after the observation "You put X in Y".
        # However, if the agent finishes without having picked up or placed the item, we block.
        
        # Simple check: Did we hold the required object and then release it?
        # Or did we reach the target location with the object?
        # Since we don't have a perfect parser for every goal type, we use a conservative approach:
        # If the goal implies a "pick and place" (contains "take...to" or "put...in"), 
        # we need to have a history of picking and dropping.
        # But we only have the *current* state. 
        # Let's rely on the observation history for the final confirmation if state is ambiguous.
        
        # Check for "Nothing happens" in the last few observations which often indicates a failed attempt
        # that wasn't resolved.
        history_text = ""
        if view.history:
            recent = view.history[-3:]
            for ev in recent:
                if hasattr(ev, 'observation') and ev.observation:
                    hist_obs = ev.observation.content if hasattr(ev.observation, 'content') else ""
                    history_text += hist_obs + " "
        
        if "nothing happens" in history_text.lower() and "task success" not in history_text.lower():
            # The agent likely got stuck in a loop doing the same thing
            return FinishEffect(
                block=True,
                block_reason="Recent actions resulted in 'Nothing happens'. Task likely incomplete."
            )
        
        # If we have a specific inventory item that is part of the goal, and it's still in inventory,
        # and the goal implies moving it, we should block.
        # Example: Goal "take mug to sink". If 'mug' is in inventory, we haven't placed it yet.
        # This is a strong signal of premature finish.
        
        # Extract potential target objects from goal (simple heuristic: words after 'the' or 'a')
        # This is rough but catches common patterns.
        # Better: Check if the goal contains a verb like "pick", "take", "put".
        # If "put" or "place" is in goal, inventory should be empty (or not contain the target object).
        
        if "put" in goal_text or "place" in goal_text or "take" in goal_text:
            # Look for object names in the goal
            # This is tricky without NER. Let's assume if inventory is not empty, 
            # and we are finishing, it might be a mistake IF the goal implies moving something.
            # However, some tasks end with "look at X" where you pick it up.
            # Let's stick to the most reliable check: Did the last observation confirm success?
            # The CompletionGate already does keyword check. We add the "Nothing happens" check.
            # Let's add a check: If the goal mentions an object, and we are holding it, 
            # and we are NOT at the target location (if mentioned), block.
            
            # If we are holding something, and the goal says "put X in Y", we probably haven't done it.
            # We can't easily parse X and Y, but if inventory is not empty, it's a risk.
            # Wait, "look at obj in light" requires holding the object? No, usually just looking.
            # "pick and place" requires holding then dropping.
            
            # Let's rely on the structured state to ensure we aren't finishing while holding the target.
            # If inventory is not empty, and the goal involves movement, it's suspicious.
            if self.inventory:
                # Heuristic: If we are holding something, we probably haven't placed it yet.
                # Exception: If the goal is just to pick it up (e.g. "pick up the mug").
                # But ALFWorld goals are usually "put X in Y" or "take X to Y".
                # Let's block if inventory is not empty AND goal has "put" or "to".
                if "put" in goal_text or "to" in goal_text:
                     return FinishEffect(
                        block=True,
                        block_reason=f"Inventory not empty ({list(self.inventory)}). Goal '{self.task_goal}' likely requires placing an item."
                    )

        return FinishEffect(block=False)