from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event
import re


class ConstraintVerificationGuard:
    """
    Monitors the agent's progress towards satisfying constraints extracted by GoalConstraintTracker.
    Blocks 'finish' actions if the agent has not explicitly verified the current candidate
    against the constraints (e.g., checked price, attributes on a product page).
    
    Mechanism:
    1. Listens for state updates from GoalConstraintTracker (or re-extracts if missing).
    2. Detects if the agent is on a product detail page (heuristic: history contains 'Buy' or 'Add to Cart' options, or specific page markers).
    3. In before_finish, checks if the agent has confirmed the constraints are met.
       If not, and constraints exist, it blocks the finish and suggests a verification step.
    """

    def __init__(self):
        self.constraints = []
        self.is_on_product_page = False
        self.has_verified_constraints = False
        self.task_instruction = ""

    def initialize(self, ctx: EpisodeContext) -> None:
        self.constraints = []
        self.is_on_product_page = False
        self.has_verified_constraints = False
        self.task_instruction = ""
        # Try to pull constraints from existing state if GoalConstraintTracker ran first
        state = ctx.private_state
        if isinstance(state, dict) and "constraints" in state:
            self.constraints = state["constraints"]
            self.task_instruction = state.get("task_instruction", "")

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Ensure constraints are loaded if not already
        if not self.constraints and not self.task_instruction:
            if view.history:
                # Re-extract if missing (fallback)
                self._try_extract_constraints(view.history[0])

        # If we are on a product page and haven't verified, guide the agent
        if self.is_on_product_page and not self.has_verified_constraints and self.constraints:
            return ViewPatch(
                append_instructions="CRITICAL: You are on a product page. Before finishing, you MUST verify that the product meets ALL constraints: " + ", ".join(self.constraints) + ". Check the price and attributes explicitly.",
                changed=True
            )
        
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # No immediate veto here; we want to let the agent explore, but we might track navigation.
        # If the agent tries to finish without being on a product page, that's a logic error we catch in before_finish.
        if isinstance(action, ToolCall):
            # Heuristic: If the agent calls 'search' or 'navigate', we might be moving away from a product page
            if action.name in {"search", "navigate", "back"}:
                # Reset product page status if moving away
                if action.name == "back":
                    self.is_on_product_page = False
                elif action.name in {"search", "navigate"}:
                    # Assume we are leaving a product page or searching for a new one
                    # We will re-assess in after_observation
                    pass
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Update state based on observation
        if event.observation:
            obs_content = event.observation.content if hasattr(event.observation, 'content') else ""
            
            # Heuristic to detect product detail page
            # Common markers in WebShop: "Buy Now", "Add to Cart", "Price: $", "Item Condition"
            if any(marker in obs_content for marker in ["Buy Now", "Add to Cart", "Price: $", "Item Condition"]):
                self.is_on_product_page = True
            elif "Back to Search" in obs_content or "Page 1" in obs_content:
                self.is_on_product_page = False

            # Try to extract constraints if not done
            if not self.constraints:
                self._try_extract_constraints(event)

            # Check if the agent has explicitly verified constraints in the current thought/action?
            # This is hard to parse perfectly, so we rely on the agent's explicit "I have verified..." statement
            # or we assume verification if they stay on the page and don't finish immediately.
            # For now, we don't auto-set has_verified_constraints to True unless we see a specific pattern.
            # We rely on the block in before_finish to force the check.

        # Share state with other components
        api.set_state({
            "constraints": self.constraints,
            "is_on_product_page": self.is_on_product_page,
            "has_verified_constraints": self.has_verified_constraints,
            "task_instruction": self.task_instruction
        })
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If no constraints, allow finish
        if not self.constraints:
            return FinishEffect(block=False)

        # If not on a product page, finishing is likely premature (didn't find item)
        if not self.is_on_product_page:
            return FinishEffect(
                block=True, 
                block_reason="Finish attempted without being on a product detail page. You have not selected a candidate to verify against constraints."
            )

        # If on product page but haven't verified, block
        # We assume the agent needs to explicitly confirm the constraints are met.
        # Since we can't easily parse the agent's internal thought in 'action' (it's just the Finish call),
        # we block unless the agent has previously indicated verification (tracked in state).
        # If the agent hasn't verified, we force them to check.
        if not self.has_verified_constraints:
            return FinishEffect(
                block=True,
                block_reason="Constraints exist but have not been explicitly verified on the current product page. Please confirm the product meets: " + ", ".join(self.constraints)
            )

        return FinishEffect(block=False)

    def _try_extract_constraints(self, event_or_view):
        """Helper to extract constraints from the first event or view if not already done."""
        content = ""
        if hasattr(event_or_view, 'observation') and event_or_view.observation:
            obs = event_or_view.observation
            if hasattr(obs, 'content'):
                content = obs.content
        elif hasattr(event_or_view, 'content'):
            content = event_or_view.content
        
        if not content:
            return

        self.task_instruction = content
        if "Task:" in content:
            parts = content.split("Task:", 1)
            if len(parts) > 1:
                self.task_instruction = parts[1].strip()

        constraints = []
        text_lower = self.task_instruction.lower()
        
        # Price constraints
        if "price" in text_lower or "cost" in text_lower or "dollars" in text_lower:
            patterns = [
                r"price.*?(?:lower|under|less|max|below).*?(\d+\.?\d*)",
                r"(?:lower|under|less|max|below).*?price.*?(\d+\.?\d*)",
                r"(?:\$|dollars).*?(\d+\.?\d*)"
            ]
            for p in patterns:
                match = re.search(p, text_lower)
                if match:
                    val = match.group(1)
                    constraints.append(f"Price <= ${val}")
                    break
        
        # Attribute constraints (simplified)
        attr_patterns = [
            r"(?:and|with|must be|must have)\s+([^,]+?)(?:,|\.|\s*$)",
            r"(?:choose|pick|select)\s+([^,]+?)(?:,|\.|\s*$)"
        ]
        for p in attr_patterns:
            matches = re.findall(p, text_lower)
            for m in matches:
                m = m.strip()
                if m and len(m) > 2 and not m.startswith("price") and not m.startswith("and"):
                    constraints.append(f"Attribute: {m}")
        
        self.constraints = list(dict.fromkeys(constraints))

