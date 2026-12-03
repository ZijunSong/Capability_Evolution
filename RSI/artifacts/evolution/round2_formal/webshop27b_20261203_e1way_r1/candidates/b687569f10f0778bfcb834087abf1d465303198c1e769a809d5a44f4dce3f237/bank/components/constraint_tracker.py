from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ConstraintTracker:
    def initialize(self, ctx: EpisodeContext) -> None:
        """Extract constraints from the task description and initialize state."""
        self.satisfied_constraints = set()
        self.total_constraints = []
        self.task_description = ""
        
        try:
            if ctx.task:
                self.task_description = ctx.task
                # Heuristic extraction of constraints based on common patterns in webshop tasks
                # Patterns: "price lower than X", "attribute Y", "size Z", "brand A"
                # We normalize to lower case for matching
                desc_lower = self.task_description.lower()
                
                # Extract price constraint
                import re
                price_match = re.search(r"price (lower than|under|<|\$?)([\d.]+)", desc_lower)
                if price_match:
                    price_val = float(price_match.group(2))
                    self.total_constraints.append(("price", price_val))
                
                # Extract product type/brand/attributes
                # Simple heuristic: look for noun phrases or specific keywords after "i need", "i want", "looking for"
                # For robustness, we just store the raw description for later matching if simple extraction fails
                # But we try to identify specific attributes like "sensitive skin", "fat free", "keto friendly"
                keywords = ["sensitive skin", "fat free", "keto friendly", "kosher certified", "low calorie", 
                            "optical zoom", "bronze finish", "glass shades", "white", "black", "size 9"]
                for kw in keywords:
                    if kw in desc_lower:
                        self.total_constraints.append(("attribute", kw))
                
                # If no specific constraints found, we rely on the full text for a safety net
                if not self.total_constraints:
                    self.total_constraints.append(("general", self.task_description))
        except Exception:
            # If parsing fails, we proceed with an empty tracker to avoid crashing
            pass

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        """Inject guidance if constraints remain unsatisfied."""
        state = api.get_state()
        satisfied = state.get("satisfied_constraints", set())
        remaining = [c for c in self.total_constraints if c not in satisfied]
        
        if not remaining:
            return ViewPatch(changed=False)
        
        # Build a concise instruction
        remaining_str = ", ".join([c[0] if c[0] == "price" else c[1] for c in remaining])
        instruction = f"CRITICAL: Still need to satisfy: {remaining_str}. Focus your next action on finding/verifying these specific details. Do not finish until all are met."
        
        return ViewPatch(
            append_instructions=instruction,
            changed=True
        )

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        """No veto logic here; we guide via context."""
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        """Update satisfied constraints based on observation content."""
        state = api.get_state()
        satisfied = set(state.get("satisfied_constraints", []))
        
        if event.observation is None:
            return StatePatch()
        
        obs_content = event.observation.content
        obs_lower = obs_content.lower()
        
        # Check against our extracted constraints
        new_satisfied = set()
        for con_type, con_val in self.total_constraints:
            if (con_type, con_val) in satisfied:
                continue
            
            matched = False
            if con_type == "price":
                # Check if the observation mentions a price <= con_val
                import re
                # Look for price patterns in the observation
                prices = re.findall(r"\$?([\d.]+)", obs_lower)
                for p_str in prices:
                    try:
                        p_val = float(p_str)
                        if p_val <= con_val:
                            matched = True
                            break
                    except ValueError:
                        continue
            elif con_type == "attribute":
                # Check if the attribute string appears in the observation
                if con_val in obs_lower:
                    matched = True
            elif con_type == "general":
                # Fallback: if the item seems to match the general description (heuristic)
                # We assume if the observation contains the main keywords, it's a match
                # This is weak but prevents total failure
                if any(kw in obs_lower for kw in self.task_description.split() if len(kw) > 3):
                    matched = True
            
            if matched:
                new_satisfied.add((con_type, con_val))
        
        if new_satisfied:
            updated_satisfied = satisfied.union(new_satisfied)
            return StatePatch(set={"satisfied_constraints": list(updated_satisfied)})
        
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        """Block finish if constraints are not fully satisfied."""
        state = api.get_state()
        satisfied = set(state.get("satisfied_constraints", []))
        total = set(self.total_constraints)
        
        if not total.issubset(satisfied):
            remaining = [str(c) for c in total - satisfied]
            return FinishEffect(
                block=True,
                block_reason=f"Constraints not met: {remaining}. Do not finish."
            )
        
        return FinishEffect(block=False)