from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event
import re


class ConstraintTracker:
    def initialize(self, ctx: EpisodeContext) -> None:
        # Extract constraints from the task description if present
        task_desc = getattr(ctx.task, "description", str(ctx.task)) if ctx.task else ""
        self.constraints = self._parse_constraints(task_desc)
        self.met_constraints = set()
        self.last_search_query = ""
        self.search_count = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        if not self.constraints:
            return ViewPatch(changed=False)

        # Check if we have made progress in the current step
        # We track search queries to detect loops or stagnation
        instructions = []
        
        # Identify unmet constraints
        unmet = [c for c in self.constraints if c not in self.met_constraints]
        
        if unmet:
            # Format a concise reminder of what is still needed
            constraint_str = ", ".join(unmet)
            instructions.append(f"REMINDER: You still need to satisfy these constraints: {constraint_str}.")
            
            # If we have searched multiple times with similar queries, suggest refinement
            if self.search_count > 1:
                instructions.append("You have searched multiple times. Try to refine your search query to specifically target the remaining constraints or check the current page results more carefully before searching again.")
        
        if instructions:
            return ViewPatch(
                append_instructions="\n".join(instructions),
                changed=True
            )
        
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Update internal state based on proposed action
        if isinstance(action, ToolCall):
            if action.name == "search":
                self.search_count += 1
                query = action.arguments.get("query", "")
                self.last_search_query = query
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None or not obs.ok:
            return StatePatch()
        
        content = obs.content
        
        # Heuristic: If we see a product page or a list, try to match constraints
        # We look for keywords in the observation that might satisfy our constraints
        # This is a simplified heuristic; a more robust one would parse the structured data if available
        
        # Check if the observation contains indicators of constraint satisfaction
        # e.g., price, specific attributes
        
        # If the observation is a product detail page (often indicated by 'Page' or specific product names)
        # We assume if the agent is looking at a product, it might be checking constraints.
        # We don't auto-mark as met unless we see explicit confirmation, but we can track if we are on a product page.
        
        # Simple heuristic: if the content mentions a price or specific attribute matching our constraints
        # Note: This is a basic check; real-world might need more sophisticated parsing.
        
        # For now, we just update the state to reflect we've seen the observation
        # The real "met" logic is hard without structured data, so we rely on the agent to self-report
        # via the finish action or explicit tool calls. 
        # However, we can track if we have seen a price that matches the limit.
        
        # Let's try to detect price mentions
        price_match = re.search(r'\$([0-9]+\.?[0-9]*)', content)
        if price_match:
            price = float(price_match.group(1))
            # Check against price constraints
            for c in self.constraints:
                if c.startswith("price"):
                    limit = float(c.split("<")[1])
                    if price < limit:
                        if c not in self.met_constraints:
                            self.met_constraints.add(c)
        
        return StatePatch(set={"met_constraints": list(self.met_constraints)})

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Block finish if there are still unmet constraints
        unmet = [c for c in self.constraints if c not in self.met_constraints]
        if unmet:
            return FinishEffect(
                block=True,
                block_reason=f"Unmet constraints: {', '.join(unmet)}. Please verify all constraints are satisfied before finishing."
            )
        return FinishEffect(block=False)

    def _parse_constraints(self, task_desc: str) -> list:
        """Extract simple constraints from task description."""
        constraints = []
        
        # Price constraint: "price lower than X" or "price < X"
        price_match = re.search(r'price (?:lower than|<)\s*([0-9]+\.?[0-9]*)', task_desc, re.IGNORECASE)
        if price_match:
            constraints.append(f"price<{price_match.group(1)}")
        
        # Categorical constraints: keywords like "fat free", "kosher", "sensitive skin", "keto friendly"
        # We look for common patterns in the task description
        # This is a simplified list; in a real system, we might use an LLM to extract these.
        keywords = [
            "fat free", "kosher", "low calorie", "sensitive skin", "keto friendly",
            "organic", "gluten free", "vegan", "cruelty free", "alcohol free",
            "white", "black", "red", "blue", "green", "size 9", "size 10",
            "optical zoom", "bronze finish", "glass shades", "peaches", "peas", "beans"
        ]
        
        # Basic keyword extraction: if the keyword is in the description, it's a constraint
        # We try to be smart about phrases
        text_lower = task_desc.lower()
        for key in keywords:
            if key.lower() in text_lower:
                # Avoid duplicates if a keyword is part of another
                # Simple check: if the key itself is present as a phrase
                constraints.append(key)
        
        # Remove duplicates
        return list(dict.fromkeys(constraints))
