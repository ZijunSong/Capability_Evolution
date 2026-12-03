from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event
import re


class SearchQueryOptimizer:
    """
    Intercepts 'search' tool calls to optimize the query string.
    - Removes filler words ('search', 'buy', 'i want', 'looking for').
    - Ensures critical constraints (price, specific attributes) are included if missing.
    - Prevents overly verbose queries that might confuse the search engine.
    """

    def __init__(self):
        self.constraints = []
        self.task_text = ""
        self.filler_patterns = [
            r'^search\s+',
            r'^buy\s+',
            r'^i\s+want\s+',
            r'^i\s+need\s+',
            r'^looking\s+for\s+',
            r'^please\s+find\s+',
            r'^help\s+me\s+find\s+',
            r'^find\s+a\s+',
        ]
        self.filler_regex = re.compile('|'.join(self.filler_patterns), re.IGNORECASE)

    def initialize(self, ctx: EpisodeContext) -> None:
        self.constraints = []
        self.task_text = ""
        # We will extract constraints lazily from the first view or observation
        pass

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # No direct instruction injection needed here; we act on the proposal
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        if not isinstance(action, ToolCall):
            return ProposalEffect(action=None)

        # Only optimize 'search' tool calls
        if action.name != "search":
            return ProposalEffect(action=None)

        # Ensure we have the task text to check for missing constraints
        if not self.task_text:
            if view.history:
                first_event = view.history[0]
                if hasattr(first_event, 'observation') and first_event.observation:
                    obs = first_event.observation
                    if hasattr(obs, 'content') and obs.content:
                        self.task_text = obs.content
                        self._parse_constraints(self.task_text)

        original_query = action.arguments.get("query", "")
        if not original_query:
            return ProposalEffect(action=None)

        # Step 1: Clean filler words
        optimized_query = self.filler_regex.sub('', original_query).strip()
        # Clean up multiple spaces
        optimized_query = re.sub(r'\s+', ' ', optimized_query).strip()

        # Step 2: Enrich with missing constraints if the query is too simple
        # Heuristic: If the query is short (< 3 words) and we have constraints, add them
        word_count = len(optimized_query.split())
        if word_count < 3 and self.constraints:
            # Append constraints that are not already in the query
            query_lower = optimized_query.lower()
            added_parts = []
            for c in self.constraints:
                # Simple check: if the constraint keyword (e.g., 'price', 'organic') isn't in query
                # Note: This is a simple heuristic. A robust version would parse the constraint value.
                # For now, we append the whole constraint string if it's not obviously present.
                # To be safer, we only append if the constraint text is NOT a substring of the query
                if c.lower() not in query_lower:
                    # Try to extract just the key part if it's a full sentence
                    # e.g., "Price <= $50" -> "price under 50"
                    # For simplicity, append the constraint text but clean it up
                    clean_c = re.sub(r'<=|>|\$|dollars', '', c).strip()
                    added_parts.append(clean_c)
            
            if added_parts:
                optimized_query += " " + " ".join(added_parts)

        # Step 3: Veto if the query became empty
        if not optimized_query:
            return ProposalEffect(veto=True, veto_reason="Empty query after optimization")

        # Step 4: Return the modified action if changed
        if optimized_query != original_query:
            # Create a new ToolCall with the optimized query
            # We must preserve other arguments if any
            new_args = dict(action.arguments)
            new_args["query"] = optimized_query
            # We need to construct a new ToolCall. Since we can't import the class constructor directly without knowing the exact fields, 
            # we rely on the fact that ToolCall is a dataclass. 
            # However, the API expects us to return a ProposalEffect with an action.
            # The ProposalEffect(action=new_action) replaces the action.
            # We need to make sure we can reconstruct the ToolCall.
            # Assuming ToolCall has fields: name, arguments, type (or similar). 
            # The prompt says "action.name", "action.arguments". 
            # Let's assume we can reconstruct it by copying the object or creating a new one.
            # Since we don't have the constructor signature explicitly in the prompt for ToolCall, 
            # but we know it's a dataclass from rsi.contracts.action.
            # We will try to instantiate it. If ToolCall(name, arguments, type) is the signature.
            # Wait, the prompt says "from rsi.contracts.action import ToolCall, Finish". 
            # It doesn't show the fields. But usually it's (name, arguments, type).
            # Let's assume standard dataclass behavior. 
            # Actually, the safest way is to modify the arguments dict in place if the object is mutable? 
            # No, dataclasses are often immutable or we should return a new one.
            # Let's assume we can create a new ToolCall.
            try:
                new_action = ToolCall(
                    name=action.name,
                    arguments=new_args,
                    type=getattr(action, 'type', 'tool_call') # default if missing
                )
                return ProposalEffect(action=new_action)
            except TypeError:
                # Fallback if constructor signature is different, try to copy and modify
                # This is a risk, but the prompt implies we can return a new action.
                # If we can't construct it, we might have to veto or return None (no change).
                # Let's assume the standard signature works.
                pass 

        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Update task text if we haven't seen it yet
        if not self.task_text and event.observation:
            obs = event.observation
            if hasattr(obs, 'content') and obs.content:
                self.task_text = obs.content
                self._parse_constraints(self.task_text)
                return StatePatch(set={"optimizer_initialized": True})
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # No blocking logic here; the optimizer ensures search quality, not finish correctness directly.
        # The GoalConstraintTracker handles the finish blocking.
        return FinishEffect(block=False)

    def _parse_constraints(self, text: str):
        """Extract constraints similar to the tracker but stored locally for quick access."""
        constraints = []
        text_lower = text.lower()
        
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
                    constraints.append(f"price under {val}")
                    break
        
        # Attribute constraints
        # Look for "and [attribute]" or "with [attribute]"
        attr_patterns = [
            r"(?:and|with|must be|must have|choose|pick|select)\s+([^,]+?)(?:,|\.|\s*$)",
        ]
        for p in attr_patterns:
            matches = re.findall(p, text_lower)
            for m in matches:
                m = m.strip()
                if m and len(m) > 2 and not m.startswith("price") and not m.startswith("cost"):
                    # Clean up the attribute string
                    clean_m = re.sub(r'^the\s+', '', m)
                    constraints.append(clean_m)
        
        self.constraints = list(dict.fromkeys(constraints))
