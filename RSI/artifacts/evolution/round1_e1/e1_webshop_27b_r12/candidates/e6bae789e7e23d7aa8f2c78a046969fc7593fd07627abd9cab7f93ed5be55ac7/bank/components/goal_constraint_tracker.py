from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class GoalConstraintTracker:
    """
    Extracts hard constraints from the initial task description (e.g., price limits,
    specific attributes) and injects them into the context before every model call.
    Blocks premature finish actions if constraints are not explicitly verified or met.
    """

    def __init__(self):
        self.constraints = []
        self.verified_constraints = []
        self.task_instruction = ""

    def initialize(self, ctx: EpisodeContext) -> None:
        self.constraints = []
        self.verified_constraints = []
        self.task_instruction = ""
        # We will extract constraints in the first after_observation or from the view
        # Since we don't have the task text directly in initialize, we wait for the first view
        # or rely on the first PublicView.history[0] which usually contains the task.
        pass

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Extract task instruction if not already done
        if not self.task_instruction:
            # The first event in history usually contains the task description
            if view.history:
                first_event = view.history[0]
                # History events are Event objects. Check if it has an action or observation.
                # Usually the task is in the initial observation or the prompt.
                # In WebShop, the task is often in the 'instruction' part of the first observation.
                if hasattr(first_event, 'observation') and first_event.observation:
                    obs = first_event.observation
                    if hasattr(obs, 'content') and obs.content:
                        # Heuristic: The task is usually at the start of the content or a specific field
                        # If content starts with "Task:", extract it.
                        self.task_instruction = obs.content
                        if "Task:" in obs.content:
                            parts = obs.content.split("Task:", 1)
                            if len(parts) > 1:
                                self.task_instruction = parts[1].strip()
                        # Also try to parse constraints now
                        self._parse_constraints(self.task_instruction)

        # Build a reminder instruction
        reminder = ""
        if self.constraints:
            reminder = "CONSTRAINT REMINDER: " + ", ".join(self.constraints) + ". Ensure these are met before finishing."
        elif self.task_instruction:
            # Fallback: just remind of the task if parsing failed
            reminder = f"TASK REMINDER: {self.task_instruction[:200]}..."

        if reminder:
            return ViewPatch(
                append_instructions=reminder,
                changed=True
            )

        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # We allow all proposals here to avoid blocking valid exploration.
        # The blocking logic is better suited for before_finish.
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Update task instruction if available in observation
        if not self.task_instruction and event.observation:
            obs = event.observation
            if hasattr(obs, 'content') and obs.content:
                self.task_instruction = obs.content
                if "Task:" in obs.content:
                    parts = obs.content.split("Task:", 1)
                    if len(parts) > 1:
                        self.task_instruction = parts[1].strip()
                self._parse_constraints(self.task_instruction)
                return StatePatch(set={"constraints_extracted": True})
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If we have constraints and the agent hasn't verified them or met them, block.
        # This is a heuristic: if there are constraints, we require the agent to have
        # explicitly stated it met them or we check the history for success indicators.
        # Since we can't easily parse the full state of 'met', we rely on the agent's
        # answer to be consistent with the constraints.
        
        if not self.constraints:
            # No constraints tracked, allow finish
            return FinishEffect(block=False)
        
        # Heuristic: If the task is complex (has constraints) and the answer is empty or generic, block.
        # Or if the history is very short (premature finish).
        if len(view.history) < 3:
            return FinishEffect(block=True, block_reason="Premature finish detected. Constraints not yet verified.")
        
        # If the agent provides an answer, we assume it's their best shot, but we can log a warning.
        # To be more aggressive: if the answer doesn't look like it addresses the constraints (e.g., price), block?
        # That might be too brittle. Let's stick to the "premature finish" logic for now.
        
        return FinishEffect(block=False)

    def _parse_constraints(self, text: str):
        """Simple heuristic parser for common WebShop constraints."""
        constraints = []
        text_lower = text.lower()
        
        # Price constraints
        if "price" in text_lower or "cost" in text_lower:
            import re
            # Look for "price lower than X" or "under X" or "max X"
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
        
        # Attribute constraints (e.g., "black", "organic", "size 9")
        # Look for "and [attribute]" or "with [attribute]"
        import re
        # Common patterns for attributes
        attr_patterns = [
            r"(?:and|with|must be|must have)\s+([^,]+?)(?:,|\.|\s*$)",
            r"(?:choose|pick|select)\s+([^,]+?)(?:,|\.|\s*$)"
        ]
        for p in attr_patterns:
            matches = re.findall(p, text_lower)
            for m in matches:
                m = m.strip()
                if m and len(m) > 2 and not m.startswith("price"):
                    constraints.append(f"Attribute: {m}")
        
        # Remove duplicates
        self.constraints = list(dict.fromkeys(constraints))
        self.verified_constraints = []
