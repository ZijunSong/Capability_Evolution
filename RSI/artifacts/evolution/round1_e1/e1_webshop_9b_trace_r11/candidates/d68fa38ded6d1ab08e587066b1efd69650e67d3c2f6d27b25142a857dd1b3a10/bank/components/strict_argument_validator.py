from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class StrictArgumentValidator:
    """
    Validates tool call arguments against expected schemas before the model generates
    the action. Blocks proposals where the agent attempts to pass complex/structured
    arguments (e.g., dicts with 'price') into simple tools (e.g., 'search') that
    expect primitive values (e.g., string 'query').
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.veto_count = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        if self.veto_count > 0:
            return ViewPatch(
                append_instructions="Recent argument validation errors occurred. Ensure tool arguments match the tool's expected schema (e.g., search expects a string query, not a dict)."
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # If it's not a tool call, nothing to validate
        if not isinstance(action, ToolCall):
            return ProposalEffect(action=None)

        tool_name = action.name
        arguments = action.arguments

        # Safety check: arguments might be None or not a dict
        if arguments is None or not isinstance(arguments, dict):
            # If strict validation isn't possible, allow it but maybe log
            return ProposalEffect(action=None)

        # Known problematic pattern: passing a dict to 'search' where 'query' should be a string
        # or passing complex constraints where the tool only accepts a simple query string.
        # Specifically, if 'query' key exists but is a dict, or if there are unexpected keys.
        
        if tool_name == "search":
            query_value = arguments.get("query")
            # If query is a dict, it's likely an error (e.g., {"query": "...", "price": 50})
            if isinstance(query_value, dict):
                return ProposalEffect(
                    veto=True,
                    veto_reason="Search tool expected a string query, received a dict. Use only the query text.",
                    notes=f"Detected dict query: {str(query_value)[:50]}"
                )
            
            # Also check for unexpected keys that imply structured constraints
            # (heuristically, if 'price' or 'budget' is in the args for a search tool)
            if "price" in arguments or "budget" in arguments or "max_price" in arguments:
                if "query" in arguments:
                    # Warn/Block if structured constraints are mixed into search
                    return ProposalEffect(
                        veto=True,
                        veto_reason="Search tool called with structured constraints (price, etc.). Use a separate tool or format query as a sentence.",
                        notes=f"Detected constraints: {list(arguments.keys())}"
                    )

        # Check for other common tools that might receive dicts
        # e.g., 'add_to_cart' usually expects item_id (str/int), not a full product dict
        if tool_name == "add_to_cart":
            item_id = arguments.get("item_id")
            if isinstance(item_id, dict):
                 return ProposalEffect(
                    veto=True,
                    veto_reason="Add to cart expects an item_id (string/int), not a dict.",
                    notes=f"Detected dict item_id"
                )

        # No veto triggered
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()
        
        # Reset veto counter on success to allow retries
        if obs.ok:
            self.veto_count = 0
            return StatePatch(set={"veto_count": 0})
        
        # If it failed, increment counter to add warnings in next before_model
        self.veto_count += 1
        return StatePatch(set={"veto_count": self.veto_count})

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # No specific block logic needed here, just allow finish if we haven't been blocking
        return FinishEffect(block=False)
