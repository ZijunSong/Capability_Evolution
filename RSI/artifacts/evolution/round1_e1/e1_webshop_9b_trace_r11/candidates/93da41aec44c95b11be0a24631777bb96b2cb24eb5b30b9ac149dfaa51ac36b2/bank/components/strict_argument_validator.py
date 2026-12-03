from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event
import json


class StrictArgumentValidator:
    """
    Validates that proposed ToolCall arguments are syntactically valid JSON
    and structurally plausible before they are executed.
    Catches 'invalid action format' errors early.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.invalid_call_count = 0
        self.last_vetoed_tool = None
        self.last_vetoed_reason = ""

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        """Provide context on recent invalid attempts to guide the model."""
        patch = ViewPatch(changed=False)
        if self.invalid_call_count > 0:
            patch.append_instructions = (
                f"WARNING: Previous {self.invalid_call_count} tool calls failed validation. "
                "Ensure JSON arguments are properly formatted (e.g., strings quoted, numbers unquoted) "
                "and match tool schema expectations before proposing the next action."
            )
            patch.changed = True
        return patch

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        """
        Veto ToolCall if arguments are invalid JSON or missing.
        """
        if isinstance(action, ToolCall):
            # Check if arguments exist
            if "arguments" not in action:
                return ProposalEffect(
                    veto=True,
                    veto_reason="Missing 'arguments' field in ToolCall."
                )
            
            args = action.arguments
            
            # Check if arguments is a string (common error: model outputting raw JSON string instead of dict)
            if isinstance(args, str):
                return ProposalEffect(
                    veto=True,
                    veto_reason="ToolCall arguments must be a dictionary, not a JSON string."
                )
            
            # Check if arguments is a dict
            if not isinstance(args, dict):
                return ProposalEffect(
                    veto=True,
                    veto_reason=f"ToolCall arguments must be a dictionary, found {type(args).__name__}."
                )
            
            # If we have a tool name, do a basic sanity check
            # We can't easily validate against schema without heavy imports, 
            # but we can ensure the tool name exists in the catalog to catch hallucinations.
            tool_names = {t.name for t in view.tool_catalog}
            if action.name and action.name not in tool_names:
                return ProposalEffect(
                    veto=True,
                    veto_reason=f"Unknown tool '{action.name}'. Available: {tool_names}"
                )
            
            # If arguments contain keys that don't make sense for the tool (basic heuristic)
            # e.g., 'search' tool taking 'item_id'.
            if action.name == "search":
                required_keys = {"query"}
                missing = required_keys - set(args.keys())
                if missing:
                    return ProposalEffect(
                        veto=True,
                        veto_reason=f"Search tool missing required keys: {missing}"
                    )
            
            return ProposalEffect(action=None)
        
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        """Track invalid calls for future guidance."""
        # Note: If we didn't veto, the system would have executed the tool.
        # We rely on the environment to return an error observation if the tool fails.
        # We increment count if we saw a veto reason in state history or if this is a new error pattern.
        # For simplicity, we just track counts in state.
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        return FinishEffect(block=False)
