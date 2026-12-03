from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import ToolCall, Finish
from typing import Optional


class ActionValidator:
    """
    Validates that tool calls respect the original task's constraints,
    specifically price limits. If a search or selection action ignores
    the price constraint, it injects a correction instruction.
    """
    
    def __init__(self):
        self.last_task_price = None
        self.last_query = None

    def initialize(self, ctx: EpisodeContext) -> None:
        # Initialize state if needed, though private_state is managed by harness
        self.last_task_price = None
        self.last_query = None

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        """
        Check if the next action is a search/selection and ensure it includes
        the price constraint from the task history.
        """
        # Look for the task definition in history to extract price constraint
        # History is a list of strings. We look for the task line.
        history_str = "\n".join(view.history)
        
        # Simple heuristic: find the task line (starts with 'Task: ') and extract price
        # Format: "Task: <description> ... price lower than <num> dollars"
        import re
        task_match = re.search(r'Task: .*?price lower than (\d+\.?\d*)\s*dollars', history_str, re.IGNORECASE)
        
        if task_match:
            try:
                required_price = float(task_match.group(1))
                self.last_task_price = required_price
            except ValueError:
                pass
        
        # Look for the query line (often after 'Instruction: ' or 'stepN')
        # We need to know if the current action's query matches a previous query
        # or if we need to inject the constraint into a new query.
        # Since we only have 'view' here, we check the current action in 'after_proposal' 
        # but here we can add general guidance if we suspect a repeat without constraint.
        # However, without seeing the action yet, we can only set up context.
        # Let's assume the model will use the query from the last successful action or the task.
        # If no query seen yet, we can't validate.
        
        # Actually, the standard flow is: before_model -> model acts -> after_proposal.
        # In after_proposal, we have the action. We can validate there.
        # But we can also guide the view in before_model if we know a constraint is missing.
        # Let's rely on after_proposal for strict validation and here just ensure
        # we are tracking state.
        
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        """
        Validate the proposed ToolCall against the task's price constraint.
        If the action is a search or selection that lacks the price constraint
        (or the result implies ignoring it), veto and suggest correction.
        """
        if not isinstance(action, ToolCall):
            return ProposalEffect(action=None)
        
        action_name = action.name
        action_args = action.arguments
        
        # Get the query from arguments if present (common for Search)
        query = action_args.get("query") if isinstance(action_args, dict) else None
        
        if self.last_task_price is not None:
            price_str = f"price lower than {self.last_task_price} dollars"
            
            # Check if query already contains the price constraint
            query_lower = query.lower()
            price_lower = price_str.lower()
            
            if query_lower not in price_lower and price_lower not in query_lower:
                # The action does not explicitly mention the price constraint.
                # We need to guide the agent to re-evaluate or include it.
                # If this is a search, we should suggest adding the price.
                # If this is a selection (e.g., 'select'), we check if the item matches.
                # Since we can't easily know if the item matches without execution,
                # we focus on Search actions where we can modify the query.
                
                if action_name == "search":
                    # Veto and suggest adding price to query
                    return ProposalEffect(
                        action=None,
                        veto=True,
                        veto_reason="Missing price constraint in search query",
                        notes=f"Query should include: {price_str}"
                    )
                elif action_name == "select" or action_name == "add_to_cart":
                    # We cannot validate the item's price without searching first.
                    # But we can warn if the query used previously didn't have it.
                    # For now, we allow it, assuming the search result was filtered.
                    # A more robust system would check the 'structured' data of the previous observation.
                    pass
                else:
                    # Generic warning for other actions
                    return ProposalEffect(
                        action=None,
                        veto=True,
                        veto_reason="Action may violate task constraints",
                        notes=f"Ensure {price_str} is considered"
                    )
            else:
                # Constraint is present, good.
                self.last_query = query
                return ProposalEffect(action=None)
        
        return ProposalEffect(action=None)

    def after_observation(self, event, api: RuntimeAPI) -> StatePatch:
        """
        Update state if the observation contains structured data about the item's price.
        This helps future decisions verify if a constraint was met.
        """
        obs = event.observation
        if obs is None:
            return StatePatch()
        
        # Check structured data for price
        structured = obs.structured
        if structured and isinstance(structured, dict):
            # Look for common price fields
            price = None
            if "price" in structured:
                try:
                    price = float(structured["price"])
                except (TypeError, ValueError):
                    pass
            if "prices" in structured:
                 try:
                    # Often a list or single value
                    p = structured["prices"]
                    if isinstance(p, list) and len(p) > 0:
                        price = float(p[0])
                    elif isinstance(p, dict) and "min" in p:
                        price = float(p["min"])
                    else:
                        price = float(p)
                except (TypeError, ValueError, IndexError, KeyError):
                    pass
            
            if price is not None:
                # Store the last seen price for debugging or future checks
                api.set_state({"last_observed_price": price})
        
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        """
        Block finishing if the last known price constraint was violated or not met.
        We check if the last observed price (if any) was above the required price.
        """
        state = api.get_state()
        last_price = state.get("last_observed_price")
        
        if last_price is not None and self.last_task_price is not None:
            if last_price > self.last_task_price:
                return FinishEffect(
                    block=True,
                    block_reason=f"Last observed price ({last_price}) exceeds limit ({self.last_task_price})"
                )
        
        return FinishEffect(block=False)
