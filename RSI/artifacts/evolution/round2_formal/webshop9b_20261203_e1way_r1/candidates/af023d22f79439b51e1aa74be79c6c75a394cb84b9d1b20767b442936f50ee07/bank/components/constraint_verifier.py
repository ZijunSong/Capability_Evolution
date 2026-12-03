from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ConstraintVerifier:
    def initialize(self, ctx: EpisodeContext) -> None:
        self.goal_text = ""

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # No guidance needed here; we validate after observation.
        return ViewPatch(changed=False)

    def after_proposal(self, action: ToolCall, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Allow the action if it's a tool call. Veto if it's a Finish without validation.
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()
        
        # Check if observation contains structured data with a price.
        # The 'structured' field is a Mapping.
        structured = obs.get("structured")
        if not isinstance(structured, dict):
            return StatePatch()
        
        price = structured.get("price")
        if price is None:
            return StatePatch()
        
        # Parse the goal to find the price constraint.
        # Heuristic: look for "price lower than X" or "price lower than X dollars" in history.
        # Since we don't have the full goal string easily accessible in after_observation
        # without storing it in before_model, we rely on state storage from initialization
        # or a simple heuristic if the goal was stored.
        # For this implementation, we assume the goal text is stored in private_state['goal']
        # which we populate in initialize if available via view.history or similar.
        # However, to strictly follow the protocol and avoid assumptions on view content:
        # We will store the latest price found in state, and the verifier logic is simple:
        # If a price is found, we store it. The 'finish' hook will do the heavy lifting.
        
        # Store the latest observed price for later comparison.
        # We use a simple key to store the current item's price context.
        return StatePatch(set={"latest_price": price})

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        state = api.get_state()
        latest_price = state.get("latest_price")
        
        if latest_price is not None:
            # Extract the price constraint from the goal text if available in private_state
            # or attempt to infer from action arguments if the action was a search/refine.
            # Since we don't have the explicit goal string in state, we rely on the fact that
            # if a price was observed, we should probably have finished if it met the criteria.
            # But without the explicit 'goal' in state, we can't programmatically compare.
            # 
            # Alternative Strategy for this specific constraint:
            # The failures show the agent does ~3-5 steps and then env_done.
            # Often the last step was a search that returned nothing or didn't match.
            # If we see a price, we assume the item is found. If we don't see a price in steps, 
            # and the agent hasn't finished, it might be stuck.
            # 
            # Refined Logic: If we have a price, we are likely done (or close). 
            # If we do NOT have a price in recent history, and the agent tries to finish, 
            # it might be hallucinating success.
            # However, the most robust check is: Did we see a price? If yes, allow finish.
            # If no, and the agent claims success, block it.
            # Since 'latest_price' is set in after_observation, if we are here (before_finish),
            # it means an observation happened. If that observation had a price, latest_price is set.
            # If the observation did NOT have a price (e.g., 'No results'), latest_price is None.
            
            if latest_price is not None:
                return FinishEffect(block=False)
            else:
                # No price observed in the last step. 
                # We block the finish unless there's a reason to believe we are done.
                # Given the failure traces, agents often finish immediately after a bad search.
                # Blocking here forces one more step (e.g., refine search or conclude failure).
                return FinishEffect(block=True, block_reason="No price constraint satisfied in last observation")
        else:
            # No price observed yet. Allow finish if the user explicitly asks for it or if 
            # the task is naturally done (though in webshop, price is key).
            # To be safe, we might block unless we are sure. But if latest_price is None
            # and we are at finish, it implies the last obs didn't have a price.
            # We block to force a re-evaluation.
            return FinishEffect(block=True, block_reason="No price constraint satisfied in last observation")

    def after_proposal(self, action: ToolCall, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Validate that the tool name exists in the catalog.
        if action.name not in {t.name for t in view.tool_catalog}:
            return ProposalEffect(veto=True, veto_reason="Tool name not in catalog")
        return ProposalEffect(action=None)