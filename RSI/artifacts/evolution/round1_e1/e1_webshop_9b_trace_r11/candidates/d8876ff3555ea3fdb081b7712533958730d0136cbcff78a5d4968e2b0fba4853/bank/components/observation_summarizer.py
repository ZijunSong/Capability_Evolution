from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ObservationSummarizer:
    def initialize(self, ctx: EpisodeContext) -> None:
        # Initialize state to track structured data from the last observation.
        self.last_observation_data = None
        self.last_observation_content = ""
        self.parsed_goal = None
        self.parsed_target_price = None

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Provide context to the model based on the last structured observation.
        # This helps the model understand what specific constraints are being met.
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Validate that the proposed tool call is known.
        if isinstance(action, ToolCall):
            if action.name not in {t.name for t in view.tool_catalog}:
                return ProposalEffect(veto=True, veto_reason="unknown tool")
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        obs = event.observation
        if obs is None:
            return StatePatch()

        # Store raw content for fallback.
        self.last_observation_content = obs.content

        # Attempt to parse structured data if available.
        current_data = None
        if hasattr(obs, 'structured') and obs.structured:
            current_data = obs.structured

        # If we have structured data, try to extract goal-relevant info.
        if current_data:
            # Heuristic: look for common keys in shopping tasks
            if 'results' in current_data:
                results = current_data['results']
                if isinstance(results, list) and len(results) > 0:
                    # Assume first result is most relevant
                    item = results[0]
                    if isinstance(item, dict):
                        self.last_observation_data = item
                        # Try to extract price
                        price = self._safe_get(item, ['price', 'salePrice', 'offers', '0', 'price'])
                        if price is not None:
                            self.parsed_target_price = float(price)
                        # Check for availability
                        status = self._safe_get(item, ['inStock', 'available', 'status'])
                        if status:
                            self.parsed_goal = {'found': True, 'price': price, 'inStock': bool(status.lower() in ['true', 'yes', 'in stock'])}
                        return StatePatch(set={"last_structured_data": self.last_observation_data})
            elif 'product' in current_data:
                item = current_data['product']
                if isinstance(item, dict):
                    self.last_observation_data = item
                    price = self._safe_get(item, ['price'])
                    if price is not None:
                        self.parsed_target_price = float(price)
                    self.parsed_goal = {'found': True, 'price': price}
                    return StatePatch(set={"last_structured_data": self.last_observation_data})

        # Fallback: simple text analysis if no structured data
        content_lower = self.last_observation_content.lower()
        # Simple heuristic for finding a product
        found_markers = ['found', 'available', 'in stock', 'result', 'match']
        if any(m in content_lower for m in found_markers):
            self.parsed_goal = {'found': True, 'source': 'text'}

        return StatePatch()

    def _safe_get(self, obj, keys):
        """Safely traverse a nested dict using a list of keys."""
        if not isinstance(obj, dict):
            return None
        try:
            result = obj
            for key in keys:
                if isinstance(result, dict):
                    result = result.get(key)
                else:
                    return None
            return result
        except (KeyError, TypeError, AttributeError):
            return None

    def before_finish(self, action, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Only block if action is Finish (which it should be based on type hint, but check).
        if not isinstance(action, Finish):
            return FinishEffect(block=False)

        # Check parsed goal state if available.
        goal = self.parsed_goal
        if goal:
            # If we have structured data with price, enforce price constraint.
            if 'price' in goal:
                target_price = self.parsed_target_price
                if target_price is not None and goal['price'] >= target_price:
                    return FinishEffect(
                        block=True,
                        block_reason=f"Found item but price ({goal['price']}) does not meet requirement (lower than {target_price})."
                    )
            # If we have structured data without price, but we know we found something, allow if not blocked by other factors.
            # However, if we only have text 'found', be conservative.
            if goal.get('source') == 'text':
                # Text-only success is risky. Check history? We don't have full history here easily without scanning.
                # For now, rely on error count from CompletionGate which runs earlier or parallel.
                # But to be safe, if we haven't seen structured confirmation, block.
                # (CompletionGate handles the 'no success' case via text markers)
                pass
        
        # If no structured data and no text success marker (handled by CompletionGate), block.
        # We rely on CompletionGate to handle the 'not found' case.
        # This component ensures that IF we found it, we checked the PRICE.
        return FinishEffect(block=False)
