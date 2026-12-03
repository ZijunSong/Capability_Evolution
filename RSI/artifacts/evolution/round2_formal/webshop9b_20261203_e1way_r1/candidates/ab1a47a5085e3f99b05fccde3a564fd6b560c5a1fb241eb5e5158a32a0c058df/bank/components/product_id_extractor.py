from rsi.harness.component import EpisodeContext, PublicView, RuntimeAPI, ViewPatch, StatePatch
from rsi.contracts.events import Event


class ProductIDExtractor:
    def initialize(self, ctx: EpisodeContext) -> None:
        # Store state for tracking if we've already tried to fix a listing
        self.last_product_guidance_sent = False
        self.attempt_count = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        """
        Analyze the last observation to see if the agent is stuck on a product list.
        If so, append instructions to look for specific actions (click, add_to_cart) 
        or specific product identifiers.
        """
        # Check if we have history to look at
        if not view.history:
            return ViewPatch(changed=False)

        last_event = view.history[-1]
        obs = last_event.observation

        if obs is None:
            return ViewPatch(changed=False)

        content = obs.content.lower()
        
        # Heuristics to detect a product list page
        list_indicators = [
            'results found', 'total results', 'page 1 of',
            'price:', 'add to cart', 'buy now', 'product details',
            'view item', 'select', 'option'
        ]
        
        is_product_page = any(ind in content for ind in list_indicators)
        
        # If it's NOT a product page, do nothing
        if not is_product_page:
            return ViewPatch(changed=False)

        # If we are on a product page, guide the agent to take a decisive action.
        # We assume the agent might be stuck in a 'search' loop.
        # We instruct it to look for specific tool calls like 'click' or 'add_to_cart' 
        # or to refine the search to a specific product name.
        
        # Reset counter for this new cycle
        self.attempt_count += 1
        
        guidance = ""
        if self.attempt_count == 1:
            # First time seeing a list: tell it to click/select
            guidance = "This page shows product listings. Identify a specific product that matches the goal and perform an action to select it (e.g., 'click' or 'add_to_cart'). Do not perform another search."
            self.last_product_guidance_sent = True
        elif self.attempt_count > 5:
            # If we keep seeing lists, maybe the query is too broad
            guidance = "Still seeing product lists. The current query might be too broad. Refine the query to include specific product names, brands, or model numbers from the visible list."
            self.last_product_guidance_sent = True
        
        if guidance:
            return ViewPatch(append_instructions=guidance, changed=True)

        return ViewPatch(changed=False)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        """Track state related to product extraction attempts."""
        return StatePatch()

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> None:
        """No specific veto needed here, the before_model guidance should steer the action."""
        pass

    def before_finish(self, action, view: PublicView, api: RuntimeAPI) -> None:
        """No specific finish blocking needed."""
        pass

    def initialize(self, ctx: EpisodeContext) -> None:
        # Override initialize to ensure clean state if called multiple times
        self.last_product_guidance_sent = False
        self.attempt_count = 0


class ProductIDExtractor:
    def initialize(self, ctx: EpisodeContext) -> None:
        self.last_product_guidance_sent = False
        self.attempt_count = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        if not view.history:
            return ViewPatch(changed=False)

        last_event = view.history[-1]
        obs = last_event.observation

        if obs is None:
            return ViewPatch(changed=False)

        content = obs.content.lower()
        
        list_indicators = [
            'results found', 'total results', 'page 1 of',
            'price:', 'add to cart', 'buy now', 'product details',
            'view item', 'select', 'option'
        ]
        
        is_product_page = any(ind in content for ind in list_indicators)
        
        if not is_product_page:
            return ViewPatch(changed=False)

        self.attempt_count += 1
        
        guidance = ""
        if self.attempt_count == 1:
            guidance = "This page shows product listings. Identify a specific product that matches the goal and perform an action to select it (e.g., 'click' or 'add_to_cart'). Do not perform another search."
            self.last_product_guidance_sent = True
        elif self.attempt_count > 5:
            guidance = "Still seeing product lists. The current query might be too broad. Refine the query to include specific product names, brands, or model numbers from the visible list."
            self.last_product_guidance_sent = True
        
        if guidance:
            return ViewPatch(append_instructions=guidance, changed=True)

        return ViewPatch(changed=False)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        return StatePatch()

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> None:
        pass

    def before_finish(self, action, view: PublicView, api: RuntimeAPI) -> None:
        pass

    def initialize(self, ctx: EpisodeContext) -> None:
        self.last_product_guidance_sent = False
        self.attempt_count = 0