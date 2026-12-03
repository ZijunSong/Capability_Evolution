from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ContextualFailureTracker:
    """
    Tracks failure patterns (consecutive errors, premature finishes, lack of progress)
    and intervenes to prevent task failure.
    
    Mechanisms:
    1. Blocks 'finish' if recent errors suggest the task is incomplete.
    2. Injects recovery instructions after repeated tool errors.
    3. Tracks 'stagnation' (many steps without success) to suggest plan changes.
    """

    def __init__(self):
        self.error_count = 0
        self.last_error_type = None
        self.step_count = 0
        self.stagnation_threshold = 5  # Steps without a clear 'ok' observation might indicate a loop
        self.consecutive_errors_threshold = 2
        self.max_errors_before_intervention = 3

    def initialize(self, ctx: EpisodeContext) -> None:
        # Reset state for new episode
        self.error_count = 0
        self.last_error_type = None
        self.step_count = 0
        # Store thresholds from config if available, otherwise use defaults
        self.stagnation_threshold = int(ctx.config.get("stagnation_threshold", 5))
        self.consecutive_errors_threshold = int(ctx.config.get("consecutive_errors_threshold", 2))
        self.max_errors_before_intervention = int(ctx.config.get("max_errors_before_intervention", 3))

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        """
        Inject instructions if we are in a failure state (e.g., repeated errors).
        """
        instructions = []
        
        if self.error_count >= self.consecutive_errors_threshold:
            instructions.append(
                "WARNING: Multiple recent action errors. Re-evaluate your current state and plan carefully. "
                "Do not repeat the same action. Verify the object names and locations before acting."
            )
        
        if self.error_count >= self.max_errors_before_intervention:
            instructions.append(
                "CRITICAL: Excessive errors detected. Stop and think. "
                "Review the entire history to identify what went wrong. "
                "If you are stuck, try a different approach or re-read the task goal."
            )
        
        if instructions:
            return ViewPatch(
                append_instructions=" ".join(instructions),
                changed=True
            )
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        """
        Validate proposed actions. 
        (Currently minimal validation to avoid blocking valid but complex actions, 
         but could expand to check for known bad patterns).
        """
        # Check for unknown tools (basic sanity)
        if isinstance(action, ToolCall):
            known_tools = {t.name for t in view.tool_catalog}
            if action.name not in known_tools:
                return ProposalEffect(veto=True, veto_reason=f"Unknown tool: {action.name}")
        
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        """
        Update internal state based on the outcome of the last action.
        """
        self.step_count += 1
        
        obs = event.observation
        
        # If there is an observation, check for errors
        if obs is not None:
            if not obs.ok:
                self.error_count += 1
                self.last_error_type = obs.error_kind
                
                # Track the error in private state for other components or debugging
                current_errors = api.get_state().get("failure_tracker_errors", 0)
                return StatePatch(
                    set={"failure_tracker_errors": current_errors + 1},
                    notes=f"Error {self.error_count}: {obs.error_kind}"
                )
            else:
                # Success resets the error counter
                if self.error_count > 0:
                    self.error_count = 0
                    self.last_error_type = None
                return StatePatch(set={"failure_tracker_errors": 0})
        else:
            # No observation (e.g., internal step) - don't reset, just continue
            pass
            
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        """
        Block premature finishes if there are unresolved errors or if the task seems incomplete.
        """
        state = api.get_state()
        recent_errors = state.get("failure_tracker_errors", 0)
        
        # If we have seen errors recently (or are in a high error count state), block finish
        if self.error_count > 0:
            return FinishEffect(
                block=True,
                block_reason=f"Recent errors detected ({self.error_count}). Task likely incomplete. Do not finish yet."
            )
        
        # If we have been running for a long time without success, check for stagnation
        # (This is a heuristic; 'env_done' is usually the env's way of saying 'done', 
        # but if we are here, it's a user-initiated finish)
        if self.step_count > 20 and recent_errors > 0:
             return FinishEffect(
                block=True,
                block_reason="High step count with recent errors. Re-evaluate progress before finishing."
            )
        
        return FinishEffect(block=False)
