from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class LoopPrevention:
    """
    Detects and prevents repetitive loops in tool usage.
    Tracks the last N tool calls and observations. If a proposed action
    repeats a recent pattern without new information, it vetoes the action
    or instructs the model to change strategy.
    """

    def __init__(self):
        self.recent_calls = []  # List of (tool_name, args_hash)
        self.recent_obs_hashes = []  # List of observation content hashes
        self.max_history = 5
        self.loop_count = 0

    def initialize(self, ctx: EpisodeContext) -> None:
        self.recent_calls = []
        self.recent_obs_hashes = []
        self.loop_count = 0

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        if self.loop_count > 0:
            msg = f"WARNING: Potential loop detected ({self.loop_count}x). You must change your strategy. "
            if len(self.recent_calls) > 0:
                last_call = self.recent_calls[-1]
                msg += f"You recently used '{last_call[0]}' with similar arguments. Try a different search query, different filter, or browse a different product."
            return ViewPatch(append_instructions=msg, changed=True)
        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        if not isinstance(action, ToolCall):
            return ProposalEffect(action=None)

        # Normalize arguments for comparison
        args_str = str(sorted(action.arguments.items())) if action.arguments else ""
        call_sig = (action.name, args_str)

        # Check for exact repetition of recent calls
        if call_sig in self.recent_calls:
            self.loop_count += 1
            # Veto the action to force a different path
            return ProposalEffect(
                veto=True,
                veto_reason=f"Repetitive tool call detected: {action.name} with args '{args_str}'. Please try a different action."
            )

        # Check for repeated observation state (if we have history)
        # This is a simpler check: if the history is long and the last few observations are identical
        # We can't easily hash the whole observation here without event data, so we rely on call repetition primarily.
        
        # Update history
        self.recent_calls.append(call_sig)
        if len(self.recent_calls) > self.max_history:
            self.recent_calls.pop(0)

        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Reset loop count if we get a new, different observation
        if event.observation:
            obs_content = event.observation.content or ""
            # Simple check: if observation content is similar to the last one, we might be stuck
            # But since we are tracking calls, we reset loop count only if the call was NOT a loop
            # Actually, if we successfully made a call and got a result, we might have broken a loop.
            # However, if the observation is identical to the previous one, we are likely in a loop.
            # Let's track observation hashes to detect 'stuck' states even if the tool call was slightly different.
            
            # We need to access previous state to compare. Let's store the last obs hash in state.
            state = api.get_state()
            last_obs_hash = state.get("_loop_last_obs_hash")
            
            # Simple hash of content
            current_hash = hash(obs_content)
            
            if last_obs_hash is not None and current_hash == last_obs_hash:
                # Observation didn't change despite a new action -> likely stuck
                self.loop_count += 1
                api.log("Loop prevention: Observation unchanged", obs_len=len(obs_content))
            else:
                # New observation, reset loop counter
                self.loop_count = 0
                # Update state with new hash
                patch = StatePatch(set={"_loop_last_obs_hash": current_hash})
                return patch

        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If we are in a deep loop, maybe we should block finish? 
        # But usually finish is the exit. If the agent is looping, it won't reach finish.
        # If it reaches finish while in a loop, it's likely giving up or hallucinating success.
        if self.loop_count >= 2:
            return FinishEffect(
                block=True,
                block_reason="Agent appears stuck in a loop. Finishing now likely yields incorrect results."
            )
        return FinishEffect(block=False)
