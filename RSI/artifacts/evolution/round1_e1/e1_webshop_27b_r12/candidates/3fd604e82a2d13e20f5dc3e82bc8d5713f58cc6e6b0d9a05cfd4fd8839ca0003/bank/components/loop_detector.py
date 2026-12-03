from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event
import hashlib


class LoopDetector:
    """
    Detects repetitive tool calls and observation patterns to break loops.
    Prevents 'max_actions' failures caused by the agent getting stuck in a cycle.
    """

    def __init__(self):
        self.history_window = 5
        self.tool_call_history = []  # List of (tool_name, arg_hash, obs_hash)
        self.observation_hashes = []
        self.loop_count = 0
        self.last_veto_reason = None

    def initialize(self, ctx: EpisodeContext) -> None:
        self.history_window = 5
        self.tool_call_history = []
        self.observation_hashes = []
        self.loop_count = 0
        self.last_veto_reason = None

    def _hash_args(self, args: dict) -> str:
        """Create a stable hash of tool arguments."""
        try:
            import json
            # Sort keys to ensure consistent hashing for same args in different order
            return hashlib.md5(json.dumps(args, sort_keys=True).encode()).hexdigest()[:8]
        except Exception:
            return "unknown"

    def _hash_observation(self, obs) -> str:
        """Create a stable hash of the observation content."""
        if obs is None:
            return "none"
        try:
            content = getattr(obs, 'content', str(obs))
            # Truncate for efficiency if very long
            if len(content) > 1000:
                content = content[:500] + "..." + content[-500:]
            return hashlib.md5(content.encode()).hexdigest()[:8]
        except Exception:
            return "error"

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Check for loops in the recent history
        loop_detected = False
        reason = ""

        # Check for repetitive tool calls with same args leading to similar obs
        if len(self.tool_call_history) >= 2:
            # Look for recent repetition
            recent = self.tool_call_history[-self.history_window:]
            # If the last 2 calls are identical (tool + args + result)
            if len(recent) >= 2:
                last = recent[-1]
                prev = recent[-2]
                if last[0] == prev[0] and last[1] == prev[1] and last[2] == prev[2]:
                    loop_detected = True
                    reason = "Repetitive action/result cycle detected."

        # Check for observation repetition (stuck on same page)
        if len(self.observation_hashes) >= 2:
            if self.observation_hashes[-1] == self.observation_hashes[-2]:
                loop_detected = True
                reason = "No progress detected (same observation twice)."

        if loop_detected:
            self.loop_count += 1
            instruction = f"WARNING: LOOP DETECTED ({self.loop_count} times). You are repeating actions or stuck on the same page. {reason}. " \
                          f"Change your strategy: try a different search query, refine filters differently, or navigate back and try another path."
            return ViewPatch(
                append_instructions=instruction,
                changed=True
            )

        return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # Veto if it's a ToolCall that is identical to the immediately preceding call
        if not isinstance(action, ToolCall):
            return ProposalEffect(action=None)

        if len(self.tool_call_history) >= 1:
            last_tool, last_args_hash, _ = self.tool_call_history[-1]
            current_args_hash = self._hash_args(action.arguments)

            if action.name == last_tool and current_args_hash == last_args_hash:
                # Strong veto on exact repetition
                return ProposalEffect(
                    veto=True,
                    veto_reason="Exact repetition of previous tool call. Change strategy."
                )

        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Update history with the action and observation from this event
        action = event.action
        obs = event.observation

        obs_hash = self._hash_observation(obs)
        self.observation_hashes.append(obs_hash)
        # Keep window size manageable
        if len(self.observation_hashes) > self.history_window + 2:
            self.observation_hashes = self.observation_hashes[-(self.history_window + 2):]

        if isinstance(action, ToolCall):
            args_hash = self._hash_args(action.arguments)
            self.tool_call_history.append((action.name, args_hash, obs_hash))
            # Keep window size manageable
            if len(self.tool_call_history) > self.history_window + 2:
                self.tool_call_history = self.tool_call_history[-(self.history_window + 2):]

        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # If we are in a loop and the agent tries to finish, it's likely a hallucinated success.
        # However, blocking finish might be too aggressive if the task is actually done.
        # We'll just log it or give a warning if the loop count is high.
        if self.loop_count > 0:
            # Don't block, but maybe log? The ViewPatch instruction should have helped.
            pass
        return FinishEffect(block=False)
