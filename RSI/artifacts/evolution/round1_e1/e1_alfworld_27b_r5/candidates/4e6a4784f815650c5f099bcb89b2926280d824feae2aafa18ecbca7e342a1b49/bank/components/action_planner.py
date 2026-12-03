from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event


class ActionPlanner:
    """
    Generates high-level planning guidance before each model call.
    Analyzes the task and recent history to suggest the next logical step,
    aiming to reduce looping and improve trajectory adherence.
    """

    def initialize(self, ctx: EpisodeContext) -> None:
        self.plan_call_count = 0
        self.max_plan_calls = ctx.config.get("max_extra_llm_calls", 5)
        self.last_planned_step = ""
        self.history_buffer_size = 5

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        # Only plan if we haven't used our budget and we are not at the very start
        # (start usually has good context from the system prompt)
        if self.plan_call_count >= self.max_plan_calls:
            return ViewPatch(changed=False)

        # Check if we have enough history to make a meaningful plan
        if not view.history or len(view.history) < 2:
            return ViewPatch(changed=False)

        # Construct context for the planner
        recent_obs = []
        recent_actions = []
        # Look back at the last few events
        events_to_consider = view.history[-self.history_buffer_size:]
        
        for ev in events_to_consider:
            if hasattr(ev, 'action') and ev.action is not None:
                if isinstance(ev.action, ToolCall):
                    recent_actions.append(f"Action: {ev.action.name}({ev.action.arguments})")
            if hasattr(ev, 'observation') and ev.observation is not None:
                obs_content = getattr(ev.observation, 'content', '')
                if obs_content:
                    # Truncate long observations
                    if len(obs_content) > 200:
                        obs_content = obs_content[:200] + "..."
                    recent_obs.append(obs_content)

        # Build prompt for auxiliary model
        task_desc = view.task if isinstance(view.task, str) else str(view.task)
        
        prompt = (
            f"Task: {task_desc}\n"
            f"Recent Actions:\n" + "\n".join(recent_actions) + "\n"
            f"Recent Observations:\n" + "\n".join(recent_obs) + "\n"
            f"Question: What is the immediate next step required to progress towards the goal? "
            f"Be specific. If the last action failed, suggest the corrective action. "
            f"If the task seems done, say 'FINISH'. "
            f"Output ONLY the suggested action or 'FINISH'."
        )

        try:
            # Call auxiliary model with strict token limit
            response = api.call_model(prompt, max_new_tokens=30)
            self.plan_call_count += 1
            
            # Clean up response
            suggestion = response.strip().lower()
            
            if suggestion == "finish":
                # If planner thinks we are done, we will let the CompletionGate handle the actual finish
                # But we can warn the model
                instruction = "Planning suggests the task may be complete. Verify observations before finishing."
            else:
                instruction = f"Planning suggests the next step is: {response.strip()}"

            self.last_planned_step = response.strip()
            
            return ViewPatch(
                append_instructions=instruction,
                changed=True
            )

        except Exception:
            # If planning fails, do not block, just skip this step
            api.log("ActionPlanner: Planning call failed, skipping.", error=str(Exception))
            return ViewPatch(changed=False)

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # We don't veto here, but we could log if the action deviates significantly from the plan
        # For now, return empty effect
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        # Track if we are in a loop? Maybe in future versions.
        # For now, just ensure state patch is valid
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # We don't block finish here; CompletionGate handles that.
        # We just return no-op.
        return FinishEffect(block=False)
