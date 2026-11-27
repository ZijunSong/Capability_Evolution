"""§5.4-1 pre-decision guidance adapter (ALFWorld 27B champion conversion).

Source champion: runs/e1_alfworld_27b_r5/evolve/champion.json, candidate
83ae9fdf670c70bd7cfbcc8a908d6a67309574d5735cc645f7a1d7b8e5d94bf8
(bank 7e1ee5ec..., single component ``CompletionGate``, gen0 macro 0.833).

The 27B champion raises runtime performance through ``before_finish`` VETOES —
a success-keyword heuristic plus an auxiliary verification call, intercepting
the finish AFTER it was proposed — plus a reactive caution note that only
appears AFTER the first veto.  Post-hoc interception never touches the model's
next-token distribution, so direct-likelihood distillation (OPD as advantage)
would read a teacher that scores exactly like the base policy (the 9B audit
r6 measured exactly that: delta_abs_mean 0.0013 < empty-bank control 0.0017).

This component converts the DERIVABLE gate rules into text guidance emitted in
``before_model`` — BEFORE any candidate action exists, shared by all candidate
tokens (guide §5.4-1) — while keeping the champion's own ``before_finish``
gate verbatim so runtime behavior stays close to the champion.  Only rules
computable from the PUBLIC view/history are converted; nothing that requires
seeing the proposed action first.

Rules (all traceable to the 27B champion's own code, NOT the 9B champion):
- rule 1 (CompletionGate.before_finish heuristic): no success keyword in the
  recent 5 observations ⇒ finishing now would be premature.
- rule 2 (CompletionGate.before_model): after a vetoed finish attempt, the
  champion injects a caution note; the converted bank injects the same note
  pre-decision for the next decision (the veto happens after before_model, so
  the attempts state is causally sound).

guidance_adapter_version: predecision_guidance_v1_27b (recorded in the bank
manifest extra so eval/training provenance distinguishes it from both the
original 27B champion bank and the 9B conversion).
"""
from rsi.harness.component import (
    EpisodeContext, FinishEffect, ProposalEffect, PublicView, RuntimeAPI,
    StatePatch, ViewPatch,
)
from rsi.contracts.action import Finish, ToolCall
from rsi.contracts.events import Event

GUIDANCE_HEADER = (
    "Current harness guidance (computed before you act):\n"
)

# Verbatim from the 27B champion CompletionGate.initialize (the champion's own
# success vocabulary — kept exactly, including its known loose terms, so the
# converted bank's pre-decision rule matches the gate it was derived from).
SUCCESS_KEYWORDS = (
    "done",
    "success",
    "completed",
    "finished",
    "task done",
    "goal achieved",
    "you have",
    "picked up",
    "placed",
)

CAUTION_NOTE = (
    "Caution: The task may not be complete. "
    "Review the last observation carefully. "
    "If the goal is not explicitly achieved, take an action to verify or complete it. "
    "Do not use 'finish' until you are certain the task is done."
)


def _recent_observations_lower(view: PublicView, n: int = 5) -> str:
    # Champion heuristic window: last 5 events' observation contents, lowercased.
    parts = []
    for ev in list(view.history)[-n:]:
        obs = getattr(ev, "observation", None)
        if obs is not None and getattr(obs, "content", None):
            parts.append(obs.content.lower())
    return " ".join(parts)


class PreDecisionGuidance:
    def initialize(self, ctx: EpisodeContext) -> None:
        # mirrors CompletionGate state
        self.finish_attempts = 0
        self.max_finish_attempts = 3
        self.aux_call_count = 0
        self.max_aux_calls = ctx.config.get("max_extra_llm_calls", 5)

    def before_model(self, view: PublicView, api: RuntimeAPI) -> ViewPatch:
        lines = []
        history_text = _recent_observations_lower(view)

        # rule 1 — champion heuristic, negated: no success keyword in the
        # recent window ⇒ a finish now would be premature (this is exactly
        # the condition under which the champion's gate blocks/vetoes).
        found_success = any(kw in history_text for kw in SUCCESS_KEYWORDS)
        if not found_success:
            lines.append(
                "- No task-completion confirmation appears in the recent "
                "history. Finishing now would be premature: verify the goal "
                "by actually interacting with the environment (take/put/use "
                "objects) before considering finish."
            )
        # rule 2 — the champion's reactive caution, now injected pre-decision
        # once a finish attempt has been vetoed in this episode.
        if self.finish_attempts >= 1:
            lines.append(f"- {CAUTION_NOTE}")

        if not lines:
            return ViewPatch(changed=False)
        return ViewPatch(
            append_instructions=GUIDANCE_HEADER + "\n".join(lines),
            changed=True,
        )

    def after_proposal(self, action, view: PublicView, api: RuntimeAPI) -> ProposalEffect:
        # The 27B champion's after_proposal is a no-op — kept as-is (the
        # conversion adds no legality veto that the champion did not have).
        return ProposalEffect(action=None)

    def after_observation(self, event: Event, api: RuntimeAPI) -> StatePatch:
        return StatePatch()

    def before_finish(self, action: Finish, view: PublicView, api: RuntimeAPI) -> FinishEffect:
        # Verbatim champion runtime gate (CompletionGate.before_finish): the
        # veto is what made the champion work at runtime; the TRAINING signal
        # now comes from the pre-decision text above, which is generated
        # before any candidate action exists (§5.4-1).
        try:
            self.finish_attempts += 1

            history_text = ""
            if view.history:
                recent_events = view.history[-5:]
                for ev in recent_events:
                    if hasattr(ev, "observation") and ev.observation is not None:
                        if hasattr(ev.observation, "content"):
                            history_text += ev.observation.content + " "

            history_lower = history_text.lower()
            found_success = any(kw in history_lower for kw in SUCCESS_KEYWORDS)

            if found_success:
                self.finish_attempts = 0  # Reset on success
                return FinishEffect(block=False)

            if (
                self.aux_call_count < self.max_aux_calls
                and self.finish_attempts < self.max_finish_attempts
            ):
                try:
                    prompt = (
                        f"Task: {view.task}\n"
                        f"Last Observations: {history_text[-500:]}\n"
                        f"Question: Has the task been successfully completed based on the observations? "
                        f"Answer YES if the goal is met, NO otherwise."
                    )
                    response = api.call_model(prompt, max_new_tokens=10)
                    self.aux_call_count += 1

                    if "yes" in response.lower():
                        self.finish_attempts = 0
                        return FinishEffect(block=False)
                    return FinishEffect(
                        block=True,
                        block_reason="Auxiliary verification indicates task is not complete.",
                    )
                except Exception:
                    return FinishEffect(
                        block=True,
                        block_reason="Verification failed to execute; assuming task incomplete.",
                    )

            return FinishEffect(
                block=True,
                block_reason="Task completion not confirmed in observations. Please verify state before finishing.",
            )
        except Exception:
            return FinishEffect(
                block=True,
                block_reason="Completion check error; blocking finish.",
            )
