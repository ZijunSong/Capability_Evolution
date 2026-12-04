"""H0: the fixed minimal agent loop.

Per step: render user goal / tool schemas / legal history -> model proposes one
action -> parse/validate -> run the basic tool -> append the real observation ->
continue or finish.  No auto-decomposition, reflection, verification, retrieval
planning, summarizer, cross-task memory, or extra LLM calls exist in H0 itself.
Format errors are visible feedback and consume action budget.  Network-level
resend is separated from model decision errors.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from rsi.contracts.action import ACTION_SCHEMA_ID, Action, ActionParseError, Finish, ToolCall, encode_action, parse_action
from rsi.contracts.common import digest_of
from rsi.contracts.errors import (
    BudgetExceeded,
    InfraError,
    ModelInvalidAction,
)
from rsi.contracts.events import CostRecord, Event, EventKind, Visibility
from rsi.contracts.observation import Observation
from rsi.contracts.policy import PolicyArtifact, RuntimeContract, SamplingParams
from rsi.contracts.task import PublicTask
from rsi.contracts.trace import DecisionRecord, EpisodeTrace
from rsi.harness.composition import HarnessComposition
from rsi.harness.component import EpisodeContext, PublicView
from rsi.harness.loader import LoadedBank
from rsi.runtime.api import MeteredAPI
from rsi.runtime.budgets import BudgetLedger, BudgetSpec
from rsi.runtime.clock import monotonic_ms
from rsi.runtime.context import CONTEXT_POLICY_ID, ContextPolicy, prompt_hash, view_digest
from rsi.contracts.observation import tool_catalog_digest


@dataclass
class EpisodeResult:
    trace: EpisodeTrace
    final_artifact: Any = None
    env_state_digest: str = ""
    budget_snapshot: dict[str, int] = field(default_factory=dict)
    component_triggers: dict[str, int] = field(default_factory=dict)
    # PR-4: component_id -> {invoked, changed_view, changed_action, errored};
    # coverage = changed counts, NOT trigger counts (no-op hooks inflate those).
    component_effects: dict[str, dict[str, int]] = field(default_factory=dict)
    # component_id -> error string; non-empty means the bank misbehaved
    # (component_runtime_error) and evaluation must flag protocol failure.
    component_errors: dict[str, str] = field(default_factory=dict)


class MinimalLoop:
    """Runs one episode under H0 (+ optional bank components for Teacher/Full)."""

    def __init__(
        self,
        *,
        env: Any,
        policy: Any,
        bank: LoadedBank,
        budgets: BudgetSpec | None = None,
        sampling: SamplingParams | None = None,
        context_policy: ContextPolicy | None = None,
        campaign_id: str = "dev",
        round_index: int = 0,
        batch_index: int = 0,
        visibility: Visibility = Visibility.STUDENT,
        max_chars: int = 8000,
        seed_namespace: str | None = None,
    ):
        self.env = env
        self.policy = policy
        self.bank = bank
        self.budgets = budgets or BudgetSpec()
        self.sampling = sampling or SamplingParams()
        self.context_policy = context_policy or ContextPolicy()
        self.campaign_id = campaign_id
        # P1 §4: actor-seed namespace — paired arms pass the SAME namespace
        # (the comparison-group seed) so campaign/output-dir/bank changes do
        # not perturb matched rollouts.  None keeps the legacy campaign_id
        # namespace for unpaired runs and old tests.
        self.seed_namespace = str(seed_namespace) if seed_namespace is not None else campaign_id
        self.round_index = round_index
        self.batch_index = batch_index
        self.visibility = visibility
        self.max_chars = max_chars

    # ------------------------------------------------------------------
    def run_episode(self, task: PublicTask, seed: int) -> EpisodeResult:
        ledger = BudgetLedger(spec=self.budgets)

        # Episode watchdog (jsrku/2os96 postmortem): a stalled episode inside a
        # non-interruptible call (env.step C layer, generate kernel, disk-full
        # retry loop) can never reach the top-of-loop budget check, so the
        # whole rank hangs until the 240min NCCL watchdog kills the JOB (not
        # just this episode). A daemon thread watches a per-episode deadline:
        # on breach it logs the stall evidence and hard-exits THIS process so
        # torchrun elastic restart takes over (resume from the latest
        # checkpoint, <=checkpoint_every steps lost). This is the only kill
        # path that works from inside the parent-process episode architecture
        # (spawn/fork isolation are proven impossible in this stack).
        #
        # rj7qp postmortem (2026-12-04): the arm point used to sit AFTER
        # env.reset — the env-build region (tool_catalog / reset / scenario
        # init) was unwatched, and that is exactly where the round-A analysis
        # panel wedged.  Arm BEFORE any env call.
        import os
        import threading

        _watchdog_min = float(os.environ.get("RSI_EPISODE_WATCHDOG_MINUTES") or 90)
        _wd_deadline = monotonic_ms() + _watchdog_min * 60_000.0
        _wd_fired = threading.Event()

        def _episode_watchdog() -> None:
            while not _wd_fired.wait(timeout=30.0):
                if monotonic_ms() < _wd_deadline:
                    continue
                # Deadline breached. If the episode produced ANY event since
                # start we still give it the full deadline (progress-based
                # grace is handled by re-arming below); exit hard either way —
                # 90min per episode is far above the p99 healthy rollout and
                # far below the 240min NCCL kill window.
                print(
                    f"[episode-watchdog] STALL: episode exceeded {_watchdog_min:g}min "
                    f"(task={task.task_id}) — hard-exiting for elastic restart "
                    f"(resume from latest checkpoint)",
                    flush=True,
                )
                os._exit(70)

        _wd_thread = threading.Thread(target=_episode_watchdog, daemon=True, name="episode-watchdog")
        _wd_thread.start()

        catalog = self.env.tool_catalog()
        init_obs = self.env.reset(task, seed)

        api = MeteredAPI(
            tool_runner=self._component_tool_runner,
            model_caller=self._component_model_caller,
            ledger=ledger,
            visibility=self.visibility.value,
        )
        composition = HarnessComposition(self.bank, api)
        ctx = EpisodeContext(
            episode_id=digest_of({"task": task.task_id, "seed": seed, "bank": self.bank.bank_digest})[:16],
            task=task,
            tool_catalog=catalog,
            rng_seed=seed,
            extra_llm_call_budget=self.budgets.max_extra_llm_calls,
            config={
                "max_actions": self.budgets.max_actions,
                "max_tool_calls": self.budgets.max_tool_calls,
                "max_extra_llm_calls": self.budgets.max_extra_llm_calls,
                "max_wall_ms": self.budgets.max_wall_ms,
                "rng_seed": seed,
            },
        )
        composition.initialize_all(ctx)

        # Refactor guide §6.1: every DecisionRecord carries the REAL protocol
        # identity (renderer + profile + window + budgets + env/tool schemas)
        # — an empty runtime_contract_digest must not enter new artifacts.
        from rsi.runtime.context import ContextPolicy as _CP

        try:
            contract = build_runtime_contract(
                env=self.env,
                bank=self.bank,
                budgets=self.budgets,
                policy=self.policy,
                context_policy=self.context_policy if isinstance(self.context_policy, _CP) else None,
            )
            contract_digest = (
                contract.digest() if hasattr(contract, "digest") else digest_of(contract.to_json())
            )
        except Exception:  # noqa: BLE001 - toy/test envs may lack identity hooks;
            # real adapters always provide environment_identity, so a formal
            # run never hits this fallback (and tests assert on it).
            contract_digest = digest_of(
                {
                    "loop": "MinimalLoop",
                    "version": "h0_v1",
                    "profile": (
                        self.context_policy.profile.digest()
                        if isinstance(self.context_policy, _CP) and self.context_policy.profile
                        else None
                    ),
                    "max_chars": getattr(self.context_policy, "max_chars", None),
                }
            )

        events: list[Event] = []
        decisions: list[DecisionRecord] = []
        order = 0

        def push(ev: Event) -> None:
            nonlocal order
            events.append(ev)
            order += 1

        push(
            Event(
                event_id=Event.make_id(ctx.episode_id, 0),
                order=0,
                component_id="h0",
                event_kind=EventKind.EPISODE_BOUNDARY,
                pre_state_digest=self.env.state_digest(),
                post_state_digest=self.env.state_digest(),
                observation=init_obs,
                visibility=self.visibility,
                effect_type="state_change",
                information_provenance=("environment:reset",),
            )
        )

        done = False
        final_answer: str | None = None
        terminated_reason = "max_actions"
        # Real monotonic clock: freezegun patches perf_counter process-globally
        # during AppWorld episodes, which would time the simulated date (see
        # runtime/clock.py docstring).
        t_start = monotonic_ms()

        while not done:
            try:
                ledger.check_wall()
            except BudgetExceeded:
                terminated_reason = "budget_wall"
                break
            if ledger.actions_used >= self.budgets.max_actions:
                terminated_reason = "max_actions"
                break

            pre_state = self.env.state_digest()
            # P0 §3.1: the DECISION-PRE event boundary.  The sample below was
            # (and must be recorded as) taken when ``events`` had exactly this
            # many entries — the action's own result/error event belongs to the
            # NEXT decision's history, never to the prefix being scored.  The
            # old post-execution ``len(events)`` leaked the scored action's
            # feedback into every teacher-side reconstruction (one event late).
            pre_sample_event_end = len(events)
            pre_sample_remaining_actions = ledger.remaining_actions()
            view = PublicView(
                task=task,
                tool_catalog=catalog,
                history=tuple(events),
                remaining_action_budget=ledger.remaining_actions(),
            )
            composition.set_decision_index(len(decisions))
            view = composition.apply_before_model(view)
            v_digest = view_digest(view, policy=self.context_policy)
            snap = self.env.snapshot()

            self._current_decision_index = len(decisions)
            self._current_episode_key = ctx.episode_id
            self._current_task_id = task.task_id
            self._current_env_seed = seed
            sample, prompt_ids = self._sample_with_network_retry(view, ledger)
            action_token_ids = sample.token_ids
            old_logprobs = sample.logprobs

            try:
                action = parse_action(sample.text)
            except ActionParseError as e:
                ledger.charge_action(1)
                err = Observation(
                    content=f"invalid action format: {e}; respond with one JSON object",
                    ok=False,
                    error_kind="model_invalid_action",
                )
                push(
                    Event(
                        event_id=Event.make_id(ctx.episode_id, order),
                        order=order,
                        component_id="h0",
                        event_kind=EventKind.ERROR,
                        pre_state_digest=pre_state,
                        post_state_digest=self.env.state_digest(),
                        observation=err,
                        visibility=self.visibility,
                        effect_type="none",
                        information_provenance=("runtime:parser",),
                        cost=CostRecord(actor_output_tokens=len(action_token_ids)),
                    )
                )
                self._record_decision(
                    decisions,
                    task=task,
                    episode_id=ctx.episode_id,
                    decision_index=len(decisions),
                    public_event_end=pre_sample_event_end,
                    remaining_actions_at_decision=pre_sample_remaining_actions,
                    snapshot_ref=snap.ref_id,
                    v_digest=v_digest,
                    prompt_ids=prompt_ids,
                    action_token_ids=action_token_ids,
                    old_logprobs=old_logprobs,
                    runtime_contract_digest=contract_digest,
                )
                continue

            # Component veto / rewrite of the proposal.
            eff = composition.apply_after_proposal(action, view)
            if eff.veto:
                ledger.charge_action(1)
                veto_obs = Observation(
                    content=f"proposal vetoed: {eff.veto_reason}",
                    ok=False,
                    error_kind="component_veto",
                )
                push(
                    Event(
                        event_id=Event.make_id(ctx.episode_id, order),
                        order=order,
                        component_id="h0",
                        event_kind=EventKind.ERROR,
                        pre_state_digest=pre_state,
                        post_state_digest=self.env.state_digest(),
                        observation=veto_obs,
                        visibility=self.visibility,
                    )
                )
                # PR-4 (audit §9.2): a vetoed decision still consumed a model
                # call and action budget — record it, or OPD/RL silently loses
                # the gradient datum and the cost ledger undercounts.
                self._record_decision(
                    decisions,
                    task=task,
                    episode_id=ctx.episode_id,
                    decision_index=len(decisions),
                    public_event_end=pre_sample_event_end,
                    remaining_actions_at_decision=pre_sample_remaining_actions,
                    snapshot_ref=snap.ref_id,
                    v_digest=v_digest,
                    prompt_ids=prompt_ids,
                    action_token_ids=action_token_ids,
                    old_logprobs=old_logprobs,
                )
                continue
            executed_text = None
            if eff.action is not None:
                action = eff.action
                # PR-4: executed action differs from the sampled tokens —
                # record the executed text so alignment never assumes
                # executed == sampled.
                executed_text = encode_action(action)

            ledger.charge_action(1)

            if isinstance(action, Finish):
                fin = composition.apply_before_finish(action, view)
                if fin.block:
                    blocked = Observation(
                        content=f"finish blocked: {fin.block_reason}",
                        ok=False,
                        error_kind="finish_blocked",
                    )
                    push(
                        Event(
                            event_id=Event.make_id(ctx.episode_id, order),
                            order=order,
                            component_id="h0",
                            event_kind=EventKind.ERROR,
                            pre_state_digest=pre_state,
                            post_state_digest=self.env.state_digest(),
                            observation=blocked,
                            visibility=self.visibility,
                        )
                    )
                    self._record_decision(
                        decisions,
                        task=task,
                        episode_id=ctx.episode_id,
                        decision_index=len(decisions),
                    public_event_end=pre_sample_event_end,
                    remaining_actions_at_decision=pre_sample_remaining_actions,
                        snapshot_ref=snap.ref_id,
                        v_digest=v_digest,
                        prompt_ids=prompt_ids,
                        action_token_ids=action_token_ids,
                        old_logprobs=old_logprobs,
                    )
                    continue
                if fin.action is not None:
                    action = fin.action
                assert isinstance(action, Finish)
                final_answer = action.answer
                result = self.env.step(action)
                push(
                    Event(
                        event_id=Event.make_id(ctx.episode_id, order),
                        order=order,
                        component_id="h0",
                        event_kind=EventKind.FINISH,
                        pre_state_digest=pre_state,
                        post_state_digest=self.env.state_digest(),
                        action=action,
                        observation=result.observation,
                        visibility=self.visibility,
                        effect_type="state_change",
                        information_provenance=("model:finish",),
                        cost=CostRecord(actor_output_tokens=len(action_token_ids)),
                    )
                )
                self._record_decision(
                    decisions,
                    task=task,
                    episode_id=ctx.episode_id,
                    decision_index=len(decisions),
                    public_event_end=pre_sample_event_end,
                    remaining_actions_at_decision=pre_sample_remaining_actions,
                    snapshot_ref=snap.ref_id,
                    v_digest=v_digest,
                    prompt_ids=prompt_ids,
                    action_token_ids=action_token_ids,
                    old_logprobs=old_logprobs,
                    executed_action_text=executed_text,
                    runtime_contract_digest=contract_digest,
                )
                done = True
                terminated_reason = "finish"
                break

            assert isinstance(action, ToolCall)
            try:
                ledger.charge_tool_call(1)
            except BudgetExceeded:
                terminated_reason = "budget_tools"
                break
            result = self.env.step(action)
            tool_event = Event(
                event_id=Event.make_id(ctx.episode_id, order),
                order=order,
                component_id="h0",
                event_kind=EventKind.TOOL_CALL,
                pre_state_digest=pre_state,
                post_state_digest=self.env.state_digest(),
                action=action,
                observation=result.observation,
                visibility=self.visibility,
                effect_type="state_change",
                information_provenance=(f"environment:{action.name}",),
                cost=CostRecord(tool_calls=1, actor_output_tokens=len(action_token_ids)),
            )
            push(tool_event)
            composition.apply_after_observation(tool_event)
            self._record_decision(
                decisions,
                task=task,
                episode_id=ctx.episode_id,
                decision_index=len(decisions),
                    public_event_end=pre_sample_event_end,
                    remaining_actions_at_decision=pre_sample_remaining_actions,
                snapshot_ref=snap.ref_id,
                v_digest=v_digest,
                prompt_ids=prompt_ids,
                action_token_ids=action_token_ids,
                old_logprobs=old_logprobs,
                executed_action_text=executed_text,
                runtime_contract_digest=contract_digest,
            )
            if result.done:
                done = True
                terminated_reason = "env_done"

        wall_ms = monotonic_ms() - t_start
        trace = EpisodeTrace(
            episode_id=ctx.episode_id,
            task_id=task.task_id,
            domain=task.domain,
            policy_digest=self.policy.policy_artifact.policy_id,
            bank_digest=self.bank.bank_digest,
            events=tuple(events),
            decisions=tuple(decisions),
            final_answer=final_answer,
            outcome_reward=None,
            terminated_reason=terminated_reason,
            synthetic=bool(getattr(self.env, "environment_identity", lambda: {})().get("synthetic", False)),
        )
        artifact = None
        if hasattr(self.env, "final_artifact"):
            try:
                artifact = self.env.final_artifact()
            except Exception:  # noqa: BLE001 - artifact is best-effort at runtime level
                artifact = None
        _wd_fired.set()  # episode finished normally — disarm the watchdog
        return EpisodeResult(
            trace=trace,
            final_artifact=artifact,
            env_state_digest=self.env.state_digest(),
            budget_snapshot=ledger.snapshot(),
            component_triggers=dict(composition.trigger_report()),
            component_effects=dict(composition.effect_report()),
            component_errors=dict(composition.state.errors),
        )

    # ------------------------------------------------------------------
    def _derive_actor_seed(self, decision_index: int, attempt: int = 0) -> int:
        """Stable per-sample actor seed (guide §7.4; P1 §4 namespace fix).

        ``(seed_namespace, task_id, env_seed, batch_index, decision_index,
        attempt, role=student)`` hashed with hashlib (NOT Python's
        process-randomized ``hash()``) so the same decision reproduces across
        ranks/restarts.

        P1 §4: the namespace deliberately EXCLUDES ``campaign_id`` and the
        episode id (which hashes the bank digest).  Paired arms (A0/A1/A2)
        that share a comparison-group seed + task + env seed now start from
        the SAME actor seeds even when their campaign ids, output dirs or
        banks differ — changing those must not change the matched rollout's
        random stream.
        """
        import hashlib

        payload = "|".join(
            str(x)
            for x in (
                self.seed_namespace,
                getattr(self, "_current_task_id", ""),
                int(getattr(self, "_current_env_seed", 0) or 0),
                self.batch_index,
                decision_index,
                attempt,
                "student",
            )
        )
        return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")

    def _sample_with_network_retry(self, view: PublicView, ledger: BudgetLedger) -> tuple[Any, list[int]]:
        prompt = self.context_policy.render(view)
        prompt_ids = self.policy.encode(prompt)
        decision_index = int(getattr(self, "_current_decision_index", 0))
        last_exc: BaseException | None = None
        for _attempt in range(self.budgets.max_network_retries + 1):
            try:
                # guide §7.4: the derived seed DRIVES this sample (params.seed
                # is honored by HFPolicy.sample under a fork_rng scope) and is
                # recorded on the DecisionRecord — reproducible sampling, and
                # teacher/aux requests never perturb the student stream.
                seeded = self.sampling.__class__(
                    max_new_tokens=self.sampling.max_new_tokens,
                    temperature=self.sampling.temperature,
                    top_p=self.sampling.top_p,
                    stop=self.sampling.stop,
                    seed=self._derive_actor_seed(decision_index, _attempt),
                )
                self._last_actor_seed = seeded.seed
                self._last_actor_attempt = int(_attempt)
                return self.policy.sample(prompt_ids, seeded), prompt_ids
            except InfraError as e:
                last_exc = e
                try:
                    ledger.charge_network_retry()
                except BudgetExceeded:
                    raise
        raise InfraError(f"network retries exhausted: {last_exc}")

    def _record_decision(
        self,
        decisions: list[DecisionRecord],
        *,
        task: PublicTask,
        episode_id: str,
        decision_index: int,
        snapshot_ref: str,
        v_digest: str,
        prompt_ids: Sequence[int],
        action_token_ids: Sequence[int],
        old_logprobs: Sequence[float],
        executed_action_text: str | None = None,
        runtime_contract_digest: str = "",
        public_event_end: int = -1,
        remaining_actions_at_decision: int | None = None,
    ) -> None:
        decisions.append(
            DecisionRecord(
                campaign_id=self.campaign_id,
                round_index=self.round_index,
                batch_index=self.batch_index,
                episode_id=episode_id,
                decision_index=decision_index,
                environment_snapshot_ref=snapshot_ref,
                public_view_digest=v_digest,
                runtime_contract_digest=runtime_contract_digest,
                policy_digest=self.policy.policy_artifact.policy_id,
                tokenizer_digest=self.policy.tokenizer_digest,
                chat_template_digest=self.policy.chat_template_digest,
                bank_digest=self.bank.bank_digest,
                student_prompt_token_ids=tuple(int(i) for i in prompt_ids),
                sampled_action_token_ids=tuple(int(i) for i in action_token_ids),
                old_logprobs=tuple(float(x) for x in old_logprobs),
                action_mask=tuple(1 for _ in action_token_ids),
                # PR-06 (guide §6.2) + P0 §3.1: the DECISION-PRE public-prefix
                # boundary at sampling time.  The sample happened when ``events``
                # had exactly this many entries — any OPD consumer must slice
                # with it, never with decision_index, and never with the
                # post-execution event count.
                public_event_end=public_event_end,
                actor_sampling_seed=int(getattr(self, "_last_actor_seed", 0) or 0) or None,
                executed_action_text=executed_action_text,
                behavior_policy_version=self.policy.policy_artifact.policy_id,
                sampling_parameters={
                    "temperature": self.sampling.temperature,
                    "top_p": self.sampling.top_p,
                    "max_new_tokens": self.sampling.max_new_tokens,
                },
                # P0 §3.1: explicit boundary semantics.  ``pre_sample_v1`` means
                # ``public_event_end`` counts events strictly BEFORE the sampled
                # action's own execution event; legacy records (-1 / missing
                # marker) are unverifiable and rejected by teacher-side
                # reconstruction unless the empty-bank rebuild passes.
                extra={
                    "public_prefix_boundary_version": "pre_sample_v1",
                    "remaining_actions_at_decision": int(
                        remaining_actions_at_decision
                        if remaining_actions_at_decision is not None
                        else -1
                    ),
                    "task_id": task.task_id,
                    "env_seed": int(getattr(self, "_current_env_seed", 0) or 0),
                    # Round plan §5.1: the recorded actor-input identity — the
                    # teacher-side plain rebuild must reproduce
                    # ``student_prompt_token_ids`` token-for-token (this hash
                    # makes the check mandatory for NON-EMPTY residual banks
                    # too, not only the legacy empty-bank path).
                    "student_prompt_hash": digest_of(
                        {"prefix_ids": [int(i) for i in prompt_ids]}
                    )[:16],
                    # the bank the STUDENT actually rolled out under (residual
                    # under harness_plan) — teacher-side pairing reads it to
                    # prove plain == actor input under the same bank.
                    "residual_bank_digest": self.bank.bank_digest,
                    # same-decision retry identity (guide §7.4): which network
                    # retry attempt produced the recorded sample.
                    "sampling_attempt": int(getattr(self, "_last_actor_attempt", 0) or 0),
                },
            )
        )

    # -- component-callable side channels --------------------------------
    def _component_tool_runner(self, call: ToolCall) -> Observation:
        result = self.env.step(call)
        return result.observation

    def _component_model_caller(self, prompt: str, max_new_tokens: int) -> str:
        ids = self.policy.encode(prompt)
        from rsi.contracts.policy import SamplingParams

        sample = self.policy.sample(ids, SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0))
        return sample.text


def build_runtime_contract(
    *,
    env: Any,
    bank: LoadedBank,
    budgets: BudgetSpec,
    policy: Any,
    context_policy: ContextPolicy | None = None,
) -> RuntimeContract:
    """Refactor guide §6.1: the contract records the REAL context policy
    (window + profile digests), not defaults; formal artifacts must not carry
    an empty runtime_contract_digest."""
    identity = env.environment_identity()
    catalog = env.tool_catalog()
    return RuntimeContract(
        h0_source_hash=digest_of({"loop": "MinimalLoop", "version": "h0_v1"}),
        base_prompt_hash=prompt_hash(context_policy),
        parser_id=ACTION_SCHEMA_ID,
        context_policy_id=CONTEXT_POLICY_ID,
        base_tool_schema_hash=tool_catalog_digest(catalog),
        visibility_protocol="student_visible_history_v1",
        budgets=budgets.to_json(),
        scoring_protocol="official_per_domain_v1",
        env_identity=dict(identity),
        tokenizer_hash=policy.tokenizer_digest,
        chat_template_hash=policy.chat_template_digest,
    )
