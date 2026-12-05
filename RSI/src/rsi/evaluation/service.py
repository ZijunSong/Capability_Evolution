"""Evaluation service: run a policy under minimal/bank harness on a split panel.

Real episodes through the H0 loop, official per-domain scorers, per-task raw
records, cost accounting, equal-domain macro aggregation.  Toy/synthetic runs
are flagged; report merge refuses to fold them into formal results.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rsi.config import CampaignConfig
from rsi.contracts.errors import ProtocolViolation
from rsi.contracts.events import CostRecord, total_cost
from rsi.contracts.observation import ScoreRecord
from rsi.evaluation.aggregation import SuiteResult, aggregate_scores
from rsi.evaluation.costs import CostLedger
from rsi.environments.registry import global_registry
from rsi.harness.loader import LoadedBank, load_bank_ref, load_empty_bank
from rsi.providers.factory import build_policy
from rsi.runtime.clock import monotonic_ms
from rsi.evaluation.task_resolver import TaskResolver, install_materialize_task_id
from rsi.runtime.budgets import BudgetSpec
from rsi.runtime.loop import MinimalLoop


@dataclass
class EvalRunResult:
    suite: SuiteResult
    records: tuple[ScoreRecord, ...]
    costs: CostLedger
    per_task: dict[str, dict[str, Any]] = field(default_factory=dict)
    skipped_domains: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "suite": self.suite.to_json(),
            "records": [
                {
                    "task_id": r.task_id,
                    "domain": r.domain,
                    "value": r.value,
                    "success": r.success,
                    "metric_name": r.metric_name,
                    "synthetic": r.synthetic,
                }
                for r in self.records
            ],
            "costs": self.costs.to_json(),
            "per_task": self.per_task,
            "skipped_domains": self.skipped_domains,
        }


def _bounded_steps(trace, *, max_steps: int = 30, max_chars: int = 400) -> list[dict]:
    """Bounded per-step evidence from the episode trace: action text +
    observation head/tail.  Caps keep one panel's json manageable (30 steps x
    400 chars ≈ 12KB/task worst case)."""
    steps: list[dict] = []
    for ev in list(trace.events)[:max_steps]:
        entry: dict = {"order": ev.order, "kind": ev.event_kind.value}
        if ev.action is not None:
            from rsi.contracts.action import encode_action

            try:
                entry["action"] = encode_action(ev.action)[:max_chars]
            except Exception:  # noqa: BLE001 - encode is best-effort
                entry["action"] = None
        if ev.observation is not None:
            content = str(ev.observation.content or "")
            entry["obs_head"] = content[: max_chars // 2]
            if len(content) > max_chars // 2:
                entry["obs_tail"] = content[-(max_chars // 4):]
            entry["obs_len"] = len(content)
            if getattr(ev.observation, "ok", True) is False:
                entry["obs_ok"] = False
        steps.append(entry)
    return steps


def resolve_bank(harness: str, bank_ref: str | None) -> LoadedBank:
    if harness == "minimal":
        return load_empty_bank()
    if harness == "bank":
        if not bank_ref:
            raise ProtocolViolation("--harness bank requires --bank <manifest/ref>")
        return load_bank_ref(bank_ref)
    raise ProtocolViolation(f"unknown harness mode {harness!r}")


def _serial_task_watchdog_minutes() -> float:
    """Serial run_panel stall watchdog (2026-12-04 hardening round).

    The serial body — ``adapter_factory -> env.reset -> run_episode`` — runs
    OUTSIDE every parallel-path watchdog (r2's three all live there), and
    dk53w's r1 wedge class was exactly the unwatched adapter/env-build region
    (mid-panel silence, 1 GPU at 10-17% SM for hours).  On the serial path a
    stalled task would otherwise be invisible forever.  A per-task deadline
    (default 100min: episode watchdog 90 + env-build headroom) turns any
    stall into a loud ``os._exit(70)`` with a filter-visible STALL line.
    Note this does NOT fire on SLOW-but-progressing work — xiofa's ~11h
    silent serial analysis grind completed every episode well inside the
    deadline; the grind itself is fixed by capping the analysis pool (see
    evolution.service analysis_runner).  0 disables."""
    return float(os.environ.get("RSI_PANEL_TASK_WATCHDOG_MINUTES") or 100)


def _arm_serial_task_watchdog(task_id: str, domain: str, role: str) -> Any:
    """Arm the serial-path per-task stall watchdog; returns the disarm Event.

    Daemon thread + ``os._exit(70)`` — the same kill shape as the episode
    watchdog, because a stall inside a non-interruptible C call can never be
    interrupted by a raise from the main thread.  The STALL line carries
    ``watchdog``/``STALL`` so it passes the entry stream filter (军规⑭)."""
    import threading
    import time

    fired = threading.Event()
    limit_min = _serial_task_watchdog_minutes()
    if limit_min <= 0:
        return fired
    deadline = time.monotonic() + limit_min * 60.0

    def _watch(
        _deadline: float = deadline,
        _fired: "threading.Event" = fired,
        _limit: float = limit_min,
    ) -> None:
        while not _fired.wait(timeout=30.0):
            if time.monotonic() < _deadline:
                continue
            print(
                f"[panel-task-watchdog] STALL: serial panel task exceeded "
                f"{_limit:g}min (task={task_id} domain={domain} role={role}) — "
                "hard-exiting so the failure is loud (adapter build / env reset / "
                "episode region is otherwise unwatched on the serial path)",
                flush=True,
            )
            os._exit(70)

    threading.Thread(target=_watch, daemon=True, name="panel-task-watchdog").start()
    return fired


def run_panel(
    cfg: CampaignConfig,
    *,
    policy: Any,
    bank: LoadedBank,
    role: str,
    seed: int,
    round_index: int | None = None,
    max_per_domain: int | None = None,
    campaign_id: str | None = None,
) -> EvalRunResult:
    suite_cfg = cfg.section("suite")
    runtime_cfg = cfg.section("runtime")
    domains = list(suite_cfg.get("domains") or [])
    resolver = TaskResolver(cfg)
    from rsi.runtime.factory import build_runtime_parts

    parts = build_runtime_parts(runtime_cfg)
    budgets, sampling, context_policy = parts.budgets, parts.sampling, parts.context_policy
    registry = global_registry()
    records: list[ScoreRecord] = []
    costs = CostLedger()
    per_task: dict[str, dict[str, Any]] = {}
    skipped_domains: dict[str, str] = {}
    campaign = campaign_id or cfg.campaign_id

    for domain in domains:
        executable, why = registry.probe_executable(domain)
        if not executable:
            # Loud skip — identical for baseline and every candidate, so
            # comparisons stay valid; recorded for the report.
            skipped_domains[domain] = why
            continue
        bundle = registry.get(domain)
        provider = bundle.task_provider_factory()
        scorer = bundle.scorer_factory()
        # PR-3 (audit §10.5): when the config declares a frozen split manifest,
        # it — not a fresh directory enumeration — decides the task set.
        if resolver.authoritative:
            tasks = resolver.resolve(
                install_materialize_task_id(provider),
                domain=domain,
                role=role,
                round_index=round_index,
            )
        else:
            tasks = provider.public_tasks(role, round_index=round_index)
        if max_per_domain is not None:
            tasks = tasks[:max_per_domain]
        for i, task in enumerate(tasks):
            # rj7qp postmortem: arm BEFORE the adapter/env build — the wedge
            # region — not just around the episode.
            _wd_fired = _arm_serial_task_watchdog(
                task_id=task.task_id, domain=domain, role=role
            )
            try:
                env = bundle.adapter_factory()
                loop = MinimalLoop(
                    env=env,
                    policy=policy,
                    bank=bank,
                    budgets=budgets,
                    sampling=sampling,
                    context_policy=context_policy,
                    campaign_id=campaign,
                    # P1 §4: the eval actor-seed namespace is the PANEL SEED (not
                    # the campaign id) — H0 vs bank confirm arms on the same
                    # panel seed now start matched rollouts from the same actor
                    # seeds even when their campaigns/output dirs/banks differ.
                    seed_namespace=f"eval-seed-{seed}",
                )
                t0 = monotonic_ms()
                result = loop.run_episode(task, seed=seed + i)
                wall_ms = monotonic_ms() - t0
                artifact = result.final_artifact
                if artifact is None:
                    from rsi.contracts.observation import ArtifactRef

                    artifact = ArtifactRef(ref_id=task.task_id, kind="answer")
                record = scorer.evaluate(artifact, provider.private_ref(task.task_id))
                records.append(record)
                ev_cost = total_cost(result.trace.events)
                costs.add_episode(
                    success=record.success,
                    protocol_valid=result.trace.terminated_reason not in ("max_actions",),
                    completed=result.trace.terminated_reason == "finish",
                    cost=ev_cost,
                    wall_ms=wall_ms,
                )
                per_task[task.task_id] = {
                    "domain": domain,
                    "value": record.value,
                    "metric_name": record.metric_name,
                    "success": record.success,
                    "details": dict(record.details) if isinstance(record.details, dict) else {},
                    "terminated_reason": result.trace.terminated_reason,
                    "n_decisions": len(result.trace.decisions),
                    "wall_ms": wall_ms,
                    "bank_digest": bank.bank_digest,
                    "policy_digest": policy.policy_artifact.policy_id,
                    "synthetic": record.synthetic,
                    "component_errors": dict(result.component_errors),
                    # E1-pre (guide §9): bounded real-step evidence — the actual
                    # actions and observations (truncated) so the evolver can see
                    # WHAT failed, not just that it failed.  Persisted per task in
                    # the eval json; EvidenceStore reads these directly.
                    "steps": _bounded_steps(result.trace),
                    # Round B1 probe (plan v2 §4.2/§7.3): per-episode telemetry so
                    # paired round probes can report trigger engagement, veto
                    # (changed before_finish) counts and verifier (extra-LLM)
                    # spend without re-running the panel.
                    "component_triggers": dict(result.component_triggers),
                    "component_effects": dict(result.component_effects),
                    "budget": dict(result.budget_snapshot),
                    "cost": total_cost(result.trace.events).to_json(),
                }
                env.close()
                # qk2il postmortem (2026-12-05): serial analysis episodes share
                # the master device with the proposer; 64 alloc/free cycles
                # left 72.5GiB allocated + 5.5GiB reserved-but-unallocated and
                # the proposer prefill OOMed on its first 1.06GiB allocation
                # (and r1's unlogged death was the same class mid-analysis on
                # a long-episode KV spike).  Release the cached blocks after
                # every episode so each task — and the proposer after the
                # panel — starts with the fragmentation dropped.
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001 - cache drop is best-effort
                    pass
                # xiofa/rj7qp misdiagnosis antidote (2026-12-04): the serial
                # path used to print NOTHING per task, so an 11h analysis
                # grind was indistinguishable from a hard hang in the pod log
                # (both times the run was killed while healthy).  One
                # filter-visible line per completed task — 'serial-panel'
                # passes the entry stream filter.
                print(
                    f"[serial-panel] done {domain}:{task.task_id} "
                    f"({len(per_task)}/{len(tasks)}) value={record.value} "
                    f"reason={result.trace.terminated_reason} wall_ms={wall_ms}",
                    flush=True,
                )
            finally:
                _wd_fired.set()

    suite = aggregate_scores(records, aggregate=str(suite_cfg.get("aggregate", "equal_domain_macro")))
    return EvalRunResult(
        suite=suite,
        records=tuple(records),
        costs=costs,
        per_task=per_task,
        skipped_domains=skipped_domains,
    )


def _ensure_expected_bank_digest(bank: LoadedBank, expected: str | None) -> None:
    """Round plan §6.5: the published bank identity must match the eval's contract."""
    if expected is not None and bank.bank_digest != expected:
        raise ProtocolViolation(
            f"eval bank digest mismatch: got {bank.bank_digest[:16]}, expected "
            f"{expected[:16]} — the published bank identity does not "
            "match this eval's contract (plan §6.5)"
        )


def _ensure_expected_policy_digest(actual: str, expected: str | None) -> None:
    """Round plan §6.5: the eval must run the model the contract names."""
    if expected is not None and str(actual) != str(expected):
        raise ProtocolViolation(
            f"eval policy digest mismatch: got {str(actual)[:16]}, expected "
            f"{str(expected)[:16]} — the eval ran a different model than "
            "the round contract expects (adapter not loaded or wrong arm, plan §6.5)"
        )


def _ensure_expected_task_ids(result: Any, expected: Any) -> None:
    """Round plan §6.5: the panel must run the EXACT registered task set."""
    if not expected:
        return
    _got_tasks = set(getattr(result, "per_task", {}) or {})
    _want_tasks = set(expected)
    if not _got_tasks:
        raise ProtocolViolation(
            "expected_task_ids given but the eval result carries no per_task map — "
            "cannot verify the exact task set (plan §6.5)"
        )
    _missing = sorted(_want_tasks - _got_tasks)
    _extra = sorted(_got_tasks - _want_tasks)
    if _missing or _extra:
        raise ProtocolViolation(
            f"eval task-set mismatch: missing={_missing[:8]} extra={_extra[:8]} — "
            "the panel must run the EXACT registered task set (plan §6.5)"
        )


def run_eval(
    cfg: CampaignConfig,
    *,
    harness: str = "minimal",
    bank_ref: str | None = None,
    split: str = "harness_select",
    seed: int | None = None,
    policy: Any | None = None,
    max_per_domain: int | None = None,
    write: bool = True,
    workers: int | None = None,
    provider_override: str | None = None,
    expected_policy_digest: str | None = None,
    expected_bank_digest: str | None = None,
    expected_task_ids: Any = None,
) -> dict[str, Any]:
    """Run a formal eval panel.

    Round plan §6.5/§7: callers MAY pass the EXPECTED model digest, the
    EXPECTED published-bank digest and the EXPECTED exact task set — the run
    refuses on any mismatch (identity errors are hard failures, not
    warnings).  Non-empty bank refs are fully supported (harness="bank").
    """
    bank = resolve_bank(harness, bank_ref)
    run_seed = cfg.seed if seed is None else seed
    _ensure_expected_bank_digest(bank, expected_bank_digest)
    if workers is None:
        import os

        workers = int(os.environ.get("RSI_PANEL_WORKERS", 1) or 1)
    if workers >= 2 and policy is None:
        # Multi-GPU panel workers rebuild the policy per process; only valid
        # when the policy comes from the config (no injected instance).
        # Deliberately NOT building a parent-side policy here: a second 54GB
        # materialization in the parent was a co-cause of the kygt9 OOM chain.
        from rsi.evaluation.parallel import run_panel_mp
        from rsi.providers.factory import policy_identity_digest

        # tkacf postmortem (20261126): _worker_identity was referenced at the
        # run_panel_mp call (and read back for pol_policy_digest) BEFORE its
        # definition at the payload block below — every parallel-path eval
        # died with UnboundLocalError, while the job-level try/except turned
        # 8 failed arms into a green `succeed` with an empty summary.
        # Initialize before first use so the parallel path can fill it.
        _worker_identity: dict[str, str] = {}

        bank_ref_for_worker = bank_ref if harness == "bank" else None
        if provider_override:
            raise ProtocolViolation(
                "--provider override requires the serial path (workers=1); "
                "parallel workers rebuild policies from config only"
            )
        result = run_panel_mp(
            cfg,
            bank_ref=bank_ref_for_worker,
            role=split,
            seed=run_seed,
            max_per_domain=max_per_domain,
            workers=workers,
            require_gpu=True,
            worker_identity_out=_worker_identity,
        )
        pol_policy_digest = _worker_identity.get("policy_id", "") or policy_identity_digest(cfg)
    else:
        pol = policy if policy is not None else build_policy(cfg, provider_override=provider_override)
        pol_policy_digest = pol.policy_artifact.policy_id
        result = run_panel(
            cfg,
            policy=pol,
            bank=bank,
            role=split,
            seed=run_seed,
            max_per_domain=max_per_domain,
        )
    _ensure_expected_policy_digest(pol_policy_digest, expected_policy_digest)
    _ensure_expected_task_ids(result, expected_task_ids)
    # guide §7.5: the parallel path's real worker policy hash wins over the
    # base-config derivation — otherwise a trained-adapter arm is recorded
    # under its BASE identity and eval files collide across arms (臂①与臂③
    # 覆盖事故的根因).  run_panel_mp verifies worker uniformity before
    # returning; the dict it fills carries the agreed identity.
    # (tkacf postmortem: initialization moved above the parallel branch —
    # the definition here alone left the first use UnboundLocal.)
    payload: dict[str, Any] = {
        "ok": True,
        "command": "eval",
        "harness": harness,
        "bank_ref": bank_ref or "minimal",
        "bank_digest": bank.bank_digest,
        "policy_digest": pol_policy_digest,
        "split": split,
        "seed": run_seed,
        "config_digest": cfg.digest(),
        "result": result.to_json(),
    }
    if write:
        runs_root = cfg.resolve_path(str(cfg.section("execution").get("runs_root", "runs")))
        assert runs_root is not None
        out_dir = runs_root / cfg.campaign_id / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        # output identity carries the REAL policy hash: same split/seed under a
        # different adapter (base vs trained arm) must never share a filename.
        tag = f"{split}_{harness}_{bank.bank_digest[:8]}_{run_seed}_{str(pol_policy_digest)[:16]}"
        out_path = out_dir / f"eval_{tag}.json"
        if out_path.exists():
            # exclusive-create semantics: an existing file means this exact
            # identity already ran — refuse instead of overwriting (guide §7.5)
            raise ProtocolViolation(
                f"eval output already exists for this identity: {out_path} — "
                "new attempt must use a fresh run/out dir (assert_fresh_eval_dir)"
            )
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), "utf-8")
        payload["result_path"] = str(out_path)
    return payload
