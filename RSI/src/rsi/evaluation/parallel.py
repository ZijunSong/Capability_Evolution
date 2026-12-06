"""Multi-GPU parallel panel evaluation.

Shards panel tasks across N worker processes, each pinned to its own GPU
(``CUDA_VISIBLE_DEVICES`` set per spawned child before the lazy torch import),
each building its own policy instance from the campaign config.  Results merge
into the same :class:`EvalRunResult` shape as the serial path with identical
per-task seeds, so serial and parallel runs are comparable.

This is task/data parallelism for evaluation (one model replica per GPU).  The
proposer runs in the parent process on ``RSI_PROPOSER_DEVICE`` (default cpu) so
it never collides with a worker's GPU memory.

Module import must stay torch-free at top level: spawned children set the
device env before the first lazy ``import torch``.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rsi.contracts.errors import InfraError, ProtocolViolation
from rsi.runtime.clock import monotonic_ms
from rsi.contracts.events import CostRecord
from rsi.contracts.observation import ScoreRecord
from rsi.evaluation.aggregation import aggregate_scores
from rsi.evaluation.costs import CostLedger
from rsi.evaluation.service import EvalRunResult

DEFAULT_MAX_WORKERS = 8


def detect_gpu_ids() -> list[int]:
    """GPU ids visible to this process (empty list when CUDA is unavailable)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        return list(range(torch.cuda.device_count()))
    except Exception:  # noqa: BLE001 - torch may be absent in CPU-only installs
        return []


def resolve_worker_plan(
    *,
    workers: int | None = None,
    gpu_ids: Sequence[int] | None = None,
    require_gpu: bool = False,
) -> tuple[int, list[int | None]]:
    """Return (n_workers, gpu_id_per_worker).  ``None`` gpu = CPU worker."""
    gpus = list(gpu_ids) if gpu_ids is not None else detect_gpu_ids()
    if workers is None:
        workers = min(DEFAULT_MAX_WORKERS, len(gpus)) if gpus else 1
    workers = max(1, int(workers))
    if workers > 1 and not gpus:
        if require_gpu:
            raise ProtocolViolation(
                f"panel parallelism requested ({workers} workers) but no CUDA GPU is "
                "visible; refusing to pretend CPU workers are an 8-GPU run"
            )
        return workers, [None] * workers  # honest CPU multiprocessing
    if workers > len(gpus):
        raise ProtocolViolation(
            f"panel workers={workers} exceeds visible GPUs={gpus}; pin fewer workers "
            "(RSI_PANEL_WORKERS) or free devices"
        )
    return workers, [gpus[i] for i in range(workers)]


@dataclass(frozen=True)
class TaskAssignment:
    domain: str
    task_id: str
    task_index: int  # index within domain's role slice; fixes the episode seed
    gpu_id: int | None


def _build_assignments(
    *,
    domains: Sequence[str],
    role: str,
    round_index: int | None,
    max_per_domain: int | None,
    gpu_ids: Sequence[int | None],
    cfg: Any | None = None,
) -> list[TaskAssignment]:
    """Enumerate (domain, task_id) assignments.

    PR-3 (audit §10.5): when ``cfg`` declares a frozen authoritative split
    manifest, the manifest — not a fresh directory enumeration — decides the
    task list; providers only materialize the exact frozen ids.
    """
    from rsi.environments.registry import global_registry

    resolver = None
    if cfg is not None:
        from rsi.evaluation.task_resolver import TaskResolver, install_materialize_task_id

        resolver = TaskResolver(cfg)
    registry = global_registry()
    assignments: list[TaskAssignment] = []
    k = 0
    for domain in domains:
        provider = registry.get(domain).task_provider_factory()
        if resolver is not None and resolver.authoritative:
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
            assignments.append(
                TaskAssignment(
                    domain=domain,
                    task_id=task.task_id,
                    task_index=i,
                    gpu_id=gpu_ids[k % len(gpu_ids)],
                )
            )
            k += 1
    return assignments


# ---------------------------------------------------------------------------
# worker (top-level for spawn pickling; must stay torch-free at import time)
# ---------------------------------------------------------------------------


_role_tasks_cache: dict[tuple[str, str, Any], tuple] = {}


def _worker_stall_minutes() -> float:
    """Worker stall-watchdog threshold in minutes (0 disables the watchdog).

    Sized for 2026-12-03 dk53w/xiofa postmortem: healthy inter-assignment gaps
    are seconds (one episode ≈ 20-240s); a 30min silent gap can only be a
    wedge (provider load / env build / policy build / a stuck episode).
    """
    return float(os.environ.get("RSI_PANEL_WORKER_STALL_MINUTES") or 30)


def _payload_timeout_minutes() -> float:
    """Master-side per-payload (per-worker-batch) wall budget in minutes."""
    return float(os.environ.get("RSI_PANEL_PAYLOAD_TIMEOUT_MINUTES") or 480)


def _panel_worker(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    gpu_id = payload["gpu_id"]
    if gpu_id is not None:
        # Before any lazy torch import: the child sees exactly one device.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # Worker-level stall watchdog (2026-12-03 dk53w/xiofa postmortem): the
    # per-episode watchdog in MinimalLoop.run_episode covers only episode
    # execution, but both round-A formals froze BETWEEN episodes — in the
    # unwatched provider-load / env-build / policy-build gaps (last log lines
    # were task loads, exactly one GPU alive at low SM, zero progress for 4-5h,
    # no watchdog fire, no BrokenProcessPool).  A daemon thread arms a deadline
    # refreshed at every assignment completion; any silent gap longer than
    # RSI_PANEL_WORKER_STALL_MINUTES (default 30, 0=off) hard-exits this worker
    # so the master surfaces the failure loudly instead of hanging.  The STALL
    # line deliberately carries the `panel_worker` token — the entry scripts'
    # stream filter passes it through to the visible log.
    _stall_min = _worker_stall_minutes()
    if _stall_min > 0:
        import threading

        _last_progress = [time.monotonic()]
        _stall_deadline_s = _stall_min * 60.0
        # Disarm flag (2026-12-07 duohi 3× postmortem): once this worker's
        # assignment list is exhausted it sits in the result-return path while
        # SLOWER workers still grind their own lists; a healthy finished worker
        # must NOT be killed for the resulting tail-wait gap (all three duohi
        # attempts died at 94-96/96 when the round-robin-fastest worker's
        # watchdog fired ~30min after its last completion, minutes before the
        # cell would have completed).  The watchdog stays armed DURING the
        # assignment loop — real wedges (provider/env/episode) still die loud.
        _assignments_done = [False]

        def _bump_progress() -> None:
            _last_progress[0] = time.monotonic()

        def _worker_stall_watchdog() -> None:
            while not _assignments_done[0]:
                time.sleep(30.0)
                if _assignments_done[0]:
                    break
                idle = time.monotonic() - _last_progress[0]
                if idle < _stall_deadline_s:
                    continue
                print(
                    f"[panel_worker gpu={gpu_id}] STALL: no assignment finished for "
                    f"{idle / 60.0:.0f}min (limit {_stall_min:g}min) — hard-exiting so "
                    f"the master fails loudly; the last log line before this STALL is "
                    f"the wedge site (provider load / env build / policy build gap).",
                    flush=True,
                )
                os._exit(70)

        threading.Thread(
            target=_worker_stall_watchdog, daemon=True, name="panel-stall-watchdog"
        ).start()
    else:
        _assignments_done = [False]

        def _bump_progress() -> None:  # watchdog disabled: keep the loop uniform
            return None

    from rsi.config import load_config
    from rsi.contracts.observation import ArtifactRef
    from rsi.environments.registry import global_registry
    from rsi.evaluation.service import resolve_bank
    from rsi.harness.loader import load_bank_ref
    from rsi.providers.factory import build_policy
    from rsi.runtime.factory import build_runtime_parts
    from rsi.runtime.loop import MinimalLoop

    cfg = load_config(payload["config_path"])
    parts = build_runtime_parts(cfg.section("runtime"))
    budgets, sampling = parts.budgets, parts.sampling
    context_policy = parts.context_policy
    # Bank/policy construction failures are candidate-caused (e.g. a candidate
    # whose component fails protocol validation): report every assignment as an
    # error record instead of killing the whole pool (which used to abort the
    # entire evolve run via InfraError).
    try:
        bank = load_bank_ref(payload["bank_ref"]) if payload["bank_ref"] else resolve_bank("minimal", None)
        device = "cuda:0" if gpu_id is not None else "cpu"
        # Stagger model loads: 8 workers hitting from_pretrained at the same
        # instant stacked host-RAM peaks and disk seeks (kygt9). Small offset.
        if gpu_id:
            time.sleep(float(gpu_id) * 2.0)
        print(f"[panel_worker gpu={gpu_id}] building policy on {device}", flush=True)
        policy = build_policy(cfg, device=device)
        print(f"[panel_worker gpu={gpu_id}] policy ready", flush=True)
    except Exception as e:  # noqa: BLE001
        return [
            {
                "record": {
                    "task_id": spec["task_id"],
                    "domain": spec["domain"],
                    "metric_name": "task_success",
                    "value": 0.0,
                    "success": False,
                    "details": {"error": repr(e)},
                    "scorer_version": "error",
                    "synthetic": True,
                },
                "cost": {},
                "wall_ms": 0.0,
                "terminated_reason": "worker_setup_error",
                "n_decisions": 0,
                "bank_digest": "",
                "policy_digest": "",
                "component_errors": {"worker_setup": repr(e)},
            }
            for spec in payload["assignments"]
        ]
    registry = global_registry()

    out: list[dict[str, Any]] = []
    n_assign = len(payload["assignments"])
    print(f"[panel_worker gpu={gpu_id}] start: {n_assign} assignments", flush=True)
    for spec in payload["assignments"]:
        executable, why = registry.probe_executable(spec["domain"])
        if not executable:
            out.append(
                {
                    "record": {
                        "task_id": spec["task_id"],
                        "domain": spec["domain"],
                        "metric_name": "skipped",
                        "value": 0.0,
                        "success": False,
                        "details": {"skipped": why},
                        "scorer_version": "skipped",
                        "synthetic": False,
                    },
                    "cost": {},
                    "wall_ms": 0.0,
                    "terminated_reason": "domain_skipped",
                    "n_decisions": 0,
                    "bank_digest": "",
                    "policy_digest": "",
                    "component_errors": {},
                }
            )
            _bump_progress()
            continue
        try:
            bundle = registry.get(spec["domain"])
            provider = bundle.task_provider_factory()
            scorer = bundle.scorer_factory()
            # Resolve the domain's task list once (cache across this worker's
            # assignments); PR-3 keeps the frozen manifest authoritative here
            # exactly as in the parent-side enumeration.
            rkey = (spec["domain"], payload["role"], payload["round_index"])
            if rkey not in _role_tasks_cache:
                if payload.get("manifest_authoritative"):
                    from rsi.evaluation.task_resolver import (
                        TaskResolver,
                        install_materialize_task_id,
                    )

                    _role_tasks_cache[rkey] = TaskResolver(cfg).resolve(
                        install_materialize_task_id(provider),
                        domain=spec["domain"],
                        role=payload["role"],
                        round_index=payload["round_index"],
                    )
                else:
                    _role_tasks_cache[rkey] = provider.public_tasks(
                        payload["role"], round_index=payload["round_index"]
                    )
            tasks = _role_tasks_cache[rkey]
            if payload["max_per_domain"] is not None:
                tasks = tasks[: payload["max_per_domain"]]
            task = next(t for t in tasks if t.task_id == spec["task_id"])
            env = bundle.adapter_factory()
            loop = MinimalLoop(
                env=env,
                policy=policy,
                bank=bank,
                budgets=budgets,
                sampling=sampling,
                context_policy=context_policy,
                campaign_id=payload["campaign_id"],
                # P1 §4: same panel-seed namespace as the serial eval path —
                # worker and serial evals produce the same actor seeds for
                # the same (seed, task, env-seed, decision) tuple.
                seed_namespace=f"eval-seed-{payload['seed']}",
            )
            t0 = monotonic_ms()
            result = loop.run_episode(task, seed=payload["seed"] + spec["task_index"])
            wall_ms = monotonic_ms() - t0
            artifact = result.final_artifact or ArtifactRef(ref_id=task.task_id, kind="answer")
            record = scorer.evaluate(artifact, provider.private_ref(task.task_id))
            from rsi.contracts.events import total_cost

            from rsi.evaluation.service import _bounded_steps

            out.append(
                {
                    "record": {
                        "task_id": record.task_id,
                        "domain": record.domain,
                        "metric_name": record.metric_name,
                        "value": record.value,
                        "success": record.success,
                        "details": dict(record.details),
                        "scorer_version": record.scorer_version,
                        "synthetic": record.synthetic,
                    },
                    "cost": total_cost(result.trace.events).to_json(),
                    "wall_ms": wall_ms,
                    "terminated_reason": result.trace.terminated_reason,
                    "n_decisions": len(result.trace.decisions),
                    "steps": _bounded_steps(result.trace),
                    "bank_digest": bank.bank_digest,
                    "policy_digest": policy.policy_artifact.policy_id,
                    "component_errors": dict(result.component_errors),
                    # Round B1 probe telemetry (plan v2 §4.2/§7.3) — must be
                    # present in BOTH the serial and the parallel record paths
                    # (the two paths build records independently).
                    "component_triggers": dict(result.component_triggers),
                    "component_effects": dict(result.component_effects),
                    "budget": dict(result.budget_snapshot),
                }
            )
            print(
                f"[panel_worker gpu={gpu_id}] done {spec['task_id']} "
                f"({len(out)}/{n_assign}) value={record.value} "
                f"reason={result.trace.terminated_reason} wall_ms={wall_ms:.0f}",
                flush=True,
            )
            env.close()
            _bump_progress()
        except Exception as e:  # noqa: BLE001 - one task must not kill the pool
            out.append(
                {
                    "record": {
                        "task_id": spec["task_id"],
                        "domain": spec["domain"],
                        "metric_name": "task_success",
                        "value": 0.0,
                        "success": False,
                        "details": {"error": repr(e)},
                        "scorer_version": "error",
                        "synthetic": True,
                    },
                    "cost": {},
                    "wall_ms": 0.0,
                    "terminated_reason": "task_error",
                    "n_decisions": 0,
                    "bank_digest": "",
                    "policy_digest": "",
                    "component_errors": {"task_error": repr(e)},
                }
            )
            _bump_progress()
    # All assignments processed — disarm the stall watchdog before the
    # (potentially long) result-return/tail wait; see _assignments_done above.
    _assignments_done[0] = True
    return out


# ---------------------------------------------------------------------------


def run_panel_mp(
    cfg: Any,
    *,
    bank_ref: str | None = None,
    role: str,
    seed: int,
    round_index: int | None = None,
    max_per_domain: int | None = None,
    campaign_id: str | None = None,
    workers: int | None = None,
    gpu_ids: Sequence[int] | None = None,
    require_gpu: bool = False,
    worker_identity_out: dict[str, str] | None = None,
) -> EvalRunResult:
    """Parallel :func:`run_panel` across pinned GPU workers.

    ``bank_ref`` is a bank ref/path (``None`` = minimal/empty bank).  Seeds are
    ``seed + task_index`` exactly as in the serial path, so serial and parallel
    results are comparable per task.
    """
    from rsi.config import CampaignConfig

    if not isinstance(cfg, CampaignConfig):
        raise ProtocolViolation("run_panel_mp requires a loaded CampaignConfig")
    suite_cfg = cfg.section("suite")
    domains = list(suite_cfg.get("domains") or [])
    n_workers, gpu_plan = resolve_worker_plan(
        workers=workers, gpu_ids=gpu_ids, require_gpu=require_gpu
    )
    assignments = _build_assignments(
        domains=domains,
        role=role,
        round_index=round_index,
        max_per_domain=max_per_domain,
        gpu_ids=gpu_plan,
        cfg=cfg,
    )
    if not assignments:
        suite = aggregate_scores([], aggregate=str(suite_cfg.get("aggregate", "equal_domain_macro")))
        return EvalRunResult(suite=suite, records=(), costs=CostLedger(), per_task={})

    chunks: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
    chunk_gpu: list[int | None] = [None] * n_workers
    for i, a in enumerate(assignments):
        w = i % n_workers
        chunks[w].append({"domain": a.domain, "task_id": a.task_id, "task_index": a.task_index})
        chunk_gpu[w] = a.gpu_id

    payloads = [
        {
            "config_path": str(cfg.config_path),
            "bank_ref": bank_ref,
            "role": role,
            "seed": seed,
            "round_index": round_index,
            "max_per_domain": max_per_domain,
            "campaign_id": campaign_id or cfg.campaign_id,
            "manifest_authoritative": bool(
                (cfg.section("suite") or {}).get("manifest_is_authoritative", False)
            ),
            "gpu_id": chunk_gpu[w],
            "assignments": chunks[w],
        }
        for w in range(n_workers)
        if chunks[w]
    ]

    # guide §7.5: the parent must NOT trust ``policy_identity_digest(cfg)`` (the
    # base-config derivation) for parallel evals — workers build the policy
    # themselves (possibly with a trained adapter via RSI_POLICY_ADAPTER), so
    # each worker reports the ACTUAL loaded policy hash and the parent verifies
    # all workers agree; disagreement is an identity violation, not a warning.
    # Task-error records carry policy_digest="" and are excluded from the
    # check but still keep their own identity slot empty (fail-loud per task).
    ctx = mp.get_context("spawn")
    # 2026-12-03 dk53w/xiofa postmortem: ex.map waits per-future forever when a
    # worker wedges OUTSIDE the per-episode watchdog (provider load / env build
    # / policy build gaps) — the master then hangs silently for hours with one
    # GPU alive and zero output.  Bound the whole panel with
    # RSI_PANEL_PAYLOAD_TIMEOUT_MINUTES (default 480 = 8h; sized for a 27B
    # ALFWorld 95-task batch at ~4min/episode ≈ 6h worst healthy case).  On
    # breach: cancel what we can and os._exit(70) — a plain raise would run the
    # executor's atexit join, which blocks on the wedged child forever.
    from concurrent.futures import ALL_COMPLETED, ProcessPoolExecutor
    from concurrent.futures import wait as _fut_wait

    _payload_timeout_min = _payload_timeout_minutes()
    try:
        # ProcessPoolExecutor (unlike mp.Pool.map) raises BrokenProcessPool when
        # a child is SIGKILLed (e.g. OOM), instead of waiting on it forever —
        # the kygt9 hang was Pool.map spinning on dead workers with zero output.
        with ProcessPoolExecutor(max_workers=len(payloads), mp_context=ctx) as ex:
            _futs = {ex.submit(_panel_worker, p): w for w, p in enumerate(payloads)}
            _done, _not_done = _fut_wait(
                set(_futs), timeout=_payload_timeout_min * 60.0, return_when=ALL_COMPLETED
            )
            if _not_done:
                for _f in _not_done:
                    _f.cancel()
                _stuck_w = sorted(_futs[_f] for _f in _not_done)
                _finished_w = sorted(_futs[_f] for _f in _done)
                print(
                    f"[panel_master] STALL: payload timeout {_payload_timeout_min:g}min — "
                    f"stuck worker slots {_stuck_w}, finished {_finished_w}; hard-exiting so "
                    f"the failure is loud (pod log tail before this line = the wedge site).",
                    flush=True,
                )
                os._exit(70)
            results = [_f.result() for _f in _futs]  # BrokenProcessPool surfaces here, loudly
    except Exception as e:  # noqa: BLE001 - surface worker crashes loudly
        raise InfraError(f"panel worker failed: {e!r}") from e

    _worker_ids = {
        w: next((it["policy_digest"] for it in batch if it.get("policy_digest")), "")
        for w, batch in enumerate(results)
    }
    _present = {pid for pid in _worker_ids.values() if pid}
    if len(_present) > 1:
        from rsi.contracts.errors import ProtocolViolation as _PV

        raise _PV(
            f"parallel panel workers report DIFFERENT policy identities: {_present} — "
            "worker rebuilds must be identical (same config/adapter); refusing to merge"
        )
    if worker_identity_out is not None and _present:
        worker_identity_out["policy_id"] = next(iter(_present))

    records: list[ScoreRecord] = []
    costs = CostLedger()
    per_task: dict[str, dict[str, Any]] = {}
    skipped_domains: dict[str, str] = {}
    for batch in results:
        for item in batch:
            r = item["record"]
            if r.get("metric_name") == "skipped":
                skipped_domains[str(r["domain"])] = str((r.get("details") or {}).get("skipped", "unknown"))
                continue
            record = ScoreRecord(
                task_id=r["task_id"],
                domain=r["domain"],
                metric_name=r["metric_name"],
                value=r["value"],
                success=r["success"],
                details=r["details"],
                scorer_version=r["scorer_version"],
                synthetic=r["synthetic"],
            )
            records.append(record)
            cost = CostRecord(**item["cost"])
            costs.add_episode(
                success=record.success,
                protocol_valid=item["terminated_reason"] not in ("max_actions",),
                completed=item["terminated_reason"] == "finish",
                cost=cost,
                wall_ms=item["wall_ms"],
            )
            per_task[record.task_id] = {
                "domain": record.domain,
                "value": record.value,
                "metric_name": record.metric_name,
                "success": record.success,
                "details": dict(record.details),
                "steps": item.get("steps") or [],
                "terminated_reason": item["terminated_reason"],
                "n_decisions": item["n_decisions"],
                "wall_ms": item["wall_ms"],
                "bank_digest": item["bank_digest"],
                "policy_digest": item["policy_digest"],
                "synthetic": record.synthetic,
                "component_errors": dict(item.get("component_errors") or {}),
                "component_triggers": dict(item.get("component_triggers") or {}),
                "component_effects": dict(item.get("component_effects") or {}),
                "budget": dict(item.get("budget") or {}),
                "cost": dict(item.get("cost") or {}),
            }
    records.sort(key=lambda r: (r.domain, r.task_id))
    suite = aggregate_scores(records, aggregate=str(suite_cfg.get("aggregate", "equal_domain_macro")))
    return EvalRunResult(
        suite=suite, records=tuple(records), costs=costs, per_task=per_task, skipped_domains=skipped_domains
    )
