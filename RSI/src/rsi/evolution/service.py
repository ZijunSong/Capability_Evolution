"""CLI service for harness evolution (`rsi.cli evolve`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from rsi.config import CampaignConfig
from rsi.contracts.errors import ProtocolViolation
from rsi.evolution.archive import Archive
from rsi.evolution.packet import build_packet
from rsi.evolution.proposer import APIProposer, SelfProposer
from rsi.evolution.search import EvolutionBudgets, EvolutionSearch
from rsi.evaluation.service import run_panel
from rsi.harness.loader import load_bank_ref, load_empty_bank
from rsi.providers.factory import build_policy


def _build_proposer(cfg: CampaignConfig, policy: Any):
    evo = cfg.section("evolution")
    mode = str(evo.get("proposer_mode", "self"))
    if mode == "self":
        raw_constraints = evo.get("proposer_constraints") or []
        if isinstance(raw_constraints, str):
            raw_constraints = [raw_constraints]
        return SelfProposer(
            policy=policy,
            max_new_tokens=int(evo.get("proposer_max_new_tokens", 1024)),
            max_retries=int(evo.get("proposer_max_retries", 2)),
            use_base_weights=str(evo.get("proposer_policy", "current") or "current") == "base",
            constraints=tuple(str(c) for c in raw_constraints if str(c).strip()),
        )
    if mode == "assisted":
        api_cfg = cfg.section("providers") or cfg.raw.get("proposer_api") or {}
        if not api_cfg:
            raise ProtocolViolation("proposer_mode=assisted requires a providers/proposer_api section")
        from rsi.providers.openai_compat import OpenAICompatClient

        client = OpenAICompatClient(
            base_url=str(api_cfg["base_url"]),
            model=str(api_cfg["model"]),
            api_key_env=str(api_cfg.get("api_key_env", "RSI_API_KEY")),
        )
        return APIProposer(client=client)
    raise ProtocolViolation(f"unknown proposer_mode {mode!r} (fixture mode is test-only)")


def _wire_policy_adapter_env(cfg: Any, policy_adapter: str | None) -> dict[str, Any]:
    """Resolve the round adapter ref and publish it via ``RSI_POLICY_ADAPTER``.

    The adapter must be visible to EVERY process that builds a policy from
    this config: the master (proposer) AND run_panel_mp workers — workers
    call build_policy in their own interpreter, which loads an adapter ONLY
    from the RSI_POLICY_ADAPTER env.  The previous master-only explicit
    load_policy_adapter call left workers measuring the BASE model while
    reporting self-consistent worker identities — an identity lie the
    parallel worker-consistency check cannot catch (2026-12-03 smoke 事故:
    evidence-contract rejections against base-model failure fragments).
    Wire the env BEFORE build_policy so one mechanism serves everyone.

    Returns the provenance dict (empty when no adapter is configured).
    """
    ref = policy_adapter or str(cfg.section("evolution").get("policy_adapter", "") or "").strip()
    if ref:
        # Round plan §6.5: the SAME adapter ref format feeds both round lines —
        # training/service.py resolves relative init_adapter refs via
        # cfg.resolve_path (config-relative); the evolution entry must match,
        # or a ref like "runs/.../export" double-prefixes into runs/runs/.
        from pathlib import Path as _Path

        path = _Path(ref)
        if not path.is_absolute():
            path = cfg.resolve_path(ref)
        prev = os.environ.get("RSI_POLICY_ADAPTER")
        if prev and prev != str(path):
            raise ProtocolViolation(
                f"RSI_POLICY_ADAPTER already set to {prev!r}; refusing to "
                f"silently shadow the config adapter ref {ref!r}"
            )
        os.environ["RSI_POLICY_ADAPTER"] = str(path)
        return {
            "ref": ref,
            "resolved_path": str(path),
            "loaded_via": "RSI_POLICY_ADAPTER env (master proposer + run_panel_mp workers)",
        }
    return {}


def run_evolve(
    cfg: CampaignConfig,
    *,
    initial_bank_ref: str | None = None,
    policy_adapter: str | None = None,
    parent_bank: str | None = None,
) -> dict[str, Any]:
    """Run one evolution round on an EXPLICIT model+bank pair.

    Round plan §6.5: evolution must explicitly receive the round-start model
    adapter and the parent bank — the editor model is the round's parent
    (A: ``M_F``; B2: the B1-accepted adapter), never an implicit default.
    Resolution order: explicit argument > ``evolution.policy_adapter`` /
    ``evolution.parent_bank`` config keys > the legacy ``initial_bank_ref``
    CLI bank > the empty bank.
    """
    evo = cfg.section("evolution")
    runs_root = cfg.resolve_path(str(cfg.section("execution").get("runs_root", "runs")))
    assert runs_root is not None
    run_dir = runs_root / cfg.campaign_id
    run_dir.mkdir(parents=True, exist_ok=True)
    archive = Archive(run_dir / "evolve" / "archive")

    # One env mechanism wires the adapter to master AND run_panel_mp workers
    # (helper docstring holds the 2026-12-03 事故 rationale).
    _adapter_info = _wire_policy_adapter_env(cfg, policy_adapter)
    policy = build_policy(cfg, device=os.environ.get("RSI_PROPOSER_DEVICE") or None)
    if _adapter_info:
        # build_policy consumed the env: _maybe_load_trained_adapter stamped
        # kind="trained" + content digest into policy.policy_artifact — record
        # it as proof the MASTER policy actually carries the adapter.
        _adapter_info["master_policy_artifact"] = str(getattr(policy, "policy_artifact", ""))
    max_per_domain = evo.get("dev_panel_per_domain")
    selection_role = str(cfg.section("suite").get("selection_role", "harness_select"))
    # Panel parallelism: env override > execution.panel_workers > 1.
    panel_workers = int(
        os.environ.get("RSI_PANEL_WORKERS")
        or cfg.section("execution").get("panel_workers", 1)
        or 1
    )

    # Refactor guide §9: analysis_runner gives the packet REAL action/
    # observation fragments from work_train (evolution's own pool), separate
    # from panel scoring.  Bounded: few tasks, few decisions each, fixed
    # char caps — the proposer reads evidence, not whole trajectories.
    def analysis_runner(bank) -> dict[str, Any]:
        analysis_role = str(cfg.section("suite").get("evolution_role", "work_train"))
        # xiofa/rj7qp postmortem (2026-12-04): E1's analysis pool was the
        # provider's default 64-task work_train slice (task_providers.py
        # ``dev_pool[:64]``), so the serial in-master analysis pass cost 64
        # episodes per generation — overnight-feasible.  In the frozen-panel
        # era ``evolution_role: work_train`` resolves to the FULL 664-task
        # frozen panel, i.e. 664 SERIAL master-process episodes per
        # generation (policy is injected → the parallel routing in run_eval
        # is bypassed): xiofa ground through one SILENTLY for ~11h (parent
        # panel done 18:38 → gen0 proposal 05:42), looking exactly like a
        # hard hang in the logs (only rare provider cache-hit lines), and was
        # misdiagnosed as frozen and killed at gen1; rj7qp replayed the same
        # signature.  NOT a wedge — a geometry bug: 8 generations × 11h serial
        # is infeasible AND indistinguishable from a hang.  Cap it back to
        # E1's geometry; ``RSI_ANALYSIS_MAX_TASKS`` overrides.
        analysis_max = int(os.environ.get("RSI_ANALYSIS_MAX_TASKS") or 64)
        result = run_panel(
            cfg,
            policy=policy,
            bank=bank,
            role=analysis_role,
            seed=cfg.seed,
            campaign_id=f"{cfg.campaign_id}-analysis",
            max_per_domain=analysis_max,
        )
        # capture real steps from the traces via per-task telemetry only —
        # run_panel does not persist traces; the fragment therefore quotes the
        # deterministic render inputs (view digests) plus termination and the
        # component effect summary, which ARE the actor-visible facts.
        from rsi.evolution.outcomes import Outcome, classify_outcome, is_failure_outcome

        failure_cases: list[dict[str, Any]] = []
        success_cases: list[dict[str, Any]] = []
        invalid_cases: list[dict[str, Any]] = []
        # PR-04 (guide §4.3): classified failure windows replace the first-8-
        # steps dump — one error step + its predecessor per mechanism, with
        # event refs the hypothesis can cite.
        from rsi.evolution.failure_windows import failure_windows_from_steps

        failure_windows: list[dict[str, Any]] = []
        for tid, m in result.per_task.items():
            # PR-03 (guide §4.1): unified outcome classification.  The old
            # `value < 1e-9` rule sent AppWorld partial-credit trajectories
            # (value 0.4, strict success False) into the proposer's SUCCESS
            # summary.  component_errors stay a separate reliability signal —
            # they no longer overwrite the task outcome.
            try:
                outcome = classify_outcome(m)
            except ValueError:
                outcome = Outcome.INVALID
            if outcome is Outcome.INVALID:
                invalid_cases.append({"task_id": tid, "reason": "invalid_measurement"})
                continue
            failed = is_failure_outcome(outcome)
            if failed:
                for w in failure_windows_from_steps(
                    task_id=tid,
                    steps=(m.get("steps") or []),
                    terminated_reason=str(m.get("terminated_reason")),
                    value=float(m.get("value") or 0.0),
                    success=bool(m.get("success")),
                    measurement_status=(m.get("details") or {}).get("measurement_status"),
                ):
                    failure_windows.append(w.to_json())
            # Real steps first (guide §9): the proposer must see the actual
            # actions/observations, telemetry only as context.
            step_lines = []
            for s in (m.get("steps") or [])[:8]:
                act = s.get("action") or ""
                obs = s.get("obs_head") or ""
                err = "" if s.get("obs_ok", True) else " [OBS_ERROR]"
                step_lines.append(f"step{s['order']}: {act[:160]} -> {obs[:160]}{err}")
            fragment = (
                f"terminated={m.get('terminated_reason')} value={m.get('value')} "
                f"n_decisions={m.get('n_decisions', 0)} :: "
                + " | ".join(step_lines)
                + f" :: component_effects={result_component_effects(m)}"
            )
            case = {
                "task_id": tid,
                "fragment": fragment[:1400],
                "n_decisions": m.get("n_decisions", 0),
                "error_kind": next(iter(m.get("component_errors") or {}), None),
            }
            (failure_cases if failed else success_cases).append(case)
        failure_cases.sort(key=lambda c: -c["n_decisions"])
        return {
            "failure_cases": failure_cases[:8],
            "success_cases": success_cases[:4],
            "invalid_cases": invalid_cases,
            "failure_windows": failure_windows[:12],
            # rj7qp postmortem provenance: the analysis pool geometry must be
            # auditable (E1 = 64-task slice; the unbounded 664-serial variant
            # is what wedged the round-A formals).
            "analysis_task_budget": analysis_max,
            "analysis_tasks_run": len(result.per_task),
        }

    def result_component_effects(m: dict[str, Any]) -> dict:
        # component effects ride on the per-task record when the loop saved them
        return m.get("component_effects") or {}

    def panel_runner(bank):
        # v4 postmortem (2026-11-13): evolve's spawn-mp panels hung at the
        # banner in ALL FOUR job attempts (evbyz/advuk/7blwo/x4zn0) — including
        # with the vendor import lock and a CPU-only master. The healthy H0
        # eval (irb8r) and every local single-process repro show the serial
        # path is reliable (6-10min/task, 1 GPU). RSI_EVOLVE_PANEL_SERIAL=1
        # forces the serial in-process panel for evolve only; slower but the
        # only topology with four-for-four evidence of not freezing.
        serial_panel = os.environ.get("RSI_EVOLVE_PANEL_SERIAL", "") == "1"
        if panel_workers >= 2 and not serial_panel:
            from rsi.evaluation.parallel import run_panel_mp

            result = run_panel_mp(
                cfg,
                bank_ref=str(bank.root),
                role=selection_role,
                seed=cfg.seed,
                max_per_domain=int(max_per_domain) if max_per_domain else None,
                workers=panel_workers,
                require_gpu=True,
            )
        else:
            result = run_panel(
                cfg,
                policy=policy,
                bank=bank,
                role=selection_role,
                seed=cfg.seed,
                max_per_domain=int(max_per_domain) if max_per_domain else None,
            )
        scores: dict[str, dict[str, float]] = {}
        # PR-03 (guide §4.1/4.2): EVAL_INVALID records must be rejected
        # explicitly, not folded into scores as a 0.0 "method failure".
        invalid_records: dict[str, dict[str, Any]] = {}
        for rec in result.records:
            meta = dict(rec.details) if isinstance(rec.details, dict) else {}
            status = str(meta.get("measurement_status") or "VALID").upper()
            if status in ("EVAL_INVALID", "INVALID"):
                invalid_records[rec.task_id] = {
                    "error_kind": meta.get("error_kind"),
                    "metric_name": rec.metric_name,
                }
                continue
            scores.setdefault(rec.domain, {})[rec.task_id] = rec.value
        # PR-5 (audit §5.1): the packet previously received only value/termin-
        # ation with trigger_stats stubbed to {} — the proposer's "evidence"
        # was just a failure label plus a canned hint.  Pass the real per-task
        # telemetry through: decisions, wall time, scorer metric identity,
        # partial credit and component errors, so diagnose/build_packet can
        # quote concrete fragments instead of inventing mechanisms.
        per_task = {
            tid: {
                "value": meta["value"],
                "metric_name": meta.get("metric_name"),
                "success": meta.get("success"),
                "partial_test_pass_rate": (meta.get("details") or {}).get("partial_test_pass_rate"),
                "measurement_status": (meta.get("details") or {}).get("measurement_status"),
                "terminated_reason": meta["terminated_reason"],
                "n_decisions": meta.get("n_decisions", 0),
                "wall_ms": meta.get("wall_ms", 0.0),
                "component_errors": meta.get("component_errors") or {},
                "steps": meta.get("steps") or [],
            }
            for tid, meta in result.per_task.items()
        }
        digests = {meta["policy_digest"] for meta in result.per_task.values()}
        component_errors = {
            tid: meta.get("component_errors")
            for tid, meta in result.per_task.items()
            if meta.get("component_errors")
        }
        return {
            "scores": scores,
            "per_task": per_task,
            "cost": result.costs.to_json(),
            "protocol_ok": result.costs.infra_failures == 0 and not invalid_records,
            "budget_ok": True,
            "component_errors": component_errors,
            "invalid_records": invalid_records,
            "error_rate": (len(component_errors) / max(1, len(result.per_task))) if component_errors else 0.0,
            "policy_digest": (
                next(iter(digests)) if len(digests) == 1 else policy.policy_artifact.policy_id
            ),
        }

    # Collect known task ids for the anti-task-id-constant audit.
    known_ids: list[str] = []
    from rsi.environments.registry import global_registry

    registry = global_registry()
    for domain in cfg.section("suite").get("domains") or []:
        provider = registry.get(domain).task_provider_factory()
        known_ids.extend(t.task_id for t in provider.public_tasks("harness_select"))
        known_ids.extend(t.task_id for t in provider.public_tasks("work_train"))

    _effective_bank_ref = initial_bank_ref or parent_bank or str(evo.get("parent_bank", "") or "") or None
    initial_bank = load_bank_ref(_effective_bank_ref) if _effective_bank_ref else load_empty_bank()
    # Round plan 20261202 §3.1: the A-line search is capped at 144 episodes —
    # the separate analysis pass would re-roll the parent on a second panel
    # and blow the cap.  An EMPTY suite.evolution_role disables the analysis
    # runner (the packet still quotes REAL action/observation steps from the
    # panel's per-task telemetry via _fragments_from_per_task).  Legacy
    # configs keep their work_train analysis unchanged.
    _analysis_role = str(cfg.section("suite").get("evolution_role", "work_train") or "").strip()
    # Evidence-contract mode (2026-12-03): "enforce" = PR-04 §4.3 prose gate
    # rejects the candidate before materialization; "e1_salvage" = E1's
    # actual 11-05 mechanism (the contract did not exist until 0c6830f on
    # 11-07 — E1's bare envelopes were coercion-salvaged with an empty
    # hypothesis and evaluated ungated).  Salvage stamps honest provenance
    # on the candidate instead of fabricating fields.
    evidence_contract_mode = str(evo.get("evidence_contract", "enforce") or "enforce").strip()
    if evidence_contract_mode not in ("enforce", "e1_salvage"):
        raise ValueError(
            f"evolution.evidence_contract must be enforce|e1_salvage, got {evidence_contract_mode!r}"
        )
    search = EvolutionSearch(
        proposer=_build_proposer(cfg, policy),
        archive=archive,
        panel_runner=panel_runner,
        analysis_runner=analysis_runner if _analysis_role else None,
        packet_builder=build_packet,
        budgets=EvolutionBudgets(
            max_generations=int(evo.get("max_generations", 8)),
            candidates_per_generation=int(evo.get("candidates_per_generation", 2)),
            max_candidate_evaluations=int(evo.get("max_candidate_evaluations", 16)),
            plateau_patience=int(evo.get("plateau_patience", 3)),
            # PR-04 (guide §11.1): the field existed on EvolutionBudgets but
            # was never wired from YAML — repairs were silently unlimited-by-
            # default while configs believed they had set 1.
            max_candidate_repairs=int(evo.get("max_candidate_repairs", 2)),
        ),
        parent_bank_root=initial_bank.root if _effective_bank_ref else None,
        candidates_root=run_dir / "candidates",
        known_task_ids=known_ids,
        seed_mode=str(evo.get("seed_mode", "empty_each_round")),
        evidence_contract=evidence_contract_mode,
    )
    result = search.run()
    payload = result.to_json()
    payload["command"] = "evolve"
    payload["config_digest"] = cfg.digest()
    # Round plan §6.5 provenance: WHICH model and parent bank this evolution
    # ran on — the round pipeline reads these to lock the round manifest.
    payload["policy_adapter"] = _adapter_info
    payload["parent_bank_ref"] = _effective_bank_ref or ""
    payload["parent_bank_digest"] = initial_bank.bank_digest
    payload["editor_policy_digest"] = policy.policy_artifact.policy_id
    payload["evidence_contract"] = evidence_contract_mode
    # Round-B2 §4.3.1 provenance: which standing candidate constraints were in
    # force for this search (echoed verbatim from the config into the result).
    _pc = evo.get("proposer_constraints") or []
    payload["proposer_constraints"] = (
        [_pc] if isinstance(_pc, str) else [str(c) for c in _pc]
    )
    out = run_dir / "evolve" / "evolve_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), "utf-8")
    if result.champion is not None:
        champion_ref = {
            "bank_dir": str(result.champion.bank_dir),
            "bank_digest": result.champion.bank_digest,
            "candidate_id": result.champion.candidate_id,
            "hypothesis": result.champion.hypothesis,
        }
        champ_path = run_dir / "evolve" / "champion.json"
        champ_path.write_text(json.dumps(champion_ref, indent=2, sort_keys=True), "utf-8")
        payload["champion_ref"] = str(champ_path)
    payload["result_path"] = str(out)
    return payload
