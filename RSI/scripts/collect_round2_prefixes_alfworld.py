#!/usr/bin/env python3
"""Collect decision-pre prefixes for the round-B2 §8 shadow replay (ALFWorld).

Runs M_1 (round-B1 trained C adapter via ``RSI_POLICY_ADAPTER``) with the
MINIMAL bank on the frozen ``probe_dev`` panel (32 tasks, seed 42) and dumps,
for every decision point, the pre-decision public view — task JSON, tool
catalog, the public event history as JSON, and the remaining budget — plus
the frozen proposal / finish intent taken from the decision's own event.

View reconstruction is EXACT, not heuristic: with the minimal bank the loop
builds the decision-pre view deterministically as
``PublicView(task, catalog, tuple(events[:public_event_end]), remaining)``
(src/rsi/runtime/loop.py: the view is constructed BEFORE apply_before_model,
and the minimal bank has no before_model hooks, so apply is identity).  Every
recorded view is bit-verified at collect time by recomputing
``view_digest(view, policy=parts.context_policy)`` and asserting equality with
the decision's recorded ``public_view_digest`` — a mismatch skips the record
(fail-closed, counted) instead of silently trusting the reconstruction.

Fail-closed elsewhere too: legacy records without ``public_event_end`` are
skipped and counted; decisions whose own event carries no parseable action
(veto / parse-fail) are still emitted, with ``proposal: null`` (the §8 replay
driver handles null-proposal rows by scoring the before_model features only).

Summary rows carry NO win truth — the ALFWorld actor side does not know the
engine's ``won`` state (the scorer re-executes elsewhere); the collector is a
prefix source, not an evaluation.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))

MINIMAL_BANK = "banks/empty"
M1_EXPORT = "runs/round_b1_27b_20261202_r1_armc/train/export"
M1_POLICY_ID_PREFIX = "02956416"
MINIMAL_DIGEST_PREFIX = "1beba6d6"


def _event_from_json(d: dict) -> "Event":  # noqa: F821
    from rsi.contracts.action import Finish, ToolCall
    from rsi.contracts.events import CostRecord, Event, EventKind, Visibility
    from rsi.contracts.observation import Observation

    action = None
    aj = d.get("action")
    if isinstance(aj, dict):
        if aj.get("type") == "finish":
            action = Finish(answer=aj.get("answer"), artifact_refs=tuple(aj.get("artifact_refs") or ()))
        elif aj.get("type") == "tool_call":
            action = ToolCall(name=aj["name"], arguments=dict(aj.get("arguments") or {}))
        else:
            raise ValueError(f"unknown action type in event json: {aj!r}")
    obs = None
    oj = d.get("observation")
    if isinstance(oj, dict):
        # to_public_dict drops provenance/cost — rebuilt observation keeps the
        # content surface the §8 features and bank components actually read.
        obs = Observation(
            content=str(oj.get("content") or ""),
            ok=bool(oj.get("ok", True)),
            error_kind=oj.get("error_kind"),
            structured=dict(oj.get("structured") or {}),
        )
    return Event(
        event_id=d["event_id"],
        order=int(d["order"]),
        component_id=d.get("component_id", "h0"),
        event_kind=EventKind(d["event_kind"]),
        pre_state_digest=d.get("pre_state_digest", ""),
        post_state_digest=d.get("post_state_digest", ""),
        action=action,
        observation=obs,
        visibility=Visibility(d.get("visibility", "student")),
        effect_type=d.get("effect_type", "none"),
        information_provenance=tuple(d.get("information_provenance") or ()),
        cost=CostRecord(**(d.get("cost") or {})),
        data=dict(d.get("data") or {}),
    )


def main() -> int:
    from rsi.config import load_config
    from rsi.environments.registry import global_registry
    from rsi.evaluation.task_resolver import TaskResolver, install_materialize_task_id
    from rsi.harness.component import PublicView
    from rsi.harness.loader import load_bank_ref
    from rsi.providers.factory import build_policy
    from rsi.runtime.context import view_digest
    from rsi.runtime.factory import build_runtime_parts
    from rsi.runtime.loop import MinimalLoop

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--bank", default=MINIMAL_BANK, help="collector-side bank (default minimal)")
    ap.add_argument("--panel", default="data/splits/round_20261202_alfworld_split.json")
    ap.add_argument("--panel-name", default="probe_dev")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-episodes", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary-out", default="")
    ap.add_argument("--seed-namespace", default="roundb2-alfworld-prefix")
    args = ap.parse_args()

    cfg = load_config(args.config)
    parts = build_runtime_parts(cfg.section("runtime"))
    budgets, sampling, context_policy = parts.budgets, parts.sampling, parts.context_policy

    bank = load_bank_ref(args.bank)
    assert bank.bank_digest.startswith(MINIMAL_DIGEST_PREFIX), (
        f"collector bank must be MINIMAL ({MINIMAL_DIGEST_PREFIX}), got {bank.bank_digest}"
    )
    print(f"bank digest: {bank.bank_digest[:16]} components={[c.manifest.id for c in bank.components]}")

    import os

    adapter_env = os.environ.get("RSI_POLICY_ADAPTER") or ""
    assert adapter_env == M1_EXPORT, f"RSI_POLICY_ADAPTER must be the M_1 export: {adapter_env!r}"

    panel_path = Path(args.panel)
    if not panel_path.is_absolute():
        panel_path = RSI_ROOT / panel_path
    split = json.loads(panel_path.read_text(encoding="utf-8"))
    roles = {a["role"]: a["task_ids"] for a in split["manifests"]["alfworld"]["assignments"]}
    panel_ids = roles.get(args.panel_name)
    if not panel_ids:
        raise SystemExit(f"FATAL: role {args.panel_name!r} missing from {panel_path}")
    all_ids = list(panel_ids)
    if args.n_shards > 1:
        if args.shard < 0 or args.shard >= args.n_shards:
            raise SystemExit(f"FATAL: --shard {args.shard} outside [0,{args.n_shards})")
        all_ids = all_ids[args.shard :: args.n_shards]
    task_ids = all_ids[: args.max_episodes]
    print(f"panel {args.panel_name}: {len(panel_ids)} tasks, shard {args.shard}/{args.n_shards} using {len(task_ids)}")

    policy = build_policy(cfg, device=args.device)
    pol_id = str(policy.policy_artifact.policy_id)
    assert pol_id.startswith(M1_POLICY_ID_PREFIX), f"policy is not M_1 export: {pol_id}"
    print("policy ready (M_1):", pol_id[:16], flush=True)

    domain = "alfworld"
    registry = global_registry()
    bundle = registry.get(domain)
    provider = install_materialize_task_id(bundle.task_provider_factory())
    resolver = TaskResolver(cfg)
    manifest_digest = resolver.manifest_digest(domain)
    print(f"manifest digest: {manifest_digest[:16]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_records = 0
    n_legacy = 0
    n_gate_fail = 0
    n_no_action = 0
    n_episodes_done = 0
    sum_fh = Path(args.summary_out).open("w", encoding="utf-8") if args.summary_out else None
    with out.open("w", encoding="utf-8") as fh:
        for tid in task_ids:
            task = provider.materialize_task_id(tid)
            env = bundle.adapter_factory()
            loop = MinimalLoop(
                env=env,
                policy=policy,
                bank=bank,
                budgets=budgets,
                sampling=sampling,
                context_policy=context_policy,
                campaign_id=f"{args.seed_namespace}-{args.seed}",
                seed_namespace=args.seed_namespace,
            )
            t0 = time.time()
            try:
                result = loop.run_episode(task, args.seed)
            finally:
                env.close()
            n_episodes_done += 1
            events = result.trace.events
            catalog = env.tool_catalog()
            task_payload = {
                "task_id": task.task_id,
                "domain": task.domain,
                "instruction": task.instruction,
                "group_id": task.group_id,
                "metadata": dict(task.metadata),
            }
            ep_decisions = 0
            ep_records = 0
            ep_gate_fail = 0
            ended_by_finish = False
            for di, dec in enumerate(result.trace.decisions):
                end = int(getattr(dec, "public_event_end", -1))
                if end < 0:
                    n_legacy += 1
                    continue
                own_ev = events[end] if 0 <= end < len(events) else None
                if own_ev is None:
                    n_gate_fail += 1
                    ep_gate_fail += 1
                    continue
                if getattr(own_ev, "action", None) is not None and own_ev.action.__class__.__name__ == "Finish":
                    ended_by_finish = True
                history_json = [events[i].to_json() for i in range(min(end, len(events)))]
                try:
                    history_objs = [_event_from_json(d) for d in history_json]
                except Exception as e:  # fail-closed: unrebuildable prefix
                    print(f"[collect] {tid} d{di}: event rebuild failed ({e}) — skipped", flush=True)
                    n_gate_fail += 1
                    ep_gate_fail += 1
                    continue
                remaining = int((dec.extra or {}).get("remaining_actions_at_decision", -1))
                view = PublicView(
                    task=task,
                    tool_catalog=catalog,
                    history=tuple(history_objs),
                    remaining_action_budget=remaining if remaining >= 0 else len(history_objs),
                )
                recomputed = view_digest(view, policy=context_policy)
                if recomputed != str(getattr(dec, "public_view_digest", "")):
                    print(f"[collect] {tid} d{di}: view digest MISMATCH "
                          f"(recomputed {recomputed[:12]} != recorded {str(dec.public_view_digest)[:12]}) — skipped",
                          flush=True)
                    n_gate_fail += 1
                    ep_gate_fail += 1
                    continue
                # frozen proposal / finish intent from the decision's OWN event
                # (the model_proposal/finish event pushed at index `end`).
                act = getattr(own_ev, "action", None)
                if act is None:
                    proposal_payload = None
                    finish_payload = None
                    n_no_action += 1
                else:
                    aj = act.to_json()
                    if aj.get("type") == "finish":
                        # constructor-form payloads (shadow loaders rebuild via
                        # Finish(answer=..., artifact_refs=...), no from_json).
                        proposal_payload = None
                        finish_payload = {"answer": aj.get("answer"), "artifact_refs": list(aj.get("artifact_refs") or ())}
                    else:
                        proposal_payload = {"name": aj["name"], "arguments": dict(aj.get("arguments") or {})}
                        finish_payload = None
                rec = {
                    "task_id": tid,
                    "domain": domain,
                    "group_id": task.group_id,
                    "episode_id": str(getattr(dec, "episode_id", "")),
                    "decision_index": int(getattr(dec, "decision_index", di)),
                    "public_event_end": end,
                    "remaining_action_budget": remaining if remaining >= 0 else len(history_objs),
                    "view": {
                        "task": task_payload,
                        "tool_catalog": [dataclasses.asdict(t) for t in catalog],
                        "history": history_json,
                        "remaining_action_budget": remaining if remaining >= 0 else len(history_objs),
                    },
                    "proposal": proposal_payload,
                    "finish": finish_payload,
                    "policy_digest": str(getattr(dec, "policy_digest", "")),
                    "bank_digest": bank.bank_digest,
                    "manifest_digest": manifest_digest,
                    "collect_seed": args.seed,
                    "shard": args.shard,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_records += 1
                ep_records += 1
                ep_decisions += 1
            if sum_fh is not None:
                sum_fh.write(json.dumps({
                    "task_id": tid,
                    "n_decisions": ep_decisions,
                    "n_records": ep_records,
                    "n_gate_fail": ep_gate_fail,
                    "ended_by_finish": ended_by_finish,
                    "seconds": round(time.time() - t0, 1),
                    "shard": args.shard,
                }, ensure_ascii=False) + "\n")
                sum_fh.flush()
            print(f"[collect] {tid}: {ep_decisions} decisions -> {ep_records} records "
                  f"({time.time() - t0:.1f}s, gate_fail={ep_gate_fail}, finish={ended_by_finish})", flush=True)
    if sum_fh is not None:
        sum_fh.close()
    print(json.dumps({
        "out": str(out),
        "episodes": n_episodes_done,
        "records": n_records,
        "legacy_skipped": n_legacy,
        "gate_fail_skipped": n_gate_fail,
        "no_action_records": n_no_action,
    }, indent=2))
    if n_records == 0:
        print("FATAL: no prefixes collected", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
