#!/usr/bin/env python3
"""Collect decision-pre probe prefix candidates (WebShop round B1, plan §4.1).

Runs the BASE model (M_0) with the RESIDUAL bank R_1 on the frozen
``probe_dev`` panel and dumps, for every decision point, the pre-decision
public view (events[:public_event_end], public-JSON form) plus the student's
recorded prompt/action token ids.  These records are the probe's prefix
candidates: the recorded sampled action is the PLAIN-side first proposal
(same prompt reuses the same output), the probe's guided side re-renders the
same view with the overlay bank and samples once more.

Fail-closed: legacy records without ``public_event_end`` are skipped and
counted (never reconstructed heuristically).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))


def main() -> int:
    from rsi.config import load_config
    from rsi.environments.registry import global_registry
    from rsi.evaluation.task_resolver import TaskResolver, install_materialize_task_id
    from rsi.harness.loader import load_bank_ref
    from rsi.providers.factory import build_policy
    from rsi.runtime.factory import build_runtime_parts
    from rsi.runtime.loop import MinimalLoop

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--bank", required=True, help="residual bank dir (student rollout view)")
    ap.add_argument("--panel", default="",
                    help="frozen round panels JSON (required unless --tasks-json is given)")
    ap.add_argument("--panel-name", default="probe_dev")
    ap.add_argument("--tasks-json", default="",
                    help="explicit task list (bare [ids] or {\"task_ids\": [...]}) — overrides --panel/--panel-name; "
                         "with --n-shards the list is sliced deterministically for multi-process sharding")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-episodes", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary-out", default="",
                    help="optional per-episode ending jsonl (task_id, purchased, ended_by_finish, n_decisions, seconds)")
    ap.add_argument("--seed-namespace", default="roundb-webshop-probe")
    args = ap.parse_args()
    if not args.tasks_json and not args.panel:
        ap.error("either --tasks-json or --panel must be given")

    cfg = load_config(args.config)
    parts = build_runtime_parts(cfg.section("runtime"))
    budgets, sampling, context_policy = parts.budgets, parts.sampling, parts.context_policy

    bank = load_bank_ref(args.bank)
    print(f"bank digest: {bank.bank_digest[:16]} components={[c.manifest.id for c in bank.components]}")

    if args.tasks_json:
        raw = json.loads(Path(args.tasks_json).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            ids = raw["task_ids"] if "task_ids" in raw else raw["hard_task_ids"]
        else:
            ids = raw
        all_ids = [str(t) for t in ids]
        if args.n_shards > 1:
            if args.shard < 0 or args.shard >= args.n_shards:
                raise SystemExit(f"FATAL: --shard {args.shard} outside [0,{args.n_shards})")
            all_ids = all_ids[args.shard :: args.n_shards]
            print(f"shard {args.shard}/{args.n_shards}: {len(all_ids)} tasks")
        task_ids = all_ids[: args.max_episodes]
        print(f"explicit task list: {len(all_ids)} tasks, using {len(task_ids)}")
    else:
        panels = json.loads(Path(args.panel).read_text(encoding="utf-8"))
        panel = panels["panels"].get(args.panel_name)
        if not panel:
            raise SystemExit(f"FATAL: panel {args.panel_name!r} missing from {args.panel}")
        task_ids = list(panel["task_ids"])[: args.max_episodes]
        print(f"panel {args.panel_name}: {len(panel['task_ids'])} tasks, using {len(task_ids)}")

    domain = "webshop"
    device = args.device
    policy = build_policy(cfg, device=device)
    print("policy ready", flush=True)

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
    n_finish_sampled = 0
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
            if sum_fh is not None:
                from rsi.contracts.action import Finish as _Finish

                _last_action = None
                for _ev in reversed(events):
                    if getattr(_ev, "action", None) is not None:
                        _last_action = _ev.action
                        break
                # Truth recovery (2026-12-04 census post-mortem, doc iteration
                # 16): ``final_artifact`` is ALWAYS a non-None ArtifactRef —
                # webshop_env.final_artifact() writes the scorer record and
                # returns a ref unconditionally — so ``is not None`` meant
                # every episode was labelled purchased and every finish
                # ending was hidden.  ``bought`` in the official
                # final_artifact.json is the only authoritative purchase
                # signal (env done fired = official click[buy now]); a Finish
                # ending never lands in the official ``actions`` list (the
                # Finish path returns before _actions.append), so the executed
                # Finish action on the trace is the ending signal.
                _purchased = False
                _artifact_missing = False
                _artifact_path = getattr(result.final_artifact, "path", None)
                if _artifact_path:
                    try:
                        with open(_artifact_path, encoding="utf-8") as _af:
                            _purchased = bool(json.load(_af).get("bought"))
                    except Exception:
                        _artifact_missing = True
                else:
                    _artifact_missing = True
                sum_fh.write(json.dumps({
                    "task_id": tid,
                    "purchased": _purchased,
                    "ended_by_finish": isinstance(_last_action, _Finish),
                    "artifact_truth_missing": _artifact_missing,
                    "n_decisions": len(result.trace.decisions),
                    "seconds": round(time.time() - t0, 1),
                    "shard": args.shard,
                }, ensure_ascii=False) + "\n")
                sum_fh.flush()
            for di, dec in enumerate(result.trace.decisions):
                end = int(getattr(dec, "public_event_end", -1))
                if end < 0:
                    n_legacy += 1
                    continue
                sampled = getattr(dec, "sampled_action_token_ids", ())
                prompt_ids = list(getattr(dec, "student_prompt_token_ids", ()) or ())
                events_json = [events[i].to_json() for i in range(min(end, len(events)))]
                # The decision's OWN event (the one its processing pushed at
                # index ``end``): executed tool/finish events carry action,
                # veto/parse-fail/budget events carry action=None.  Fork-B
                # full-episode replay needs it because the per-decision
                # prefixes stop BEFORE the last decision's own event.
                own_ev = events[end].to_json() if 0 <= end < len(events) else None
                rec = {
                    "task_id": tid,
                    "domain": domain,
                    "group_id": getattr(task, "group_id", ""),
                    "episode_id": str(getattr(dec, "episode_id", "")),
                    "decision_index": int(getattr(dec, "decision_index", di)),
                    "public_event_end": end,
                    "remaining_actions_at_decision": int(
                        (dec.extra or {}).get("remaining_actions_at_decision", -1)
                    ),
                    "events": events_json,
                    "own_event": own_ev,
                    # the trigger selector reads candidate["view"]; it IS the
                    # frozen prefix's public events in serialized form — the
                    # overlay predicate handles this dict shape duck-typed.
                    "view": {"task_id": tid, "events": events_json},
                    "student_prompt_token_ids": prompt_ids,
                    "sampled_action_token_ids": list(sampled or ()),
                    # NOTE: DecisionRecord.executed_action_text is only set when
                    # a bank component REWROTE the proposal (loop: eff.action is
                    # not None) — None means "sampled == executed", NOT "nothing
                    # executed".  Replay must derive executed actions from the
                    # event stream, never from this field.
                    "executed_action_text": getattr(dec, "executed_action_text", None),
                    "extra": {k: v for k, v in (dec.extra or {}).items()
                              if isinstance(v, (str, int, float, bool, list, dict))},
                    "bank_digest": bank.bank_digest,
                    "manifest_digest": manifest_digest,
                    "collect_seed": args.seed,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_records += 1
            print(
                f"[collect] {tid}: {len(result.trace.decisions)} decisions "
                f"({time.time() - t0:.1f}s, purchased={_purchased})"
                + (" ARTIFACT_TRUTH_MISSING" if _artifact_missing else ""),
                flush=True,
            )
    if sum_fh is not None:
        sum_fh.close()
        _rows = [json.loads(l) for l in Path(args.summary_out).read_text(encoding="utf-8").splitlines() if l.strip()]
        _p = sum(1 for r in _rows if r["purchased"])
        _f = sum(1 for r in _rows if r["ended_by_finish"])
        print(f"summary: episodes={len(_rows)} purchased={_p} ended_by_finish={_f} -> {args.summary_out}")
    print(
        json.dumps(
            {
                "out": str(out),
                "episodes": n_episodes_done,
                "records": n_records,
                "legacy_skipped": n_legacy,
                "finish_sampled_note": "count finish proposals via analysis, not here",
            },
            indent=2,
        )
    )
    if n_records == 0:
        print("FATAL: no probe candidates collected", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
