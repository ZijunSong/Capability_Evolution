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
    ap.add_argument("--panel", required=True, help="frozen round panels JSON")
    ap.add_argument("--panel-name", default="probe_dev")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-episodes", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-namespace", default="roundb-webshop-probe")
    args = ap.parse_args()

    cfg = load_config(args.config)
    parts = build_runtime_parts(cfg.section("runtime"))
    budgets, sampling, context_policy = parts.budgets, parts.sampling, parts.context_policy

    bank = load_bank_ref(args.bank)
    print(f"residual bank digest: {bank.bank_digest[:16]} components={[c.manifest.id for c in bank.components]}")

    panels = json.loads(Path(args.panel).read_text(encoding="utf-8"))
    panel = panels["panels"].get(args.panel_name)
    if not panel:
        raise SystemExit(f"FATAL: panel {args.panel_name!r} missing from {args.panel}")
    task_ids = list(panel["task_ids"])[: args.max_episodes]
    print(f"panel {args.panel_name}: {len(panel['task_ids'])} tasks, using {len(task_ids)}")

    domain = "webshop"
    device = "cuda:0"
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
            for di, dec in enumerate(result.trace.decisions):
                end = int(getattr(dec, "public_event_end", -1))
                if end < 0:
                    n_legacy += 1
                    continue
                sampled = getattr(dec, "sampled_action_token_ids", ())
                prompt_ids = list(getattr(dec, "student_prompt_token_ids", ()) or ())
                events_json = [events[i].to_json() for i in range(min(end, len(events)))]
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
                    # the trigger selector reads candidate["view"]; it IS the
                    # frozen prefix's public events in serialized form — the
                    # overlay predicate handles this dict shape duck-typed.
                    "view": {"task_id": tid, "events": events_json},
                    "student_prompt_token_ids": prompt_ids,
                    "sampled_action_token_ids": list(sampled or ()),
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
                f"({time.time() - t0:.1f}s, purchased={result.final_artifact is not None})",
                flush=True,
            )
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
