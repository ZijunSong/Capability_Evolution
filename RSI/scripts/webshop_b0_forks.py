#!/usr/bin/env python3
"""WebShop B0 P1 fork instrument: what would a vetoed finish have scored?

(plan v2 §4.1 P1; doc webshop_b0_round_probe_20261205.md §四)

Input: the decision records dumped by ``collect_round_probe_prefixes.py`` for
the W1-only (R) collection run — every decision carries the public event
prefix and the verbatim ``sampled_action_token_ids``.  A **finish proposal**
is a record whose sampled ids decode to a ``Finish`` action while
``executed_action_text`` is None (nothing was executed — the runtime's
before_finish veto fired instead; confirmed by a later decision's prefix
containing a ``finish blocked:`` feedback event).

Two forks per selected proposal, both from a FRESH adapter of the same frozen
environment (audit rule: independent recompute, no snapshot hand-off):

- **fork A** — replay the recorded prefix (reset + every executed action,
  each observation byte-compared against the recorded event stream), then
  submit the sampled Finish verbatim → ``final_artifact`` → official
  ``WebShopScorer.evaluate``.  This is the outcome the veto prevented.
- **fork B** — replay the FULL recorded episode the same way → official
  recompute of the episode's outcome; cross-checked against the collector's
  summary row (``bought`` from the official final_artifact).

Also reports the continuation cost after each veto (executed actions and
further vetoes until episode end).

Fail-closed: decode/parse failures, replay observation mismatches, manifest
identity drift, or a missing summary row are recorded as problems and mark
the fork invalid — nothing is silently dropped.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))

PRE_REGISTERED = {
    "max_forks": 24,
    "min_tasks": 8,
    "scheme": "replay-prefix + verbatim proposal (fork A) / full replay (fork B), fresh adapter each, official scorer",
}


def _decode(tok, ids: list[int]) -> str:
    return tok.decode([int(i) for i in ids], skip_special_tokens=True)


def _load_records(fp: str) -> list[dict]:
    recs = []
    with open(fp, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def _group_episodes(recs: list[dict]) -> dict:
    eps: dict = {}
    for r in recs:
        key = (r["task_id"], int(r.get("collect_seed", -1)), str(r.get("episode_id", "")))
        eps.setdefault(key, []).append(r)
    for key in eps:
        eps[key].sort(key=lambda r: int(r["decision_index"]))
    return eps


def _executed_events(prefix_events: list[dict]) -> list[dict]:
    return [ev for ev in prefix_events if ev.get("action") is not None]


def _veto_evidence(ep_records: list[dict], decision_index: int) -> dict:
    """A later decision's prefix must contain the veto feedback event."""
    for r in ep_records:
        if int(r["decision_index"]) <= decision_index:
            continue
        for ev in r["events"]:
            if ev.get("action") is not None:
                continue
            obs = ev.get("observation") or {}
            content = str(obs.get("content", ""))
            if content.startswith("finish blocked"):
                return {
                    "found": True,
                    "in_decision_index": int(r["decision_index"]),
                    "event_order": ev.get("order"),
                    "block_reason": content[len("finish blocked:"):].strip()[:200],
                }
    return {"found": False, "in_decision_index": None, "event_order": None, "block_reason": None}


def _replay(adapter, events_ref: list[dict], executed_texts: list[str], problems: list[str],
            fork_label: str, *, tail_unverified_ok: bool = False) -> dict:
    """Replay executed actions; byte-compare each observation with the
    recorded executed-event stream (aligned one-to-one in order).

    ``tail_unverified_ok``: the recorded prefix can only cover executed
    events up to the last decision's prompt — any remaining replay steps
    (the final decision's own action) are executed without a recorded
    counterpart and reported as unverified tail steps instead of a failure.
    """
    expected = _executed_events(events_ref)
    n_verify = len(expected)
    if n_verify > len(executed_texts):
        problems.append(
            f"{fork_label}: executed-event count mismatch "
            f"(recorded prefix has {n_verify} executed events, records give {len(executed_texts)} executed actions)"
        )
        return {"ok": False, "n_actions": 0, "n_verified": 0, "n_unverified_tail": 0}
    from rsi.contracts.action import ToolCall, parse_action

    checked = 0
    for i, (ev, text) in enumerate(zip(expected, executed_texts)):
        try:
            action = parse_action(text)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{fork_label}: replay action {i} failed to parse ({e!r}): {text[:120]!r}")
            return {"ok": False, "n_actions": i, "n_verified": checked, "n_unverified_tail": 0}
        if not isinstance(action, ToolCall):
            problems.append(f"{fork_label}: replay action {i} is not a ToolCall: {type(action).__name__}")
            return {"ok": False, "n_actions": i, "n_verified": checked, "n_unverified_tail": 0}
        step = adapter.step(action)
        obs_json = ev.get("observation") or {}
        want = str(obs_json.get("content", ""))
        got = step.observation.content if step.observation is not None else ""
        if got != want:
            problems.append(
                f"{fork_label}: observation mismatch at replay step {i} "
                f"(action {action.name}): recorded={want[:120]!r} replayed={got[:120]!r}"
            )
            return {"ok": False, "n_actions": i + 1, "n_verified": checked, "n_unverified_tail": 0}
        checked += 1
    n_tail = 0
    if len(executed_texts) > n_verify:
        if not tail_unverified_ok:
            problems.append(
                f"{fork_label}: {len(executed_texts) - n_verify} replay steps beyond the recorded prefix "
                "(tail_unverified_ok=False)"
            )
            return {"ok": False, "n_actions": checked, "n_verified": checked, "n_unverified_tail": 0}
        for text in executed_texts[n_verify:]:
            try:
                action = parse_action(text)
            except Exception as e:  # noqa: BLE001
                problems.append(f"{fork_label}: tail action failed to parse ({e!r}): {text[:120]!r}")
                return {"ok": False, "n_actions": checked + n_tail, "n_verified": checked, "n_unverified_tail": n_tail}
            adapter.step(action)
            n_tail += 1
    return {"ok": True, "n_actions": len(executed_texts), "n_verified": checked, "n_unverified_tail": n_tail}


def _score(bundle, provider, task_id: str, adapter, submit_finish=None) -> dict:
    """Score the adapter's final artifact.  ``submit_finish`` (fork A): the
    VERBATIM parsed proposal is stepped first — the outcome the veto prevented.
    fork B passes None: the replay already ended the way the recorded episode
    ended, so the artifact is taken as-is (no extra Finish is invented)."""
    if submit_finish is not None:
        adapter.step(submit_finish)
    artifact = adapter.final_artifact()
    record = bundle.scorer_factory().evaluate(artifact, provider.private_ref(task_id))
    det = record.details or {}
    return {
        "value": record.value,
        "success": bool(record.success),
        "purchased": bool(det.get("purchased")),
        "raw_reward": det.get("raw_reward"),
        "harsh_success": bool(det.get("harsh_success")),
    }


def _fork_outcome(bundle, provider, task, adapter, events_ref, executed_texts, problems,
                  fork_label, *, submit_finish=None) -> dict:
    rep = _replay(adapter, events_ref, executed_texts, problems, fork_label,
                  tail_unverified_ok=submit_finish is None)
    if not rep["ok"]:
        return {"replay": rep, "scored": False, "scorer": None}
    score = _score(bundle, provider, task.task_id, adapter, submit_finish=submit_finish)
    return {"replay": rep, "scored": True, "scorer": score}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="runtime config (identity: manifest digest)")
    ap.add_argument("--records", required=True, help="collector decision records jsonl")
    ap.add_argument("--summary", required=True, help="collector per-episode summary jsonl")
    ap.add_argument("--tokenizer", required=True, help="model dir for decoding sampled ids")
    ap.add_argument("--max-forks", type=int, default=PRE_REGISTERED["max_forks"])
    ap.add_argument("--min-tasks", type=int, default=PRE_REGISTERED["min_tasks"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from rsi.config import load_config
    from rsi.environments.registry import global_registry
    from rsi.evaluation.task_resolver import TaskResolver, install_materialize_task_id
    from rsi.harness.loader import load_bank_ref

    cfg = load_config(args.config)
    resolver = TaskResolver(cfg)
    manifest_digest = resolver.manifest_digest("webshop")

    recs = _load_records(args.records)
    eps = _group_episodes(recs)
    summary_rows = {}
    with open(args.summary, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                summary_rows[row["task_id"]] = row

    bank_digests = sorted({str(r.get("bank_digest", "")) for r in recs})
    print(json.dumps({
        "records": len(recs), "episodes": len(eps), "bank_digests": bank_digests,
        "manifest_digest": manifest_digest[:16],
    }, indent=2))

    problems: list[str] = []
    for r in recs:
        if str(r.get("manifest_digest", "")) != manifest_digest:
            problems.append(
                f"manifest digest drift: record {r['task_id']}#{r['decision_index']} has "
                f"{str(r.get('manifest_digest', ''))[:16]} != resolver {manifest_digest[:16]}"
            )
    if len(bank_digests) != 1:
        problems.append(f"records span multiple bank digests: {bank_digests}")

    # ---- decode proposals, find vetoed finish forks --------------------
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    candidates = []
    n_decode_fail = 0
    n_finish_proposals = 0
    for (tid, seed, eid), ep_records in sorted(eps.items()):
        last_idx = max(int(r["decision_index"]) for r in ep_records)
        for r in ep_records:
            di = int(r["decision_index"])
            if r.get("executed_action_text") is not None:
                continue  # executed step, not a bare proposal
            ids = r.get("sampled_action_token_ids") or []
            if not ids:
                continue
            try:
                text = _decode(tok, ids)
            except Exception as e:  # noqa: BLE001
                n_decode_fail += 1
                problems.append(f"decode failed: {tid}#{di}: {e!r}")
                continue
            from rsi.contracts.action import Finish, parse_action

            try:
                action = parse_action(text)
            except Exception:
                continue  # sampled non-action text on a skipped decision — normal
            if not isinstance(action, Finish):
                continue
            n_finish_proposals += 1
            veto = _veto_evidence(ep_records, di)
            if not veto["found"]:
                # unverified tail: no later decision prefix exists to prove the veto
                if di >= last_idx:
                    problems.append(f"unverified tail proposal {tid}#{di} (last decision, no later prefix)")
                else:
                    problems.append(f"proposal {tid}#{di} lacks veto evidence in later prefixes")
                continue
            candidates.append({
                "task_id": tid, "seed": seed, "episode_id": eid,
                "decision_index": di, "proposal_text": text, "veto": veto,
                "ep_records": ep_records,
            })

    # ---- round-robin selection across tasks (pre-registered spread) ----
    by_task: dict = {}
    for c in candidates:
        by_task.setdefault(c["task_id"], []).append(c)
    for lst in by_task.values():
        lst.sort(key=lambda c: c["decision_index"])
    selected = []
    task_cycle = sorted(by_task)
    while len(selected) < args.max_forks and any(by_task[t] for t in task_cycle):
        for t in task_cycle:
            if by_task[t] and len(selected) < args.max_forks:
                selected.append(by_task[t].pop(0))
    tasks_covered = sorted({c["task_id"] for c in selected})
    shortfall_note = None
    if len(selected) < args.max_forks or len(tasks_covered) < args.min_tasks:
        shortfall_note = (
            f"collected sample: {len(selected)} forks over {len(tasks_covered)} tasks "
            f"(pre-registered target {args.max_forks}/{args.min_tasks}); "
            "report the shortfall honestly — do not pad"
        )

    # ---- execute the forks ---------------------------------------------
    registry = global_registry()
    bundle = registry.get("webshop")
    provider = install_materialize_task_id(bundle.task_provider_factory())

    from rsi.contracts.action import ToolCall

    fork_rows = []
    task_cache: dict = {}
    for c in selected:
        tid = c["task_id"]
        if tid not in task_cache:
            task_cache[tid] = provider.materialize_task_id(tid)
        task = task_cache[tid]
        ep = c["ep_records"]
        d = c["decision_index"]
        ref_rec = next(r for r in ep if int(r["decision_index"]) == d)
        events_ref = ref_rec["events"]

        # replay scripts: executed action texts per decision
        def exec_texts(upto_exclusive=None, upto_inclusive=None):
            texts = []
            for r in ep:
                di = int(r["decision_index"])
                if upto_exclusive is not None and di >= upto_exclusive:
                    break
                if upto_inclusive is not None and di > upto_inclusive:
                    break
                if r.get("executed_action_text") is not None:
                    texts.append(r["executed_action_text"])
            return texts

        prefix_texts = exec_texts(upto_exclusive=d)
        row = {
            "task_id": tid, "seed": c["seed"], "episode_id": c["episode_id"],
            "decision_index": d,
            "proposal_text": c["proposal_text"],
            "veto": c["veto"],
        }
        summary_row = summary_rows.get(tid)
        if summary_row is None:
            problems.append(f"fork {tid}#{d}: no collector summary row for truth cross-check")

        # fork A: prefix replay + the VERBATIM parsed proposal (the outcome
        # the veto prevented)
        from rsi.contracts.action import Finish, parse_action

        proposal_action = parse_action(c["proposal_text"])
        assert isinstance(proposal_action, Finish), (
            f"fork {tid}#{d}: proposal no longer parses to Finish: {type(proposal_action).__name__}"
        )
        adapter_a = bundle.adapter_factory()
        try:
            adapter_a.reset(task, c["seed"])
            a_out = _fork_outcome(bundle, provider, task, adapter_a, events_ref,
                                  prefix_texts, problems, f"forkA {tid}#{d}",
                                  submit_finish=proposal_action)
        finally:
            adapter_a.close()
        row["fork_A"] = a_out

        # fork B: full-episode replay (audit: independent recompute).  The
        # recorded prefix only covers executed events up to the last
        # decision's prompt — the final decision's own action replays as an
        # explicitly-reported unverified tail.
        full_texts = exec_texts()
        adapter_b = bundle.adapter_factory()
        try:
            adapter_b.reset(task, c["seed"])
            last_rec = ep[-1]
            rep_b = _replay(adapter_b, last_rec["events"], full_texts, problems,
                            f"forkB {tid}#{d}", tail_unverified_ok=True)
            if rep_b["ok"]:
                b_out = {"replay": rep_b, "scored": True,
                         "scorer": _score(bundle, provider, task.task_id, adapter_b)}
            else:
                b_out = {"replay": rep_b, "scored": False, "scorer": None}
        finally:
            adapter_b.close()
        row["fork_B"] = b_out
        if summary_row is not None and b_out["scored"]:
            row["fork_B"]["matches_summary_purchased"] = (
                bool(b_out["scorer"]["purchased"]) == bool(summary_row.get("purchased"))
            )

        # continuation cost after the veto
        later = [r for r in ep if int(r["decision_index"]) > d]
        row["continuation"] = {
            "later_decisions": len(later),
            "executed_actions_after_veto": sum(1 for r in later if r.get("executed_action_text") is not None),
            "unexecuted_decisions_after_veto": sum(1 for r in later if r.get("executed_action_text") is None),
            "later_purchased": bool(summary_row.get("purchased")) if summary_row else None,
            "later_ended_by_finish": bool(summary_row.get("ended_by_finish")) if summary_row else None,
        }
        fork_rows.append(row)

    # ---- aggregates -----------------------------------------------------
    def _scores(label):
        return [r[label]["scorer"] for r in fork_rows if r[label]["scored"]]

    a_scores, b_scores = _scores("fork_A"), _scores("fork_B")
    report = {
        "schema": "webshop_b0_fork_report_v1",
        "pre_registered": {k: v for k, v in PRE_REGISTERED.items()},
        "identity": {
            "manifest_digest": manifest_digest,
            "records_bank_digests": bank_digests,
            "tokenizer": args.tokenizer,
            "n_records": len(recs),
            "n_episodes": len(eps),
            "n_finish_proposals": n_finish_proposals,
            "n_decode_failures": n_decode_fail,
        },
        "selection": {
            "candidates_verified": len(candidates),
            "selected": len(selected),
            "tasks_covered": len(tasks_covered),
            "task_ids": tasks_covered,
            "shortfall_note": shortfall_note,
        },
        "forks": fork_rows,
        "aggregate": {
            "fork_A": {
                "n_scored": len(a_scores),
                "n_purchased": sum(1 for s in a_scores if s["purchased"]),
                "n_raw_reward_positive": sum(1 for s in a_scores if (s["raw_reward"] or 0) > 0),
                "value_mean": round(statistics.fmean([s["value"] for s in a_scores]), 4) if a_scores else None,
                "premise_note": "fork A = the outcome each veto prevented; purchases here mean W1 blocked a would-be purchase",
            },
            "fork_B": {
                "n_scored": len(b_scores),
                "n_purchased": sum(1 for s in b_scores if s["purchased"]),
                "summary_agreement": sum(1 for r in fork_rows if r.get("fork_B", {}).get("matches_summary_purchased")),
                "summary_checked": sum(1 for r in fork_rows if r.get("fork_B", {}).get("matches_summary_purchased") is not None),
            },
            "continuation": {
                "mean_executed_after_veto": round(statistics.fmean([r["continuation"]["executed_actions_after_veto"] for r in fork_rows]), 2) if fork_rows else None,
                "mean_unexecuted_after_veto": round(statistics.fmean([r["continuation"]["unexecuted_decisions_after_veto"] for r in fork_rows]), 2) if fork_rows else None,
                "later_purchased_n": sum(1 for r in fork_rows if r["continuation"]["later_purchased"]),
            },
        },
        "problems": problems,
    }
    report["aggregate"]["fork_A"]["verdict_note"] = (
        "W1 premise holds on this sample: every vetoed proposal scores 0 on replay"
        if a_scores and all((s["raw_reward"] or 0) == 0 and not s["purchased"] for s in a_scores)
        else "W1 premise VIOLATED on this sample: some vetoed proposal would have scored > 0"
    ) if a_scores else "no fork scored — see problems"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "forks": len(fork_rows),
        "tasks": len(tasks_covered),
        "fork_A_purchased": report["aggregate"]["fork_A"]["n_purchased"],
        "fork_A_positive_reward": report["aggregate"]["fork_A"]["n_raw_reward_positive"],
        "fork_B_agreement": f"{report['aggregate']['fork_B']['summary_agreement']}/{report['aggregate']['fork_B']['summary_checked']}",
        "n_problems": len(problems),
        "out": str(out),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
