#!/usr/bin/env python3
"""WebShop B0 P1 fork instrument: what would a vetoed finish have scored?

(plan v2 §4.1 P1; doc webshop_b0_round_probe_20261205.md §四)

Input: the decision records dumped by ``collect_round_probe_prefixes.py`` for
the W1-only (R) collection run — every decision carries the public event
prefix, the verbatim ``sampled_action_token_ids`` and its **own event** (the
one event the decision's processing pushed at ``public_event_end``: executed
tool/finish events carry ``action``, veto/parse-fail events carry
``action=None``).

A **finish proposal** is a record whose sampled ids decode to a ``Finish``
action.  Its fate is read off its own event:

- own event carries an action → the finish (or a component rewrite of it)
  actually executed — NOT a veto fork; normal, no problem raised.
- own event is ``action=None`` with a ``finish blocked:`` observation → the
  runtime's before_finish veto fired: fork candidate (primary evidence).
- records without ``own_event`` (legacy collector): fall back to the
  later-prefix scan (a later decision's prefix containing the veto feedback).

The executed action stream for replay is **derived from the recorded events,
never from ``DecisionRecord.executed_action_text``** — that field is only set
when a bank component rewrote the proposal (loop: ``eff.action is not None``);
``None`` means "sampled == executed", not "nothing executed" (smoke r1
post-mortem, doc iteration 26).  Executed texts are rebuilt byte-for-byte as
``json.dumps(event_json["action"], sort_keys=True)`` — the same canonical form
``encode_action`` produces, so ``parse_action`` round-trips it.

Two forks per selected proposal, both from a FRESH adapter of the same frozen
environment (audit rule: independent recompute, no snapshot hand-off):

- **fork A** — replay the recorded prefix of the vetoed decision (reset +
  every executed action, each observation byte-compared against the recorded
  event stream), then submit the sampled Finish verbatim → ``final_artifact``
  → official ``WebShopScorer.evaluate``.  The outcome the veto prevented.
- **fork B** — replay the FULL recorded episode the same way: the last
  decision's prefix covers all earlier executed actions, and the last
  decision's own event provides the verified tail (stepped and
  byte-compared like any other action; an ``action=None`` tail means nothing
  was executed there — budget-terminal).  Official recompute of the
  episode's outcome, cross-checked against the collector summary (``bought``).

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


def _executed_pairs(events: list[dict]) -> list[tuple[str, str]]:
    """(action_text, expected_obs_content) for every EXECUTED event in a
    recorded prefix.  Executed actions are rebuilt from the event stream —
    canonical ``json.dumps(action_json, sort_keys=True)``, byte-identical to
    ``encode_action``."""
    out = []
    for ev in events:
        a = ev.get("action")
        if a is None:
            continue
        out.append((
            json.dumps(a, sort_keys=True),
            str((ev.get("observation") or {}).get("content", "")),
        ))
    return out


def _own_pairs(ep_records: list[dict], upto_exclusive: int | None = None) -> list[tuple[str, str]]:
    """Same stream, rebuilt from the records' own events (used to cross-check
    the prefix-derived replay script of fork A)."""
    out = []
    for r in ep_records:
        if upto_exclusive is not None and int(r["decision_index"]) >= upto_exclusive:
            break
        own = r.get("own_event")
        if not own:
            continue
        a = own.get("action")
        if a is None:
            continue
        out.append((
            json.dumps(a, sort_keys=True),
            str((own.get("observation") or {}).get("content", "")),
        ))
    return out


def _own_executed(rec: dict) -> bool:
    own = rec.get("own_event")
    return bool(own) and own.get("action") is not None


def _veto_evidence(ep_records: list[dict], decision_index: int) -> dict:
    """Legacy fallback: a later decision's prefix must contain the veto
    feedback event (only used for records dumped without ``own_event``)."""
    for r in ep_records:
        if int(r["decision_index"]) <= decision_index:
            continue
        for ev in r["events"]:
            if ev.get("action") is not None:
                continue
            content = str((ev.get("observation") or {}).get("content", ""))
            if content.startswith("finish blocked"):
                return {
                    "found": True,
                    "in_decision_index": int(r["decision_index"]),
                    "event_order": ev.get("order"),
                    "block_reason": content[len("finish blocked:"):].strip()[:200],
                }
    return {"found": False, "in_decision_index": None, "event_order": None, "block_reason": None}


def _classify_finish_record(rec: dict, ep_records: list[dict]) -> dict:
    """Classify a record whose sampled ids decode to a Finish proposal.

    Returns ``{"kind": candidate|executed|no_evidence|inconsistent, "veto": …,
    "via": own_event|later_prefix|None, "detail": str}``.  ``own_event`` is the
    primary evidence; the later-prefix scan is the legacy fallback.
    """
    di = int(rec["decision_index"])
    own = rec.get("own_event")
    if own is not None:
        own_action = own.get("action")
        own_content = str((own.get("observation") or {}).get("content", ""))
        if own_action is not None:
            # the finish executed as-is (episode ended here) or was rewritten
            # by a component before execution — not a veto fork
            return {"kind": "executed", "veto": None, "via": None, "detail": ""}
        if own_content.startswith("finish blocked"):
            return {
                "kind": "candidate", "via": "own_event",
                "veto": {
                    "found": True, "in_decision_index": di,
                    "event_order": own.get("order"),
                    "block_reason": own_content[len("finish blocked:"):].strip()[:200],
                },
                "detail": "",
            }
        return {
            "kind": "inconsistent", "veto": None, "via": None,
            "detail": own_content[:80],
        }
    veto = _veto_evidence(ep_records, di)
    if not veto["found"]:
        return {
            "kind": "no_evidence", "veto": None, "via": None,
            "detail": "no own_event, none in later prefixes",
        }
    return {"kind": "candidate", "veto": veto, "via": "later_prefix", "detail": ""}


def _replay(adapter, pairs: list[tuple[str, str]], problems: list[str], fork_label: str) -> dict:
    """Replay executed actions; byte-compare each observation against the
    recorded executed-event stream (one-to-one, in order)."""
    from rsi.contracts.action import ToolCall, parse_action

    checked = 0
    for i, (text, want) in enumerate(pairs):
        try:
            action = parse_action(text)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{fork_label}: replay action {i} failed to parse ({e!r}): {text[:120]!r}")
            return {"ok": False, "n_actions": i, "n_verified": checked}
        if not isinstance(action, ToolCall):
            problems.append(f"{fork_label}: replay action {i} is not a ToolCall: {type(action).__name__}")
            return {"ok": False, "n_actions": i, "n_verified": checked}
        step = adapter.step(action)
        got = step.observation.content if step.observation is not None else ""
        if got != want:
            problems.append(
                f"{fork_label}: observation mismatch at replay step {i} "
                f"(action {action.name}): recorded={want[:120]!r} replayed={got[:120]!r}"
            )
            return {"ok": False, "n_actions": i + 1, "n_verified": checked}
        checked += 1
    return {"ok": True, "n_actions": len(pairs), "n_verified": checked}


def _replay_tail(adapter, own_event: dict, problems: list[str], fork_label: str,
                 n_verified_so_far: int) -> dict:
    """Step the last decision's own executed action (fork B tail) and
    byte-compare its observation.  ``own_event`` with ``action=None`` (veto /
    parse-fail / budget-terminal) means nothing was executed there."""
    from rsi.contracts.action import parse_action

    a = own_event.get("action")
    if a is None:
        return {"ok": True, "tail_action": None, "n_verified": n_verified_so_far}
    text = json.dumps(a, sort_keys=True)
    try:
        action = parse_action(text)
    except Exception as e:  # noqa: BLE001
        problems.append(f"{fork_label}: tail action failed to parse ({e!r}): {text[:120]!r}")
        return {"ok": False, "tail_action": None, "n_verified": n_verified_so_far}
    want = str((own_event.get("observation") or {}).get("content", ""))
    step = adapter.step(action)
    got = step.observation.content if step.observation is not None else ""
    if got != want:
        problems.append(
            f"{fork_label}: tail observation mismatch (action {action.name}): "
            f"recorded={want[:120]!r} replayed={got[:120]!r}"
        )
        return {"ok": False, "tail_action": None, "n_verified": n_verified_so_far}
    return {"ok": True, "tail_action": a.get("type"), "n_verified": n_verified_so_far + 1}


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


def _fork_outcome(bundle, provider, task, adapter, pairs, problems, fork_label,
                  *, submit_finish=None) -> dict:
    rep = _replay(adapter, pairs, problems, fork_label)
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
    n_records_missing_own = sum(1 for r in recs if r.get("own_event") is None)
    print(json.dumps({
        "records": len(recs), "episodes": len(eps), "bank_digests": bank_digests,
        "records_missing_own_event": n_records_missing_own,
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
    n_executed_not_vetoed = 0
    n_own_veto = 0
    n_later_prefix_veto = 0
    for (tid, seed, eid), ep_records in sorted(eps.items()):
        for r in ep_records:
            di = int(r["decision_index"])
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
                continue  # sampled non-action text on a non-trigger decision — normal
            if not isinstance(action, Finish):
                continue
            n_finish_proposals += 1
            cls = _classify_finish_record(r, ep_records)
            if cls["kind"] == "candidate":
                if cls["via"] == "own_event":
                    n_own_veto += 1
                else:
                    n_later_prefix_veto += 1
                candidates.append({
                    "task_id": tid, "seed": seed, "episode_id": eid,
                    "decision_index": di, "proposal_text": text,
                    "veto": cls["veto"], "ep_records": ep_records,
                })
            elif cls["kind"] == "executed":
                n_executed_not_vetoed += 1
            elif cls["kind"] == "no_evidence":
                problems.append(f"proposal {tid}#{di} lacks veto evidence ({cls['detail']})")
            else:
                problems.append(
                    f"record {tid}#{di}: sampled ids decode to Finish but the own event is "
                    f"neither executed nor a finish veto ({cls['detail']!r})"
                )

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
        prefix_pairs = _executed_pairs(ref_rec["events"])
        # integrity: the prefix-derived replay script must equal the own-event
        # stream of the preceding decisions (validates own-event attribution).
        # Skipped (with a note) when own events are missing (legacy records) —
        # an absent field is not evidence of a broken stream.
        own_stream = _own_pairs(ep, upto_exclusive=d)
        preceding = [r for r in ep if int(r["decision_index"]) < d]
        own_missing = sum(1 for r in preceding if r.get("own_event") is None)
        integrity_note = None
        if own_missing == 0 and preceding:
            if [p[0] for p in own_stream] != [p[0] for p in prefix_pairs]:
                problems.append(
                    f"fork {tid}#{d}: own-event executed stream != prefix executed stream "
                    f"({len(own_stream)} vs {len(prefix_pairs)} actions) — record integrity"
                )
        elif own_missing:
            integrity_note = (f"own_event missing for {own_missing}/{len(preceding)} preceding "
                              "decisions — integrity check skipped")

        row = {
            "task_id": tid, "seed": c["seed"], "episode_id": c["episode_id"],
            "decision_index": d,
            "proposal_text": c["proposal_text"],
            "veto": c["veto"],
        }
        if integrity_note:
            row["integrity_note"] = integrity_note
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
            a_out = _fork_outcome(bundle, provider, task, adapter_a, prefix_pairs,
                                  problems, f"forkA {tid}#{d}",
                                  submit_finish=proposal_action)
        finally:
            adapter_a.close()
        row["fork_A"] = a_out

        # fork B: full-episode replay (audit: independent recompute).  The
        # last decision's prefix covers all earlier executed actions; the
        # last decision's own event is the verified tail.
        last_rec = ep[-1]
        adapter_b = bundle.adapter_factory()
        b_out: dict = {"replay": None, "scored": False, "scorer": None}
        try:
            adapter_b.reset(task, c["seed"])
            rep_b = _replay(adapter_b, _executed_pairs(last_rec["events"]),
                            problems, f"forkB {tid}#{d}")
            tail = last_rec.get("own_event")
            if rep_b["ok"] and tail is not None:
                tail_rep = _replay_tail(adapter_b, tail, problems, f"forkB {tid}#{d}",
                                        rep_b["n_verified"])
                rep_b = {
                    "ok": tail_rep["ok"],
                    "n_actions": rep_b["n_actions"] + (1 if tail_rep["tail_action"] else 0),
                    "n_verified": tail_rep["n_verified"],
                    "tail_action": tail_rep["tail_action"],
                }
            elif rep_b["ok"]:
                rep_b["tail_action"] = "unverified_legacy_record"
                problems.append(
                    f"forkB {tid}#{d}: last decision has no own_event — tail not replayed "
                    "(legacy collector records); fork B scored on the prefix state only"
                )
            b_out = {"replay": rep_b, "scored": bool(rep_b["ok"])}
            if b_out["scored"]:
                b_out["scorer"] = _score(bundle, provider, task.task_id, adapter_b)
        finally:
            adapter_b.close()
        row["fork_B"] = b_out
        if summary_row is not None and b_out["scored"]:
            row["fork_B"]["matches_summary_purchased"] = (
                bool(b_out["scorer"]["purchased"]) == bool(summary_row.get("purchased"))
            )

        # continuation cost after the veto (own-event based: an executed
        # decision is one whose own event carries an action)
        later = [r for r in ep if int(r["decision_index"]) > d]
        row["continuation"] = {
            "later_decisions": len(later),
            "executed_actions_after_veto": sum(1 for r in later if _own_executed(r)),
            "unexecuted_decisions_after_veto": sum(1 for r in later if not _own_executed(r)),
            "later_purchased": bool(summary_row.get("purchased")) if summary_row else None,
            "later_ended_by_finish": bool(summary_row.get("ended_by_finish")) if summary_row else None,
        }
        fork_rows.append(row)

    # ---- aggregates -----------------------------------------------------
    def _scores(label):
        return [r[label]["scorer"] for r in fork_rows if r[label]["scored"]]

    a_scores, b_scores = _scores("fork_A"), _scores("fork_B")
    report = {
        "schema": "webshop_b0_fork_report_v2",
        "pre_registered": {k: v for k, v in PRE_REGISTERED.items()},
        "identity": {
            "manifest_digest": manifest_digest,
            "records_bank_digests": bank_digests,
            "records_missing_own_event": n_records_missing_own,
            "tokenizer": args.tokenizer,
            "n_records": len(recs),
            "n_episodes": len(eps),
            "n_finish_proposals": n_finish_proposals,
            "n_finish_executed_or_rewritten": n_executed_not_vetoed,
            "n_veto_via_own_event": n_own_veto,
            "n_veto_via_later_prefix": n_later_prefix_veto,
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
