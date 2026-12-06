#!/usr/bin/env python3
"""Offline diagnostic #2 (doc webshop_viewlayer_ledger_probe_20261206.md,
subtractive probe design): does pruning OLD search-result events extend the
visible horizon enough to matter, on the same frozen R-arm fork records
(24 episodes / 431 decisions) used by diagnostic #1?

Filter simulated (frozen BEFORE any run — this is the pre-design):
  keep every event EXCEPT search-result events strictly older than the
  newest search-result event, with a newest-4 safety floor (never drop the
  4 most recent events).  Zero text added (no header growth).

Measured:
  Q1 visible events / horizon per decision, baseline vs filtered.
  Q2 what kinds of events become newly visible (item pages / clicks /
      episode boundary), and how many decisions gain >=1 item page.
  Q3 at the 11 duplicate-search decisions and 24 re-click moments (from
      diagnostic #1 census): is the relevant earlier event visible
      baseline vs filtered?  Also the backfire channel: how often a
      PRUNED search page was the only in-view record of a query that was
      later re-searched (query-line loss).
  Q4 never over budget; filter fires (changed_view) on every decision
      with >=1 prunable event.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))
sys.path.insert(0, str(RSI_ROOT / "scripts"))

from webshop_view_budget_diag_20261206 import (  # noqa: E402
    RECORDS, MAX_CHARS, SAFETY, rendered_event_chars, simulate_visible,
)

ASIN_RE = __import__("re").compile(r"^B0[A-Z0-9]{8}$")
SAFETY_FLOOR = 4  # newest-N events always kept


def is_search_result(ev: dict) -> bool:
    obs = ev.get("observation") or {}
    return "Total results:" in (obs.get("content") or "")


def ev_kind(ev: dict) -> str:
    a = ev.get("action") or {}
    name = (a.get("name") or "").lower()
    args = a.get("arguments") or {}
    if name == "click":
        t = args.get("text") or ""
        if ASIN_RE.match(t):
            return "item_click"
        return f"click:{t[:24]}"
    if name == "search":
        return "search"
    return ev.get("event_kind") or "other"


def pruner_filter(events: list[dict]) -> tuple[list[dict], int]:
    """Return (kept events, n_pruned).  Frozen design above."""
    if len(events) <= SAFETY_FLOOR:
        return list(events), 0
    ordered = sorted(events, key=lambda e: e["order"])
    newest_search = max((e["order"] for e in ordered if is_search_result(e)), default=None)
    newest4 = {e["order"] for e in ordered[-SAFETY_FLOOR:]}
    kept, pruned = [], 0
    for e in ordered:
        if (newest_search is not None and is_search_result(e)
                and e["order"] < newest_search and e["order"] not in newest4):
            pruned += 1
            continue
        kept.append(e)
    return kept, pruned


def simulate_filtered(events: list[dict], header_chars: int) -> tuple[list[int], int]:
    kept, _ = pruner_filter(events)
    return simulate_visible(kept, header_chars)


def main() -> int:
    recs = [json.loads(l) for l in open(RECORDS)]
    by_ep: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_ep[r["episode_id"]].append(r)
    eps = sorted(by_ep.values(), key=lambda rs: rs[0]["task_id"])

    # header calibration identical to diagnostic #1 (median over 3 prompts)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/mnt/songzijun/models/Qwen3.5-9B", trust_remote_code=True)
    WRAP = len("\n\nHistory:\n") + len("\n\nNext action:")
    diffs = []
    for r in recs[:3]:
        prompt = tok.decode(r["student_prompt_token_ids"])
        _, body = simulate_visible(r["events"], 0)
        diffs.append(len(prompt) - body - WRAP)
    header_chars = int(statistics.median(diffs))
    print(f"header_chars={header_chars}")

    per_decision = []
    newly_visible_kinds = defaultdict(int)
    decisions_gaining_item = 0
    decisions_gain_any = 0
    filter_fires = 0
    over_budget = 0
    for ep in eps:
        for r in ep:
            hist = r["events"]
            vis_b, _ = simulate_visible(hist, header_chars)
            vis_f, used = simulate_filtered(hist, header_chars)
            if used > MAX_CHARS - header_chars - SAFETY + 2:
                over_budget += 1
            kept, pruned = pruner_filter(hist)
            if pruned:
                filter_fires += 1
            gain = [o for o in vis_f if o not in set(vis_b)]
            loss = [o for o in vis_b if o not in set(vis_f)]
            ev_by_order = {e["order"]: e for e in hist}
            for o in gain:
                newly_visible_kinds[ev_kind(ev_by_order[o])] += 1
            if any("item_click" == ev_kind(ev_by_order[o]) for o in gain):
                decisions_gaining_item += 1
            if gain:
                decisions_gain_any += 1
            per_decision.append({
                "task": r["task_id"], "d": r["decision_index"],
                "n_hist": len(hist), "n_vis_base": len(vis_b), "n_vis_filt": len(vis_f),
                "pruned": pruned,
                "gain_orders": gain, "loss_orders": loss,
                "gain_kinds": [ev_kind(ev_by_order[o]) for o in gain],
                "loss_kinds": [ev_kind(ev_by_order[o]) for o in loss],
            })

    n = len(per_decision)
    hor_b = [p["n_vis_base"] for p in per_decision]
    hor_f = [p["n_vis_filt"] for p in per_decision]
    summary = {
        "schema": "webshop_hfilter_diag_v1",
        "records": RECORDS.name, "n_decisions": n,
        "header_chars": header_chars,
        "filter": "drop search-result events older than newest search page; newest-4 floor",
        "q1": {
            "mean_visible_base": round(statistics.fmean(hor_b), 2),
            "mean_visible_filtered": round(statistics.fmean(hor_f), 2),
            "decisions_gain_any": decisions_gain_any,
            "decisions_gain_item_page": decisions_gaining_item,
            "decisions_loss_any": sum(1 for p in per_decision if p["loss_orders"]),
            "filter_fires": filter_fires,
            "over_budget": over_budget,
        },
        "q2_newly_visible_kinds": dict(sorted(newly_visible_kinds.items(), key=lambda kv: -kv[1])),
        "q3_backfire": [],  # filled below
    }

    # Q3: duplicate-search moments — per-episode MERGED-DEDUP stream (records
    # are cumulative prefixes; scanning each record's full prefix inflates
    # ~18x — the exact bug fixed in diagnostic #1, do not repeat).  Walk the
    # episode's deduped event stream in order; for each duplicate moment use
    # the record whose own decision produced it (own_event.order match).
    rec_by_event: dict[int, dict] = {}
    for r in recs:
        oe = r.get("own_event") or {}
        if oe.get("order") is not None:
            rec_by_event[(r["episode_id"], oe["order"])] = r
    n_dup = n_dup_recoverable = n_queryline_lost = 0
    n_reclick = n_reclick_recoverable = 0
    for ep in eps:
        eid = ep[0]["episode_id"]
        merged: dict[int, dict] = {}
        for r in ep:
            for e in r["events"]:
                merged[e["order"]] = e
        stream = [merged[k] for k in sorted(merged)]
        seen_queries: dict[str, int] = {}
        item_pages: dict[str, int] = {}
        for e in stream:
            a = e.get("action") or {}
            name = (a.get("name") or "").lower()
            args = a.get("arguments") or {}
            r = rec_by_event.get((eid, e["order"]))
            if r is None:
                continue
            if name == "search":
                q = (args.get("query") or "").strip().lower()
                if q and q in seen_queries:
                    vis_b, _ = simulate_visible(r["events"], header_chars)
                    vis_f, _ = simulate_filtered(r["events"], header_chars)
                    sb, sf = set(vis_b), set(vis_f)
                    orig = seen_queries[q]
                    n_dup += 1
                    if orig not in sb and orig in sf:
                        n_dup_recoverable += 1
                    if orig in sb and orig not in sf:
                        n_queryline_lost += 1
                if q:
                    seen_queries[q] = e["order"]
            elif name == "click" and ASIN_RE.match(args.get("text") or ""):
                t = args["text"]
                if t in item_pages:
                    vis_b, _ = simulate_visible(r["events"], header_chars)
                    vis_f, _ = simulate_filtered(r["events"], header_chars)
                    sb, sf = set(vis_b), set(vis_f)
                    orig = item_pages[t]
                    n_reclick += 1
                    if orig not in sb and orig in sf:
                        n_reclick_recoverable += 1
                item_pages[t] = e["order"]
    summary["q3_backfire"] = {
        "dup_searches": n_dup,
        "dup_searches_orig_page_gained_into_view": n_dup_recoverable,
        "dup_searches_orig_page_visible_base_but_pruned": n_queryline_lost,
        "item_reclicks": n_reclick,
        "item_reclicks_orig_page_gained_into_view": n_reclick_recoverable,
    }

    out = RSI_ROOT / "runs/webshop_b0_round_probe_20261205/b0/hfilter_diag.json"
    out.write_text(json.dumps({"summary": summary,
                               "per_decision": per_decision}, indent=1) + "\n")
    print(json.dumps(summary, indent=1)[:2000])
    print("saved:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
