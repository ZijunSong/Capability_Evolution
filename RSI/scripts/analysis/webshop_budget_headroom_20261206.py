#!/usr/bin/env python3
"""Offline headroom check for the view-budget lever (doc
webshop_viewlayer_ledger_probe_20261206.md, subtractive no-go follow-up):
at runtime.max_chars in {8000,12000,16000,24000}, how much of the frozen
R-arm records' visibility deficit — and the motivating repeat moments
(duplicate searches, item re-clicks) — actually returns to view?

Same frozen fork records, same renderer simulation as diagnostic #1.
No queue time is spent before this check justifies the arm.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))
sys.path.insert(0, str(RSI_ROOT / "scripts"))

from webshop_view_budget_diag_20261206 import (  # noqa: E402
    RECORDS, SAFETY, rendered_event_chars,
)

ASIN_RE = re.compile(r"^B0[A-Z0-9]{8}$")


def vis_orders(events, header, budget_chars):
    budget = budget_chars - header - SAFETY
    ordered = sorted(events, key=lambda e: e["order"], reverse=True)
    out, used = [], 0
    for idx, ev in enumerate(ordered):
        t = rendered_event_chars(ev) + 2
        if used + t > budget:
            break
        out.append(ev["order"])
        used += t
    return set(out)


def main() -> int:
    recs = [json.loads(l) for l in open(RECORDS)]
    by_ep = defaultdict(list)
    for r in recs:
        by_ep[r["episode_id"]].append(r)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/mnt/songzijun/models/Qwen3.5-9B", trust_remote_code=True)
    WRAP = len("\n\nHistory:\n") + len("\n\nNext action:")
    diffs = []
    for r in recs[:3]:
        prompt = tok.decode(r["student_prompt_token_ids"])
        from webshop_view_budget_diag_20261206 import simulate_visible
        _, body = simulate_visible(r["events"], 0)
        diffs.append(len(prompt) - body - WRAP)
    header = int(statistics.median(diffs))

    rec_by_event = {}
    for r in recs:
        oe = r.get("own_event") or {}
        if oe.get("order") is not None:
            rec_by_event[(r["episode_id"], oe["order"])] = r

    results = {}
    for budget in (8000, 12000, 16000, 24000):
        n_dup = n_dup_rec = n_re = n_re_rec = n_dec = 0
        vis_counts = []
        n_full_hist = 0
        for eid, ep in by_ep.items():
            merged = {}
            for r in ep:
                for e in r["events"]:
                    merged[e["order"]] = e
            stream = [merged[k] for k in sorted(merged)]
            sq, ip = {}, {}
            for e in stream:
                a = e.get("action") or {}
                name = (a.get("name") or "").lower()
                args = a.get("arguments") or {}
                r = rec_by_event.get((eid, e["order"]))
                if r is None:
                    continue
                n_dec += 1
                v = vis_orders(r["events"], header, budget)
                vis_counts.append(len(v))
                if len(v) == len(r["events"]):
                    n_full_hist += 1
                if name == "search":
                    q = (args.get("query") or "").strip().lower()
                    if q and q in sq:
                        n_dup += 1
                        if sq[q] in v:
                            n_dup_rec += 1
                    if q:
                        sq[q] = e["order"]
                elif name == "click" and ASIN_RE.match(args.get("text") or ""):
                    t = args["text"]
                    if t in ip:
                        n_re += 1
                        if ip[t] in v:
                            n_re_rec += 1
                    ip[t] = e["order"]
        results[budget] = {
            "mean_visible_events": round(statistics.fmean(vis_counts), 2),
            "decisions_full_history_in_view": n_full_hist,
            "pct_full_history": round(100 * n_full_hist / n_dec, 1),
            "dup_searches": n_dup,
            "dup_searches_orig_page_in_view": n_dup_rec,
            "item_reclicks": n_re,
            "item_reclicks_orig_page_in_view": n_re_rec,
        }
        print(f"budget={budget}: {json.dumps(results[budget])}")

    out = RSI_ROOT / "runs/webshop_b0_round_probe_20261205/b0/budget_headroom.json"
    out.write_text(json.dumps({"header_chars": header, "budgets": results}, indent=1) + "\n")
    print("saved:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
