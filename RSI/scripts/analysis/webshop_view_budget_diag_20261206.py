#!/usr/bin/env python3
"""Offline diagnostic (doc webshop_b0_round_probe_20261205.md 迭代 32):
history-window information loss + repeat-command census on the B0 formal
R-arm fork records (24 episodes / 431 decisions, full event streams).

Questions (from the 22.6k-chars-seen vs 8000-char-render observation):
  Q1 when do older events start dropping out of the model's view?
  Q2 is key information (clicked items, earlier search results) still visible
     when the model needs it (at purchase / at re-search)?
  Q3 how much "grinding" is literal repetition of already-dropped work
     (duplicate search queries, adjacent repeats of failed commands)?
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent.parent  # scripts/analysis/ -> RSI
sys.path.insert(0, str(RSI_ROOT / "src"))
sys.path.insert(0, str(RSI_ROOT / "scripts"))

from rsi.runtime.context import _render_structured  # noqa: E402

RECORDS = RSI_ROOT / "runs/webshop_b0_round_probe_20261205/b0/fork_records.jsonl"
MAX_CHARS = 8000  # configs/rsi_webshop_react_9b_v3.yaml runtime.max_chars
SAFETY = 64       # render_view: budget = max_chars - len(header) - 64


def action_text(ev_json: dict) -> str | None:
    a = ev_json.get("action")
    if a is None:
        return None
    return json.dumps(a, sort_keys=True)


def rendered_event_chars(ev: dict) -> int:
    """Byte-identical reconstruction of context.render_event length."""
    order = ev["order"]
    a_txt = action_text(ev)
    obs = ev.get("observation")
    structured_tail = ""
    if obs is not None:
        structured_tail = _render_structured(obs.get("structured") or {})
    if a_txt is not None and obs is not None:
        return len(f"[{order}] action: {a_txt}\n[{order}] observation: {obs.get('content') or ''}{structured_tail}")
    if a_txt is not None:
        return len(f"[{order}] action: {a_txt}{structured_tail}")
    if obs is not None:
        return len(f"[{order}] observation: {obs.get('content') or ''}{structured_tail}")
    return len(f"[{order}] {ev['event_kind']}: {json.dumps(dict(ev.get('data') or {}), sort_keys=True)}")


def simulate_visible(events: list[dict], header_chars: int) -> tuple[list[int], int]:
    """Mirror context.render_view: newest-first fill within the char budget.
    Returns (visible event orders oldest-first, rendered body chars)."""
    budget = MAX_CHARS - header_chars - SAFETY
    if budget < 0:
        raise SystemExit(f"header {header_chars} exceeds budget")
    ordered = sorted(events, key=lambda e: e["order"], reverse=True)
    visible: list[int] = []
    used = 0
    for idx, ev in enumerate(ordered):
        text_len = rendered_event_chars(ev) + 2
        if idx == 0 and text_len > budget:
            visible.append(ev["order"])
            used = budget
            break
        if used + text_len > budget:
            break
        visible.append(ev["order"])
        used += text_len
    visible.reverse()
    return visible, used


def main() -> int:
    recs = [json.loads(l) for l in open(RECORDS)]
    by_ep: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_ep[r["episode_id"]].append(r)
    eps = sorted(by_ep.values(), key=lambda rs: rs[0]["task_id"])

    # -- calibrate header length: decode 3 real prompts, header = prompt -
    #    body - wrappers (body computed from events with the same formula the
    #    renderer uses, so the constant is exact for this bank/task family)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/mnt/songzijun/models/Qwen3.5-9B", trust_remote_code=True)
    WRAP = len("\n\nHistory:\n") + len("\n\nNext action:")
    diffs = []
    for r in recs[:3]:
        prompt = tok.decode(r["student_prompt_token_ids"])
        _, body = simulate_visible(r["events"], 0)  # body chars w/ header=0
        diffs.append(len(prompt) - body - WRAP)
    header_chars = int(statistics.median(diffs))
    cross = []
    for r in recs[:3]:
        prompt = tok.decode(r["student_prompt_token_ids"])
        vis, _ = simulate_visible(r["events"], header_chars)
        n_vis_actual = prompt.count("\n[") // 2 or prompt.count("\n[")
        cross.append({"task": r["task_id"], "sim_visible": len(vis),
                      "hist": len(r["events"]), "prompt_chars": len(prompt)})

    # -- per-decision visibility stats
    per_decision = []
    for ep in eps:
        for r in ep:
            hist = r["events"]
            vis, used = simulate_visible(hist, header_chars)
            per_decision.append({
                "task": r["task_id"], "d": r["decision_index"],
                "n_hist": len(hist), "n_visible": len(vis),
                "n_dropped": len(hist) - len(vis),
                "horizon": (r["decision_index"] - vis[0]) if vis else None,
            })
    n_hist_all = [p["n_hist"] for p in per_decision]
    dropped = [p for p in per_decision if p["n_dropped"] > 0]
    decisions_with_hist_ge5 = [p for p in per_decision if p["n_hist"] >= 5]

    # first decision where dropping starts, per episode
    first_drop = []
    for ep in eps:
        drops = [p["d"] for p in per_decision if p["task"] == ep[0]["task_id"] and p["n_dropped"] > 0]
        first_drop.append(min(drops) if drops else None)

    # -- Q3 repeat census (per-episode merged event stream; visibility taken
    #    at the DECISION that proposed the duplicate, i.e. simulated on that
    #    record's own prefix)
    rep = {"episodes": 0, "searches_total": 0, "dup_query_pairs": 0,
           "dup_search_after_drop": 0, "dup_click_targets": 0,
           "adjacent_repeat_total": 0, "adjacent_repeat_failed": 0,
           "queries_once": 0}
    per_ep_rep = []
    for ep in eps:
        rep["episodes"] += 1
        ep_sorted = sorted(ep, key=lambda r: r["decision_index"])
        seen_queries: Counter = Counter()   # query -> occurrence count
        first_order: dict[str, int] = {}    # query -> first search event order
        click_counts = Counter()
        ep_dup = 0
        prev_exec = None  # (action_text, obs_ok)
        for r in ep_sorted:
            vis_orders = set(simulate_visible(r["events"], header_chars)[0])
            own = r.get("own_event") or {}
            a = own.get("action")
            if a is not None:
                name = (a.get("name") or "").lower()
                a_txt = json.dumps(a, sort_keys=True)
                prev_obs_ok = None
                # obs ok of the previous EXECUTED decision = last event with
                # action in this record's prefix
                for ev in reversed(r["events"]):
                    if ev.get("action") is not None:
                        prev_obs_ok = (ev.get("observation") or {}).get("ok")
                        break
                if name == "search":
                    rep["searches_total"] += 1
                    q = (a.get("arguments") or {}).get("query") or ""
                    seen_queries[q] += 1
                    if q in first_order:
                        rep["dup_query_pairs"] += 1
                        ep_dup += 1
                        if first_order[q] not in vis_orders:
                            rep["dup_search_after_drop"] += 1
                    else:
                        first_order[q] = own["order"]
                elif name == "click":
                    click_counts[(a.get("arguments") or {}).get("target") or ""] += 1
                if prev_exec is not None and a_txt == prev_exec[0]:
                    rep["adjacent_repeat_total"] += 1
                    if prev_exec[1] is False:
                        rep["adjacent_repeat_failed"] += 1
                prev_exec = (a_txt, prev_obs_ok)
        rep["dup_click_targets"] += sum(1 for c in click_counts.values() if c > 1)
        rep["queries_once"] += sum(1 for c in seen_queries.values() if c == 1)
        per_ep_rep.append({"task": ep[0]["task_id"], "n_decisions": len(ep),
                           "dup_pairs": ep_dup})

    out = {
        "provenance": {"records": str(RECORDS), "n_records": len(recs),
                       "n_episodes": len(eps), "bank": "round_b0_w1_only (R)",
                       "max_chars": MAX_CHARS},
        "header_chars_calibrated": header_chars,
        "calibration_crosscheck": cross,
        "visibility": {
            "decisions": len(per_decision),
            "n_hist_mean": round(statistics.fmean(n_hist_all), 2),
            "n_hist_max": max(n_hist_all),
            "decisions_with_dropping": len(dropped),
            "decisions_with_dropping_ge5hist": len([p for p in decisions_with_hist_ge5 if p["n_dropped"] > 0]),
            "first_drop_decision_distribution": dict(Counter(x for x in first_drop if x is not None)),
            "mean_horizon_when_hist_ge5": round(statistics.fmean([p["horizon"] for p in decisions_with_hist_ge5 if p["horizon"]]), 2),
            "mean_n_dropped_when_hist_ge5": round(statistics.fmean([p["n_dropped"] for p in decisions_with_hist_ge5]), 2),
            "visible_ratio_hist_ge5": round(statistics.fmean([p["n_visible"] / p["n_hist"] for p in decisions_with_hist_ge5]), 3),
        },
        "repeat_census": rep,
        "per_episode_repeats": per_ep_rep,
    }
    fp = RSI_ROOT / "runs/webshop_b0_round_probe_20261205/b0/view_budget_diag.json"
    fp.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["visibility"], ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print("header_chars:", header_chars, "crosscheck:", cross)
    print("saved:", fp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
