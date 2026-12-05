#!/usr/bin/env python3
"""27B prose-defect offline diagnostic from the census-derived probe pool.

Question (round-B closure follow-up, line C): the 27B census found ~20.6% of
decisions emit think-prose with no JSON (no <think> tags, reasoning written as
body text, 512-token cap truncation -> no action -> error turn -> budget grind).
Is the no-JSON defect MECHANISTICALLY a truncation problem (fixable by raising
max_new_tokens at runtime) or an early-stop problem (model ends its turn before
any JSON - needs a format-side fix)?

Instrument: stream every decision row of the formal probe pool
(prefix_candidates.jsonl, 43,634 rows = the full 2181-episode census product,
minimal bank seed 42, sampling identity max_new_tokens=512 / temp 1.0 / top_p
1.0 / max_actions 30), decode recorded sampled_action_token_ids with the 27B
tokenizer, classify by parse_action (the strict H0 parser, same judge the
probe uses):

  ok_tool_call / ok_finish      parseable action
  unparseable_truncated         parse failed AND n_tokens >= 512 (cap hit)
  unparseable_early_stop        parse failed AND n_tokens < 512

and for truncated rows whether a JSON object was even started
('{' seen / '"type"' seen) - i.e. would more budget plausibly recover it.

Result class: diagnostic (census-derived, offline, no episode re-run).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")
sys.path.insert(0, str(RSI_ROOT / "src"))

POOL = RSI_ROOT / "runs/round_20261203_webshop27b/probe_v3/prefix_candidates.jsonl"
TOKENIZER = Path("/mnt/songzijun/models/Qwen3.5-27B")
OUT_DIR = RSI_ROOT / "runs/round_20261203_webshop27b/prose_census_diag_20261205"
CAP = 512  # census sampling identity (webshop_27b_roundB_census.yaml)

from rsi.contracts.action import ActionParseError, parse_action  # noqa: E402

from transformers import AutoTokenizer  # noqa: E402


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER), trust_remote_code=True)

    cls = Counter()
    type_hist = Counter()
    trunc_marker = Counter()
    n_hist = Counter()
    ep_dec = Counter()
    ep_unparse = Counter()
    ep_unparse_trunc = Counter()
    rows_out = []
    t0 = time.time()
    n_rows = 0

    with open(POOL) as f:
        for line in f:
            d = json.loads(line)
            n_rows += 1
            ids = d["sampled_action_token_ids"] or []
            n = len(ids)
            ep = d["episode_id"]
            ep_dec[ep] += 1
            n_hist[min(n, 512)] += 1
            text = tok.decode(ids, skip_special_tokens=True)
            try:
                act = parse_action(text)
                if act.__class__.__name__ == "Finish":
                    cls["ok_finish"] += 1
                    type_hist["finish"] += 1
                else:
                    cls["ok_tool_call"] += 1
                    type_hist["tool_call"] += 1
            except ActionParseError:
                ep_unparse[ep] += 1
                if n >= CAP:
                    cls["unparseable_truncated"] += 1
                    ep_unparse_trunc[ep] += 1
                    markers = []
                    if "{" in text:
                        markers.append("brace_started")
                    if '"type"' in text:
                        markers.append("type_key_seen")
                    if "<think>" in text:
                        markers.append("think_tag")
                    trunc_marker[tuple(markers) or ("pure_prose",)] += 1
                else:
                    cls["unparseable_early_stop"] += 1
                if len(rows_out) < 4000:  # cap example capture (4k rows plenty)
                    rows_out.append({
                        "episode_id": ep,
                        "task_id": d.get("task_id"),
                        "decision_index": d.get("decision_index"),
                        "n_tokens": n,
                        "class": ("truncated" if n >= CAP else "early_stop"),
                        "text_head": text[:300],
                        "text_tail": text[-200:],
                    })

    n_eps = len(ep_dec)
    eps_any_unparse = len(ep_unparse)
    eps_frac = (
        sum(1 for ep, c in ep_unparse.items() if c / ep_dec[ep] >= 0.2)
    )
    summary = {
        "result_class": "diagnostic",
        "source_pool": str(POOL),
        "pool_sha256_prefix": "15bcf2b2",
        "sampling_identity": {"max_new_tokens": CAP, "temperature": 1.0,
                              "top_p": 1.0, "max_actions": 30,
                              "source": "webshop_27b_roundB_census.yaml"},
        "n_rows": n_rows,
        "class_counts": dict(cls),
        "parseable_type_hist": dict(type_hist),
        "unparseable_truncated_json_started": {
            "brace_started": sum(v for k, v in trunc_marker.items() if "brace_started" in k),
            "type_key_seen": sum(v for k, v in trunc_marker.items() if "type_key_seen" in k),
            "pure_prose_no_brace": sum(v for k, v in trunc_marker.items() if k == ("pure_prose",)),
            "think_tag": sum(v for k, v in trunc_marker.items() if "think_tag" in k),
        },
        "n_tokens_hist_tail": {str(k): v for k, v in sorted(n_hist.items())[-12:]},
        "episode_footprint": {
            "n_episodes": n_eps,
            "episodes_with_any_unparseable": eps_any_unparse,
            "share_episodes_any_unparseable": round(eps_any_unparse / max(n_eps, 1), 4),
            "episodes_with_ge_20pct_unparseable": eps_frac,
            "mean_decisions_per_episode": round(sum(ep_dec.values()) / max(n_eps, 1), 2),
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "prose_diag_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False))
    with open(OUT_DIR / "unparseable_examples.jsonl", "w") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
