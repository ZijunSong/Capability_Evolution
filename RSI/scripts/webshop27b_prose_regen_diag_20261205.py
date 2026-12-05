#!/usr/bin/env python3
"""27B prose-defect REGENERATION diagnostic (line C, doc: prose-fix 2026-12-05).

Question: the census prose diagnostic (runs/round_20261203_webshop27b/
prose_census_diag_20261205/) showed 83.8% of unparseable 27B decisions hit the
512-token cap (7,885/9,411), 92.8% of those as pure prose with no brace.  Does
raising max_new_tokens recover parseable actions on those states, and how much
budget does the JSON need?

Design (pre-registered in docs/webshop27b_prose_defect_fix_20261205.md):
  * SELECT (CPU, deterministic, seed 42): cap-hit unparseable states stratified
    pure_prose (no '{') vs brace_started, plus an early_stop (<512 cap,
    unparseable) NEGATIVE-control stratum — a cap raise cannot recover a turn
    that ended before the cap, so early_stop recovery ~= the seed-noise
    baseline and validates the instrument.
  * REGEN (GPU, one process per card): for every selected state, sample from
    the RECORDED student prompt ids (exact runtime truth, no rebuild) at
    caps {512, 768, 1024} with the runtime sampling identity otherwise
    identical (temperature/top_p/stop from the config; derived seed
    sha256(task|idx|capN) — disjoint from the probe's seed space).
  * Judge: rsi parse_action (the strict H0 parser, same as every round
    instrument).  Record parse result, action type, output token count, first
    brace char offset, head/tail text.

Result class: diagnostic.  No episode replay, no environment interaction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")
POOL_SHA = "15bcf2b2c361a85469618b2ba58f68e6ddd54a8554b9938c8eed6e03a78f884c"
CAP_HIT = 512


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_select(args) -> int:
    """CPU pass: classify every pool decision, stratified-sample states."""
    from rsi.contracts.action import ActionParseError, parse_action
    from transformers import AutoTokenizer

    assert _sha256_file(Path(args.pool)) == POOL_SHA, "pool sha drift — not the pinned census pool"
    tok = AutoTokenizer.from_pretrained(args.model_local, trust_remote_code=True)

    prose, brace, early = [], [], []
    n_rows = n_unparse = 0
    t0 = time.time()
    with open(args.pool, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            n_rows += 1
            ids = d.get("sampled_action_token_ids") or []
            if not ids:
                continue
            text = tok.decode(list(ids), skip_special_tokens=True)
            try:
                parse_action(text)
                continue
            except ActionParseError:
                pass
            except Exception:
                continue
            n_unparse += 1
            rec = {
                "task_id": d["task_id"],
                "episode_id": d["episode_id"],
                "decision_index": int(d["decision_index"]),
                "n_recorded_tokens": len(ids),
                "student_prompt_token_ids": d.get("student_prompt_token_ids") or [],
                "text_head": text[:160],
            }
            if len(ids) >= CAP_HIT:
                (brace if "{" in text else prose).append(rec)
            else:
                early.append(rec)

    rng = random.Random(42)
    pick = sorted(prose, key=lambda r: (r["episode_id"], r["decision_index"]))
    pick_b = sorted(brace, key=lambda r: (r["episode_id"], r["decision_index"]))
    pick_e = sorted(early, key=lambda r: (r["episode_id"], r["decision_index"]))

    if args.smoke:
        n_prose, n_brace, n_early = 8, 2, 2
        caps = [512, 768]
    else:
        n_prose, n_brace, n_early = 250, 50, 50
        caps = [512, 768, 1024]

    def take(pool_list, k, stratum):
        out = rng.sample(pool_list, min(k, len(pool_list)))
        for r in out:
            r["stratum"] = stratum
        return out

    selected = take(pick, n_prose, "pure_prose") + take(pick_b, n_brace, "brace_started") + take(pick_e, n_early, "early_stop")
    meta = {
        "schema": "prose_regen_selected_v1",
        "pool": args.pool, "pool_sha256": POOL_SHA,
        "pool_rows": n_rows, "pool_unparseable": n_unparse,
        "strata_available": {"pure_prose": len(prose), "brace_started": len(brace), "early_stop": len(early)},
        "selected": {"pure_prose": min(n_prose, len(prose)), "brace_started": min(n_brace, len(brace)),
                     "early_stop": min(n_early, len(early))},
        "caps": caps, "seed": 42, "smoke": bool(args.smoke),
        "select_runtime_s": round(time.time() - t0, 1),
        "note": ("cap-hit unparseable = truncation strata (pure_prose/brace_started); "
                 "early_stop is the negative control (cap raise cannot recover it)"),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(meta, indent=1, ensure_ascii=False))
    return 0


def _derived_seed(task_id: str, decision_index: int, cap: int) -> int:
    token = f"{task_id}|{decision_index}|cap{cap}"
    return int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16)


def cmd_shard(args) -> int:
    """GPU pass: regenerate the shard's slice of the selected states."""
    sys.path.insert(0, str(RSI_ROOT / "src"))
    from rsi.config import load_config
    from rsi.contracts.action import ActionParseError, parse_action
    from rsi.providers.factory import build_policy
    from rsi.runtime.factory import build_runtime_parts

    cfg = load_config(os.environ["WEBSHOP_REGEN_CONFIG"])
    parts = build_runtime_parts(cfg.section("runtime"))
    policy = build_policy(cfg, device="cuda:0")
    base_s = parts.sampling

    rows = [json.loads(l) for l in open(args.selected, encoding="utf-8") if l.strip()]
    meta, rows = rows[0], rows[1:]
    caps = meta["caps"]
    for stratum in ("pure_prose", "brace_started", "early_stop"):
        stratum_rows = [r for r in rows if r["stratum"] == stratum]
        rows_slice = stratum_rows[args.shard:: args.nshards]
        for r in rows_slice:
            prompt_ids = list(r["student_prompt_token_ids"])
            assert prompt_ids, f"{r['task_id']}#{r['decision_index']}: no recorded prompt ids"
            for cap in caps:
                s = base_s.__class__(
                    max_new_tokens=cap,
                    temperature=base_s.temperature,
                    top_p=base_s.top_p,
                    stop=base_s.stop,
                    seed=_derived_seed(r["task_id"], r["decision_index"], cap),
                )
                t0 = time.time()
                try:
                    out = policy.sample(prompt_ids, s)
                    text = out.text
                except Exception as e:  # generation crash on one state must not kill the shard
                    text = ""
                    err = f"sample_error: {type(e).__name__}: {str(e)[:200]}"
                else:
                    err = None
                rec = {
                    "task_id": r["task_id"], "episode_id": r["episode_id"],
                    "decision_index": r["decision_index"], "stratum": r["stratum"],
                    "cap": cap, "seed": _derived_seed(r["task_id"], r["decision_index"], cap),
                    "n_prompt_tokens": len(prompt_ids),
                    "sample_runtime_s": round(time.time() - t0, 1),
                }
                if err:
                    rec.update({"parse_ok": False, "action_type": "sample_error",
                                "n_out_tokens": 0, "first_brace_offset": None,
                                "text_head": "", "error": err})
                else:
                    n_out = -1
                    try:
                        if getattr(out, "ids", None):
                            n_out = len(out.ids)
                    except Exception:
                        pass
                    if n_out < 0:
                        try:
                            n_out = len(policy.encode(text))  # re-encode fallback (approx cost)
                        except Exception:
                            pass
                    try:
                        act = parse_action(text)
                        p_ok, a_type = True, act.__class__.__name__
                    except ActionParseError:
                        p_ok, a_type = False, "unparseable"
                    except Exception as e:
                        p_ok, a_type = False, f"judge_error: {type(e).__name__}"
                    rec.update({
                        "parse_ok": p_ok, "action_type": a_type,
                        "n_out_tokens": n_out,
                        "first_brace_offset": text.find("{") if "{" in text else None,
                        "text_head": text[:200], "text_tail": text[-160:],
                    })
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    # shard summary
    from collections import defaultdict
    agg = defaultdict(lambda: {"n": 0, "n_parse": 0})
    with open(args.out, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            k = (d["stratum"], d["cap"])
            agg[k]["n"] += 1
            agg[k]["n_parse"] += int(bool(d["parse_ok"]))
    summary = {
        "schema": "prose_regen_shard_summary_v1", "shard": args.shard,
        "nshards": args.nshards, "selected_file": args.selected,
        "per_stratum_cap": {f"{s}|cap{c}": {"n": v["n"], "n_parse": v["n_parse"]}
                            for (s, c), v in sorted(agg.items())},
        "output": args.out,
    }
    Path(str(args.out) + ".summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sel = sub.add_parser("select")
    sel.add_argument("--pool", required=True)
    sel.add_argument("--model-local", required=True)
    sel.add_argument("--out", required=True)
    sel.add_argument("--smoke", action="store_true")
    sh = sub.add_parser("shard")
    sh.add_argument("--selected", required=True)
    sh.add_argument("--out", required=True)
    sh.add_argument("--shard", type=int, required=True)
    sh.add_argument("--nshards", type=int, default=8)
    args = ap.parse_args()
    return cmd_select(args) if args.cmd == "select" else cmd_shard(args)


if __name__ == "__main__":
    sys.exit(main())
