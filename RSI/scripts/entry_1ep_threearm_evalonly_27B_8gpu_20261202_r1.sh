#!/usr/bin/env bash
# 1ep-threearm EVAL-ONLY job (27B Only-OPD collapse-ckpt, 2026-12-02).
#
# Purpose: user order 2026-12-01 — 两组Only-OPD的训练如果必然崩塌，就用崩塌前
# 最后一个ckpt进行测评即可. The 27B Only-OPD arm collapsed TWICE with the same
# cliff: 7zk8m attempt3 (batches 12-16 five zeros) and iknu3's independent
# fresh retrain (batches 1-11 healthy 0.25-0.75, then 12-16 five zeros —
# same cliff position, same shape) → necessity confirmed. This job evals the
# STRICTLY pre-collapse checkpoint step_0010 (written after healthy batch 10;
# batches 1-11 all healthy; unlike the 9B arm, a true pre-onset ckpt exists
# here) on 134 final_test × seeds 42/123/2024, minimal harness — the SAME
# eval protocol as the trained rows. The report NEVER masquerades as a
# full-budget formal (mode=user_ordered_collapse_ckpt_eval, budget-asymmetry
# interpretation rule embedded).
#
# Parents proven in pod:
#   * entry_1ep_threearm_evalonly_9B_8gpu_20261201_r1.sh — adapter machinery
#     + collapse collector (trgia, 2026-12-01 16:3x).
#   * entry_evalfill_alfworld_8gpu_20261201_r1.sh — 27B eval block
#     (c11ls/ysfpg/pwjax, 2026-12-01/02).
#
# Env (set by the queue imageCommand):
#   EVAL_ARM          onlyopd (default)
#   EVAL_SEEDS        "42 123 2024" (default)
#   EVAL_ADAPTER_DIR  default = .../train/step_0010/adapter.pt (bare .pt ok)
#   EVAL_REPORT_TAG   default collapseckpt_step0010
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
cd "$RSI_ROOT"
# rsi.cli is a src-layout package — without this, `python3 -m rsi.cli` dies
# with ModuleNotFoundError (afzse/8z6gv burn, 2026-12-01).
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
ARM="${EVAL_ARM:-onlyopd}"
TRAIN_CID="harnessopd_adv_alfworld_1ep27b_${ARM}_r1"
EVAL_CID="eval_1ep_threearm_27b_${ARM}"
SEEDS="${EVAL_SEEDS:-42 123 2024}"
ADAPTER="${EVAL_ADAPTER_DIR:-$RSI_ROOT/runs/$TRAIN_CID/train/step_0010/adapter.pt}"
REPORT_TAG="${EVAL_REPORT_TAG:-collapseckpt_step0010}"
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
BASE_CFG=configs/rsi_alfworld_react_27b_v3.yaml
_RSI_SCRIPTS_LOCAL=/tmp/rsi_1ep_evalonly27b_scripts
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }

step "evalonly27b arm=$ARM seeds=[$SEEDS] adapter=$ADAPTER STAGE 1/5: alfworld dep chain"
bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true
step "STAGE 1/5 DONE: deps ready"

step "STAGE 2/5: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
step "STAGE 2/5 DONE"

step "STAGE 3/5: eval runtime cfg (same construction as the trained 27B rows) + adapter identity"
RUNTIME_CFG="/tmp/rsi_1ep_evalonly_27b_${ARM}.yaml"
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
python3 - "$RUNTIME_CFG" "$EVAL_CID" "$BASE_CFG" << PYEOF
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/$BASE_CFG"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "$EVAL_CID"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
# absolute split path: relative paths resolve against the /tmp cfg dir
cfg["suite"]["split_manifest"] = "$RSI_ROOT/data/splits/e1_alfworld_v2_confirm.json"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("eval cfg ready:", "$EVAL_CID", "profile:", cfg["runtime"]["profile"])
PYEOF
python3 -m rsi.cli data prepare --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  eval prepare ok')"
python3 -m rsi.cli data validate --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  eval validate ok')"
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - << 'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n = len(p.public_tasks("final_test"))
print(f"prewarm done: {time.time()-t0:.0f}s n_final_test={n}", flush=True)
assert n > 0
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json
export RSI_PANEL_WORKERS="${RSI_PANEL_WORKERS:-8}"
export RSI_ALFWORLD_OUT="/tmp/rsi_alfworld_out_1ep_evalonly_27b_${ARM}"
mkdir -p "$RSI_ALFWORLD_OUT"
# fail-loud adapter identity BEFORE burning 134 tasks x 3 seeds
if [ -d "$ADAPTER" ]; then
  test -f "$ADAPTER/adapter.pt" || { step "FATAL: adapter dir has no adapter.pt: $ADAPTER"; exit 1; }
else
  test -f "$ADAPTER" || { step "FATAL: collapse-ckpt adapter missing: $ADAPTER"; exit 1; }
fi
# ckpt provenance must say step=10 (the strictly pre-collapse point)
python3 - "$ADAPTER" << 'PYCK'
import json, os, sys
ad = sys.argv[1]
ck = os.path.join(os.path.dirname(ad), "checkpoint.json")
assert os.path.exists(ck), f"checkpoint.json missing next to adapter: {ck}"
d = json.load(open(ck))
gs = (d.get("identity", {}) or {}).get("global_step")
assert gs == 10, f"checkpoint global_step={gs} != 10 — wrong collapse ckpt"
print("  ckpt identity ok: global_step=10 (strictly pre-collapse)")
PYCK
export RSI_POLICY_ADAPTER="$ADAPTER"
export RSI_POLICY_ADAPTER_RANK=32
export RSI_POLICY_ADAPTER_ALPHA=64
step "STAGE 3/5 DONE"

for SEED in $SEEDS; do
  step "STAGE 4/5: eval seed $SEED (134 final_test, minimal harness, adapter=step_0010, no bank)"
  set +e
  python3 -m rsi.cli eval --config "$RUNTIME_CFG" --harness minimal --split final_test --seed "$SEED" \
    2>&1 | tee "/tmp/rsi_1ep_evalonly_27b_${ARM}_s${SEED}.log" | tail -6
  RC=${PIPESTATUS[0]}
  set -e
  step "eval seed $SEED exit rc=$RC"
  [ "$RC" = "0" ] || { step "FATAL: eval failed seed=$SEED"; exit 1; }
  python3 - "$EVAL_CID" "$SEED" << 'PYDEDUP'
import glob, json, os, sys
eval_cid, seed = sys.argv[1], sys.argv[2]
base = f"/mnt/songzijun/Capability_Evolution/RSI/runs/{eval_cid}/eval/"
mine = sorted(glob.glob(base + f"eval_final_test_*_{seed}_*.json"),
              key=os.path.getmtime)
def valid(fp):
    try:
        return json.load(open(fp)).get("ok") is True
    except Exception:
        return False
valid_mine = [f for f in mine if valid(f)]
for f in valid_mine[1:]:  # retry/concurrent duplicates: keep oldest valid
    os.remove(f)
    print("  dedupe: removed duplicate", os.path.basename(f))
print(f"  seed {seed}: {len(valid_mine)} valid file(s) kept: "
      f"{[os.path.basename(f) for f in valid_mine[:1]]}")
PYDEDUP
done
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
step "STAGE 4/5 DONE (all seeds: $SEEDS)"

step "STAGE 5/5: collapse-ckpt collect"
python3 - "$EVAL_CID" "$ARM" "$TRAIN_CID" "$RSI_ROOT" "$REPORT_TAG" "$ADAPTER" << 'PYCOLLAPSE'
import glob, json, os, statistics, sys
eval_cid, arm, train_cid, root, report_tag, adapter_dir = sys.argv[1:7]
base = f"{root}/runs/{eval_cid}/eval/"
rows = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    try:
        d = json.load(open(fp))
    except Exception:
        continue  # torn/in-flight file
    if d.get("ok") is not True:
        continue
    r = d.get("result", d)
    for dom in r.get("suite", {}).get("domains", []):
        pt = dom.get("per_task", {})
        costs = r.get("costs", {})
        rows.append({"file": os.path.basename(fp), "harness": d.get("harness"), "seed": d.get("seed"),
                     "n": dom.get("n"), "score": round(dom.get("score", 0), 4),
                     "nonzero": sum(1 for v in pt.values() if v > 0),
                     "avg_output_tokens": round(costs.get("actor_output_tokens", 0) / max(costs.get("n_tasks", 1), 1))})
if len(rows) != 3:
    print(f"[FATAL] rows={len(rows)} != 3 — collapse eval needs exactly the 3 formal seeds", file=sys.stderr); sys.exit(1)
skipped = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    try:
        d = json.load(open(fp))
    except Exception:
        continue
    for dom_name, reason in (d.get("result", {}).get("skipped_domains", {}) or {}).items():
        skipped.append(f"{os.path.basename(fp)}: {dom_name}: {str(reason)[:120]}")
if skipped:
    print("[FATAL] skipped domains present:", *skipped, sep="\n  ", file=sys.stderr); sys.exit(1)
if any(r_["n"] == 0 for r_ in rows):
    print("[FATAL] hard gate failed: n==0 present", file=sys.stderr); sys.exit(1)
if rows[0]["n"] != 134:
    print(f"[FATAL] pool-size gate failed: n={rows[0]['n']} != 134", file=sys.stderr); sys.exit(1)
scores = [r_["score"] for r_ in rows]
mean = statistics.fmean(scores)
std = statistics.stdev(scores) if len(scores) > 1 else 0.0
toks = [r_["avg_output_tokens"] for r_ in rows]
# collapse evidence: metrics_global.jsonl accumulates ALL platform attempts
# (within-job retries resumed from post-cliff ckpts and stayed at zero).
# Split into segments at each optimizer_steps_done reset; the LONGEST segment
# is the fresh attempt that contains the healthy warmup + the cliff.
mg = f"{root}/runs/{train_cid}/train/metrics_global.jsonl"
trace = []
for _l in (open(mg) if os.path.exists(mg) else []):
    _l = _l.strip()
    if not _l:
        continue
    try:
        t = json.loads(_l)
        trace.append((int(t.get("optimizer_steps_done", 0) or 0),
                      float(t.get("global_reward_mean", 0) or 0),
                      float((t.get("rl_metrics", {}) or {}).get("d_bank_abs_mean", 0) or 0)))
    except Exception:
        pass  # torn line
segments, cur, prev = [], [], 0
for t_ in trace:
    if t_[0] <= prev and cur:
        segments.append(cur); cur = []
    cur.append(t_); prev = t_[0]
if cur:
    segments.append(cur)
main_seg = max(segments, key=len) if segments else []
zero_batches = [s for s, m, _ in main_seg if m == 0.0]
nonzero = [(s, m) for s, m, _ in main_seg if m > 0.0]
last_nz = max(nonzero, key=lambda x: x[0]) if nonzero else (None, None)
stopped_at = max((s for s, _, _ in main_seg), default=0)
d_bank_max = max((db for _, _, db in trace), default=0.0)
resumed_segments = [s for s in segments if s is not main_seg]
resumed_all_zero = all(m == 0.0 for seg in resumed_segments for _, m, _ in seg) if resumed_segments else None
# checkpoint provenance: adapter_dir -> .../train/step_NNNN/adapter.pt
ckpt = {}
ckpt_dir = os.path.dirname(adapter_dir)
ckpt_fp = os.path.join(ckpt_dir, "checkpoint.json")
if os.path.exists(ckpt_fp):
    try:
        ckpt = json.load(open(ckpt_fp))
    except Exception:
        pass
pdig = ""
try:
    pdig = str(json.load(open(os.path.join(base, rows[0]["file"]))).get("policy_digest", ""))
except Exception:
    pass
rep = {
    "ok": True, "model": "27B",
    "mode": "user_ordered_collapse_ckpt_eval",
    "arm": arm,
    "arm_definition": {"aux_weight": 0.01, "outcome_advantage": "zero",
                       "aux_skip_zero_outcome_batches": False,
                       "bank": "banks/alfworld_bank_adv_v1_27b",
                       "lambda_rationale": "0.01 = only positive dose in fixed-code screen"},
    "train_cid": train_cid, "eval_cid": eval_cid,
    "train": {
        "formal_train_completed": False,
        "stopped_at_optimizer_steps_done": stopped_at,
        "stop_reason": ("batches 12-16 all zero (5 consecutive, 0/16 episodes each, infra=0, "
                        "action tokens normal, teacher signal still firing d_bank 0.018-0.043) — "
                        "cliff reproduced EXACTLY (same position, same shape) in two independent "
                        "runs: 7zk8m attempt3 and iknu3's fresh retrain (batch 1-11 healthy "
                        "0.25-0.75) → necessity confirmed. Watchdog zero_reward_mean stopped each "
                        "run; the 3 within-job retries resumed from post-cliff checkpoints, "
                        "stayed at zero and were watchdog-stopped each time (retryConfig "
                        "exhausted). User order 2026-12-01: 两组Only-OPD的训练如果必然崩塌，就用"
                        "崩塌前最后一个ckpt进行测评即可"),
        "collapse_evidence": {"consecutive_zero_batches": len(zero_batches),
                              "first_zero_step": min(zero_batches) if zero_batches else None,
                              "last_nonzero_optimizer_step": last_nz[0],
                              "last_nonzero_mean_r": last_nz[1],
                              "n_platform_retry_segments": len(resumed_segments),
                              "resumed_segments_all_zero": resumed_all_zero,
                              "cliff_reproduced_in_two_independent_runs": True,
                              "second_run_reference": "7zk8m attempt3 + iknu3 attempt0 (docs/alfworld_1ep_threearm_twomodel_20261130.md v7/v10)"},
        "eval_checkpoint": {"adapter_path": adapter_dir,
                            "checkpoint_schema": ckpt.get("schema"),
                            "checkpoint_global_step": (ckpt.get("identity", {}) or {}).get("global_step"),
                            "cadence_note": ("collapse onset is batch 12 (first zero batch); "
                                             "checkpoint_every=5 → step_0010 (written after "
                                             "healthy batch 10; batches 1-11 all healthy 0.25-0.75) "
                                             "IS strictly pre-onset — a true pre-collapse reading, "
                                             "unlike the 9B arm where onset step 2 predates the "
                                             "first checkpoint (step_0005 already 3 batches in)"),
                            "sampler_position": ckpt.get("sampler_position")},
        "d_bank_abs_mean_max": round(d_bank_max, 6),
        "policy_digest_at_eval": pdig,
    },
    "eval": {"harness": rows[0]["harness"], "n_tasks": rows[0]["n"], "seeds": [r_["seed"] for r_ in rows],
             "per_seed": rows, "mean": round(mean, 4), "std_sample": round(std, 4),
             "avg_output_tokens_mean": round(statistics.fmean(toks)) if toks else None},
    "old_matrix_reference": {"t3am_harnessopd": 0.5349, "only_opd": 0.2885, "only_rl": 0.6667, "base_zero": 0.2071,
                             "source": "docs/alfworld_experiment_record_20261127.md (OLD-code-era matrix, 134 final_test)"},
    "provenance": {"pre_registration": "docs/alfworld_1ep_threearm_twomodel_20261130.md",
                   "collector": f"collapsed-arm evalonly job (entry_1ep_threearm_evalonly_27B_8gpu_20261202_r1.sh tag={report_tag})",
                   "train_seed": 17, "eval_seeds": [42, 123, 2024],
                   "interpretation_rule": "compare against other arms' FULL-BUDGET formals with the training-budget asymmetry in mind (10 optimizer steps vs 42)"},
}
os.makedirs(f"{root}/runs/{eval_cid}", exist_ok=True)
with open(f"{root}/runs/{eval_cid}/trained_eval_summary.json", "w") as f:
    json.dump(rows, f, indent=1)
rp = f"{root}/runs/1ep_threearm_27b_{arm}_{report_tag}_report.json"
with open(rp, "w") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
for r_ in rows:
    print("seed", r_["seed"], "score=%.4f" % r_["score"], "nz=%s/%s" % (r_["nonzero"], r_["n"]), "tok=%s" % r_["avg_output_tokens"])
print(f"ARM {arm} collapse-ckpt eval: mean={mean:.4f} std={std:.4f} over {len(rows)} seeds (n={rows[0]['n']})")
print(f"report -> {rp}")
PYCOLLAPSE
step "evalonly27b DONE (arm=$ARM seeds=[$SEEDS])"
echo "1ep threearm evalonly 27b END"
