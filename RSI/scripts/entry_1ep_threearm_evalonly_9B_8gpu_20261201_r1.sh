#!/usr/bin/env bash
# 1ep-threearm EVAL-ONLY parallel seed job (9B, 2026-12-01).
# Purpose: run formal-seed evals in their own 8-GPU job(s) instead of the
# training job's serial tail (user directive: parallel seed evals), and —
# user order 2026-12-01 — eval a COLLAPSED arm from its last usable
# checkpoint instead of burning the full budget on a collapsed run.
#
# Convergence contract with the main entry (entry_1ep_threearm_9B_*):
#   * the runtime eval config is built from the SAME base yaml with the SAME
#     campaign_id / runs_root / absolute manifest / same local model path ->
#     rsi.cli writes the SAME hashed filename into the SAME shared dir
#     (runs/<eval_cid>/eval/), which the main job's collector globs.
#   * if the main job concurrently runs the same seed, both artifacts are
#     legitimate readings of the same (adapter, seed, manifest) triple; the
#     per-seed dedupe keeps exactly ONE file per seed so every collector's
#     hard gate (rows == 3) sees a clean dir.
#   * best-effort collect: when all three formal seed files are present, run
#     the same collector as the main entry (identical content -> last writer
#     wins safely).
#
# Env (set by the queue imageCommand):
#   EVAL_SEED          single seed (e.g. 2024) — the onlyrl parallel rescue case
#   EVAL_SEEDS         optional multi-seed list ("42 123 2024") — overrides EVAL_SEED
#   EVAL_ARM           onlyrl (default) | onlyopd | harnessopd
#   EVAL_ADAPTER_DIR   optional adapter override (e.g. .../train/step_0005/adapter.pt
#                      — factory.py accepts a bare .pt file); default = train/export
#   EVAL_REPORT_TAG    optional; when set, the collapsed-arm collector writes
#                      runs/1ep_threearm_9b_<arm>_<tag>_report.json with full
#                      collapse evidence + checkpoint provenance instead of the
#                      standard formal report
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
cd "$RSI_ROOT"
# rsi.cli is a src-layout package — without this, `python3 -m rsi.cli` dies
# with ModuleNotFoundError (afzse/8z6gv 3-attempt burn, 2026-12-01 11:22).
# Mirrors the main training entry's line 44.
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
ARM="${EVAL_ARM:-onlyrl}"
TRAIN_CID="harnessopd_adv_alfworld_1ep9b_${ARM}_r1"
EVAL_CID="eval_1ep_threearm_9b_${ARM}"
SEEDS="${EVAL_SEEDS:-${EVAL_SEED:-}}"
[ -n "$SEEDS" ] || { echo "FATAL: EVAL_SEED or EVAL_SEEDS required"; exit 1; }
ADAPTER="${EVAL_ADAPTER_DIR:-$RSI_ROOT/runs/$TRAIN_CID/train/export}"
REPORT_TAG="${EVAL_REPORT_TAG:-}"
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
_RSI_SCRIPTS_LOCAL=/tmp/rsi_1ep_threearm_scripts
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }

step "evalonly arm=$ARM seeds=[$SEEDS] adapter=$ADAPTER STAGE 1/5: alfworld dep chain"
bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true
step "STAGE 1/5 DONE: deps ready"

step "STAGE 2/5: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
step "STAGE 2/5 DONE"

step "STAGE 3/5: eval runtime cfg (identical construction to main entry)"
RUNTIME_CFG="/tmp/rsi_1ep_threearm_evalonly_${ARM}.yaml"
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
python3 - "$RUNTIME_CFG" "$EVAL_CID" << PYEOF
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_alfworld_react_9b_v3.yaml"))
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
export RSI_ALFWORLD_OUT="/tmp/rsi_alfworld_out_1ep_evalonly_${ARM}"
mkdir -p "$RSI_ALFWORLD_OUT"
if [ -d "$ADAPTER" ]; then
  test -f "$ADAPTER/adapter.pt" || { step "FATAL: adapter dir has no adapter.pt: $ADAPTER"; exit 1; }
else
  test -f "$ADAPTER" || { step "FATAL: trained adapter missing: $ADAPTER"; exit 1; }
fi
export RSI_POLICY_ADAPTER="$ADAPTER"
export RSI_POLICY_ADAPTER_RANK=32
export RSI_POLICY_ADAPTER_ALPHA=64
step "STAGE 3/5 DONE"

for SEED in $SEEDS; do
  step "STAGE 4/5: eval seed $SEED (134 final_test, minimal harness, adapter=$ADAPTER, no bank)"
  set +e
  python3 -m rsi.cli eval --config "$RUNTIME_CFG" --harness minimal --split final_test --seed "$SEED" \
    2>&1 | tee "/tmp/rsi_1ep_evalonly_${ARM}_s${SEED}.log" | tail -6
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
# a valid artifact must parse with ok=true
def valid(fp):
    try:
        return json.load(open(fp)).get("ok") is True
    except Exception:
        return False
valid_mine = [f for f in mine if valid(f)]
for f in valid_mine[1:]:  # duplicates (concurrent main-job run): keep oldest valid
    os.remove(f)
    print("  dedupe: removed duplicate", os.path.basename(f))
print(f"  seed {seed}: {len(valid_mine)} valid file(s) kept: "
      f"{[os.path.basename(f) for f in valid_mine[:1]]}")
PYDEDUP
done
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
step "STAGE 4/5 DONE (all seeds: $SEEDS)"

step "STAGE 5/5: collect"
if [ -n "$REPORT_TAG" ]; then
  # Collapsed-arm collector (user order 2026-12-01: 必然塌缩的臂用崩塌前最后
  # ckpt 测评).  Writes a dedicated report — collapse evidence + checkpoint
  # provenance — and NEVER masquerades as a full-budget formal.
  python3 - "$EVAL_CID" "$ARM" "$TRAIN_CID" "$RSI_ROOT" "$REPORT_TAG" "$ADAPTER" << 'PYCOLLAPSE'
import glob, json, os, statistics, sys
eval_cid, arm, train_cid, root, report_tag, adapter_dir = sys.argv[1:7]
base = f"{root}/runs/{eval_cid}/eval/"
rows = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    try:
        d = json.load(open(fp))
    except Exception:
        continue  # torn/in-flight file from a concurrent writer
    r = d.get("result", d)
    s = r.get("suite", {})
    for dom in s.get("domains", []):
        pt = dom.get("per_task", {})
        rows.append({"file": os.path.basename(fp), "harness": d.get("harness"), "seed": d.get("seed"),
                     "n": dom.get("n"), "score": round(dom.get("score", 0), 4),
                     "nonzero": sum(1 for v in pt.values() if v > 0)})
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
# collapse evidence from the stopped training run's metrics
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
zero_batches = [s for s, m, _ in trace if m == 0.0]
nonzero = [(s, m) for s, m, _ in trace if m > 0.0]
last_nz = max(nonzero, key=lambda x: x[0]) if nonzero else (None, None)
stopped_at = max((s for s, _, _ in trace), default=0)
d_bank_max = max((db for _, _, db in trace), default=0.0)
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
    "ok": True, "model": "9B",
    "mode": "user_ordered_collapse_ckpt_eval",
    "arm": arm,
    "arm_definition": {"aux_weight": 0.01, "outcome_advantage": "zero",
                       "aux_skip_zero_outcome_batches": False,
                       "bank": "banks/alfworld_bank_adv_v1",
                       "lambda_rationale": "0.01 = only positive dose in fixed-code screen"},
    "train_cid": train_cid, "eval_cid": eval_cid,
    "train": {
        "formal_train_completed": False,
        "stopped_at_optimizer_steps_done": stopped_at,
        "stop_reason": ("16 consecutive zero-reward batches (steps 2-17, 0/16 episodes solved each, "
                        "infra=0, action format normal) — deterministic repeat of the v3 collapse "
                        "under the same seed; user ordered stop + pre-collapse-checkpoint eval "
                        "(2026-12-01: 两组Only-OPD的训练如果必然崩塌，就用崩塌前最后一个ckpt进行测评即可)"),
        "collapse_evidence": {"consecutive_zero_batches": len(zero_batches),
                              "first_zero_step": min(zero_batches) if zero_batches else None,
                              "last_nonzero_optimizer_step": last_nz[0],
                              "last_nonzero_mean_r": last_nz[1]},
        "eval_checkpoint": {"adapter_path": adapter_dir,
                            "checkpoint_schema": ckpt.get("schema"),
                            "checkpoint_global_step": (ckpt.get("identity", {}) or {}).get("global_step"),
                            "cadence_note": ("checkpoint_every=5 and collapse onset is step 2 — NO strictly "
                                             "pre-onset checkpoint exists; step_0005 is the earliest "
                                             "(least-trained) available, hence the least-damaged eval point"),
                            "sampler_position": ckpt.get("sampler_position")},
        "d_bank_abs_mean_max": round(d_bank_max, 6),
        "policy_digest_at_eval": pdig,
    },
    "eval": {"harness": rows[0]["harness"], "n_tasks": rows[0]["n"], "seeds": [r_["seed"] for r_ in rows],
             "per_seed": rows, "mean": round(mean, 4), "std_sample": round(std, 4)},
    "old_matrix_reference": {"t3am_harnessopd": 0.5349, "only_opd": 0.2885, "only_rl": 0.6667, "base_zero": 0.2071,
                             "source": "docs/alfworld_experiment_record_20261127.md (OLD-code-era matrix, 134 final_test)"},
    "provenance": {"pre_registration": "docs/alfworld_1ep_threearm_twomodel_20261130.md",
                   "collector": f"collapsed-arm evalonly job (entry_1ep_threearm_evalonly_9B_8gpu_20261201_r1.sh tag={report_tag})",
                   "train_seed": 17, "eval_seeds": [42, 123, 2024],
                   "interpretation_rule": "compare against other arms' FULL-BUDGET formals with the training-budget asymmetry in mind"},
}
os.makedirs(f"{root}/runs/{eval_cid}", exist_ok=True)
with open(f"{root}/runs/{eval_cid}/trained_eval_summary.json", "w") as f:
    json.dump(rows, f, indent=1)
rp = f"{root}/runs/1ep_threearm_9b_{arm}_{report_tag}_report.json"
with open(rp, "w") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
for r_ in rows:
    print("seed", r_["seed"], "score=%.4f" % r_["score"], "nz=%s/%s" % (r_["nonzero"], r_["n"]))
print(f"ARM {arm} collapse-ckpt eval: mean={mean:.4f} std={std:.4f} over {len(rows)} seeds (n={rows[0]['n']})")
print(f"report -> {rp}")
PYCOLLAPSE
else
  # standard best-effort collect — identical collector to the main entry (formal mode)
  python3 - "$EVAL_CID" "$ARM" "$TRAIN_CID" "$RSI_ROOT" << 'PYCOLLECT'
import glob, json, os, statistics, sys
eval_cid, arm, train_cid, root = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
mode = "formal"
batches = 42
base = f"{root}/runs/{eval_cid}/eval/"
rows = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    try:
        d = json.load(open(fp))
    except Exception:
        continue  # torn/in-flight file from a concurrent writer
    r = d.get("result", d)
    s = r.get("suite", {})
    for dom in s.get("domains", []):
        pt = dom.get("per_task", {})
        rows.append({"file": os.path.basename(fp), "harness": d.get("harness"), "seed": d.get("seed"),
                     "n": dom.get("n"), "score": round(dom.get("score", 0), 4),
                     "nonzero": sum(1 for v in pt.values() if v > 0)})
expect_seeds = 3
if len(rows) != expect_seeds:
    print(f"[collect skipped] rows={len(rows)} (need {expect_seeds}) — seeds still in flight; "
          "main job's collector will run when all three land")
    sys.exit(0)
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
tr = json.load(open(f"{root}/runs/{train_cid}/train/train_result.json"))
mg = f"{root}/runs/{train_cid}/train/metrics_global.jsonl"
db = []
for _l in (open(mg) if os.path.exists(mg) else []):
    _l = _l.strip()
    if not _l:
        continue
    try:
        db.append(float(json.loads(_l).get("rl_metrics", {}).get("d_bank_abs_mean", 0) or 0))
    except Exception:
        pass
old_ref = {"t3am_harnessopd": 0.5349, "only_opd": 0.2885, "only_rl": 0.6667, "base_zero": 0.2071,
           "source": "docs/alfworld_experiment_record_20261127.md (OLD-code-era matrix, 134 final_test)"}
rep = {
    "ok": True, "model": "9B", "mode": mode, "arm": arm,
    "arm_definition": {"aux_weight": {"harnessopd": 0.01, "onlyopd": 0.01, "onlyrl": 0.0}[arm],
                       "outcome_advantage": {"harnessopd": "official", "onlyopd": "zero", "onlyrl": "official"}[arm],
                       "bank": None if arm == "onlyrl" else "banks/alfworld_bank_adv_v1",
                       "lambda_rationale": "0.01 = only positive dose in fixed-code screen"},
    "train_cid": train_cid, "eval_cid": eval_cid,
    "train": {"ok": tr.get("ok"), "rollout_batches_done": tr.get("rollout_batches_done"),
              "optimizer_steps_done": tr.get("optimizer_steps_done"), "batches_expected": batches,
              "d_bank_abs_mean_max": max(db) if db else 0.0,
              "adapter_digest": (tr.get("export", {}) or {}).get("adapter_digest")},
    "eval": {"harness": rows[0]["harness"], "n_tasks": rows[0]["n"], "seeds": [r_["seed"] for r_ in rows],
             "per_seed": rows, "mean": round(mean, 4), "std_sample": round(std, 4)},
    "old_matrix_reference": old_ref,
    "provenance": {"pre_registration": "docs/alfworld_1ep_threearm_twomodel_20261130.md",
                   "collector": "evalonly parallel seed job (entry_1ep_threearm_evalonly_9B_8gpu_20261201_r1.sh)",
                   "train_seed": 17, "eval_seeds": [42, 123, 2024]},
}
out_dir = f"{root}/runs/{eval_cid}"
os.makedirs(out_dir, exist_ok=True)
with open(f"{out_dir}/trained_eval_summary.json", "w") as f:
    json.dump(rows, f, indent=1)
rp = f"{root}/runs/1ep_threearm_9b_{arm}_report.json"
with open(rp, "w") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
for r_ in rows:
    print("seed", r_["seed"], "score=%.4f" % r_["score"], "nz=%s/%s" % (r_["nonzero"], r_["n"]))
print(f"ARM {arm} {mode}: mean={mean:.4f} std={std:.4f} over {len(rows)} seeds (n={rows[0]['n']})")
PYCOLLECT
fi
step "evalonly DONE (arm=$ARM seeds=[$SEEDS])"
echo "1ep threearm evalonly END"
