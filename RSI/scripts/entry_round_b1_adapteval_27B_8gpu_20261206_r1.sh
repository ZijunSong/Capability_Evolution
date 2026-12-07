#!/usr/bin/env bash
# ALFWorld 27B round-B1 three-arm ADAPTER development eval (plan v2 §7.1),
# 2026-12-06 r1.  Fork of the probe entry (proven chain) with per-cell
# adapter wiring.
#
# Question (§7.1): which training arm internalized finish_clear_pending
# best, can the pruned deployment deliver, and does runtime q still add
# value on the trained model?  Four cells on the SAME panel/seeds/scorer:
#   A_R : arm A adapter (outcome-only) + residual bank R
#   B_R : arm B adapter (min teacher)  + residual bank R
#   C_R : arm C adapter (q teacher)    + residual bank R
#   C_E : arm C adapter + full bank E_1   (runtime q added back)
# (M_parent,E) baseline is REUSED from the probe formal artifact
# (identity re-gated), per plan §7.2 cache-reuse rule.
#
# Parents proven in pod:
#   * entry_round_b1_probe_27B_8gpu_20261205_r1.sh — same dep chain, model
#     copy, runtime cfg construction, panel-manifest wiring, worker env.
#   * _maybe_load_trained_adapter (providers/factory.py) — strict adapter
#     load from RSI_POLICY_ADAPTER env, defaults r32/alpha64/Qwen3 targets
#     = exactly the training geometry.
#   * run_eval(expected_policy_digest=..., expected_bank_digest=...) —
#     hard identity refusal inside the eval service.
#
# Env (queue imageCommand):
#   ADAPTEVAL_MODE  smoke (default) | formal
#   ADAPTEVAL_TAG   r1/r2/... job tag
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
cd "$RSI_ROOT"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODE="${ADAPTEVAL_MODE:-smoke}"
TAG="${ADAPTEVAL_TAG:-r1}"
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
BASE_CFG=configs/rsi_alfworld_react_27b_v3.yaml
SPLIT_MANIFEST="$RSI_ROOT/data/splits/round_20261202_alfworld_split.json"
DRIVER_LOCAL=/tmp/rsi_round_b1_adapteval_driver.py
DEPS_LOCAL=/tmp/rsi_b1_adapteval_deps_chain.sh
OUT_DIR="$RSI_ROOT/runs/round_b1_adapteval_27b_${MODE}_${TAG}"
RUNS_ROOT="$RSI_ROOT/runs"
case "$MODE" in
  smoke)  CAMPAIGN="eval_round_b1_adapteval_27b_smoke"; PANEL=probe_dev;   MAXT=16; SEEDS="42";;
  formal) CAMPAIGN="eval_round_b1_adapteval_27b_formal"; PANEL=decision_dev; MAXT=0; SEEDS="42 123";;
  *) echo "FATAL: ADAPTEVAL_MODE must be smoke|formal"; exit 1;;
esac
# Overrides for partial-internalization third-seed runs (2026-12-07 s7):
# ADAPTEVAL_SEEDS / ADAPTEVAL_CELLS / ADAPTEVAL_BASELINE_ROWS.  Inert by
# default (fall back to the mode table / driver defaults above).
SEEDS="${ADAPTEVAL_SEEDS:-$SEEDS}"
CELLS_ARG="${ADAPTEVAL_CELLS:-}"
BASELINE_ROWS="${ADAPTEVAL_BASELINE_ROWS:-}"
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }

step "STAGE 0: pin driver+deps copies (mid-run FS edits immune) + sha256 provenance"
mkdir -p "$OUT_DIR"
cp "$RSI_ROOT/scripts/run_round_b1_adapteval.py" "$DRIVER_LOCAL"
cp "$RSI_ROOT/scripts/_deps_alfworld_chain.sh" "$DEPS_LOCAL"
sha256sum "$DRIVER_LOCAL" "$DEPS_LOCAL" | tee "$OUT_DIR.sha256"

step "STAGE 1/5: alfworld dep chain (proven E1 chain, local copy)"
bash "$DEPS_LOCAL" || { step "FATAL: alfworld dep chain failed"; exit 1; }
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true
step "STAGE 1/5 DONE"

step "STAGE 2/5: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
step "STAGE 2/5 DONE"

step "STAGE 3/5: runtime cfg + adapter identity pre-checks (fail-loud BEFORE eval)"
RUNTIME_CFG="/tmp/rsi_round_b1_adapteval_${MODE}_${TAG}.yaml"
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
python3 - "$RUNTIME_CFG" "$CAMPAIGN" "$SPLIT_MANIFEST" "$MODEL_LOCAL" "$RUNS_ROOT" << PYEOF
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/$BASE_CFG"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"   # base weights; adapters arrive via env per cell
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RUNS_ROOT"
cfg["suite"]["split_manifest"] = "$SPLIT_MANIFEST"
cfg["suite"]["manifest_is_authoritative"] = True
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("adapteval cfg ready:", "$CAMPAIGN")
PYEOF
python3 -m rsi.cli data prepare --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  prepare ok')"
python3 -m rsi.cli data validate --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - << 'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
print(f"prewarm done: {time.time()-t0:.0f}s", flush=True)
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json
export RSI_PANEL_WORKERS="${RSI_PANEL_WORKERS:-8}"
# Adapter identity pre-checks (cheap structural pass): every cell arm's
# export must exist, carry a policy_artifact with parent=M_0, and a matching
# adapter.pt.  The DIGEST-face check (eval worker identity = factory formula
# sha256(base|adigest), cross-checked against the export digest) happens in
# the driver BEFORE any episode — smoke qz5tb lesson: a structural-only
# pre-check passed while the digest gate failed after a full cell ran.
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
python3 - << 'PYCK'
import json, os, sys
root = "/mnt/songzijun/Capability_Evolution/RSI/runs"
arms = {"A": f"{root}/round_b1_27b_20261202_r1_arma/train/export",
        "B": f"{root}/round_b1_27b_20261202_r1_armb/train/export",
        "C": f"{root}/round_b1_27b_20261202_r1_armc/train/export"}
for a, d in arms.items():
    assert os.path.isfile(f"{d}/adapter.pt"), f"arm {a}: adapter.pt missing: {d}"
    art = json.load(open(f"{d}/policy_artifact.json"))["artifact"]
    pid, parent = art["policy_id"], art["parent_policy_id"]
    assert len(pid) == 64 and len(parent) == 64, f"arm {a}: digest lengths"
    assert parent.startswith("944c658d"), f"arm {a}: parent {parent[:8]} != M_0"
    print(f"  arm {a}: policy …{pid[:8]} parent …{parent[:8]} ok")
print("adapter identity pre-checks PASS (3/3)")
PYCK
# Fresh-namespace guard (§7.5 assert_fresh_eval_dir): a previous attempt's
# aggregates in this campaign's eval dir would make every write fail AFTER
# its cell ran.  Archive the whole namespace up front — nothing is deleted,
# provenance preserved under a timestamped name.
EVAL_NS="$RSI_ROOT/runs/${CAMPAIGN}"
if [ -d "$EVAL_NS" ] && [ -n "$(ls -A "$EVAL_NS" 2>/dev/null)" ]; then
  ARCH_TS=$(date +%Y%m%d_%H%M%S)
  mv "$EVAL_NS" "${EVAL_NS}_archived_${ARCH_TS}"
  step "archived stale eval namespace -> $(basename "${EVAL_NS}_archived_${ARCH_TS}")"
fi
step "STAGE 3/5 DONE"

step "STAGE 4/5: adapter eval cells panel=$PANEL max=$MAXT seeds=[$SEEDS] mode=$MODE"
set +e
ARGS=(--config "$RUNTIME_CFG" --mode "$MODE" --panel "$PANEL" --out "$OUT_DIR")
if [ "$MAXT" -gt 0 ]; then ARGS+=(--max-tasks "$MAXT"); fi
ARGS+=(--seeds $SEEDS)
if [ -n "$CELLS_ARG" ]; then ARGS+=(--cells $CELLS_ARG); fi
if [ -n "$BASELINE_ROWS" ]; then ARGS+=(--baseline-rows "$BASELINE_ROWS"); fi
python3 "$DRIVER_LOCAL" "${ARGS[@]}" \
  2>&1 | tee "$OUT_DIR.driver_console.log" | tail -60
RC=${PIPESTATUS[0]}
set -e
step "driver exit rc=$RC"
[ "$RC" = "0" ] || { step "FATAL: adapteval driver failed rc=$RC"; exit 1; }
step "STAGE 4/5 DONE"

step "STAGE 5/5: report presence gate"
test -f "$OUT_DIR/adapteval_report.json" || { step "FATAL: report missing"; exit 1; }
test -f "$OUT_DIR/episode_adapteval.jsonl" || { step "FATAL: episode rows missing"; exit 1; }
python3 - "$OUT_DIR" << 'PY'
import json, sys
out = sys.argv[1]
rep = json.load(open(f"{out}/adapteval_report.json"))
assert rep.get("ok") is True, rep.get("problems", "report not ok")
n_rows = sum(1 for _ in open(f"{out}/episode_adapteval.jsonl"))
print(f"report ok; episode rows={n_rows}")
for k, v in (rep.get("matrix") or {}).items():
    p = v.get("pooled", {})
    print(f"  {k}: pooled={p.get('mean_delta_pp')}pp CI[{p.get('bootstrap',{}).get('lo_pp')},{p.get('bootstrap',{}).get('hi_pp')}] b2g/g2b={p.get('n_bad_to_good')}/{p.get('n_good_to_bad')}")
PY
step "round-B1 adapteval $MODE DONE ($CAMPAIGN)"
echo "round b1 adapteval END"
