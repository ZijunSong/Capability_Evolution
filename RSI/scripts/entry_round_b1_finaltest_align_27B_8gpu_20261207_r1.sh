#!/usr/bin/env bash
# ALFWorld 27B round-B1 FINAL-TEST alignment eval (2026-12-07, user order:
# "都测一下final test上的结果,以对齐/mnt/songzijun/HarnessOPD_results.md当中的结果").
#
# Purpose: the B1-line numbers (student-before 49.31±1.20 / teacher-before
# 52.43±1.20 / trained C 56.60±0.60 on decision_dev 96) are on a DIFFERENT
# panel than the 1ep-threearm table (134-task final_test), so they cannot sit
# next to 61.94/69.15/72.89.  This job re-evaluates the B1 artifacts on THE
# SAME panel with THE SAME protocol: split manifest e1_alfworld_v2_confirm.json
# (the 1ep table's manifest), final_test 134 × seeds 42/123/2024, minimal and
# bank harness — five cells:
#   BASE_MIN : base M_0 + minimal             deterministic re-anchor of the
#                                             old student-before row (61.94)
#   C_MIN    : arm C adapter + minimal        B1 trained student — the row that
#                                             slots next to 72.89±1.55
#   BASE_E   : base M_0 + full bank E_1       B1 teacher-before (old row used
#                                             the 1ep champion bank 7e1ee5ec;
#                                             bank lineage differs — footnoted)
#   C_R      : arm C adapter + residual bank  B1 pruned deployment face
#   BASE_R   : base M_0 + residual bank       harness-effect isolation on the
#                                             comparable panel (minimal vs bank)
#
# Identity (offline pre-flight 2026-12-07, byte-exact): base face 944c658d…,
# C worker face 0d6e646c…, C adapter 905cf2b7…, banks minimal 1beba6d6 /
# residual 60495c0c / full a8107d83.  All gates are hard-fail BEFORE episodes
# (adapteval machine, driver run_b1_finaltest_align.py).
#
# Env (set by the queue imageCommand): ALIGN_MODE smoke|formal, ALIGN_TAG r1.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
cd "$RSI_ROOT"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODE="${ALIGN_MODE:-smoke}"
TAG="${ALIGN_TAG:-r1}"
# ALIGN_RESUME=1: continue a stopped attempt in place — existing (cell,seed)
# eval artifacts are reused via driver --resume and the namespace archive
# guard is skipped (the artifacts ARE the resume source).
RESUME="${ALIGN_RESUME:-0}"
# Seed-split parallel jobs (user order 2026-12-08: one 8-GPU job per seed):
# ALIGN_SEEDS narrows the seed set, ALIGN_CELLS narrows the cells, and
# ALIGN_CAMPAIGN gives each split job an ISOLATED namespace — mandatory,
# otherwise this entry's fresh-namespace archive guard would eat the other
# split jobs' in-flight artifacts in the shared campaign (b5bf49d lesson).
CAMPAIGN="${ALIGN_CAMPAIGN:-eval_round_b1_finaltest_align_27b_${MODE}}"
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
BASE_CFG=configs/rsi_alfworld_react_27b_v3.yaml
# THE alignment manifest — the 1ep-threearm table's split (NOT the B1-line
# round_20261202 manifest; byte-comparable panels require this exact file).
SPLIT_MANIFEST="$RSI_ROOT/data/splits/e1_alfworld_v2_confirm.json"
DRIVER_LOCAL=/tmp/rsi_b1_finaltest_align_driver.py
DEPS_LOCAL=/tmp/rsi_b1_align_deps_chain.sh
OUT_DIR="$RSI_ROOT/runs/round_b1_finaltest_align_27b_${MODE}_${TAG}"
RUNS_ROOT="$RSI_ROOT/runs"
case "$MODE" in
  smoke)  PANEL=final_test; MAXT=3; SEEDS="42";;
  formal) PANEL=final_test; MAXT=0; SEEDS="42 123 2024";;
  *) echo "FATAL: ALIGN_MODE must be smoke|formal"; exit 1;;
esac
SEEDS="${ALIGN_SEEDS:-$SEEDS}"
CELLS_ARG="${ALIGN_CELLS:-}"
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }

step "STAGE 0: pin driver+deps copies (mid-run FS edits immune) + sha256 provenance"
mkdir -p "$OUT_DIR"
cp "$RSI_ROOT/scripts/run_b1_finaltest_align.py" "$DRIVER_LOCAL"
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

step "STAGE 3/5: runtime cfg (evalfill byte-shape) + identity pre-checks"
RUNTIME_CFG="/tmp/rsi_round_b1_finaltest_align_${MODE}_${TAG}.yaml"
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
python3 - "$RUNTIME_CFG" "$CAMPAIGN" "$SPLIT_MANIFEST" "$MODEL_LOCAL" "$RUNS_ROOT" << PYEOF
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/$BASE_CFG"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"   # base weights; C adapter arrives via env per cell
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RUNS_ROOT"
cfg["suite"]["split_manifest"] = "$SPLIT_MANIFEST"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("align cfg ready:", "$CAMPAIGN")
PYEOF
python3 -m rsi.cli data prepare --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  prepare ok')"
python3 -m rsi.cli data validate --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - << 'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n = len(p.public_tasks("final_test"))
print(f"prewarm done: {time.time()-t0:.0f}s n_final_test={n}", flush=True)
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json
export RSI_PANEL_WORKERS="${RSI_PANEL_WORKERS:-8}"
# Adapter structural pre-check (arm C export only).  The digest-face check
# (worker identity = sha256(base|adigest), cross-checked against the export)
# runs inside the driver BEFORE any episode — smoke qz5tb lesson.
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
python3 - << 'PYCK'
import json, os
d = "/mnt/songzijun/Capability_Evolution/RSI/runs/round_b1_27b_20261202_r1_armc/train/export"
assert os.path.isfile(f"{d}/adapter.pt"), f"arm C: adapter.pt missing: {d}"
art = json.load(open(f"{d}/policy_artifact.json"))["artifact"]
assert len(art["policy_id"]) == 64, "arm C: policy_id length"
assert art["parent_policy_id"].startswith("944c658d"), "arm C: parent != M_0"
print(f"  arm C: policy …{art['policy_id'][:8]} parent …{art['parent_policy_id'][:8]} ok")
print("adapter identity pre-check PASS (1/1)")
PYCK
# Fresh-namespace guard: archive any previous attempt's namespace up front
# (exclusive-create would otherwise fail AFTER a cell had already run).
# Skipped in RESUME mode — the existing artifacts are the resume source.
EVAL_NS="$RSI_ROOT/runs/${CAMPAIGN}"
if [ "$RESUME" != "1" ] && [ -d "$EVAL_NS" ] && [ -n "$(ls -A "$EVAL_NS" 2>/dev/null)" ]; then
  ARCH_TS=$(date +%Y%m%d_%H%M%S)
  mv "$EVAL_NS" "${EVAL_NS}_archived_${ARCH_TS}"
  step "archived stale eval namespace -> $(basename "${EVAL_NS}_archived_${ARCH_TS}")"
fi
if [ "$RESUME" = "1" ]; then
  step "RESUME mode: reusing existing (cell,seed) artifacts, namespace NOT archived"
fi
step "STAGE 3/5 DONE"

step "STAGE 4/5: alignment cells panel=$PANEL max_per_domain=$MAXT seeds=[$SEEDS] mode=$MODE"
set +e
ARGS=(--config "$RUNTIME_CFG" --mode "$MODE" --panel "$PANEL" --out "$OUT_DIR")
if [ "$MAXT" -gt 0 ]; then ARGS+=(--max-tasks "$MAXT"); fi
ARGS+=(--seeds $SEEDS)
if [ "$RESUME" = "1" ]; then ARGS+=(--resume); fi
if [ -n "$CELLS_ARG" ]; then ARGS+=(--cells $CELLS_ARG); fi
python3 "$DRIVER_LOCAL" "${ARGS[@]}" \
  2>&1 | tee "$OUT_DIR.driver_console.log" | tail -60
RC=${PIPESTATUS[0]}
set -e
step "driver exit rc=$RC"
[ "$RC" = "0" ] || { step "FATAL: alignment driver failed rc=$RC"; exit 1; }
step "STAGE 4/5 DONE"

step "STAGE 5/5: report presence gate + alignment table print"
test -f "$OUT_DIR/finaltest_align_report.json" || { step "FATAL: report missing"; exit 1; }
test -f "$OUT_DIR/episode_finaltest_align.jsonl" || { step "FATAL: episode rows missing"; exit 1; }
python3 - "$OUT_DIR" << 'PY'
import json, sys
out = sys.argv[1]
rep = json.load(open(f"{out}/finaltest_align_report.json"))
assert rep.get("ok") is True, rep.get("problems", "report not ok")
print("report ok; cells:", rep["cells"])
for c, st in rep["cell_stats"].items():
    ps = " ".join(f"s{r['seed']}={100*r['macro_score']:.2f}" for r in st["per_seed"])
    print(f"  {c}: {100*st['mean']:.2f}% +- {100*st['std_sample']:.2f}%  [{ps}]")
for k, v in (rep.get("paired") or {}).items():
    p = v["pooled"]
    print(f"  {k}: {p['mean_delta_pp']}pp CI[{p['bootstrap']['lo_pp']},{p['bootstrap']['hi_pp']}] b2g/g2b={p['n_bad_to_good']}/{p['n_good_to_bad']}")
ac = rep.get("anchor_check_evalfill_base_min") or {}
if ac.get("present"):
    print(f"  anchor determinism vs evalfill base_min: {'BIT-EXACT' if ac.get('determinism_ok') else 'DRIFT'}")
ref = rep.get("alignment_reference") or {}
for k in ("student_before_min", "teacher_before_bank_7e1ee5ec", "trained_harnessopd_min_1ep"):
    if k in ref:
        print(f"  ref {k}: {ref[k]['mean']:.2f}% +- {ref[k]['std_sample']:.2f}%")
PY
step "round-B1 final-test alignment $MODE DONE ($CAMPAIGN)"
echo "round b1 finaltest align END"
