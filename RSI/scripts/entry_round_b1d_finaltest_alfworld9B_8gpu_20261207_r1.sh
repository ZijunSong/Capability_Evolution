#!/usr/bin/env bash
# ALFWorld 9B round-B1/D FINAL_TEST alignment eval (2026-12-08, slim rebuild).
#
# v2 r1 entry (18498B) wedged 3/3 as a platform zombie BEFORE executing one
# line (no mkdir, no logs, pod not found by 5 observation channels) while
# every <=16KB entry ran green -> 16KB image_command truncation hypothesis.
# This entry is ~6KB: the alfworld dep chain is SOURCED from the proven
# shared file (adapteval chain) and the collector lives in a standalone .py
# (scripts/run_finaltest_collect.py). Logic otherwise unchanged.
#
# Cells (x seeds 42/123/2024, panel final_test n==134, e1 confirm manifest):
#   pre_min / pre_R / pre_E : M_parent 63eea503, banks empty 1beba6d6 /
#                             residual 60495c0c / full a8107d83, no adapter
#   d_min  / d_R            : B1-D adapter d7331b95 (worker e42dfb5b) with
#                             minimal / residual deployment faces
# Smoke (FINALTEST_SMOKE=1): seed 42, cells pre_min+d_min, cap 6 tasks.
#
# v3 path fix (2026-12-08): canary p8hfb proved the payload non-poisonous
# (entry executed end-to-end under the green-clone envelope) but exposed a
# wiring bug: the idempotent-skip glob and the collector both scanned
# $OUT_ROOT(/eval/) while the eval driver actually writes artifacts to
# runs/eval_${CAMPAIGN}/eval/ (see cell-log result_path). Consequence:
# collector FATAL (empty pool) -> rc!=0 -> 3 platform retries died
# identically on a ~20 min cadence. Fix: skip glob and FT_OUT_ROOT point at
# the real artifact dir; the report is copied back to OUT_ROOT (canonical).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
RUNTIME_CFG=/tmp/rsi_round_b1d_finaltest_alfworld9b_cfg.yaml
SMOKE="${FINALTEST_SMOKE:-0}"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round b1d finaltest alfworld9b)"' EXIT

if [ "$SMOKE" = "1" ]; then
  CAMPAIGN="eval_round_b1d_finaltest_alfworld9b_smoke"; MAXFLAG="--max-per-domain 6"
  SEEDS=(42); CELLS=(pre_min d_min); EXPECT_N=6
  OUT_ROOT="$RSI_ROOT/runs/round_b1d_finaltest_alfworld9b_smoke_20261207"
else
  CAMPAIGN="eval_round_b1d_finaltest_alfworld9b_20261207"; MAXFLAG=""
  SEEDS=(${FT_SEED_ONLY:-42 123 2024}); CELLS=(pre_min pre_R pre_E d_min d_R); EXPECT_N=134
  OUT_ROOT="$RSI_ROOT/runs/round_b1d_finaltest_alfworld9b_20261207"
fi
mkdir -p "$OUT_ROOT"
EVAL_DIR="$RSI_ROOT/runs/${CAMPAIGN}/eval"   # real eval-driver artifact dir; campaign_id already carries the eval_ prefix (result_path proof, dry-run 12-08)

step "STAGE 1/5: alfworld dep chain (proven shared file, local copy)"
DEPS_LOCAL=/tmp/rsi_b1_finaltest_deps_chain.sh
cp "$RSI_ROOT/scripts/_deps_alfworld_chain.sh" "$DEPS_LOCAL"
sha256sum "$DEPS_LOCAL" | tee "$OUT_ROOT.deps_sha256"
bash "$DEPS_LOCAL" || { step "FATAL: alfworld dep chain failed"; exit 1; }
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

step "STAGE 2/5: model pre-copy + identity gates"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"
D_EXPORT="$RSI_ROOT/runs/round_b1d_alfworld9b_20261207_r1/train/export"
export FT_P16_PRE=63eea503707c6dc0   # M_0 pod face (probe formal artifacts)
export FT_P16_D=e42dfb5bceeb220a     # D eval-worker face (offline lock)
python3 - <<'PYCK'
import json, os
from rsi.harness.loader import load_bank, load_empty_bank
root = "/mnt/songzijun/Capability_Evolution/RSI"
rd = load_bank(f"{root}/banks/round_20261202/round_b1_residual").bank_digest
fd = load_bank(f"{root}/banks/round_20261202/round_b1_full").bank_digest
ed = load_empty_bank().bank_digest
assert rd.startswith("60495c0c"), f"residual bank drifted: {rd[:8]}"
assert fd.startswith("a8107d83"), f"full bank drifted: {fd[:8]}"
assert ed.startswith("1beba6d6"), f"empty bank drifted: {ed[:8]}"
art = json.load(open(f"{root}/runs/round_b1d_alfworld9b_20261207_r1/train/export/policy_artifact.json"))["artifact"]
assert art["parent_policy_id"].startswith("63eea503") and art["policy_id"].startswith("d7331b95")
assert os.path.isfile(f"{root}/runs/round_b1d_alfworld9b_20261207_r1/train/export/adapter.pt")
print(f"identity OK: R={rd[:8]} E={fd[:8]} min={ed[:8]} D=…d7331b95 parent 63eea503")
PYCK
# re-derive envs in the shell (python can't export to parent)
export FT_BANK_RESIDUAL=$(PYTHONPATH="$RSI_ROOT/src" python3 -c "from rsi.harness.loader import load_bank; print(load_bank('$RSI_ROOT/banks/round_20261202/round_b1_residual').bank_digest)")
export FT_BANK_FULL=$(PYTHONPATH="$RSI_ROOT/src" python3 -c "from rsi.harness.loader import load_bank; print(load_bank('$RSI_ROOT/banks/round_20261202/round_b1_full').bank_digest)")
export FT_BANK_EMPTY=$(PYTHONPATH="$RSI_ROOT/src" python3 -c "from rsi.harness.loader import load_empty_bank; print(load_empty_bank().bank_digest)")

step "STAGE 3/5: runtime cfg + prepare/validate (e1 confirm manifest)"
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_alfworld_react_9b_v3.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
cfg["suite"]["split_manifest"] = "$RSI_ROOT/data/splits/e1_alfworld_v2_confirm.json"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", "$CAMPAIGN")
PY
python3 -m rsi.cli data prepare --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', d['domains']['alfworld'])"
python3 -m rsi.cli data validate --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - <<'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n2 = len(p.public_tasks("final_test"))
print(f"prewarm done: {time.time()-t0:.0f}s final_test={n2}", flush=True)
assert n2 > 0
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json
export RSI_PANEL_WORKERS=7

step "STAGE 4/5: cells panel=final_test seeds=[${SEEDS[*]}] mode smoke=$SMOKE"
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
run_cell() {
  local CELL="$1" HARNESS="$2" BANKARG="$3" DIG8="$4" P16="$5" SEED="$6" WITH_ADAPTER="$7"
  local existing
  existing=$(ls "$EVAL_DIR"/eval_final_test_${HARNESS}_${DIG8}_${SEED}_${P16}*.json 2>/dev/null | head -1 || true)
  if [ -n "$existing" ]; then
    step "cell $CELL seed $SEED: artifact present — idempotent skip"; return 0
  fi
  step "-- cell $CELL: seed $SEED (adapter=$WITH_ADAPTER) --"
  if [ "$WITH_ADAPTER" = "1" ]; then
    export RSI_POLICY_ADAPTER="$D_EXPORT" RSI_POLICY_ADAPTER_RANK=32 RSI_POLICY_ADAPTER_ALPHA=64
  else
    unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
  fi
  if [ "$HARNESS" = "minimal" ]; then
    python3 -m rsi.cli eval --config $RUNTIME_CFG --harness minimal --split final_test --seed $SEED $MAXFLAG \
      2>&1 | tee "$OUT_ROOT/cell_${CELL}_s$SEED.log" | tail -3
  else
    python3 -m rsi.cli eval --config $RUNTIME_CFG --harness bank --bank "$BANKARG" --split final_test --seed $SEED $MAXFLAG \
      2>&1 | tee "$OUT_ROOT/cell_${CELL}_s$SEED.log" | tail -3
  fi
}
for SEED in "${SEEDS[@]}"; do
  for CELL in "${CELLS[@]}"; do
    case "$CELL" in
      pre_min) run_cell "$CELL" minimal "" "${FT_BANK_EMPTY:0:8}" "$FT_P16_PRE" "$SEED" 0;;
      pre_R)   run_cell "$CELL" bank "$RSI_ROOT/banks/round_20261202/round_b1_residual" "${FT_BANK_RESIDUAL:0:8}" "$FT_P16_PRE" "$SEED" 0;;
      pre_E)   run_cell "$CELL" bank "$RSI_ROOT/banks/round_20261202/round_b1_full" "${FT_BANK_FULL:0:8}" "$FT_P16_PRE" "$SEED" 0;;
      d_min)   run_cell "$CELL" minimal "" "${FT_BANK_EMPTY:0:8}" "$FT_P16_D" "$SEED" 1;;
      d_R)     run_cell "$CELL" bank "$RSI_ROOT/banks/round_20261202/round_b1_residual" "${FT_BANK_RESIDUAL:0:8}" "$FT_P16_D" "$SEED" 1;;
      *) echo "[FATAL] unknown cell $CELL"; exit 1;;
    esac
  done
done
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true

step "STAGE 5/5: collector (standalone, env-driven)"
COLLECTOR_LOCAL=/tmp/rsi_finaltest_collect.py
cp "$RSI_ROOT/scripts/run_finaltest_collect.py" "$COLLECTOR_LOCAL"
export FT_OUT_ROOT="$RSI_ROOT/runs/${CAMPAIGN}" FT_CELLS="${CELLS[*]}" FT_SEEDS="${SEEDS[*]}" \
  FT_EXPECT_N="$EXPECT_N" FT_SMOKE="$SMOKE" FT_CAMPAIGN="$CAMPAIGN" FT_D_EXPORT="$D_EXPORT"
if [ -n "${FT_SEED_ONLY:-}" ]; then
  export FT_REPORT_PATH="$RSI_ROOT/runs/${CAMPAIGN}/finaltest_report_s${FT_SEED_ONLY}.json"
fi
python3 "$COLLECTOR_LOCAL"
# v6 fix (2026-12-08): report path must match the collector's actual output
# path (FT_REPORT_PATH shard report when FT_SEED_ONLY is set, default shared
# path otherwise). The v5 entry cp'd the hardcoded shared path unconditionally
# -> cp failed (rc=1) AFTER all cells landed and the collector passed, killing
# all three shard jobs post-data (s42/s2024 failed, s123 manually killed;
# artifacts + in-pod shard reports all intact — data zero loss, canonical
# report regenerated locally).
REPORT_SRC="$RSI_ROOT/runs/${CAMPAIGN}/finaltest_report.json"
if [ -n "${FT_SEED_ONLY:-}" ]; then
  REPORT_SRC="$RSI_ROOT/runs/${CAMPAIGN}/finaltest_report_s${FT_SEED_ONLY}.json"
  cp "$REPORT_SRC" "$OUT_ROOT/finaltest_report_s${FT_SEED_ONLY}.json"
else
  cp "$REPORT_SRC" "$OUT_ROOT/finaltest_report.json"
fi

step "round B1/D final_test alignment complete — report: $OUT_ROOT/finaltest_report.json"
