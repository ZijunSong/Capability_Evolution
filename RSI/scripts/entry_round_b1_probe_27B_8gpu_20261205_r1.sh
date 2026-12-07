#!/usr/bin/env bash
# ALFWorld 27B round-B1 paired runtime probe (plan v2 §4.2), 2026-12-05 r1.
#
# Question: does the finish_clear_pending runtime scope of the E1 27B champion
# (compiled into banks/round_20261202/round_b1_{residual,full}) carry
# explainable full-episode value on the round-start model M_0 (base 27B, no
# adapter), at acceptable verifier overhead?  Paired by (task, seed):
#   R   = residual bank (clear_pending scope removed, neutral pass)
#   R+q = full bank (champion delegate on both scopes)
# smoke adds the champion bank arm and REQUIRES exact champion≡full parity
# (identical logic + state init + per-episode RNG -> byte-identical episodes).
#
# Parents proven in pod:
#   * entry_1ep_threearm_evalonly_27B_8gpu_20261202_r1.sh — 27B eval stage
#     chain (deps / model copy / runtime cfg / rsi.cli eval), 2026-12-02.
#   * scripts/_deps_alfworld_chain.sh — proven E1 dependency chain.
#   * e35be24 — PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (qk2il OOM
#     postmortem; cheap insurance for long-episode KV spikes).
#
# Env (queue imageCommand):
#   PROBE_MODE   smoke (default) | formal
#   PROBE_TAG    r1/r2/... job tag
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
cd "$RSI_ROOT"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODE="${PROBE_MODE:-smoke}"
TAG="${PROBE_TAG:-r1}"
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
BASE_CFG=configs/rsi_alfworld_react_27b_v3.yaml
SPLIT_MANIFEST="$RSI_ROOT/data/splits/round_20261202_alfworld_split.json"
DRIVER_LOCAL=/tmp/rsi_round_b1_probe_driver.py
DEPS_LOCAL=/tmp/rsi_b1_probe_deps_chain.sh
OUT_DIR="$RSI_ROOT/runs/round_b1_probe_27b_${MODE}_${TAG}"
RUNS_ROOT="$RSI_ROOT/runs"
case "$MODE" in
  smoke)  CAMPAIGN="eval_round_b1_probe_27b_smoke";  PANEL=probe_dev;  MAXT=16; SEEDS="42";      ARMS="residual full champion";;
  formal) CAMPAIGN="eval_round_b1_probe_27b_formal"; PANEL=decision_dev; MAXT=0; SEEDS="42 123"; ARMS="residual full";;
  *) echo "FATAL: PROBE_MODE must be smoke|formal"; exit 1;;
esac
# PROBE_SEEDS override (2026-12-07): third pre-training baseline run needs an
# extra eval seed (e.g. PROBE_SEEDS=7) without forking the entry. Inert by
# default (falls back to the mode table above).
SEEDS="${PROBE_SEEDS:-$SEEDS}"
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }

step "STAGE 0: pin driver+deps copies (mid-run FS edits immune) + sha256 provenance"
mkdir -p "$OUT_DIR"
cp "$RSI_ROOT/scripts/run_round_b1_probe.py" "$DRIVER_LOCAL"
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

step "STAGE 3/5: runtime cfg (authoritative round manifest, base model) + validate"
RUNTIME_CFG="/tmp/rsi_round_b1_probe_${MODE}_${TAG}.yaml"
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
python3 - "$RUNTIME_CFG" "$CAMPAIGN" "$SPLIT_MANIFEST" "$MODEL_LOCAL" "$RUNS_ROOT" << PYEOF
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/$BASE_CFG"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"   # M_0: base 27B, NO adapter env below
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RUNS_ROOT"
cfg["suite"]["split_manifest"] = "$SPLIT_MANIFEST"
cfg["suite"]["manifest_is_authoritative"] = True
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("probe cfg ready:", "$CAMPAIGN", "panel manifest:", "$SPLIT_MANIFEST")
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
# HARD GUARD: the probe arms run the BASE model — an adapter env here would
# silently change M_0 identity (probe reads policy_digest per task and refuses
# non-944c658d digests, but do not even set it).
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
test -z "${RSI_POLICY_ADAPTER:-}" || { step "FATAL: RSI_POLICY_ADAPTER set"; exit 1; }
step "STAGE 3/5 DONE"

step "STAGE 4/5: probe arms ($ARMS) panel=$PANEL max=$MAXT seeds=[$SEEDS] mode=$MODE"
set +e
ARGS=(--config "$RUNTIME_CFG" --mode "$MODE" --panel "$PANEL" --out "$OUT_DIR")
if [ "$MAXT" -gt 0 ]; then ARGS+=(--max-tasks "$MAXT"); fi
ARGS+=(--seeds $SEEDS)
python3 "$DRIVER_LOCAL" "${ARGS[@]}" \
  2>&1 | tee "$OUT_DIR.driver_console.log" | tail -40
RC=${PIPESTATUS[0]}
set -e
step "driver exit rc=$RC"
[ "$RC" = "0" ] || { step "FATAL: probe driver failed rc=$RC"; exit 1; }
step "STAGE 4/5 DONE"

step "STAGE 5/5: report presence gate"
test -f "$OUT_DIR/paired_probe_report.json" || { step "FATAL: report missing"; exit 1; }
test -f "$OUT_DIR/episode_probe.jsonl" || { step "FATAL: episode_probe missing"; exit 1; }
python3 - "$OUT_DIR" << 'PY'
import json, sys
out = sys.argv[1]
rep = json.load(open(f"{out}/paired_probe_report.json"))
assert rep.get("ok") is True, rep.get("problems", "report not ok")
n_rows = sum(1 for _ in open(f"{out}/episode_probe.jsonl"))
print(f"report ok; episode_probe rows={n_rows}")
print("pooled:", json.dumps(rep.get("paired_pooled", {})))
print("parity:", (rep.get("parity") or {}).get("verdict"))
PY
step "round-B1 probe $MODE DONE ($CAMPAIGN)"
echo "round b1 probe END"
