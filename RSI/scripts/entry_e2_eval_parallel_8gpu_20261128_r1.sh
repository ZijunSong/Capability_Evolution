#!/bin/bash
# E2 rescue eval (2026-11-28) — one arm, parallel, eval-only.
# Context: hkoeq (E2-r3) trained both arms successfully but its STAGE 7 eval
# runs SERIALLY on one GPU (entry_e2_screen_8gpu_20261127_r1.sh shipped
# without RSI_PANEL_WORKERS); after >6h the A0 arm eval still had not
# finished.  Per user decision (14:2x): kill hkoeq at the 15:30 checkpoint
# and resubmit the EVAL stage as parallel jobs, one arm per 8-GPU job.
#   - Trained adapters are REUSED from runs/harnessopd_adv_alfworld_e2_{a0,a2}_r1/train/export
#     (NEVER quarantined or overwritten here).
#   - Each job handles exactly its own arm: own config file, own campaign
#     dir (quarantined if a partial serial-eval attempt left one behind).
#   - RSI_PANEL_WORKERS=8 + provider load-cache prewarm (bwozi r7-proven
#     pattern): 8 workers, each pinned to one GPU, rebuilding the policy from
#     config; trained adapters reach workers via inherited RSI_POLICY_ADAPTER.
#   - The §6.1 verifier is NOT part of this entry: once BOTH arm artifacts
#     exist, the verdict is recomputed with scripts/verify_e2_screen_20261128.py
#     (torch-free JSON check over formal queue artifacts) writing the same
#     runs/e2_screen_verdict.json the original entry would have written.
# Idempotent: skips if this arm's eval artifact already exists with ok=true.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
ARM="${E2_EVAL_ARM:?set E2_EVAL_ARM=a0|a2}"
case "$ARM" in a0|a2) ;; *) echo "FATAL: bad E2_EVAL_ARM=$ARM"; exit 1;; esac
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (e2 rescue eval arm=$ARM)"' EXIT

EVAL_CFG="$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_dev_${ARM}_r1.yaml"
EVAL_CID="eval_e2_dev_${ARM}_r1"
ADAPTER="$RSI_ROOT/runs/harnessopd_adv_alfworld_e2_${ARM}_r1/train/export"

# Idempotency: this arm's formal artifact already recorded → nothing to do.
if compgen -G "$RSI_ROOT/runs/$EVAL_CID/eval/eval_*.json" > /dev/null; then
  step "arm=$ARM eval artifact already exists — idempotent skip"
  ls -la "$RSI_ROOT/runs/$EVAL_CID/eval/"
  echo "e2 eval par END"
  exit 0
fi
test -f "$ADAPTER/adapter.pt" || { echo "FATAL: trained adapter missing: $ADAPTER" >&2; exit 1; }
step "START E2 rescue eval arm=$ARM (parallel, adapter reused from training)"

command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || echo "nvidia-smi FAILED"
# identical to the proven E2 entry path (hkoeq attempt 3 ran 6h+ with these)
export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"

# ------------------------------------------------------- JuiceFS-hardened staging
_RSI_SCRIPTS_LOCAL=/tmp/rsi_e2_rescue_scripts
mkdir -p "$_RSI_SCRIPTS_LOCAL"
for _s in _deps_alfworld_chain.sh; do
  _ok=0
  for _try in 1 2 3 4 5; do
    cp -f "$RSI_ROOT/scripts/$_s" "$_RSI_SCRIPTS_LOCAL/$_s" 2>/dev/null
    if cmp -s "$RSI_ROOT/scripts/$_s" "$_RSI_SCRIPTS_LOCAL/$_s" \
       && bash -n "$_RSI_SCRIPTS_LOCAL/$_s" \
       && grep -qF "ALFWORLD_DEPS_OK" "$_RSI_SCRIPTS_LOCAL/$_s" \
       && grep -qF "shadow-removed" "$_RSI_SCRIPTS_LOCAL/$_s"; then
      _ok=1; break
    fi
    info "staging $_s try $_try: copy mismatch/invalid — retrying"
    sleep 3
  done
  [ "$_ok" = "1" ] || { step "FATAL: staged $_s corrupted after 5 tries"; exit 1; }
done

# ------------------------------------------------------- STAGE 1: dep chain
step "STAGE 1/6: alfworld dep chain"
bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
step "STAGE 1/6 DONE: deps ready"
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

# ------------------------------------------------------- STAGE 2: pytest gate
step "STAGE 2/6: pytest gate (same green set as the P0/P2 smoke)"
TESTS=(
  tests/unit/test_pre_sample_boundary.py
  tests/unit/test_decision_scoring.py
  tests/unit/test_actor_seed_namespace.py
  tests/unit/test_frozen_teacher_scoring.py
  tests/unit/test_paired_advantage.py
  tests/unit/test_opd_advantage.py
  tests/unit/test_teacher_runtime_parity.py
  tests/integration/test_training_updates.py
)
PYTEST_RC=0
python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_e2_rescue_pytest.log || PYTEST_RC=$?
if [ "$PYTEST_RC" != "0" ]; then
  step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — eval NOT started (烟测铁律)"
  tail -60 /tmp/rsi_e2_rescue_pytest.log || true
  exit 1
fi
step "STAGE 2/6 DONE: pytest gate green"

# ------------------------------------------------------- STAGE 3: model pre-copy
step "STAGE 3/6: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/" && info "model copied: $(du -sh "$MODEL_LOCAL" | cut -f1)"
else
  info "model already staged: $(du -sh "$MODEL_LOCAL" | cut -f1)"
fi
step "STAGE 3/6 DONE"

# ------------------------------------------------------- STAGE 4: config fixup
# Quarantine ONLY this arm's EVAL campaign dir — train dirs (with the
# adapters we reuse) are never touched.
TS=$(date +%Y%m%d_%H%M%S)
test -f "$EVAL_CFG" || { echo "FATAL: eval config missing: $EVAL_CFG" >&2; exit 1; }
python3 - "$EVAL_CFG" << 'PYEOF'
import sys, yaml
p = sys.argv[1]
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
rt = cfg.get("runtime", {})
print("eval config ready:", p, "| campaign:", cfg["campaign_id"],
      "| profile:", rt.get("profile"), "| manifest:", cfg.get("suite", {}).get("split_manifest"))
PYEOF
if [ -d "$RSI_ROOT/runs/$EVAL_CID" ]; then
  mv "$RSI_ROOT/runs/$EVAL_CID" "$RSI_ROOT/runs/${EVAL_CID}.prev_${TS}"
  info "moved prior eval artifacts: $EVAL_CID -> ${EVAL_CID}.prev_${TS}"
fi
step "STAGE 4/6 DONE: configs ready"

# ------------------------------------------------------- STAGE 5: panel prepare
step "STAGE 5/6: data prepare/validate (96-task panel manifest)"
python3 -m rsi.cli data prepare --config "$EVAL_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  panel prepare ok')"
python3 -m rsi.cli data validate --config "$EVAL_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  panel validate ok')"
step "STAGE 5/6 DONE"

# ------------------------------------------------------- STAGE 6: parallel eval
step "STAGE 6/6: provider load-cache prewarm + parallel eval arm=$ARM (8 workers)"
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - << 'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n = len(p.public_tasks("weight_dev"))
print(f"prewarm done: {time.time()-t0:.0f}s n_weight_dev={n}", flush=True)
assert n > 0
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json
export RSI_PANEL_WORKERS="${RSI_PANEL_WORKERS:-8}"
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
export RSI_ALFWORLD_OUT="/tmp/rsi_alfworld_out_e2_rescue_${ARM}"
mkdir -p "$RSI_ALFWORLD_OUT"
export RSI_POLICY_ADAPTER="$ADAPTER"
export RSI_POLICY_ADAPTER_RANK=32
export RSI_POLICY_ADAPTER_ALPHA=64
set +e
python3 -m rsi.cli eval --config "$EVAL_CFG" --harness minimal --split weight_dev --seed 42 \
  2>&1 | tee "/tmp/rsi_e2_rescue_eval_${ARM}.log" "$RSI_ROOT/runs/e2_rescue_${ARM}_eval_full.log" | tail -20
RC=${PIPESTATUS[0]}
set -e
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
step "arm=$ARM eval exit rc=$RC"
[ "$RC" = "0" ] || { step "FATAL: arm=$ARM eval failed"; exit 1; }

step "STAGE 6/6 DONE — arm=$ARM eval artifact ready"
echo "e2 eval par END"
