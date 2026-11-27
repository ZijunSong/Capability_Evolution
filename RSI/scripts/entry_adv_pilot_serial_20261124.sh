#!/bin/bash
# Serial (1-rank) collapse-diagnosis run: fits 1-2 GPU fragments, no torchrun.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
ADV_DOMAIN="${ADV_DOMAIN:?set ADV_DOMAIN}"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"
export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"
export RSI_DEPS_MIN_GPUS="${RSI_DEPS_MIN_GPUS:-1}"
if [ "$ADV_DOMAIN" = "webshop" ]; then
  bash "$RSI_ROOT/scripts/_deps_webshop_chain.sh"
else
  bash "$RSI_ROOT/scripts/_deps_alfworld_chain.sh"
fi
rm -rf ~/.cache/tilelang ~/.cache/tvm 2>/dev/null || true
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
CFG="$RSI_ROOT/configs/adv_pilot_20261122/${ADV_DOMAIN}_t3am_serial3.yaml"
test -f "$CFG" || { echo "FATAL: missing $CFG" >&2; exit 1; }
python3 - "$CFG" << 'PYEOF'
import sys, yaml
p = sys.argv[1]
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print("config ready:", p, "| opd_normalize:", cfg["training"].get("opd_normalize"))
PYEOF
python3 -m rsi.cli data prepare --config "$CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen')"
if [ "$ADV_DOMAIN" = "webshop" ]; then
  BANK="$RSI_ROOT/runs/e1_webshop_9b_trace_r11/evolve/champion.json"
else
  BANK="${ADV_BANK:-$RSI_ROOT/runs/e1_alfworld_9b_r5/evolve/champion.json}"
fi
test -e "$BANK" || { echo "FATAL: bank missing: $BANK" >&2; exit 1; }
unset RANK WORLD_SIZE LOCAL_RANK 2>/dev/null || true
echo "== serial 3-step collapse diagnosis ($ADV_DOMAIN) =="
python3 -m rsi.cli train --config "$CFG" --bank "$BANK" 2>&1 | tail -60
