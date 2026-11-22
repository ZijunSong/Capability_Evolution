#!/bin/bash
# T0/T2/T3 10-step screening (guide §11.2) — one domain, one arm per job.
#   T0 = rl_only          (env advantage, OPD=0)          — base-chain control
#   T2 = opd-adv only     (env coefficient 0, alpha=0.05) — dense signal alone
#   T3 = opd-adv + env    (alpha=0.05 + batch-centered outcome) — main method
# Shared: lr=1e-5, wd=0, max_grad_norm=0.5, gap_clip=2, seed 17,
#         target_optimizer_steps=10, stop_after_zero_signal=3,
#         8 GPUs serial topology (4 episodes/rank ⇒ global batch 32).
# Arm/domain come from env: ADV_DOMAIN={webshop,alfworld} ADV_ARM={t0,t2,t3}
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
ADV_DOMAIN="${ADV_DOMAIN:?set ADV_DOMAIN=webshop|alfworld}"
ADV_ARM="${ADV_ARM:?set ADV_ARM=t0|t2|t3}"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"
export RSI_WEBSHOP_FULL_ALLOW=1

# ---------------------------------------------------------------- dep preflight
# The 3050749 image's default python may lack torch/transformers on a fresh
# import chain — the working train entries always run this preflight first.
python - <<'PY'
import importlib, subprocess, sys
need = []
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy"), ("torch", "torch"),
                 ("transformers", "transformers")):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
        "-i", "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple", *need])
for pkg, mod in (("flash-linear-attention", "flash_linear_attention"), ("causal-conv1d", "causal_conv1d")):
    try:
        importlib.import_module(mod)
    except ImportError:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q",
            "-i", "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple", pkg])
        print(("installed" if r.returncode == 0 else "MISSING (fallback kernel):"), pkg)
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "devices", torch.cuda.device_count() if torch.cuda.is_available() else 0)
print("transformers", transformers.__version__)
PY
export RSI_STEP_WATCHDOG_MINUTES="${RSI_STEP_WATCHDOG_MINUTES:-150}"
export RSI_EPISODE_WATCHDOG_MINUTES="${RSI_EPISODE_WATCHDOG_MINUTES:-90}"

echo "== adv-pilot arm=$ADV_ARM domain=$ADV_DOMAIN (10 optimizer steps) =="
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi

CFG="$RSI_ROOT/configs/adv_pilot_20261122/${ADV_DOMAIN}_${ADV_ARM}_10step.yaml"
test -f "$CFG" || { echo "FATAL: config missing: $CFG" >&2; exit 1; }

# rewrite the model path + runs root for THIS node (yaml is JuiceFS-shared)
python3 - "$CFG" << 'PYEOF'
import sys, yaml
p = sys.argv[1]
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print("config ready:", p, "| method:", cfg["training"]["method"])
PYEOF

# data prepare (frozen split manifest)
python -m rsi.cli data prepare --config "$CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', list(d.get('domains', {}).keys()))"
python -m rsi.cli data validate --config "$CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

# bank: readiness-bound champion per domain
if [ "$ADV_DOMAIN" = "webshop" ]; then
  BANK="$RSI_ROOT/runs/e1_webshop_9b_trace_r11/evolve/champion.json"
else
  BANK="$RSI_ROOT/runs/e1_alfworld_9b_r5/evolve/champion.json"
fi
test -f "$BANK" || { echo "FATAL: champion bank not found: $BANK" >&2; exit 1; }

# torchrun single node 8 ranks (unset CloudML-injected rank env, 9ixnl rule)
unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
torchrun \
  --nnodes=1 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=29777 \
  -m rsi.cli train --config "$CFG" --bank "$BANK" 2>&1 | tail -120

echo "== adv-pilot done; outputs: runs/<campaign_id>/train =="
