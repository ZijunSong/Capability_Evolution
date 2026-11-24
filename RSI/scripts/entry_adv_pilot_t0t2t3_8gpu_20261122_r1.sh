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

# ---------- readable progress helpers (nohup .log debugging aid) ----------
step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (adv-pilot $ADV_DOMAIN/$ADV_ARM)"' EXIT

step "START adv-pilot domain=$ADV_DOMAIN arm=$ADV_ARM"
step "host=$(hostname) uid=$(id -u)"
step "GPU topology:"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || echo "nvidia-smi FAILED"

export RSI_WEBSHOP_FULL_ALLOW=1
# webshop's WebAgentTextEnv import chain touches openai, which refuses to
# even IMPORT without a non-empty key (trainverify proven placeholder).
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"

# ------------------------------------------------------- domain dep chain
# r2 lesson: the image python lacks the domain engines — reuse the PROVEN
# trainverify dep chains verbatim (webshop: torch 2.10/tf5.17/pyserini 2.0.0
# re-pin + cleantext/spacy tgz + web_agent_site unpack + symlinks + JVM;
# alfworld: fla/triton/tilelang pins + textworld/alfworld/fast-downward).
step "STAGE 1/6: domain dep chain ($ADV_DOMAIN)"
if [ "$ADV_DOMAIN" = "webshop" ]; then
  bash "$RSI_ROOT/scripts/_deps_webshop_chain.sh" || { step "FATAL: webshop dep chain failed"; exit 1; }
else
  bash "$RSI_ROOT/scripts/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
fi
step "STAGE 1/6 DONE: deps ready"
python3 -c "import torch; print('    torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| devices', torch.cuda.device_count())"
# iibhi postmortem: tilelang/TVM CUDA module from a STALE per-user JIT cache
# fails with CUDA_ERROR_INVALID_IMAGE on some nodes (pod /root is fresh but the
# cache may live on the shared home). Clear it before torchrun so kernels JIT
# against THIS node's arch.
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

echo "== adv-pilot arm=$ADV_ARM domain=$ADV_DOMAIN (10 optimizer steps) =="
step "STAGE 2/6: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/" && info "model copied: $(du -sh "$MODEL_LOCAL" | cut -f1)"
else
  info "model already staged: $(du -sh "$MODEL_LOCAL" | cut -f1)"
fi
step "STAGE 2/6 DONE"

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
t = cfg["training"]
print("config ready:", p)
print("  method:", t.get("method"), "| opd_normalize:", t.get("opd_normalize"),
      "| alpha_adv:", t.get("alpha_adv"), "| gap_clip:", t.get("gap_clip"),
      "| reference_beta:", t.get("reference_beta"))
print("  target_steps:", t.get("target_optimizer_steps"),
      "| stop_zero:", t.get("stop_after_zero_signal_batches"),
      "| dump_dir:", t.get("decision_dump_dir", "(off)"))
PYEOF
step "STAGE 3/6 DONE"

python3 - "$CFG" << 'PYEOF2'
import os, sys, yaml
# ADV_BANK (derived-adapter banks like the §5.4-1 guidance bank) bypasses the
# readiness gate: the artifact binds the ORIGINAL veto champion digest.
if os.environ.get("ADV_BANK"):
    p = sys.argv[1]
    cfg = yaml.safe_load(open(p))
    cfg["training"]["require_teacher_readiness"] = False
    yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
    print("readiness gate BYPASSED (ADV_BANK derived-adapter mode)")
PYEOF2

step "STAGE 4/6: data prepare (frozen split manifest)"
python -m rsi.cli data prepare --config "$CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', list(d.get('domains', {}).keys()))"
python -m rsi.cli data validate --config "$CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
step "STAGE 4/6 DONE"

# bank: readiness-bound champion per domain; ADV_BANK overrides (e.g. the
# §5.4-1 guidance bank banks/alfworld_bank_adv_v1 — a derived adapter whose
# readiness artifact binds the ORIGINAL veto champion, so the formal gate is
# bypassed explicitly and recorded in the job description).
if [ -n "${ADV_BANK:-}" ]; then
  BANK="$ADV_BANK"
  export RSI_ADV_READINESS_BYPASS=1
elif [ "$ADV_DOMAIN" = "webshop" ]; then
  BANK="$RSI_ROOT/runs/e1_webshop_9b_trace_r11/evolve/champion.json"
else
  BANK="$RSI_ROOT/runs/e1_alfworld_9b_r5/evolve/champion.json"
fi
test -e "$BANK" || { echo "FATAL: champion bank not found: $BANK" >&2; exit 1; }
step "STAGE 5/6: bank = $BANK"
info "bank files: $(ls "$BANK" 2>/dev/null | tr '\n' ' ')"

# torchrun single node 8 ranks (unset CloudML-injected rank env, 9ixnl rule)
unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
step "STAGE 6/6: torchrun 8 ranks (training starts — watch metrics_global.jsonl)"

# live progress tailer: sample the global metrics file every 60s into this log
METRICS_DIR="$RSI_ROOT/runs/$(python3 -c "import yaml,sys; print(yaml.safe_load(open('$CFG'))['campaign_id'])")/train"
(
  while true; do
    sleep 60
    if [ -f "$METRICS_DIR/metrics_global.jsonl" ]; then
      tail -1 "$METRICS_DIR/metrics_global.jsonl" | python3 -c "
import json,sys
try:
    d = json.loads(sys.stdin.read())
    rl = d.get('rl_metrics', {})
    print('    [metrics] step=%s mean_r=%.3f opt_done=%s pos=%.1f neg=%.1f rows=%s skip=%s' % (
        d.get('step'), d.get('global_reward_mean', 0), d.get('optimizer_steps_done'),
        rl.get('adv_positive_sum', 0), rl.get('adv_negative_sum', 0),
        rl.get('n_token_adv_rows', 0), d.get('skip_reason')))
except Exception:
    pass
" 2>/dev/null
    fi
  done
) &
TAILER_PID=$!

unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
torchrun \
  --nnodes=1 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=29777 \
  -m rsi.cli train --config "$CFG" --bank "$BANK" 2>&1 | tail -150
TRAIN_RC=${PIPESTATUS[0]}
kill $TAILER_PID 2>/dev/null

step "TRAINING EXIT rc=$TRAIN_RC"
# final summary digest
RESULT="$METRICS_DIR/train_result.json"
if [ -f "$RESULT" ]; then
  step "FINAL SUMMARY"
  python3 - "$RESULT" << 'PYSUM'
import json, sys, statistics
d = json.load(open(sys.argv[1]))
tr = d.get("reward_trace", [])
print("  ok:", d.get("ok"), "| steps:", d.get("global_steps"),
      "| opt_done:", d.get("optimizer_steps_done"),
      "| rollout_batches:", d.get("rollout_batches_done"))
print("  reward_trace n=%d mean=%.4f min=%.4f max=%.4f" % (
    len(tr), statistics.fmean(tr) if tr else 0,
    min(tr) if tr else 0, max(tr) if tr else 0))
print("  checkpoint:", d.get("checkpoint"))
print("  export:", d.get("export", {}).get("artifact", {}).get("adapter_digest", "(none)"))
PYSUM
else
  step "WARNING: no train_result.json — training did not complete cleanly; check the torchrun output above"
fi
step "adv-pilot END ($ADV_DOMAIN/$ADV_ARM)"
