#!/bin/bash
# =====================================================================
# ALFWorld T3am（主方法 + §5.4-1 guidance bank 8d1f0e01）
# 8 卡 / 10 有效 optimizer steps / seed 17 / global batch 32
# 用法: nohup bash run_alfworld_t3am_10step_8gpu.sh > alfworld_t3am.log 2>&1 &
# 进度: tail -f alfworld_t3am.log   或   tail -f runs/harnessopd_adv_alfworld_v1_s17_t3_10step/train/metrics_global.jsonl
# =====================================================================
set -uo pipefail
# container compat: some images ship only python3 — shim `python` onto it
if ! command -v python >/dev/null 2>&1; then
  export PATH="$PATH"
  mkdir -p /tmp/pybin
  ln -sf "$(command -v python3)" /tmp/pybin/python
  ln -sf "$(command -v python3)" /tmp/pybin/python3
  export PATH="/tmp/pybin:$PATH"
fi
export ADV_DOMAIN=alfworld
export ADV_ARM=t3
export ADV_BANK=banks/alfworld_bank_adv_v1
exec bash /mnt/songzijun/Capability_Evolution/RSI/scripts/entry_adv_pilot_t0t2t3_8gpu_20261122_r1.sh
