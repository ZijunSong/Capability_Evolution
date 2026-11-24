#!/bin/bash
# =====================================================================
# WebShop T3am（主方法 harness_opd_adv_rl + action_mean 塌缩修复）
# 8 卡 / 10 有效 optimizer steps / seed 17 / global batch 32
# 用法: nohup bash run_webshop_t3am_10step_8gpu.sh > webshop_t3am.log 2>&1 &
# 进度: tail -f webshop_t3am.log   或   tail -f runs/harnessopd_adv_webshop_v1_s17_t3_10step/train/metrics_global.jsonl
# =====================================================================
set -uo pipefail
export ADV_DOMAIN=webshop
export ADV_ARM=t3
exec bash /mnt/songzijun/Capability_Evolution/RSI/scripts/entry_adv_pilot_t0t2t3_8gpu_20261122_r1.sh
