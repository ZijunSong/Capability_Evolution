#!/bin/bash
# =====================================================================
# ALFWorld T3am 正式训练（r4 烟测通过后进入正式排期）
#   - r4 烟测（10 步，2026-11-24 20:11-21:23，4tdfb/slave93）三条验收标准全过：
#     ①step0 起 6/8 rank 正优势（修复前恒 0）；②奖励波动不塌零；③正负优势并存。
#   - 本脚本 = 同款配置拉长到 50 有效 optimizer steps，唯一差异：
#     target_optimizer_steps 50 / checkpoint_every 10 / 新 campaign_id（防脏目录污染）
#   - 断点续训：RSI_TRAIN_RESUME=1 时从 run_dir 最新 checkpoint 续（elastic 重启自动续）
# 8 卡 / seed 17 / global batch 32 / §5.4-1 guidance bank 8d1f0e01
# 用法（在持久化容器终端内）:
#   nohup bash scripts/run_alfworld_t3am_50step_8gpu.sh > alfworld_t3am_50step.log 2>&1 &
# 进度: tail -f alfworld_t3am_50step.log
#   或 tail -f runs/harnessopd_adv_alfworld_v1_s17_t3am_50step/train/metrics_global.jsonl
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
export CFG_NAME=/mnt/songzijun/Capability_Evolution/RSI/configs/adv_pilot_20261122/alfworld_t3am_50step.yaml
# elastic-restart / continuation resume: pick up latest checkpoint in run_dir
export RSI_TRAIN_RESUME=1
# 同容器先后跑 webshop/alfworld 撞端口防护（webshop 默认 29777）
export TORCHRUN_MASTER_PORT="${TORCHRUN_MASTER_PORT:-29778}"
exec bash /mnt/songzijun/Capability_Evolution/RSI/scripts/entry_adv_pilot_t0t2t3_8gpu_20261122_r1.sh
