#!/bin/bash
# =====================================================================
# WebShop T2am（对照臂：OPD-advantage only，outcome_advantage=zero）
# 8 卡 / 10 有效 optimizer steps / seed 17 / global batch 32
# 用法: nohup bash run_webshop_t2am_10step_8gpu.sh > webshop_t2am.log 2>&1 &
# 进度: tail -f webshop_t2am.log   或
#       tail -f runs/harnessopd_adv_webshop_v1_s17_t2_10step/train/metrics_global.jsonl
# 诊断价值：隔离"纯 OPD 信号"的动态（塌缩归因的关键对照——T2 塌缩而 T3 不塌
# 则 outcome 项在起作用；两者都不塌则修复有效，两者都塌则 OPD 项仍需调整）
# 2026-11-24: opd_normalize 已对齐 action_mean（塌缩修复），旧 token_sum
# 塌缩 run 已归档为 *_token_sum_collapsed_0405_archived。
# =====================================================================
set -uo pipefail
# container compat: some images ship only python3 — shim `python` onto it
if ! command -v python >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
  mkdir -p /tmp/pybin
  ln -sf "$(command -v python3)" /tmp/pybin/python
  ln -sf "$(command -v python3)" /tmp/pybin/python3
  export PATH="/tmp/pybin:$PATH"
fi
# --- stage EVERYTHING to /tmp before exec (JuiceFS mid-script read stall
# killed attempt-1 with "error reading input file"). Two-phase self-boot:
#   phase 1 (RSI_T2AM_STAGED unset): copy THIS wrapper to /tmp, re-exec it;
#   phase 2 (RSI_T2AM_STAGED=1): copy the entry to /tmp, exec it there.
# Small-file cp from JuiceFS is far less stall-prone than bash incrementally
# reading a script off the mount, and every long-lived reader (/tmp copies)
# is immune to later JuiceFS hiccups.
_STAGE=/tmp/rsi_adv_pilot_boot
mkdir -p "$_STAGE"
if [ "${RSI_T2AM_STAGED:-0}" != "1" ]; then
  rm -f "$_STAGE/wrapper.sh" "$_STAGE/entry.sh"
  cp -f "$0" "$_STAGE/wrapper.sh" || { echo "FATAL: cannot stage wrapper to /tmp (JuiceFS stall?)"; exit 1; }
  export RSI_T2AM_STAGED=1
  exec bash "$_STAGE/wrapper.sh" "$@"
fi
cp -f /mnt/songzijun/Capability_Evolution/RSI/scripts/entry_adv_pilot_t0t2t3_8gpu_20261122_r1.sh \
      "$_STAGE/entry.sh" || { echo "FATAL: cannot stage entry to /tmp (JuiceFS stall?)"; exit 1; }
export ADV_DOMAIN=webshop
export ADV_ARM=t2
exec bash "$_STAGE/entry.sh"
