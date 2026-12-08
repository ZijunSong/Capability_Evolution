#!/usr/bin/env bash
# Submit the WebShop 9B ROUND-3C final_test POST-TRAINING readout
# (2026-12-08, doc webshop_round3c_1ep_qteacher_9B_20261208.md §六): one
# cell C1min_final (42-step adapter 7cfcc03c + minimal bank) x final_test
# 500 tasks x seeds 42/123/2024, ALL fresh, NO statistical gate (verdict=
# FINALTEST_READOUT_ONLY); paired readout vs frozen ztttj baseline.
# 烟测铁律: FT_READOUT_MODE=smoke (final_test capped at 12 tasks x seed 42,
# same formal manifest) must be green BEFORE the formal submit.
# Platform flags mirror submit_round_b1_prune_accept_webshop9B_8gpu_20261207_r1.sh
# (retry 5; env passthrough via --env — mnop9 lesson).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round3c1ep_finaltest_webshop9B_8gpu_20261208_r1.sh"
MODE="${FT_READOUT_MODE:-smoke}"   # smoke | formal (smoke FIRST — 烟测铁律)
TAG="${FT_READOUT_TAG:-}"          # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-round3c1ep-ft-formal-webshop9b-8gpu-20261208-r1${TAG}"; CID="eval_round3c1ep_ft_9b";;
  smoke)  JOB_NAME="rsi-round3c1ep-ft-smoke-webshop9b-8gpu-20261208-r1${TAG}"; CID="eval_round3c1ep_ft_9b_smoke";;
  *) echo "FATAL: FT_READOUT_MODE must be smoke|formal"; exit 1;;
esac
if [ "$MODE" = "smoke" ]; then
  PURPOSE="round3c 42步final_test读数烟测——C1min_final(7cfcc03c+空bank)×seed42上限12题, 验dep链/export身份门worker e522c4f0/bank 1beba6d6/split门f9f08bad/驱动链/报告门; 冻结配对不触发; formal 在此前不排期"
  EST="1h"
else
  PURPOSE="round3c 42步final_test训后读数(用户拍板补C1min)——C1min_final(42步adapter 7cfcc03c+空bank 1beba6d6剪除部署形态)×final_test 500题×seeds 42/123/2024全fresh; 无统计门; 配对读数vs冻结ztttj训前基线(22.93±0.95); 硬门n==500/worker e522c4f0/bank/component_errors=0/任务集一致"
  EST="3h"
fi
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 9B。目的: ${PURPOSE}。预估${EST}。产出: runs/${CID}/accept/。停止: 预检/bank门/split门/身份门/driver problems FATAL 即停; 读数 RED 不适用(无门)。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env FT_READOUT_MODE="$MODE" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
