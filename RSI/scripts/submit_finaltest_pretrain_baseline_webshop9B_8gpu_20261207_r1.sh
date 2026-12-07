#!/usr/bin/env bash
# Submit the WebShop 9B final_test PRE-TRAINING BASELINE supplement
# (2026-12-07, doc webshop_finaltest_pretrain_baseline_9B_20261207.md):
# two base cells (M0_final = base+champion 23e1b316, Efull_final = base+
# q-overlay e5caf6bb) x final_test 500 tasks x seeds 42/123/2024, ALL fresh,
# NO statistical gate (pre-training baseline readout; verdict=
# BASELINE_READOUT_ONLY).  烟测铁律: FINALTEST_BASELINE_MODE=smoke
# (final_test capped at 12 tasks x seed 42, same formal manifest) must be
# green BEFORE the formal submit.
# Platform flags mirror submit_round_b1_prune_accept_webshop9B_8gpu_20261207_r1.sh
# (retry 5; env passthrough via --env — mnop9 lesson).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_finaltest_pretrain_baseline_webshop9B_8gpu_20261207_r1.sh"
MODE="${FINALTEST_BASELINE_MODE:-smoke}"   # smoke | formal (smoke FIRST — 烟测铁律)
TAG="${FINALTEST_BASELINE_TAG:-}"          # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-finaltest-pretrain-baseline-formal-webshop9b-8gpu-20261207-r1${TAG}"; CID="eval_finaltest_pretrain_9b";;
  smoke)  JOB_NAME="rsi-finaltest-pretrain-baseline-smoke-webshop9b-8gpu-20261207-r1${TAG}"; CID="eval_finaltest_pretrain_9b_smoke";;
  *) echo "FATAL: FINALTEST_BASELINE_MODE must be smoke|formal"; exit 1;;
esac
if [ "$MODE" = "smoke" ]; then
  PURPOSE="final_test训前基线补测烟测——M0/Efull两格final_test×seed42上限12题全fresh(同formal manifest裁剪演练), 验dep链/bank digest门/split digest门f9f08bad/驱动链/报告门; 判定不进门; formal 在此前不排期"
  EST="1h"
else
  PURPOSE="final_test训前基线补测(用户拍板)——M0(基座+champion 23e1b316)与Efull(基座+q-overlay e5caf6bb)×final_test 500题×seeds 42/123/2024全fresh无统计门纯基线; n==500/身份/bank digest/component_errors=0硬门; 产出3-seed均值±std"
  EST="6h"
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
  --env FINALTEST_BASELINE_MODE="$MODE" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
