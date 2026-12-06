#!/usr/bin/env bash
# Submit the ROUND-2 9B x WebShop ACCEPTANCE job (2026-12-07, doc §三
# pre-registered gate: trained adapter + UNCHANGED champion deployment vs
# frozen B0 formal R arm, task-level paired bootstrap >= +2.0pp AND positive
# in BOTH seeds -> GREEN champion candidate).  烟测铁律: ACCEPT_MODE=smoke
# (12 decision_dev_smoke tasks, frozen smoke R reuse) must be green BEFORE
# the formal submit (96 decision_dev tasks, frozen formal R reuse).
# Platform flags mirror submit_round2_train_webshop9B_8gpu_20261206_r1.sh
# (retry 5; env passthrough via --env — mnop9 lesson: a smoke name without
# --env runs formal semantics).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round2_accept_webshop9B_8gpu_20261207_r1.sh"
MODE="${ROUND2_ACCEPT_MODE:-smoke}"   # smoke | formal (smoke FIRST — 烟测铁律)
TAG="${ROUND2_ACCEPT_TAG:-}"          # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-round2-accept-formal-webshop9b-8gpu-20261207-r1${TAG}";;
  smoke)  JOB_NAME="rsi-round2-accept-smoke-webshop9b-8gpu-20261207-r1${TAG}";;
  *) echo "FATAL: ROUND2_ACCEPT_MODE must be smoke|formal"; exit 1;;
esac
if [ "$MODE" = "smoke" ]; then
  PURPOSE="轮次2验收烟测——训后adapter+champion bank(23e1b316)部署不变, R2 12题×seed42/123 vs 冻结R(烟测产物复用); 验身份门/冻结R引用门/驱动链/报告门; formal 在此前不排期"
  EST="1.5h"
else
  PURPOSE="轮次2验收——预登记门: R2(训后adapter+champion bank 23e1b316)vs 冻结R(B0 formal产物复用), 96题×seed42/123 配对10k bootstrap, ≥+2.0pp且双seed正→GREEN候选, 否则诚实RED; 能力轴(买错/磨预算/决策/veto/token)同报"
  EST="5h"
fi
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 9B。目的: ${PURPOSE}。预估: ${EST}。产出: runs/eval_round2_accept_9b_${MODE}/accept/。停止: 预检/身份门/冻结R引用门/driver problems FATAL 即停; RED 合法不停车。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ACCEPT_MODE="$MODE" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
