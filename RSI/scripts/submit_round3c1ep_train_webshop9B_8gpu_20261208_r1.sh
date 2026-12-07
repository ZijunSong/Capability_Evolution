#!/usr/bin/env bash
# Submit the ROUND-3C FULL-EPOCH (42-step) q-teacher HARNESSOPD job
# (2026-12-08, arm C only; doc webshop_round3c_1ep_qteacher_9B_20261208.md;
# user directive "直接训一个1epoch的呀").  Platform flags mirror
# submit_round3_train_webshop9B_8gpu_20261207_r1.sh (retry 5; --env
# passthrough — mnop9 lesson).  烟测铁律: the SMOKE (2 steps, smoke-only cid)
# must be green BEFORE this formal submit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round3c1ep_train_webshop9B_8gpu_20261208_r1.sh"
MODE="${ROUND_TRAIN_MODE:-formal}"   # formal | smoke (烟测铁律: smoke FIRST)
TAG="${ROUND_TRAIN_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-round3c1ep-train-webshop9b-8gpu-20261208-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-round3c1ep-train-smoke-webshop9b-8gpu-20261208-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_TRAIN_MODE must be formal|smoke"; exit 1;;
esac
if [ "$SMOKE" = "1" ]; then
  PURPOSE="q-teacher全长烟测——C臂2步, smoke-only cid, 验uses_min{0.0}/champion bank在环/臂健康/42步预算路径; formal 在此前不排期"
  EST="2h"
else
  PURPOSE="q-teacher完整1epoch——C臂42步从头训(batch0-41无init, 同轮次2 outcome 42步批批可比, 唯一delta=aux0.01 q-gap), 教师信号全长增益+内化形态; B臂不重跑(轮次3已判净伤)"
  EST="3h"
fi
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 9B。目的: ${PURPOSE}。预估: ${EST}。产出: runs/round3c1ep_webshop9b_20261208_r1[_smoke]_armC/ 全套。停止: pytest 门/config 断言/torchrun 非零 rc/臂健康(uses_min{0.0}/步数=批数/奖励有限)任一 FATAL。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_TRAIN_SMOKE="$SMOKE" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
