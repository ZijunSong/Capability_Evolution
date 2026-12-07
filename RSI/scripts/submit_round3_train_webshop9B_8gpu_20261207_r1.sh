#!/usr/bin/env bash
# Submit the ROUND-3 9B x WebShop HARNESSOPD THREE-ARM COMPARISON job
# (2026-12-07, arms B+C sequential in one car; arm A = round 2 already GREEN,
# not re-run).  Platform flags mirror submit_round2_train_webshop9B_8gpu_20261206_r1.sh
# (retry 5; --env passthrough — mnop9 lesson: a smoke name without --env runs
# formal semantics).  烟测铁律: the round-3 SMOKE (2 steps per arm under
# smoke-only cids) must be green BEFORE this formal submit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round3_train_webshop9B_8gpu_20261207_r1.sh"
MODE="${ROUND_TRAIN_MODE:-formal}"   # formal | smoke (烟测铁律: smoke FIRST)
TAG="${ROUND_TRAIN_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-round3-train-webshop9b-8gpu-20261207-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-round3-train-smoke-webshop9b-8gpu-20261207-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_TRAIN_MODE must be formal|smoke"; exit 1;;
esac
if [ "$SMOKE" = "1" ]; then
  PURPOSE="轮次3HarnessOPD烟测——B/C臂各2步, smoke-only cid, 验uses_min身份(B{1.0}/C{0.0})/champion bank 在环/臂健康; formal 在此前不排期"
  EST="2h"
else
  PURPOSE="轮次3HarnessOPD三臂对比——B(min-teacher)/C(q-gap) 各21步顺序(A=轮次2 GREEN不重跑), 测教师信号能否在outcome之上加增益并攻买错; champion bank 在环三臂同窗口可比"
  EST="4h"
fi
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 9B。目的: ${PURPOSE}。预估: ${EST}。产出: runs/round3_webshop9b_20261207_r1[_smoke]_armB|C/ 全套。停止: pytest 门/config 断言/torchrun 非零 rc/臂健康(uses_min 身份/步数=批数/奖励有限)任一 FATAL。" \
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
