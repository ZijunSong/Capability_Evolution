#!/usr/bin/env bash
# Submit the round-B1 paired runtime probe job (plan v2 §4.2).
# PROBE_MODE=smoke|formal — smoke MUST be green (incl. champion≡full parity
# PASS) before the formal submit (烟测铁律).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1_probe_27B_8gpu_20261205_r1.sh"
MODE="${PROBE_MODE:-smoke}"
TAG="${PROBE_TAG:-r1}"
case "$MODE" in
  formal) JOB_NAME="rsi-roundb1-probe-alfworld-27b-8gpu-20261205-${TAG}";;
  smoke)  JOB_NAME="rsi-roundb1-probe-smoke-alfworld-27b-8gpu-20261205-${TAG}";;
  *) echo "FATAL: PROBE_MODE must be formal|smoke"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签:MemQA-General-V5 | RSI round-B1 ALFWorld 27B paired runtime probe (plan v2 §4.2): M_0=base 27B + banks/round_20261202/round_b1_{residual,full} on frozen dev panels, paired by (task,seed). smoke=probe_dev 16txs42 three arms incl champion≡full exact-parity gate; formal=decision_dev 96tx2seeds R vs R+q. Verdict feeds the finish_clear_pending training-entry decision. 产出:runs/round_b1_probe_27b_${MODE}_${TAG}. 停止条件:任一阶段 FATAL/身份门失败即停." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env PROBE_MODE="${MODE}" --env PROBE_TAG="${TAG}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
