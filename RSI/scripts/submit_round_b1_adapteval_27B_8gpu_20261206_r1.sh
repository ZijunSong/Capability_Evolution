#!/usr/bin/env bash
# Submit the 27B round-B1 three-arm ADAPTER development eval (plan v2 §7.1),
# 2026-12-06 r1.  Smoke first (16 tasks x seed 42 x 4 cells, ~64 episodes),
# formal (96 tasks x seeds 42/123 x 4 cells = 768 episodes) only after the
# smoke is substantively green.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1_adapteval_27B_8gpu_20261206_r1.sh"
MODE="${ADAPTEVAL_MODE:-smoke}"
TAG="${ADAPTEVAL_TAG:-r1}"
case "$MODE" in
  smoke)  JOB_NAME="rsi-b1adapteval-smoke-alfworld27b-8gpu-20261206-${TAG}";;
  formal) JOB_NAME="rsi-b1adapteval-alfworld27b-8gpu-20261206-${TAG}";;
  *) echo "FATAL: ADAPTEVAL_MODE must be smoke|formal"; exit 1;;
esac
test -f "${ENTRY}"
DESC="场景标签: MemQA-General-V5. Project: RSI round B1 ALFWorld 27B three-arm adapter development eval (plan v2 7.1). Cells A_R/B_R/C_R (arm adapters + residual bank) and C_E (arm C + full bank); (M_parent,E) baseline reused from probe formal artifact with identity re-gates. Paired by task+seed, bootstrap 10k CI, pre-registered promotion rule C-B>=+2pp, C-A>=0, C_R-M_parent_E>=-2pp. Adapter identity pre-checked fail-loud; run_eval expected digest hard gates. Smoke first."
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "${DESC}" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ADAPTEVAL_MODE="${MODE}" --env ADAPTEVAL_TAG="${TAG}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":3,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
