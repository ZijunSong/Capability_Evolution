#!/usr/bin/env bash
# Submit the 9B round-B1 three-arm ADAPTER development eval (plan v2 §7.1),
# 2026-12-06 r1.  Smoke first (probe_dev capped 16 x seed 42 x 4 cells,
# ~64 episodes), formal (decision_dev 96 x seeds 42/123 x 4 cells = 768
# episodes + reused 192-row baseline) only after the smoke is substantively
# green.  Image/dep chain = the same proven pair the 27B adapteval smoke ran
# (custom image + tilelang-dead triton fla — 9B generation on this exact
# combo was proven the same day by the fmdlx formal training rollouts).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1adapteval_alfworld9B_8gpu_20261206_r1.sh"
MODE="${ADAPTEVAL_MODE:-smoke}"
TAG="${ADAPTEVAL_TAG:-r1}"
case "$MODE" in
  smoke)  JOB_NAME="rsi-b1adapteval-smoke-alfworld9b-8gpu-20261206-${TAG}";;
  formal) JOB_NAME="rsi-b1adapteval-alfworld9b-8gpu-20261206-${TAG}";;
  *) echo "FATAL: ADAPTEVAL_MODE must be smoke|formal"; exit 1;;
esac
test -f "${ENTRY}"
DESC="场景标签: MemQA-General-V5. Project: RSI round B1 ALFWorld 9B three-arm adapter development eval (plan v2 7.1). Cells A_R/B_R/C_R (fmdlx formal training adapters + residual bank) and C_E (arm C + full bank); (M_parent,E) baseline reused from 9B probe formal artifact (arm E) with identity re-gates. Paired by task+seed, bootstrap 10k, pre-registered promotion C-B>=+2pp, C-A>=0, C_R-M_parent_E>=-2pp. Worker identity pre-locked offline (63eea503 base face). Smoke first."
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
