#!/usr/bin/env bash
# Submit the round-B2 §8 prefix collection job (2026-12-08).
# M_1 + minimal over probe_dev 32 tasks seed 42, 8 shards x 1 GPU; dumps the
# decision-pre public views + frozen proposals, then the frozen ~64 sample.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round2_prefix_probe_alfworld_27B_8gpu_20261208_r1.sh"
TAG="${PREFIX_TAG:-}"
JOB_NAME="rsi-round2-prefix-probe-alfworld-27b-8gpu-20261208-r1${TAG}"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "RSI round B2 prefix collection (plan 8): M_1 C adapter 905cf2b7 + minimal bank over frozen probe_dev 32 tasks seed 42, 8 shards x 1 GPU, dumps every decision-pre public view + frozen proposal/finish, bit-verified vs recorded public_view_digest, then frozen stratified sample ~64 (finish/repeat/mid). OUT runs/round2_prefix_probe_dev_20261208_r1." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
