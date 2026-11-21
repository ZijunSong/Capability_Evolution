#!/usr/bin/env bash
# Submit the three-arm FINAL-TEST evaluation (webshop-9B, official 500-goal
# panel, seed 17): ① H0 minimal (pre-evolution harness), ② H0 + champion bank
# bd397b10 (post-evolution harness), ③ trained student (200-step adapter
# 10a48c38 via RSI_POLICY_ADAPTER under the unchanged H0 harness).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_eval3arm_webshop_9B_8gpu_20261122_r1.sh"
test -f "${ENTRY}"
# Precondition: the 200-step student export must exist.
test -f /mnt/songzijun/Capability_Evolution/RSI/runs/train_harness_opd_webshop_9b_pilot50_32gpu/train/export/adapter.pt \
  || { echo "FATAL: student adapter export missing"; exit 1; }
test -f /mnt/songzijun/Capability_Evolution/RSI/runs/e1_webshop_9b_trace_r11/evolve/champion.json \
  || { echo "FATAL: champion bank missing"; exit 1; }
cml custom_train submit \
  --job_name rsi-eval-3arm-webshop-9b-8gpu-20261122-r1 \
  --description "Three-arm FINAL-TEST eval (webshop-9B, official 500-goal panel, seed 17, pri8): arm1 H0 minimal (pre-evolution harness) vs arm2 H0+champion bank bd397b10 (post-evolution, 5 components) vs arm3 trained student (HarnessOPD 200-step adapter 10a48c38 under unchanged H0). OUT runs/eval_3arm_webshop_9b_final." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 8 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
