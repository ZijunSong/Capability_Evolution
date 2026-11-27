#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_baseline_eval_webshop_9B_8gpu_20261125_r2.sh"
test -f "${ENTRY}"
test -f /mnt/songzijun/Capability_Evolution/RSI/runs/e1_webshop_9b_trace_r11/candidates/bd397b10f7984c02d9e80b4f3179c26316f13097006cc92d2ec6544194d6a89e/bank/manifest.json \
  || { echo "FATAL: champion bank missing"; exit 1; }
cml custom_train submit \
  --job_name rsi-eval-baseline-webshop-9b-8gpu-20261125-r2 \
  --description "WebShop baseline eval r2 (tkacf postmortem): r1 green-succeed was FAKE — all 8 arms died at service.py _worker_identity UnboundLocalError, empty summary. Code fixed (init precedes use, 139 tests green). Same matrix: arm ZERO minimal x arm ALL bank a691cf12, final_test 500, seeds 17/42/123/2024, campaign eval_baseline_webshop_9b_20261125." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 8 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
