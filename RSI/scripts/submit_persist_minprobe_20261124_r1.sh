#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_codeserver_persist_rsi_20261124_r1.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-persist-minprobe-20261124-r2 \
  --description "RSI persistent debugging instance (code-server foreground + model warm background): repeatedly-debug-training-loops without requeueing every change. 1x8 GUARANTEED_PUBLIC, preemptible with retry 10 + NodeFailure/JobPreempted policies. PASSWORD=rsi-debug-2026, port 8080. Workdir /mnt/songzijun/Capability_Evolution/RSI." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 8 --preemptible=true \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":1},"elastic":false,"preemptible":true}]' \
  --retry_config '{"enableRetry":true,"maxRetryTimes":10,"policySets":["JobFailed","NodeFailure","JobPreempted"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":false}' \
  --env CS_PASSWORD=rsi-debug-2026 \
  --image_command "$(cat "${SCRIPT_DIR}/entry_codeserver_minprobe_20261124.sh")"
