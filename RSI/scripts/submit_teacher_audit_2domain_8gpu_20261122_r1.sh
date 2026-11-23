#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_teacher_audit_2domain_1gpu_20261122_r1.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-teacher-audit-2domain-8gpu-20261122-r14 \
  --description "Teacher-signal audit (guide 5.3) webshop+alfworld, 64 work_train tasks each, scoring-only: champion-bank teacher prefix quality/changed-view, token coverage, signed-gap pos/neg distribution, per-action-kind gaps, empty-bank control (gap~0). Gates T2/T3 launch. OUT runs/teacher_audit_2domain_20261122." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 8 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --env AUDIT_SKIP_DOMAINS=alfworld \
  --image_command "$(cat "${ENTRY}")"
