#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_teacher_audit_2domain_1gpu_20261122_r1.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-teacher-audit-alfguid-8gpu-20261122-r15 \
  --description "Teacher-signal audit for the §5.4-1 pre-decision guidance bank (alfworld_bank_adv_v1, digest 8d1f0e01): veto-only champion scored like base policy (audit r6 delta 0.0013 < control 0.0017); converted gate rules into before_model text guidance so the teacher's next-token distribution moves. alfworld only (webshop skipped), compares against the r6 baseline. Gate: alfworld T2/T3 launch." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 8 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --env AUDIT_BANK_ALF=banks/alfworld_bank_adv_v1 --env AUDIT_SKIP_DOMAINS=webshop \
  --image_command "$(cat "${ENTRY}")"
