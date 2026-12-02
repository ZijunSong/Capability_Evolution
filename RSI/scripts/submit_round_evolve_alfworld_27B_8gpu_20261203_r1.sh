#!/usr/bin/env bash
# Submit the round-A evolution job (plan 20261202 §3.1/§9.2 — 先排 A).
# ROUND_EVOLVE_MODE=smoke|formal selects the config; smoke MUST be green
# before the formal submit (烟测铁律).  Queue: 8-GPU single node, same proven
# E1 topology (7 panel workers + proposer on cuda:7).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_evolve_alfworld_27B_8gpu_20261203_r1.sh"
MODE="${ROUND_EVOLVE_MODE:-formal}"
TAG="${ROUND_EVOLVE_TAG:-}"   # e.g. r2 on resubmit after a failed/false-green attempt
case "$MODE" in
  formal) JOB_NAME="rsi-rounda-evolve-alfworld-27b-8gpu-20261203-r1${TAG}";;
  smoke)  JOB_NAME="rsi-rounda-evolve-smoke-alfworld-27b-8gpu-20261203-r1${TAG}";;
  *) echo "FATAL: ROUND_EVOLVE_MODE must be formal|smoke"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "RSI round A evolution (2026-12-03, plan §3.1): M_F adapter (harnessopd 42-step export) + parent bank banks/empty, archive_code_search bank_only on the FROZEN search_dev panel (48 tasks, seed 42, panels digest 62f9b00c). One generation x 2 candidates = 144 search episodes exactly (plan cap); analysis pass OFF (panel telemetry feeds the packet). Champion -> T_A projection -> 42-step training (decision_dev gate before final). OUT runs/round_a_evolve_27b_20261203_r1." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_EVOLVE_MODE="${MODE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
