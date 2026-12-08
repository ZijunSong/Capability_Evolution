#!/usr/bin/env bash
# Submit the round-B2 harness evolution job (plan §4.3, 2026-12-08).
# ROUND_EVOLVE_MODE=smoke|formal selects the config; smoke MUST be green
# before the formal submit (烟测铁律).  Queue: 8-GPU single node, proven
# E1-way topology (7 panel workers + proposer on cuda:7).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b2_evolve_alfworld_27B_8gpu_20261208_r1.sh"
MODE="${ROUND_EVOLVE_MODE:-formal}"
TAG="${ROUND_EVOLVE_TAG:-}"   # e.g. r2 on resubmit after a failed/false-green attempt
case "$MODE" in
  formal) JOB_NAME="rsi-roundb2-evolve-alfworld-27b-8gpu-20261208-r1${TAG}";;
  smoke)  JOB_NAME="rsi-roundb2-evolve-smoke-alfworld-27b-8gpu-20261208-r1${TAG}";;
  *) echo "FATAL: ROUND_EVOLVE_MODE must be formal|smoke"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "RSI round B2 harness evolution (plan 4.3): evolves from the DEPLOYED pair - policy=M_1 C adapter 905cf2b7, parent=H_1 residual 60495c0c via warm_archive, proposer=base, e1_salvage, panel=search_dev 48 seed 42, budget 1gen x 4 cands (caps 8/12), 2 proposer constraints (4.3.1 non-re-assumption + 4.3.2 repeat-cmd class). OUT runs/round_b2_evolve_27b_20261208_r1." \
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
