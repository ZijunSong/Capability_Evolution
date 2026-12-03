#!/usr/bin/env bash
# Submit the round-A 9B x WebShop evolution job (2026-12-03 user directive:
# launch the (9B,27B)x(ALFWorld,WebShop) matrix in parallel).
# ROUND_EVOLVE_MODE=smoke|formal selects the config; smoke MUST be green
# before the formal submit (烟测铁律).  Same proven E1-webshop topology
# (r12 dep chain, 7 panel workers + proposer on cuda:7).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_evolve_webshop27B_8gpu_20261203_r1.sh"
MODE="${ROUND_EVOLVE_MODE:-formal}"
TAG="${ROUND_EVOLVE_TAG:-}"   # e.g. r2 on resubmit after a failed/false-green attempt
case "$MODE" in
  formal) JOB_NAME="rsi-rounda-evolve-webshop27b-8gpu-20261203-r1${TAG}";;
  smoke)  JOB_NAME="rsi-rounda-evolve-smoke-webshop27b-8gpu-20261203-r1${TAG}";;
  *) echo "FATAL: ROUND_EVOLVE_MODE must be formal|smoke"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "RSI round A evolution E1-way, matrix arm 27B x WebShop (2026-12-03 user directive): M_F adapter (harnessopd webshop 27B 1ep export), parent banks/empty, analysis ON (work_train), E1 12+12 official-gated panel (e1_webshop_9b.json), 8 gens x 2 cands, caps 16/24, seed 17 (E1 s17), evidence_contract=e1_salvage. Budget parent 12 + analysis 12 + <=16x12. Champion -> T_A -> 42-step training. OUT runs/round_a_evolve_webshop27b_20261203_e1way_r1." \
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
