#!/usr/bin/env bash
# Submit the round-B2 iter2 pre-training final_test job(s), seed-split trucks
# (align-line precedent).  R2FINAL_MODE=smoke runs ONE truck (seed 42, cap 4,
# residual bank as wiring stand-in); formal submits one truck per seed with
# isolated namespaces, all against the REAL E_2 bank (R2FINAL_E2_BANK env).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round2_pretrain_finaltest_27B_8gpu_20261208_r1.sh"
MODE="${R2FINAL_MODE:-formal}"
TAG="${R2FINAL_TAG:-}"
E2_BANK="${R2FINAL_E2_BANK:-}"
test -f "${ENTRY}"

ENV_E2=()
if [ -n "$E2_BANK" ]; then
  ENV_E2=(--env R2FINAL_E2_BANK="${E2_BANK}")
fi

submit_truck() {  # seed, campaign
  local seed="$1" campaign="$2"
  local job_name="rsi-round2-pretrain-finaltest-27b-${MODE}-8gpu-20261208-r1-s${seed}${TAG}"
  cml custom_train submit \
    --job_name "${job_name}" \
    --description "RSI round B2 iter2 pre-train final_test (plan 4.3 workflow B): T2_E2 = M_1 C adapter 905cf2b7 + E_2 bank on THE align panel (e1 manifest, final_test 134, seed ${seed}); S2_MIN reused from the 12-08 formal C_MIN artifacts with identity re-gates; paired T2_E2-S2_MIN + 10k bootstrap. Stack songzijun-cto:3050749 (round-1 align). OUT runs/round2_pretrain_finaltest_27b_${MODE}_"${seed}"_r1." \
    --access_type PRIVATE --tag MemQA-General-V5 \
    --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
    --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
    --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
    --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
    --env R2FINAL_MODE="${MODE}" \
    --env R2FINAL_SEEDS="${seed}" \
    --env R2FINAL_CAMPAIGN="${campaign}" \
    "${ENV_E2[@]}" \
    --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
    --diag_options '[{"name":"HangDetection","enable":false}]' \
    --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
    --image_command "$(cat "${ENTRY}")"
}

case "$MODE" in
  smoke)
    submit_truck 42 "eval_round2_pretrain_finaltest_27b_smoke";;
  formal)
    [ -n "$E2_BANK" ] || { echo "FATAL: formal requires R2FINAL_E2_BANK (real E_2)"; exit 1; }
    submit_truck 42 "eval_round2_pretrain_finaltest_27b_s42"
    submit_truck 123 "eval_round2_pretrain_finaltest_27b_s123"
    submit_truck 2024 "eval_round2_pretrain_finaltest_27b_s2024";;
  *) echo "FATAL: R2FINAL_MODE must be formal|smoke"; exit 1;;
esac
