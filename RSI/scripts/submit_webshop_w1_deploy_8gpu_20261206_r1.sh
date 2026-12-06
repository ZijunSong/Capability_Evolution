#!/usr/bin/env bash
# Submit the WebShop W1 deployment-retention pair (plan v2 §4.1 two-arm
# estimate) to the training queue.
# Usage: W1DEPLOY_MODE=smoke|formal bash scripts/submit_webshop_w1_deploy_8gpu_20261206_r1.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_webshop_w1_deploy_9B_8gpu_20261206_r1.sh"
W1DEPLOY_MODE="${W1DEPLOY_MODE:-smoke}"
test -f "${ENTRY}"

case "$W1DEPLOY_MODE" in
  smoke)
    JOB_NAME=rsi-webshop-w1deploy-smoke-8gpu-20261206-r1
    DESC="RSI WebShop W1 deploy pair SMOKE: min arm (banks/empty) eval on frozen decision_dev_smoke 12 tasks x seeds 42/123, paired against frozen B0 smoke R(w1_only)/R_old(champion) artifacts. Validates empty-bank eval, ref-artifact gate, policy identity and two-arm pair report before formal. No training gate. Est 0.5h."
    ;;
  formal)
    JOB_NAME=rsi-webshop-w1deploy-8gpu-20261206-r1
    DESC="RSI WebShop W1 deploy pair FORMAL: min arm (banks/empty) on frozen decision_dev 96 tasks x seeds 42/123, paired vs frozen B0 formal artifacts. Readouts (no training gate): R-min = W1 runtime deployment effect; R_old-min = full champion harness deployment effect. Task-level 10k paired bootstrap, per-seed direction, cost axes. Est 1.5h."
    ;;
  *) echo "W1DEPLOY_MODE must be smoke|formal"; exit 2;;
esac

DESC_LEN=$(printf '%s' "$DESC" | wc -c)
echo "description bytes: $DESC_LEN (limit 500)"
if [ "$DESC_LEN" -gt 500 ]; then echo "FATAL: description over 500 bytes"; exit 2; fi

cml custom_train submit \
  --job_name "$JOB_NAME" \
  --description "$DESC" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --env W1DEPLOY_MODE="$W1DEPLOY_MODE" \
  --image_command "$(cat "${ENTRY}")"
