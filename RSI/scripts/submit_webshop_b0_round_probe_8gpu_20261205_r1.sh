#!/usr/bin/env bash
# Submit the WebShop B0 round probe (plan v2 §4.1) to the training queue.
# Usage: B0_MODE=smoke|formal bash scripts/submit_webshop_b0_round_probe_8gpu_20261205_r1.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_webshop_b0_round_probe_9B_8gpu_20261205_r1.sh"
B0_MODE="${B0_MODE:-smoke}"
test -f "${ENTRY}"

case "$B0_MODE" in
  smoke)
    JOB_NAME=rsi-webshop-b0-smoke-8gpu-20261205-r1
    DESC="RSI WebShop B0 round probe SMOKE (plan v2 4.1): single-variable three-arm paired eval R(w1_only 23e1b316)/R_old(champion a691cf12)/R_new(w2rev c87cc2ed) on frozen decision_dev_smoke 12 tasks x seeds 42/123, plus P1 vetoed-finish fork replay dry-run (replay prefix + verbatim Finish -> official scorer). Validates bank identity, coverage gates, pairing and fork chain before the formal run. Est 1.5h."
    ;;
  formal)
    JOB_NAME=rsi-webshop-b0-roundprobe-8gpu-20261205-r1
    DESC="RSI WebShop B0 round probe FORMAL (plan v2 4.1): pre-registered three-arm paired probe R/R_old/R_new on frozen decision_dev 96 tasks x seeds 42/123 with 10k task-level paired bootstrap, plus P1 24-fork vetoed-finish replay (fork A outcome, fork B audit). Decision rule: R_new-R >= +2.0pp both seeds positive and cost cap -> P3+B0T; else runtime-verdict archive. Est 3h."
    ;;
  *) echo "B0_MODE must be smoke|formal"; exit 2;;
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
  --env B0_MODE="$B0_MODE" \
  --image_command "$(cat "${ENTRY}")"
