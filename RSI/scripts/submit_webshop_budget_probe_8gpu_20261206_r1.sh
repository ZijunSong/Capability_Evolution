#!/usr/bin/env bash
# Submit the WebShop view-budget probe (doc
# webshop_viewlayer_ledger_probe_20261206.md 迭代 4) to the training queue.
# Usage: BUDGET_MODE=smoke|formal bash scripts/submit_webshop_budget_probe_8gpu_20261206_r1.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_webshop_budget_probe_9B_8gpu_20261206_r1.sh"
BUDGET_MODE="${BUDGET_MODE:-smoke}"
test -f "${ENTRY}"

case "$BUDGET_MODE" in
  smoke)
    JOB_NAME=rsi-webshop-budget-smoke-8gpu-20261206-r1
    DESC="RSI WebShop budget probe SMOKE: R_big arm (w1_only bank, runtime.max_chars 8000->16000 only diff) on frozen decision_dev_smoke 12 tasks x seeds 42/123, paired vs frozen smoke R artifacts. Validates window-raise eval, cross-arm policy-digest-different identity gate and pair report before formal. No training gate. Est 0.5h."
    ;;
  formal)
    JOB_NAME=rsi-webshop-budget-8gpu-20261206-r1
    DESC="RSI WebShop budget probe FORMAL: R_big arm (single variable runtime.max_chars=16000, bank held w1_only 23e1b316) on frozen decision_dev 96 tasks x seeds 42/123, paired vs frozen B0 formal R artifacts (8000). Pre-registered gate: R_big-R >= +2.0pp dual-seed = GREEN deployment-config candidate; identical-axes shape = info loss not causal. 10k paired bootstrap. No training gate. Est 2h."
    ;;
  *) echo "BUDGET_MODE must be smoke|formal"; exit 2;;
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
  --env BUDGET_MODE="$BUDGET_MODE" \
  --image_command "$(cat "${ENTRY}")"
