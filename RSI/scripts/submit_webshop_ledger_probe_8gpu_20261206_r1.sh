#!/usr/bin/env bash
# Submit the WebShop view-layer ledger probe (doc
# webshop_viewlayer_ledger_probe_20261206.md) to the training queue.
# Usage: LEDGER_MODE=smoke|formal bash scripts/submit_webshop_ledger_probe_8gpu_20261206_r1.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_webshop_ledger_probe_9B_8gpu_20261206_r1.sh"
LEDGER_MODE="${LEDGER_MODE:-smoke}"
test -f "${ENTRY}"

case "$LEDGER_MODE" in
  smoke)
    JOB_NAME=rsi-webshop-ledger-smoke-8gpu-20261206-r1
    DESC="RSI WebShop ledger probe SMOKE: R_ledger arm (w1_only+CandidateLedger view-layer facts, bank 7e6d4c38) on frozen decision_dev_smoke 12 tasks x seeds 42/123, paired vs frozen B0 smoke R artifacts. Validates ledger bank eval, ref-artifact gate, policy identity and pair report before formal. No training gate. Est 0.5h."
    ;;
  formal)
    JOB_NAME=rsi-webshop-ledger-8gpu-20261206-r1
    DESC="RSI WebShop ledger probe FORMAL: R_ledger arm (view-layer candidate ledger, bank 7e6d4c38) on frozen decision_dev 96 tasks x seeds 42/123, paired vs frozen B0 formal R artifacts (23e1b316). Pre-registered gate: R_ledger-R >= +2.0pp dual-seed positive = GREEN deployment candidate. Task-level 10k paired bootstrap, cost axes. No training gate. Est 1.5h."
    ;;
  *) echo "LEDGER_MODE must be smoke|formal"; exit 2;;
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
  --env LEDGER_MODE="$LEDGER_MODE" \
  --image_command "$(cat "${ENTRY}")"
