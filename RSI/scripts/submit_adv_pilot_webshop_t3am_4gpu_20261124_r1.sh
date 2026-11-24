#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_adv_pilot_t0t2t3_8gpu_20261122_r1.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-adv-webshop-t3am-10step-4gpu-20261124-r1 \
  --description "WebShop T3 main method rerun (4-GPU gang for fragmented-queue admission; global batch 16 = 4 ranks x 4 eps; collapse signature visible by step 4 regardless) with collapse fix: opd_normalize=action_mean (per-action OPD total = alpha*mean(gap), length-independent — token_sum accumulated alpha*(-2)*30=-3.0 vs ±0.25 outcome and collapsed all three arms at step 4) + per-decision gap JSONL dump. 10 optimizer steps, alpha=0.05, gap_clip=2.0, seed 17." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 8 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":4},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --env ADV_DOMAIN=webshop --env ADV_ARM=t3 \
  --image_command "$(cat "${ENTRY}")"
