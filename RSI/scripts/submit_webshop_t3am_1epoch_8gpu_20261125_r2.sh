#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_adv_pilot_t0t2t3_8gpu_20261122_r1.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-webshop-t3am-1epoch-8gpu-20261125-r2 \
  --description "WebShop T3am continuation to full 1 epoch (2271-task work_train pool / 16 ep per step = 142 steps absolute). RSI_TRAIN_RESUME=1 continues x5e9v run_dir from step_0050 (steps 51..142, 92 new). Strict resume: any rank load failure is fatal, no silent fresh-start. CFG webshop_t3am_1epoch142.yaml, target=142 max_batches=160. x5e9v gate: 50/50 succeed, 0 infra 0 skip, reward 0.49->0.55." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 8 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --env ADV_DOMAIN=webshop --env ADV_ARM=t3 \
  --env CFG_NAME=/mnt/songzijun/Capability_Evolution/RSI/configs/adv_pilot_20261122/webshop_t3am_1epoch142.yaml \
  --env RSI_TRAIN_RESUME=1 \
  --env TORCHRUN_MAX_RESTARTS=3 \
  --image_command "$(cat "${ENTRY}")"
