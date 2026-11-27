#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_adv_pilot_t0t2t3_8gpu_20261125_r3.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-webshop-t3am-1epoch-8gpu-20261125-r3 \
  --description "WebShop T3am r3 (fnw20 postmortem). fnw20: outcome reward 0.0 x30 batches (step90-119 policy collapse) while OPD gap kept ~1e-4, zero_net_signal gate blind, then NCCL death. r3 fixes: stop_after_zero_reward_batches=5 outcome watchdog; ckpts 0090-0120 archived, resume from step_0080 (last healthy); full torchrun log to JuiceFS + tail 400. RSI_TRAIN_RESUME=1 strict, steps 81..142." \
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
