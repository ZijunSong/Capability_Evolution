#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_adv_pilot_t0t2t3_8gpu_20261122_r1.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-adv-alfworld-t3-10step-8gpu-20261122-r3 \
  --description "RSI adv-pilot t3 alfworld 10 optimizer steps (guid bank 8d1f0e01, §5.4-1 predecision guidance; audit r15 delta 0.1514=89.7x control; require_teacher_readiness bypassed — bank is a derived adapter, readiness artifact binds the veto champion) (guide 11.2 screening): shared lr=1e-5/wd=0/gn=0.5/seed17, target_optimizer_steps=10, stop_after_zero_signal=3, global batch 32 (8x4). Method $( [ t0 = t0 ] && echo rl_only || echo harness_opd_adv_rl ) with alpha_adv=0.05; readiness gate on. OUT runs/harnessopd_adv_alfworld_v1_s17_t0_10step/train." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 8 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --env ADV_DOMAIN=alfworld --env ADV_ARM=t3 --env ADV_BANK=banks/alfworld_bank_adv_v1 \
  --image_command "$(cat "${ENTRY}")"
