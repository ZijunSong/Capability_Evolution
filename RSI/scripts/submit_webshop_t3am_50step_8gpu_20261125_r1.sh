#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_adv_pilot_t0t2t3_8gpu_20261122_r1.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-webshop-t3am-50step-8gpu-20261125-r1 \
  --description "WebShop T3am formal 50 steps. Gate: dev 4-GPU smoke rc=0 (reward 0.51, infra=0, adv both signs); fixes: pyserini offline-prebuilt + jdk.incubator.vector (webshop_env.py), tilelang runtime deps apache-tvm-ffi==0.1.12/torch-c-dlpack-ext/z3-solver (uhlwm tvm_ffi gap), cuda-bindings~=13.3 ABI probe (olk9n), JRE tgz conf symlink repair. Dep chain SPLIT_OK on dev box. alpha_adv=0.05 action_mean, outcome official, seed 17, batch 32." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 8 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --env ADV_DOMAIN=webshop --env ADV_ARM=t3 \
  --env CFG_NAME=/mnt/songzijun/Capability_Evolution/RSI/configs/adv_pilot_20261122/webshop_t3am_50step.yaml \
  --env RSI_TRAIN_RESUME=1 \
  --env TORCHRUN_MAX_RESTARTS=3 \
  --image_command "$(cat "${ENTRY}")"
