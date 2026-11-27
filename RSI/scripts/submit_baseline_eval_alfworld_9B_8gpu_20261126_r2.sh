#!/usr/bin/env bash
# Submit alfworld baseline harness eval r1 (zero+all arms x 4 seeds, final_test 134)
# imageCommand = full entry content (webshop-r6 convention: no JuiceFS read dependency)
set -euo pipefail
ENTRY=/mnt/songzijun/Capability_Evolution/RSI/scripts/entry_baseline_eval_alfworld_9B_8gpu_20261126_r2.sh
cml custom_train submit \
  --job_name "rsi-eval-baseline-alfworld-9b-8gpu-20261126-r2" \
  --image_url "micr.cloud.mioffice.cn/cloudml-preset/vllm:0.29.0-cu13.0.2-py3.12-ubuntu24.04-0.1" \
  --image_command "$(cat "${ENTRY}")" \
  --framework pytorch \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8}}]' \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFSCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --queue_id "2334" \
  --priority 8 \
  --tag "MemQA-General-V5" \
  --access_type PRIVATE \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --description "ALFWorld baseline eval r2 (4gfp0 postmortem): r1 died at numpy/hf probe — No module named scipy. Chain installs textworld (pulls numpy only) but nothing installs scipy; torch 2.13->2.10 enforce can drop it. r2 pins scipy==1.15.3 before probes (numpy 2.2.6 compatible line). Matrix unchanged: zero x adv-bank alfworld_bank_adv_v1, final_test 134 tasks, seeds 17/42/123/2024."
