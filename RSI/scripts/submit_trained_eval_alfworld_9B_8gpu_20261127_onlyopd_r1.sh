#!/usr/bin/env bash
# Submit alfworld trained-adapter eval (onlyopd ablation arm) — 3 seeds x 134 tasks
# imageCommand = full entry content (webshop-r6 convention: no JuiceFS read dependency)
set -euo pipefail
ENTRY=/mnt/songzijun/Capability_Evolution/RSI/scripts/entry_trained_eval_alfworld_9B_8gpu_20261127_onlyopd_r1.sh
cml custom_train submit \
  --job_name "rsi-eval-trained-alfworld-9b-8gpu-20261127-onlyopd-r1" \
  --image_url "micr.cloud.mioffice.cn/cloudml-preset/vllm:0.29.0-cu13.0.2-py3.12-ubuntu24.04-0.1" \
  --image_command "$(cat "${ENTRY}")" \
  --framework pytorch \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8}}]' \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFSCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --queue_id "2334" \
  --priority 5 \
  --tag "MemQA-General-V5" \
  --access_type PRIVATE \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --description "场景标签 MemQA-General-V5；项目：长上下文记忆/RSI-HarnessOPD。实验目的：T3双信号消融，仅teacher gap通道(outcome_advantage=zero)1-epoch adapter,验证gap通道独立贡献；与主实验训练后eval(53.49)及baseline(20.71)三点定位。协议同dcjct：H0 minimal，frozen final_test 134 tasks，seeds 42/123/2024，官方scorer，3行hard gate。预估运行2小时。预期产出：eval_trained_alfworld_9b_20261127_onlyopd/trained_eval_summary.json。停止条件：3 seed跑完自动停；hard gate失败即退出。"
