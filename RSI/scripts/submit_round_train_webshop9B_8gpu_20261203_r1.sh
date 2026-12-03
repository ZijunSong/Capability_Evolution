#!/usr/bin/env bash
# Submit the round-B 9B x WebShop TRAIN job (2026-12-03, "WebShop round B —
# probe + partial internalization, B1 = 21 optimizer steps").  Mirrors
# submit_round_evolve_webshop9B_8gpu_20261203_r1.sh platform flags exactly.
# 烟测铁律: the probe smoke must be green BEFORE this formal submit, and the
# train entry itself gates on pytest + frozen config assertions.
# Per 训练队列GPU使用规范: 场景标签 MemQA-General-V5, 项目, 实验目的, 预估运行,
# 预期产出, 停止条件 — all in --description.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_train_webshop9B_8gpu_20261203_r1.sh"
TAG="${ROUND_TRAIN_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
JOB_NAME="rsi-roundb-train-webshop9b-8gpu-20261203-r1${TAG}"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI HarnessOPD round B（WebShop round B — probe + partial internalization, Qwen3.5-9B）。实验目的: B1 部分内化训练——raw base（无 init_adapter）+ harness_plan（残差 rollout bank + overlay guided side, capability=finish_clear_pending），aux_weight=0.01 capability-gated，21 optimizer steps（8 ranks x 2 episodes/step, seed 17 pair-seed-17, lr 1e-5, batch_start 0；42-batch 冻结 schedule 前半段）。预估运行: 8 小时。预期产出: runs/round_b1_webshop9b_20261203_r1/train/{train_result.json,round_manifest.json,metrics_global.jsonl,export/,progress.json}，adapter 供 B2 续训与 decision_dev 验收。停止条件: pytest 门/config 断言/torchrun 非零 rc/健康检查（optimizer_steps_done==21、funnel_n_trigger>0、存在非零 aux 消费更新）任一失败即 FATAL；跑满 21 步或 zero-signal 连续 3 batch 由服务侧自动停止后收车。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
