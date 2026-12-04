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
MODE="${ROUND_TRAIN_MODE:-formal}"   # formal | smoke (烟测铁律: smoke FIRST — 2 optimizer steps, smoke-only cid)
TAG="${ROUND_TRAIN_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-roundb-train-webshop9b-8gpu-20261203-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-roundb-train-smoke-webshop9b-8gpu-20261203-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_TRAIN_MODE must be formal|smoke"; exit 1;;
esac
if [ "$SMOKE" = "1" ]; then
  PURPOSE="B1 部分内化训练烟测——2 optimizer 步, smoke-only cid(round_b1_webshop9b_20261203_r1_smoke), 验证 launch 替换/harness_plan bank 路由/funnel 键/健康检查; formal 车在此之前不排期"
  EST="1.5h"
else
  PURPOSE="B1 部分内化——raw base+harness_plan(residual rollout bank+overlay guided, finish_clear_pending)，aux_weight 0.01 capability-gated，21 步(8卡×2局/步, seed17 pair-seed-17, lr 1e-5, 42批调度前段)"
  EST="8h"
fi
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 9B。目的: ${PURPOSE}。预估: ${EST}。产出: runs/round_b1_webshop9b_20261203_r1[_smoke]/train/ 全套。停止: pytest 门/config 断言/torchrun 非零 rc/健康检查(步数、funnel>0、非零 aux 消费)任一失败即 FATAL。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
