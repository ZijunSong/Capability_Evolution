#!/usr/bin/env bash
# Submit the ROUND-2 9B x WebShop CAPABILITY TRAIN job (2026-12-06, pure
# outcome RL under champion deployment, train_arm=A aux 0, 21 optimizer
# steps, targeting the B0 capability gaps).  Platform flags mirror
# submit_round_train_webshop9B_8gpu_20261203_r1.sh (retry raised 2->5 with
# RSI_TRAIN_RESUME=1 in-entry).  烟测铁律: the round-2 SMOKE must be green
# BEFORE this formal submit, and the train entry itself gates on pytest +
# frozen config assertions.
# Per 训练队列GPU使用规范: 场景标签 MemQA-General-V5, 项目, 实验目的, 预估运行,
# 预期产出, 停止条件 — all in --description.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round2_train_webshop9B_8gpu_20261206_r1.sh"
MODE="${ROUND_TRAIN_MODE:-formal}"   # formal | smoke (烟测铁律: smoke FIRST — 2 optimizer steps, smoke-only cid)
TAG="${ROUND_TRAIN_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-round2-train-webshop9b-8gpu-20261206-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-round2-train-smoke-webshop9b-8gpu-20261206-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_TRAIN_MODE must be formal|smoke"; exit 1;;
esac
if [ "$SMOKE" = "1" ]; then
  PURPOSE="轮次2能力训练烟测——2 optimizer 步, smoke-only cid(round2_webshop9b_20261206_r1_smoke), 验证 arm-A 纯outcome 替换/champion bank 路由/健康检查; formal 车在此之前不排期"
  EST="1.5h"
else
  PURPOSE="轮次2能力训练——champion 部署在环(round_b0_w1_only)纯outcome RL(train_arm=A, aux 0)，攻B0判定能力缺口(买错44%/磨预算27%)，raw base，21 步(8卡×2局/步, seed17 pair-seed-17, lr 1e-5, 42批调度前段)"
  EST="8h"
fi
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 9B。目的: ${PURPOSE}。预估: ${EST}。产出: runs/round2_webshop9b_20261206_r1[_smoke]/train/ 全套。停止: pytest 门/config 断言/torchrun 非零 rc/健康检查(步数=批数、arm-A 纯outcome 身份、奖励有限)任一失败即 FATAL。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_TRAIN_SMOKE="$SMOKE" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
