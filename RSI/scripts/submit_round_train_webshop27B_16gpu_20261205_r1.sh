#!/usr/bin/env bash
# Submit the 27B round-B1 TRAIN job (2026-12-05, doc iteration 26-27B,
# GREEN-branch prep).  Gated on the 27B probe v3 verdict per the
# pre-registered decision branch: GREEN -> train smoke first, then formal.
#
# 烟测铁律 + 军规⑧: submit ROUND_TRAIN_SMOKE=1 FIRST and let the entry go
# green end-to-end (2 optimizer steps, smoke-only cid) before the formal
# submit.  ONE mode word; the entry parses smoke|formal itself.
#
# Topology = the proven 27B 16-GPU formal shape (webshop t3am 1ep / ALFWorld
# 1ep threearm / ALFWorld round train): 2 nodes x 8 GPUs, torchrun
# --nnodes=2, 16 ranks x eprps 1 = 16 episodes/step matching the frozen
# 42-batch schedule.  queue 2334 / priority 5; retry 5 (27B multinode
# precedent t3am formal — RSI_TRAIN_RESUME=1 + train_valid idempotency make
# retries resume, and qk2il burned out at 2).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_train_webshop27B_16gpu_20261205_r1.sh"
SMOKE="${ROUND_TRAIN_SMOKE:-0}"
TAG="${ROUND_TRAIN_TAG:-}"
case "$SMOKE" in
  1) JOB_NAME="rsi-roundb1-train-smoke-webshop27b-16gpu-20261205-r1${TAG}";;
  0) JOB_NAME="rsi-roundb1-train-webshop27b-16gpu-20261205-r1${TAG}";;
  *) echo "FATAL: ROUND_TRAIN_SMOKE must be 0|1"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B1 WebShop 27B 部分内化。目的: B1 单臂配方车: 学生挂 residual bank, 冻结基座教师, guided 侧加移植 overlay(9B W1 提示), L=L_R+0.01*L_H 能力门控, outcome official+CISPO。21 步, 16 rank(2节点x8卡)x1局=冻结42批调度0..20段, seed17, lr 5e-6, aux_capability_gated。前置: 校准复探探针 GREEN(15>=3+2)+用户拍板(12-05)。ROUND_TRAIN_SMOKE=1 先行烟测(2步, smoke cid, 产物隔离)。产出: runs/round_b1_webshop27b_20261204_r1/。停止: pytest红/断言失败/训练非零rc即FATAL。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":2,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_TRAIN_SMOKE="${SMOKE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
