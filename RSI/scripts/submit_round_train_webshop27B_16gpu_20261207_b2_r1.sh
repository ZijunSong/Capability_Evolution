#!/usr/bin/env bash
# Submit the 27B round-B2 TRAIN job (2026-12-07, doc iteration 35-27B).
# User-directed: "就用当前的学生和教师，HarnessOPD 训练一个 epoch" — B2 = the
# SECOND half of the frozen 42-batch epoch (schedule batches 21-41), student
# continues from the B1 ACCEPTED export (plan §5.3 "B2 从 B1 验收模型加载").
#
# 烟测铁律 + 军规⑧: submit ROUND_TRAIN_SMOKE=1 FIRST and let the entry go
# green end-to-end (2 optimizer steps, smoke-only cid) before the formal
# submit.  ONE mode word; the entry parses smoke|formal itself.
#
# Topology = the proven 27B 16-GPU formal shape (b4dpk B1 formal): 2 nodes x
# 8 GPUs, torchrun --nnodes=2, 16 ranks x eprps 1 = 16 episodes/step matching
# the frozen 42-batch schedule.  queue 2334 / priority 5; retry 5
# (RSI_TRAIN_RESUME=1 + train_valid idempotency make retries resume).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_train_webshop27B_16gpu_20261207_b2_r1.sh"
SMOKE="${ROUND_TRAIN_SMOKE:-0}"
TAG="${ROUND_TRAIN_TAG:-}"
case "$SMOKE" in
  1) JOB_NAME="rsi-roundb2-train-smoke-webshop27b-16gpu-20261207-r1${TAG}";;
  0) JOB_NAME="rsi-roundb2-train-webshop27b-16gpu-20261207-r1${TAG}";;
  *) echo "FATAL: ROUND_TRAIN_SMOKE must be 0|1"; exit 1;;
esac
test -f "${ENTRY}"
DESC="场景标签: MemQA-General-V5。项目: RSI round B2 WebShop 27B 内化续训(完42步epoch)。目的: 用户拍板(12-07)用当前学生教师跑完plan§4的B2段: 学生=base+B1验收adapter(2be0edc3)挂residual bank, 冻结轮首教师+overlay guided, L=L_R+0.01*L_H能力门控, outcome official+CISPO。21步, 16rank(2节点x8卡)x1局=冻结42批调度21..41段(batch_start 21), seed17, lr5e-6, init_adapter=B1 export。前置: B1 formal b4dpk全绿+验收PASS+用户拍板。ROUND_TRAIN_SMOKE=1先行烟测(2步, smoke cid, 产物隔离)。产出: runs/round_b2_webshop27b_20261207_r1/。停止: pytest红/断言失败/训练非零rc即FATAL。"
# 平台军规: 描述信息不能超过 500 字符 — 发车前自检
python3 -c "d=open('/dev/stdin').read(); assert len(d) <= 500, f'desc {len(d)} > 500 chars'" <<< "$DESC" \
  || { echo "FATAL: description exceeds 500 chars ($(echo -n "$DESC" | wc -m))"; exit 1; }
echo "desc length: $(echo -n "$DESC" | wc -m) chars (<=500 OK)"
ATTEMPT_TAG="$(date +%Y%m%d_%H%M%S)"
echo "attempt tag: $ATTEMPT_TAG"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "${DESC}" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":2,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_TRAIN_SMOKE="${SMOKE}" \
  --env ATTEMPT_TAG="${ATTEMPT_TAG}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
