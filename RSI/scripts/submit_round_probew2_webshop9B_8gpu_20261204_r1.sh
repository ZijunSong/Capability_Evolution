#!/usr/bin/env bash
# Submit the round-B PROBE W2 job (2026-12-04, doc iteration 23
# pre-registration).  Mirrors the proven platform topology verbatim (queue
# 2334, priority 5, retry 2, 8-GPU node — same as probe v2 r2 xqprv and v3
# y33sn).  烟测铁律: submit ROUND_PROBEW2_MODE=smoke FIRST (probe 2/2/1,
# hint-fired frame filter over the full reused pool — the smoke prints the
# TRUE frame census) before the formal submit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_probew2_webshop9B_8gpu_20261204_r1.sh"
MODE="${ROUND_PROBEW2_MODE:-formal}"   # formal | smoke
TAG="${ROUND_PROBEW2_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-roundb-probew2-webshop9b-8gpu-20261204-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-roundb-probew2-smoke-webshop9b-8gpu-20261204-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_PROBEW2_MODE must be formal|smoke"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 9B。目的: W2探针(迭代23预登记)——内化对象转向residual搜索环提示(26.8%硬题买下副证),探针方向镜像v3: plain=raw重建(无bank)/guided=记录ids(residual部署真值);触发帧=raw重建≠记录ids(提示真实注入)∩capability_applies,等价于v3已测drift计算(4/48≈8%→帧预计900+态,census同进程落盘)。四元规则逐字。GREEN→迭代24训练对设计;RED→W2本设计下判死。复用v2采集产物。smoke=2/2/1。预估: 30min(smoke 20min)。产出: runs/round_20261203_webshop9b/probe_w2/{reused_inputs_provenance.json,probe_report.json}。停止: 任一preflight/阶段非零rc即FATAL;report落盘并打印counts后收车。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_PROBEW2_SMOKE="${SMOKE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
