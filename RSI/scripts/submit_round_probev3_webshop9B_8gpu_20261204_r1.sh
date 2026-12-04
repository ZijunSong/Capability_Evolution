#!/usr/bin/env bash
# Submit the round-B PROBE V3 job (2026-12-04, doc iteration 22
# pre-registration).  Mirrors the proven platform topology verbatim (queue
# 2334, priority 5, retry 2, 8-GPU node — same as probe v2 smokes g3t7e/ek3wx
# and formal r2 xqprv).  --env surface kept at the proven minimum.
# 烟测铁律: submit ROUND_PROBEV3_MODE=smoke FIRST (probe 2/2/1, frame filter
# over the full reused pool) before the formal submit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_probev3_webshop9B_8gpu_20261204_r1.sh"
MODE="${ROUND_PROBEV3_MODE:-formal}"   # formal | smoke
TAG="${ROUND_PROBEV3_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-roundb-probev3-webshop9b-8gpu-20261204-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-roundb-probev3-smoke-webshop9b-8gpu-20261204-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_PROBEV3_MODE must be formal|smoke"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 9B。目的: 探针v3(doc迭代22预登记)——v2均匀触发框对W1目标态功效不足(1023/11362≈9%命中率期望≈3实际0)判RED系仪器问题;v3触发框改为plain记录动作=Finish的态且∩capability_applies(本地普查939态939任务),复用v2 formal采集产物(sha256入provenance,不重新采集),四元规则bad_to_good≥good_to_bad+2逐字不变。GREEN→排期B1部分内化训练;RED→W1内化如实判死。smoke=2/2/1。预估: 25min(smoke 20min)。产出: runs/round_20261203_webshop9b/probe_v3/{reused_inputs_provenance.json,probe_report.json}。停止: 任一preflight/阶段非零rc即FATAL;report落盘并打印counts后收车。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_PROBEV3_SMOKE="${SMOKE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
