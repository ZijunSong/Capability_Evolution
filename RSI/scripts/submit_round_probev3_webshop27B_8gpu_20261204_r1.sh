#!/usr/bin/env bash
# Submit the 27B round-B PROBE V3 job (2026-12-04, doc iteration 24).
# Mirrors submit_round_probev3_webshop9B_8gpu_20261204_r1.sh platform flags
# exactly (same proven topology, queue 2334, priority 5, retry 2).
# 烟测铁律: submit ROUND_PROBEV3_MODE=smoke FIRST and let the entry go green
# end-to-end before the formal submit.  ONE mode word (military rule ⑧ —
# the census ROUND_SCOUT_SMOKE mishap): the entry parses smoke|formal itself.
#
# Pool provenance: 27B census products (t-20261204075220-soylr, minimal bank,
# harness_select 2181 tasks, seed 42) — smoke pins a partial snapshot, formal
# gates census completion (2181 summary rows + 27B hardset v2).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_probev3_webshop27B_8gpu_20261204_r1.sh"
MODE="${ROUND_PROBEV3_MODE:-formal}"   # smoke | formal
TAG="${ROUND_PROBEV3_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  smoke)  JOB_NAME="rsi-roundb-probev3-smoke-webshop27b-8gpu-20261204-r1${TAG}";;
  formal) JOB_NAME="rsi-roundb-probev3-webshop27b-8gpu-20261204-r1${TAG}";;
  *) echo "FATAL: ROUND_PROBEV3_MODE must be smoke|formal"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 27B。目的: 27B W1探针v3(预登记doc迭代24)——复用27B census产物(t-soylr, minimal, seed42)为候选池, plain_finish触发帧(记录动作=Finish∩capability_applies), 四元规则逐字bad_to_good>=good_to_bad+2; plain=census记录ids(minimal真值), guided=raw+移植9B overlay(e5caf6bb, 27B champion无W1组件); drift账本量化residual firing。smoke=partial池2/2/1仅验栈。产出: probe_report.json+判读块。预估: smoke 40min/formal 1.5h。停止: 任一阶段非零rc即FATAL。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_PROBEV3_MODE="${MODE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
