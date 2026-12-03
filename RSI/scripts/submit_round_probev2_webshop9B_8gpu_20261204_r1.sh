#!/usr/bin/env bash
# Submit the round-B PROBE V2 job (2026-12-04, doc iterations 9/13
# pre-registration).  Mirrors the proven platform topology (queue 2334,
# priority 5, retry 2).  --env surface kept at the proven minimum (2 flags;
# military rule from census smoke t-20261204014238-jvskp).
# 烟测铁律: submit ROUND_PROBEV2_MODE=smoke FIRST (8 hard-task episodes,
# 1 per shard; probe 2/2/1) before the formal submit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_probev2_webshop9B_8gpu_20261204_r1.sh"
MODE="${ROUND_PROBEV2_MODE:-formal}"   # formal | smoke
TAG="${ROUND_PROBEV2_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-roundb-probev2-webshop9b-8gpu-20261204-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-roundb-probev2-smoke-webshop9b-8gpu-20261204-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_PROBEV2_MODE must be formal|smoke"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 9B。目的: 探针v2(doc迭代9/13预登记)——residual bank在harness_select普查发现的finish-prone难任务集上采决策前缀(8卡分片,seed42),plain/guided四元计数,规则bad_to_good≥good_to_bad+2逐字不变;硬集provenance链断言(3ead8674/1beba6d6)。smoke=8题。预估: 3h(smoke 25min)。产出: runs/round_20261203_webshop9b/probe_v2/{prefix_candidates.jsonl,collect_analysis.json,probe_report.json}。停止: 任一阶段非零rc即FATAL;report落盘并打印counts后收车。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_PROBEV2_SMOKE="${SMOKE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
