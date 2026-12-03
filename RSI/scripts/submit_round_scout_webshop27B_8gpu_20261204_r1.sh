#!/usr/bin/env bash
# Submit the round-B SCOUT job (2026-12-04, probe v2 pre-registration).
# Mirrors submit_round_probe_webshop9B_8gpu_20261203_r1.sh platform flags
# exactly (same proven topology, queue 2334, priority 5, retry 2).
# 烟测铁律: submit ROUND_SCOUT_MODE=smoke FIRST and let the entry go green
# end-to-end before the formal submit.
#
# ROUND_SCOUT_POOL selects the scouting frame (doc iterations 9/13):
#   wdev — weight_dev 64-task fixed-hash sample (iteration 9; FORMAL RESULT
#          12-04: 64/64 purchased, 0 finish-prone — weight_dev has no W1
#          behavior pool; kept for provenance reproduction)
#   hsel — FULL harness_select census (2181 tasks, 8 shards; iteration 13
#          re-registration: E1 fitness shows finish failures live on the
#          harness_select pool, disjoint from final_test/weight_dev)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_scout_webshop27B_8gpu_20261204_r1.sh"
MODE="${ROUND_SCOUT_MODE:-formal}"   # formal | smoke
TAG="${ROUND_SCOUT_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
POOL="${ROUND_SCOUT_POOL:-wdev}"     # wdev | hsel
case "$POOL" in
  wdev)
    TASKS="data/splits/frozen_panels/webshop_scout64_20261204.json"
    HARDSET="data/splits/frozen_panels/webshop_probe_v2_hardset_20261204.json"
    OUTROOT="runs/round_20261203_webshop27b/scout"
    RUNTIME_EST="1.5h"
    POOL_DESC="weight_dev冻结64题(406a182f,排除三面板,seed42,8卡分片)"
    ;;
  hsel)
    TASKS="data/splits/frozen_panels/webshop_scout_hsel_all_20261204.json"
    HARDSET="data/splits/frozen_panels/webshop_probe_v2_hardset_hsel_20261204.json"
    OUTROOT="runs/round_20261203_webshop27b/scout_hsel"
    RUNTIME_EST="10h"
    POOL_DESC="harness_select全量普查2181题(全role无抽样,seed42,8卡分片)"
    ;;
  *) echo "FATAL: ROUND_SCOUT_POOL must be wdev|hsel"; exit 1;;
esac
case "$MODE" in
  formal) JOB_NAME="rsi-roundb-scout-${POOL}-webshop27b-8gpu-20261204-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-roundb-scout-smoke-${POOL}-webshop27b-8gpu-20261204-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_SCOUT_MODE must be formal|smoke"; exit 1;;
esac
test -f "${ENTRY}"
test -f "${SCRIPT_DIR}/../${TASKS}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 27B。目的: 27B B线开线普查(用户指令27B一起推进;doc迭代20)——minimal bank(banks/empty)在harness_select全量2181题采episode(8卡分片,seed42,27B单卡54GB),修正判据truth summary(bought字段+Finish instance)产出27B W1行为池真相+27B硬集;判据与9B census完全一致(3ead8674任务表/1beba6d6空bank)。smoke=8题。预估: 8h(smoke 30min)。产出: runs/round_20261203_webshop27b/scout_27b_hsel/{shard_*_summary.jsonl,webshop_probe_v2_hardset_hsel_27b_20261204.json}。停止: 任一阶段非零rc即FATAL;hardset落盘并打印统计后收车。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_SCOUT_SMOKE="${SMOKE}" \
  --env ROUND_SCOUT_POOL="${POOL}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
