#!/usr/bin/env bash
# Submit the round-B 9B x WebShop PROBE job (2026-12-03, "WebShop round B —
# probe + partial internalization").  Mirrors submit_round_evolve_webshop9B_
# 8gpu_20261203_r1.sh platform flags exactly (same proven topology).
# 烟测铁律: submit ROUND_PROBE_MODE=smoke FIRST and let the entry go green
# end-to-end before the formal submit.
# Per 训练队列GPU使用规范: 场景标签 MemQA-General-V5, 项目, 实验目的, 预估运行,
# 预期产出, 停止条件 — all in --description.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_probe_webshop9B_8gpu_20261203_r1.sh"
MODE="${ROUND_PROBE_MODE:-formal}"   # formal | smoke (smoke -> entry runs 2-episode mini probe)
TAG="${ROUND_PROBE_TAG:-}"           # e.g. r2 on resubmit after a failed/false-green attempt
case "$MODE" in
  formal) JOB_NAME="rsi-roundb-probe-webshop9b-8gpu-20261203-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-roundb-probe-smoke-webshop9b-8gpu-20261203-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_PROBE_MODE must be formal|smoke"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI HarnessOPD round B（WebShop round B — probe + partial internalization, Qwen3.5-9B）。实验目的: B1 训练前的 pre-decision 行为探针（plan §4.1）——冻结 round panels（search/probe/decision_dev）后在 probe_dev 面板上收集 decision-prefixes（seed 42, 32 episodes），再跑 plain/guided 首提议探针，产出 good_plain/good_guided/bad_to_good/good_to_bad 四元计数（--n-trigger 32 --n-control 16 --min-tasks 8；smoke 模式 2/2/1），判定 finish_clear_pending 能力是否值得 21 步部分内化训练。预估运行: 3 小时（smoke 模式约 20 分钟）。预期产出: runs/round_20261203_webshop9b/probe/{prefix_candidates.jsonl,probe_report.json,probe_entry.log} 与 data/splits/frozen_panels/round_webshop_20261203_panels.json。停止条件: 三阶段（PANEL/COLLECT/PROBE）任一非零 rc 即 FATAL 退出；探针报告正常落盘且打印 counts 后正常收车。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_PROBE_SMOKE="${SMOKE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
