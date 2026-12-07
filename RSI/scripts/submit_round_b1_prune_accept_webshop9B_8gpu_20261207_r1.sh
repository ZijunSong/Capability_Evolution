#!/usr/bin/env bash
# Submit the WebShop 9B B1 PRUNE-DEPLOYMENT ACCEPTANCE (HarnessOPD partial
# internalization panel, 2026-12-07, doc
# webshop_b1_prune_internalization_9B_20261207.md): five cells (M0/Efull/
# TRmin/TRchamp/Apruned) on decision_dev, gate = TRmin-M0 >= +2.0pp paired
# bootstrap (10k seed 20261205) on seeds 42/123 AND both positive ->
# PASS_internalized_prunable.  烟测铁律: PRUNE_ACCEPT_MODE=smoke (12
# decision_dev_smoke tasks x seed 42, all cells fresh, no adopt, no gate)
# must be green BEFORE the formal submit.
# Platform flags mirror submit_round3_accept_webshop9B_8gpu_20261207_r1.sh
# (retry 5; env passthrough via --env — mnop9 lesson).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1_prune_accept_webshop9B_8gpu_20261207_r1.sh"
MODE="${PRUNE_ACCEPT_MODE:-smoke}"   # smoke | formal (smoke FIRST — 烟测铁律)
TAG="${PRUNE_ACCEPT_TAG:-}"          # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-round-b1-prune-accept-formal-webshop9b-8gpu-20261207-r1${TAG}"; CID="eval_round_b1_prune_9b";;
  smoke)  JOB_NAME="rsi-round-b1-prune-accept-smoke-webshop9b-8gpu-20261207-r1${TAG}"; CID="eval_round_b1_prune_9b_smoke";;
  *) echo "FATAL: PRUNE_ACCEPT_MODE must be smoke|formal"; exit 1;;
esac
if [ "$MODE" = "smoke" ]; then
  PURPOSE="B1剪除部署烟测——五格(M0/Efull/TRmin/TRchamp/Apruned)各12题×seed42全fresh, 验dep链/三bank digest门/export身份门/驱动链/报告门; adopt与门不触发, 判定不进门; formal 在此前不排期"
  EST="2.5h"
else
  PURPOSE="B1部分内化验收——预登记门: TRmin(C臂adapter+空bank剪除)−M0(基座+champion 23e1b316) ≥+2.0pp 配对10k bootstrap且42/123双seed正→PASS内化可剪除; Efull教师视图首测与A剪除格探索无门; 3 seeds均值±std同报"
  EST="5h"
fi
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B WebShop 9B。目的: ${PURPOSE}。预估${EST}。产出: runs/${CID}/accept/。停止: 预检/bank门/export身份门/driver problems FATAL 即停; RED 合法不停车。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env PRUNE_ACCEPT_MODE="$MODE" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
