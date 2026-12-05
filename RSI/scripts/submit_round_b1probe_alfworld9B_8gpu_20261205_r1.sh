#!/usr/bin/env bash
# Submit the ALFWorld 9B round-B1 probe job (2026-12-05, doc iteration 1
# pre-registration).  Mirrors the proven platform topology verbatim (queue
# 2334, priority 5, retry 2, 8-GPU node — same as the WebShop probe family
# and the t3am trained-eval chain).  --env surface kept at the proven minimum.
# 烟测铁律: submit ROUND_B1PROBE_SMOKE=1 FIRST (decision_dev cap 6, seed 42,
# 3 arms) before the formal submit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1probe_alfworld9B_8gpu_20261205_r1.sh"
MODE="${ROUND_B1PROBE_MODE:-formal}"   # formal | smoke
TAG="${ROUND_B1PROBE_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-roundb1-probe-alfworld9b-8gpu-20261205-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-roundb1-probe-smoke-alfworld9b-8gpu-20261205-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_B1PROBE_MODE must be formal|smoke"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI round B1 ALFWorld 9B。目的: B1回合探针(plan v2 §4.2/§9.4预登记)——9B M_0(纯基座)上第一代CompletionGate的finish_clear_pending职责的完整回合配对值: 三臂min/R(residual,职责已摘除)/E(full,champion delegate=§5.1的R+q), 冻结decision_dev 96题×seeds 42/123, 官方scorer。主读数E−R≥+2.0pp且双seed同向→排B1三臂内化训练; RED→按预登记不排训。bank=round_b1_{residual,full}(27B champion编译产物, owner拆分=已确认边界, digest入口断言)。smoke=decision_dev cap6×seed42×3臂验栈+遥测字段。预估: smoke 50min / formal 5h。产出: runs/round_b1_probe_alfworld9b_20261205/{eval/,probe/episode_probe.jsonl,probe/paired_probe_report.json}。停止: 任一preflight/臂非零rc或身份门失败即FATAL; 报告落盘并打印verdict后收车。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_B1PROBE_SMOKE="${SMOKE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
