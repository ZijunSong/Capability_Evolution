#!/usr/bin/env bash
# Submit the 27B prose-defect REGENERATION diagnostic job (line C, 2026-12-05,
# doc docs/webshop27b_prose_defect_fix_20261205.md).  8 cards each regenerate
# their slice of stratified cap-hit census states at caps {512,768,1024}
# (smoke {512,768}, 12 states) — measures whether a max_new_tokens raise
# recovers parseable actions and how much budget JSON needs.  Diagnostic
# class: no episode replay, no env interaction.  ONE mode word (rule 8).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_regen_webshop27B_8gpu_20261205_r1.sh"
MODE="${WEBSHOP_REGEN_MODE:-formal}"   # smoke | formal
TAG="${WEBSHOP_REGEN_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  smoke)  JOB_NAME="rsi-prose-regen-smoke-webshop27b-8gpu-20261205-r1${TAG}";;
  formal) JOB_NAME="rsi-prose-regen-webshop27b-8gpu-20261205-r1${TAG}";;
  *) echo "FATAL: WEBSHOP_REGEN_MODE must be smoke|formal"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签: MemQA-General-V5。项目: RSI 27B散文病修复线C(诊断步)。目的: census诊断=83.8%废决策打满512上限(92.8%纯散文)——实测提高max_new_tokens是否恢复可解析动作及JSON所需预算。分层确定性采样(纯散文250/起括号50/早停负对照50), 从census池记录ids直接再生, 8卡并行×3臂上限{512,768,1024}, 判据=rsi parse_action。产出: aggregate_prose_regen.json(逐层恢复率+配对向量)。结果分类=diagnostic。预估: smoke 30min/formal 2h。停止: 任一分片非零rc即FATAL。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env WEBSHOP_REGEN_MODE="${MODE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":2,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
