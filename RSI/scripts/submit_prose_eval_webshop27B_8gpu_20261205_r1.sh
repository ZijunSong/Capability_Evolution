#!/usr/bin/env bash
# Submit the 27B prose-cap paired eval (line C iteration 4, doc
# docs/webshop27b_prose_defect_fix_20261205.md).  Four arms: minimal x
# {512,768} x seeds {17,42} on the official final_test 500 panel; configs
# differ in exactly one key (runtime.max_new_tokens).  ONE mode word (rule 8).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_prose_eval_webshop27B_8gpu_20261205_r1.sh"
MODE="${WEBSHOP_PROSE_EVAL_MODE:-formal}"   # smoke | formal
TAG="${WEBSHOP_PROSE_EVAL_TAG:-}"           # e.g. r2 on resubmit after failure
case "$MODE" in
  smoke)  JOB_NAME="rsi-prose-cap-eval-smoke-webshop27b-8gpu-20261205-r1${TAG}";;
  formal) JOB_NAME="rsi-prose-cap-eval-webshop27b-8gpu-20261205-r1${TAG}";;
  *) echo "FATAL: WEBSHOP_PROSE_EVAL_MODE must be smoke|formal"; exit 1;;
esac
test -f "${ENTRY}"
DESC="场景标签: MemQA-General-V5。项目: RSI 27B散文病修复线C(整局配对评测)。目的: 再生诊断+13.7pp规则已达成——实测max_new_tokens 512→768能否把废回合减半转化为官方成功率增益。四臂=minimal×{512,768}×种子{17,42}, 官方final_test 500题面板, 双配置唯一diff=max_new_tokens(入口断言), 配对语义=同seed逐task。产出: aggregate_prose_eval.json(四臂行+配对delta+废决策率副指标+预登记verdict: 双seed同向且均值≥+2.0pp→推进768)。结果分类=smoke/formal。预估: smoke 40min/formal ~21h。停止: 首臂sanity门fail即FATAL。"
python3 - "$DESC" <<'PY'
import sys
d = sys.argv[1]
assert len(d) <= 500, f"FATAL: description {len(d)} chars > 500 platform cap (trim before submit)"
print(f"desc len OK: {len(d)} chars")
PY
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "${DESC}" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env WEBSHOP_PROSE_EVAL_MODE="${MODE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
