#!/usr/bin/env bash
# Submit the ALFWorld 9B round-B1-D ADAPTER acceptance eval (2026-12-07).
# Topology mirrors the proven 12-06 9B adapteval submit verbatim (queue 2334,
# priority 5, retry 3, 8-GPU node, proven TRAINING image songzijun-cto
# — same pair the §7.1 formal ran).  烟测铁律: default mode is smoke
# (probe_dev 16 x seed 42 x 2 cells); formal only after the smoke is
# substantively green.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1d_adapteval_alfworld9B_8gpu_20261207_r1.sh"
MODE="${ADAPTEVAL_MODE:-smoke}"
TAG="${ADAPTEVAL_TAG:-r1}"
case "$MODE" in
  smoke)  JOB_NAME="rsi-b1d-adapteval-smoke-alfworld9b-8gpu-20261207-${TAG}";;
  formal) JOB_NAME="rsi-b1d-adapteval-alfworld9b-8gpu-20261207-${TAG}";;
  *) echo "FATAL: ADAPTEVAL_MODE must be smoke|formal"; exit 1;;
esac
test -f "${ENTRY}"
DESC="场景标签: MemQA-General-V5。项目: RSI round B1-D ALFWorld 9B 验收评测。目的: legacy-HarnessOPD臂(42步paired_differential训完, export d7331b95)四格验收, 格D_R(残余bank)/D_E(完整bank), 基线复用不重烧(探针E/R各192行+§7.1 A_R 192行, 身份重门), 配对10k bootstrap, 预登记四门: ①D_R−old_min≥0 ②D_R−old_full方向 ③D_E−D_R上界<2pp=内化 ④D_R−A_R对照。worker身份离线锁e42dfb5b。预估: smoke 16题×2格 1h / formal 96题×2seed×2格+复用基线 2-2.5h。产出: runs/round_b1d_adapteval_alfworld9b_*。停止: 身份门或driver非零rc即FATAL; 报告落盘收车。"
python3 - "$DESC" <<'PY'
import sys
d = sys.argv[1]
assert len(d) <= 450, f"description {len(d)} chars > 450 (platform limit 500, keep margin)"
print(f"description {len(d)} chars OK")
PY
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "${DESC}" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ADAPTEVAL_MODE="${MODE}" --env ADAPTEVAL_TAG="${TAG}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":3,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
