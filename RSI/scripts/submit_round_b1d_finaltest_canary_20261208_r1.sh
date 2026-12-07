#!/usr/bin/env bash
# Canary submit (2026-12-08): EXACT clone of the proven-green adapteval-smoke
# payload (vhj2k shape: job-name pattern, ADAPTEVAL_* envs, adapteval DESC,
# small inline command) with only the command swapped for the tiny canary
# wrapper that execs the finaltest entry (FINALTEST_SMOKE=1).
# Zombie triage: 5 strikes, every payload dimension eliminated except the
# finaltest submit's specific string combination. This canary is the last
# self-service bisect; a wedge here completes the platform escalation.
set -euo pipefail
TAG="${CANARY_TAG:-c1}"   # bump per resubmit (c1 killed: entry path-wiring bug, not payload)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1d_finaltest_canary_20261208_r1.sh"
test -f "${ENTRY}"
DESC="场景标签: MemQA-General-V5。项目: RSI round B1-D ALFWorld 9B 验收评测。目的: legacy-HarnessOPD臂(42步paired_differential训完, export d7331b95)四格验收, 格D_R(残余bank)/D_E(完整bank), 基线复用不重烧(探针E/R各192行+§7.1 A_R 192行, 身份重门), 配对10k bootstrap, 预登记四门: ①D_R−old_min≥0 ②D_R−old_full方向 ③D_E−D_R上界<2pp=内化 ④D_R−A_R对照。worker身份离线锁e42dfb5b。预估: smoke 16题×2格 1h / formal 96题×2seed×2格+复用基线 2-2.5h。产出: runs/round_b1d_adapteval_alfworld9b_*。停止: 身份门或driver非零rc即FATAL; 报告落盘收车。"
python3 - "$DESC" <<'PY'
import sys
d = sys.argv[1]
assert len(d) <= 450, f"description {len(d)} chars > 450"
print(f"description {len(d)} chars OK")
PY
cml custom_train submit \
  --job_name "rsi-b1d-adapteval-smoke-alfworld9b-8gpu-20261207-${TAG}" \
  --description "${DESC}" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ADAPTEVAL_MODE="smoke" --env ADAPTEVAL_TAG="${TAG}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":3,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
