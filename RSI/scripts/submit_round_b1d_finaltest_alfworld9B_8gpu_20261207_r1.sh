#!/usr/bin/env bash
# Submit the ALFWorld 9B round-B1/D FINAL_TEST alignment eval (2026-12-07).
# Topology mirrors the proven 12-07 B1-D adapteval submit verbatim (queue 2334,
# priority 5, retry 3, 8-GPU node, proven TRAINING image songzijun-cto — the
# final_test chain t3am ran on the same image family).  烟测铁律: default mode
# is smoke (seed 42 x pre_min+d_min x 6 tasks); formal only after the smoke is
# substantively green.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1d_finaltest_alfworld9B_8gpu_20261207_r1.sh"
MODE="${FINALTEST_MODE:-smoke}"
TAG="${FINALTEST_TAG:-r1}"
# FINALTEST_PATHREF=1 -> pass the entry BY PATH (77B ASCII image_command)
# instead of inlining it. Zombie triage (4 strikes, 2026-12-08): stored
# imageCommand is byte-exact for both zombie and green jobs, so the wedge is
# in the submit/execute pipeline, not content corruption; pathref bisects
# the "long inline command" leg. Default stays inline (proven for adapteval).
PATHREF="${FINALTEST_PATHREF:-0}"
case "$MODE" in
  smoke)  JOB_NAME="rsi-b1d-finaltest-smoke-alfworld9b-8gpu-20261207-${TAG}";;
  formal) JOB_NAME="rsi-b1d-finaltest-alfworld9b-8gpu-20261207-${TAG}";;
  *) echo "FATAL: FINALTEST_MODE must be smoke|formal"; exit 1;;
esac
test -f "${ENTRY}"
DESC="场景标签: MemQA-General-V5。项目: RSI round B1-D ALFWorld 9B final_test对齐。目的: 训练前后都测final test以对齐HarnessOPD_results.md口径(134题×seeds 42/123/2024, e1 confirm manifest)。5格: pre_min/pre_R/pre_E(M_parent 63eea503, bank面60495c0c/a8107d83/无bank)+d_min/d_R(B1-D adapter d7331b95 worker e42dfb5b)。收集器硬门n==134+身份门, 逐格3seed均值±样本std+token。预估: smoke 6题×2格 ~40min / formal 5格×3seed ≈10.5-11h(过夜)。产出: runs/round_b1d_finaltest_alfworld9b_*。停止: 身份门或收集器非零rc即FATAL; 报告落盘收车。"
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
  --env FINALTEST_MODE="${MODE}" --env FINALTEST_TAG="${TAG}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":3,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(if [ "$PATHREF" = "1" ]; then echo "bash ${ENTRY}"; else cat "${ENTRY}"; fi)"
