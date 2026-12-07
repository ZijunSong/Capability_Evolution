#!/usr/bin/env bash
# Submit the ALFWorld 9B round-B1 probe SEED-7 SUPPLEMENT job (2026-12-07,
# user request: 补测第三组 → n=3 mean±std for the pre-training teacher/student
# cells).  Topology mirrors the proven 12-05 probe submit verbatim (queue
# 2334, priority 5, retry 5, 8-GPU node, vllm preset image).  烟测铁律:
# submit ROUND_B1PROBES7_MODE=smoke FIRST (decision_dev cap 6, seed 7, 3
# arms) before the formal submit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1probe_s7_alfworld9B_8gpu_20261207_r1.sh"
MODE="${ROUND_B1PROBES7_MODE:-smoke}"   # smoke | formal
TAG="${ROUND_B1PROBES7_TAG:-}"          # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-roundb1-probe-s7-alfworld9b-8gpu-20261207-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-roundb1-probe-s7-smoke-alfworld9b-8gpu-20261207-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_B1PROBES7_MODE must be smoke|formal"; exit 1;;
esac
test -f "${ENTRY}"

DESC="场景标签: MemQA-General-V5。项目: RSI round B1 ALFWorld 9B 探针补测。目的: 第三组seed=7补测训练前教师(old_full=M_parent+完整bank a8107d83)与学生(old_min=M_parent+残余bank 60495c0c), 冻结decision_dev 96题×seed7, 三臂min/R/E同12-05 formal协议(同面板62f9b00c/同split/官方scorer/无adapter), 产出n=3均值±样本标准差(n3_summary.json); 不改2-seed四判读门。预估: smoke 6题50min / formal 3臂×96局1.5h。产出: runs/round_b1_probe_alfworld9b_s7_20261207。停止: preflight或任一臂非零rc即FATAL; 报告+n3落盘后收车。"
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
  --image_url micr.cloud.mioffice.cn/cloudml-preset/vllm:0.29.0-cu13.0.2-py3.12-ubuntu24.04-0.1 \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ROUND_B1PROBES7_SMOKE="${SMOKE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
