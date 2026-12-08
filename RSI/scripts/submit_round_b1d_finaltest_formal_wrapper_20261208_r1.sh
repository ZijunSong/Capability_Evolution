#!/usr/bin/env bash
# Formal submit (2026-12-08, v2 seed-shard): green-clone payload envelope for
# the final_test formal run, one job per seed (user design: 3 seeds in
# parallel, 3 x 8-GPU jobs, 7 panel workers each = full utilization).
#   FORMAL_SEED=42|123|2024  -> --env FT_SEED_ONLY=<seed> (entry runs that
#                              seed's 5 cells; artifacts are seed-suffixed so
#                              the three jobs share one namespace idempotently)
#   FORMAL_TAG               -> job-name suffix (default f1)
# Collector writes a per-seed report via FT_REPORT_PATH (no cross-job
# collision); the three per-seed reports merge into the canonical
# finaltest_report.json after all jobs land. Seed-42 pre cells (3 artifacts,
# 12-07, gate-clean: ok/n=134/faces/banks/zero errors) are idempotently
# reused per project reuse-row precedent.
set -euo pipefail
TAG="${FORMAL_TAG:-f1}"
SEED="${FORMAL_SEED:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1d_finaltest_formal_wrapper_20261208_r1.sh"
test -f "${ENTRY}"
DESC="场景标签: MemQA-General-V5。项目: RSI round B1-D ALFWorld 9B final_test 对齐（三车分片并行，产物按 seed 文件名共享幂等跳过；作业名沿用已绿形态）。目的: 本车 seed=${SEED:-all} 5 格 pre_min/pre_R/pre_E/d_min/d_R × 134 题，对齐 HarnessOPD_results.md 口径；pre 面 63eea503，D 面 d7331b95+adapter 1dc08a8a；split=e1_alfworld_v2_confirm.json；收集器核身份完整性后出本 seed 报告，三车合并为终表。预估 2-4h。产出 runs/round_b1d_finaltest_alfworld9b_20261207。停止: 身份门或收集器 FATAL 即停。"
python3 - "$DESC" <<'PY'
import sys
d = sys.argv[1]
assert len(d) <= 450, f"description {len(d)} chars > 450"
print(f"description {len(d)} chars OK")
PY
EXTRA_ENV=()
if [ -n "$SEED" ]; then EXTRA_ENV+=(--env FT_SEED_ONLY="${SEED}"); fi
cml custom_train submit \
  --job_name "rsi-b1d-adapteval-smoke-alfworld9b-8gpu-20261207-${TAG}" \
  --description "${DESC}" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ADAPTEVAL_MODE="smoke" --env ADAPTEVAL_TAG="${TAG}" \
  "${EXTRA_ENV[@]}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":3,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
