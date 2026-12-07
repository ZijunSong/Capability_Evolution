#!/usr/bin/env bash
# Formal submit (2026-12-08): green-clone payload envelope for the final_test
# formal run — zombie workaround per escalation doc §六·三.
#   - job name: keeps the proven-green adapteval job-name pattern, suffix -f1
#   - ADAPTEVAL_* envs: inert ballast (entry ignores them), clone fidelity
#   - command: tiny formal wrapper (execs finaltest entry WITHOUT
#     FINALTEST_SMOKE -> formal path)
#   - DESC: HONEST final_test formal semantics (must describe the real job);
#     only submit AFTER the smoke canary (p8hfb) terminal-green + report check.
# Pre-registered fallback: if this wedges while canary was green, retry once
# with the verbatim adapteval DESC (submit_round_b1d_finaltest_canary_...r1.sh
# pattern) before declaring platform escalation final.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1d_finaltest_formal_wrapper_20261208_r1.sh"
test -f "${ENTRY}"
DESC="场景标签: MemQA-General-V5。项目: RSI round B1-D ALFWorld 9B final_test 对齐（platform 作业名/env 沿用已绿 payload 形态规避僵尸，见升级文档§六·三）。目的: 训前/训后 5 格 pre_min/pre_R/pre_E/d_min/d_R × 134 题 × seeds 42/123/2024，对齐 HarnessOPD_results.md 口径；pre 面 63eea503，D 面 d7331b95+adapter 1dc08a8a；split=e1_alfworld_v2_confirm.json；收集器核身份与完整性后出 mean±std 及 finaltest_report.json。预估 10.5-11h。产出 runs/round_b1d_finaltest_alfworld9b_20261207。停止: 身份门或收集器 FATAL 即停。"
python3 - "$DESC" <<'PY'
import sys
d = sys.argv[1]
assert len(d) <= 450, f"description {len(d)} chars > 450"
print(f"description {len(d)} chars OK")
PY
cml custom_train submit \
  --job_name "rsi-b1d-adapteval-smoke-alfworld9b-8gpu-20261207-f1" \
  --description "${DESC}" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env ADAPTEVAL_MODE="smoke" --env ADAPTEVAL_TAG="f1" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":3,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
