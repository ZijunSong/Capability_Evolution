#!/usr/bin/env bash
# Submit the WebShop HarnessOPD PILOT CONTINUATION r3 (resume step_0050 -> 200).
# 50-step pilot SUCCEEDed (vvwug @14:37, train_result.json ok=True); user
# directive: extend to 200 steps. This job resumes from step_0050 and runs
# absolute step 51..200 (150 steps).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
RUN_DIR="$RSI_ROOT/runs/train_harness_opd_webshop_9b_pilot50_32gpu/train"
# Continuation precondition: the run_dir must actually hold the step_0050 ckpt
# (adapter+optimizer+checkpoint) from vvwug — refuse to submit otherwise.
test -f "$RUN_DIR/step_0050/checkpoint.json" || { echo "FATAL: $RUN_DIR/step_0050/checkpoint.json missing"; exit 1; }
test -f "$RUN_DIR/step_0050/optimizer.pt" || { echo "FATAL: optimizer.pt missing in step_0050"; exit 1; }
python3 - "$RUN_DIR/step_0050/checkpoint.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
gs = d["identity"]["global_step"]
assert gs == 50, f"checkpoint global_step={gs}, expected 50"
assert d["identity"]["bank_digest"].startswith("a691cf12"), f"bank_digest mismatch: {d['identity']['bank_digest'][:16]}"
print(f"precondition OK: step_0050 ckpt global_step={gs}, bank={d['identity']['bank_digest'][:16]} (champion bd397b10)")
PY
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_pilot_harness_opd_webshop_9b_32gpu_4node_20261119_r3_to200.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-pilot-harnessopd-webshop-9b-4n32g-20261119-r3-to200 \
  --description "WebShop HarnessOPD CONTINUATION r3 to 200 steps: resume from vvwug step_0050 (50-step pilot SUCCEED, adapter e692f24c). Runs absolute step 51..200 (150 steps), RSI_TRAIN_RESUME=1, same campaign/run_dir, max-restarts 8. LoRA r32, 4node32gpu, pri5." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":4,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
