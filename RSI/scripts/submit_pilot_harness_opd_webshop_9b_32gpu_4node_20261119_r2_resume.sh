#!/usr/bin/env bash
# Submit the WebShop HarnessOPD PILOT CONTINUATION r2 (resume step_0030 -> 50).
# rrfeh died at 03:02 (node fault on slave31; 4 restarts exhausted). 30 steps
# of adapter/optimizer state survive in step_0030; this job continues 31..50.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
RUN_DIR="$RSI_ROOT/runs/train_harness_opd_webshop_9b_pilot50_32gpu/train"
# Continuation precondition: the run_dir must actually hold the step_0030 ckpt
# (adapter+optimizer+checkpoint) from rrfeh — refuse to submit otherwise.
test -f "$RUN_DIR/step_0030/checkpoint.json" || { echo "FATAL: $RUN_DIR/step_0030/checkpoint.json missing"; exit 1; }
test -f "$RUN_DIR/step_0030/optimizer.pt" || { echo "FATAL: optimizer.pt missing in step_0030"; exit 1; }
python3 - "$RUN_DIR/step_0030/checkpoint.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
gs = d["identity"]["global_step"]
assert gs == 30, f"checkpoint global_step={gs}, expected 30"
assert d["identity"]["bank_digest"].startswith("a691cf12"), f"bank_digest mismatch: {d['identity']['bank_digest'][:16]}"
print(f"precondition OK: step_0030 ckpt global_step={gs}, bank={d['identity']['bank_digest'][:16]} (champion bd397b10)")
PY
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_pilot_harness_opd_webshop_9b_32gpu_4node_20261115_r2_resume.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-pilot-harnessopd-webshop-9b-4n32g-20261119-r2-resume \
  --description "WebShop HarnessOPD PILOT CONTINUATION r2: resume from rrfeh step_0030 (30/50 steps done, node fault killed the rest). Runs absolute step 31..50 (20 steps), RSI_TRAIN_RESUME=1, same campaign/run_dir, max-restarts 8. LoRA r32, 4node32gpu, pri5." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":4,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
