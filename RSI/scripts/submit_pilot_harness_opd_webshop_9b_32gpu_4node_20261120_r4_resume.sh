#!/usr/bin/env bash
# Submit the WebShop HarnessOPD PILOT CONTINUATION r4 (resume step_0110 -> 200).
# mbruy died at 18:51 (rank7 stall in step-111 rollout → 240min NCCL watchdog →
# SIGTERM; same stall pattern as jsrku/2os96). 110 steps survive in step_0110.
# Fix chain active: per-episode watchdog (90min hard-exit → elastic restart),
# RSI_TRAIN_RESUME=1, max-restarts 8, pri8 per user instruction.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
RUN_DIR="$RSI_ROOT/runs/train_harness_opd_webshop_9b_pilot50_32gpu/train"
# Continuation precondition: the run_dir must actually hold the step_0110 ckpt
# (adapter+optimizer+checkpoint) from mbruy — refuse to submit otherwise.
test -f "$RUN_DIR/step_0110/checkpoint.json" || { echo "FATAL: $RUN_DIR/step_0110/checkpoint.json missing"; exit 1; }
test -f "$RUN_DIR/step_0110/optimizer.pt" || { echo "FATAL: optimizer.pt missing in step_0110"; exit 1; }
python3 - "$RUN_DIR/step_0110/checkpoint.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
gs = d["identity"]["global_step"]
assert gs == 110, f"checkpoint global_step={gs}, expected 110"
assert d["identity"]["bank_digest"].startswith("a691cf12"), f"bank_digest mismatch: {d['identity']['bank_digest'][:16]}"
print(f"precondition OK: step_0110 ckpt global_step={gs}, bank={d['identity']['bank_digest'][:16]} (champion bd397b10)")
PY
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_pilot_harness_opd_webshop_9b_32gpu_4node_20261120_r4_resume.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-pilot-harnessopd-webshop-9b-4n32g-20261120-r4-resume \
  --description "WebShop HarnessOPD CONTINUATION r4 to 200 steps: resume from mbruy step_0110 (110/200 done, rank7 stall killed the rest). NEW: per-episode watchdog 90min hard-exit -> elastic restart. Runs absolute step 111..200 (90 steps), RSI_TRAIN_RESUME=1, max-restarts 8. LoRA r32, 4node32gpu, pri8." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 8 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":4,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
