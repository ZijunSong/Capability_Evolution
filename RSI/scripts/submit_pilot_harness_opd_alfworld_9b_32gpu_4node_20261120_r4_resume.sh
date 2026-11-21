#!/usr/bin/env bash
# Submit the ALFWorld HarnessOPD PILOT CONTINUATION r4 (resume step_0020 -> 50).
# 2os96 died at 15:10 (rank6 stalled in step21 → 240min NCCL watchdog →
# SIGTERM; same stall pattern as jsrku's rank0 disk-full). 20 steps survive
# in step_0020. Fix chain now active: per-episode watchdog (90min hard-exit →
# elastic restart), /tmp df-guard, RSI_TRAIN_RESUME, max-restarts 8.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
RUN_DIR="$RSI_ROOT/runs/train_harness_opd_alfworld_9b_pilot50_32gpu/train"
test -f "$RUN_DIR/step_0035/checkpoint.json" || { echo "FATAL: $RUN_DIR/step_0035/checkpoint.json missing"; exit 1; }
test -f "$RUN_DIR/step_0035/optimizer.pt" || { echo "FATAL: optimizer.pt missing in step_0035"; exit 1; }
python3 - "$RUN_DIR/step_0035/checkpoint.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
gs = d["identity"]["global_step"]
assert gs == 35, f"checkpoint global_step={gs}, expected 35"
assert d["identity"]["bank_digest"].startswith("c31e0e88"), f"bank_digest mismatch: {d['identity']['bank_digest'][:16]}"
print(f"precondition OK: step_0035 ckpt global_step={gs}, bank={d['identity']['bank_digest'][:16]} (champion c31e0e88)")
PY
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_pilot_harness_opd_alfworld_9b_32gpu_4node_20261120_r4_resume.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-pilot-harnessopd-alfworld-9b-4n32g-20261120-r4-resume \
  --description "ALFWorld HarnessOPD PILOT CONTINUATION r4: resume from 2os96 step_0020 (20/50 done, rank6 stall killed the rest). NEW: per-episode watchdog 90min hard-exit -> elastic restart (vs 240min gang death). Runs absolute step 21..50 (30 steps), RSI_TRAIN_RESUME=1, /tmp df-guard, max-restarts 8. LoRA r32, 4node32gpu, pri5." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 8 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":4,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
