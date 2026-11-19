#!/usr/bin/env bash
# Submit the ALFWorld HarnessOPD PILOT CONTINUATION r3 (resume step_0015 -> 50).
# jsrku died at 04:41 (rank0's node slave99 hit local-disk-full at 00:18 →
# rank0 stalled → 240min NCCL watchdog → SIGTERM, no restart chance). 15
# steps survive in step_0015; this job continues 16..50 with the /tmp
# df-guard added to the entry.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
RUN_DIR="$RSI_ROOT/runs/train_harness_opd_alfworld_9b_pilot50_32gpu/train"
test -f "$RUN_DIR/step_0015/checkpoint.json" || { echo "FATAL: $RUN_DIR/step_0015/checkpoint.json missing"; exit 1; }
test -f "$RUN_DIR/step_0015/optimizer.pt" || { echo "FATAL: optimizer.pt missing in step_0015"; exit 1; }
python3 - "$RUN_DIR/step_0015/checkpoint.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
gs = d["identity"]["global_step"]
assert gs == 15, f"checkpoint global_step={gs}, expected 15"
assert d["identity"]["bank_digest"].startswith("c31e0e88"), f"bank_digest mismatch: {d['identity']['bank_digest'][:16]}"
print(f"precondition OK: step_0015 ckpt global_step={gs}, bank={d['identity']['bank_digest'][:16]} (champion c31e0e88)")
PY
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_pilot_harness_opd_alfworld_9b_32gpu_4node_20261120_r3_resume.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-pilot-harnessopd-alfworld-9b-4n32g-20261120-r3-resume \
  --description "ALFWorld HarnessOPD PILOT CONTINUATION r3: resume from jsrku step_0015 (15/50 steps done, node disk-full killed the rest). Runs absolute step 16..50 (35 steps), RSI_TRAIN_RESUME=1, /tmp df-guard, same campaign/run_dir, max-restarts 8. LoRA r32, 4node32gpu, pri5." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":4,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
