#!/usr/bin/env bash
# Submit the ALFWorld HarnessOPD PILOT CONTINUATION r2 (resume step_0005 -> 50).
# knt5n died at 14:01 (a pod at 10.44.138.189 went dead mid-rollout; 5 restarts
# each hit Connection refused on the same dead pod — pod reuse across
# restarts). 5 steps survive in step_0005; this job continues 6..50.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
RUN_DIR="$RSI_ROOT/runs/train_harness_opd_alfworld_9b_pilot50_32gpu/train"
test -f "$RUN_DIR/step_0005/checkpoint.json" || { echo "FATAL: $RUN_DIR/step_0005/checkpoint.json missing"; exit 1; }
test -f "$RUN_DIR/step_0005/optimizer.pt" || { echo "FATAL: optimizer.pt missing in step_0005"; exit 1; }
python3 - "$RUN_DIR/step_0005/checkpoint.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
gs = d["identity"]["global_step"]
assert gs == 5, f"checkpoint global_step={gs}, expected 5"
assert d["identity"]["bank_digest"].startswith("c31e0e88"), f"bank_digest mismatch: {d['identity']['bank_digest'][:16]}"
print(f"precondition OK: step_0005 ckpt global_step={gs}, bank={d['identity']['bank_digest'][:16]} (champion c31e0e88)")
PY
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_pilot_harness_opd_alfworld_9b_32gpu_4node_20261119_r2_resume.sh"
test -f "${ENTRY}"
cml custom_train submit \
  --job_name rsi-pilot-harnessopd-alfworld-9b-4n32g-20261119-r2-resume \
  --description "ALFWorld HarnessOPD PILOT CONTINUATION r2: resume from knt5n step_0005 (5/50 steps done, pod fault killed the rest). Runs absolute step 6..50 (45 steps), RSI_TRAIN_RESUME=1, same campaign/run_dir, max-restarts 8. LoRA r32, 4node32gpu, pri5." \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":4,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --retry_config '{"enableRetry":false,"maxRetryTimes":1,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
