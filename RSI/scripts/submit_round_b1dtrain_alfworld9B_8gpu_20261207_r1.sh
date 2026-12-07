#!/usr/bin/env bash
# Submit the ALFWorld 9B round-B1-D (legacy-HarnessOPD signal arm) training
# job (2026-12-07).  Topology mirrors the proven fmdlx B1 submit verbatim
# (queue 2334, priority 5, retry 5, 8-GPU node, proven TRAINING image
# songzijun-cto:3050749-songzijun-cto — military rule ㉓: dep chain WITH its
# image).
#
# PRE-REGISTRATION GATE: formal mode REFUSES to submit unless the FORMAL
# round probe report carries decision.gate_pass=true (E−R >= +2.0pp + both
# seeds, judged on runs/round_b1_probe_alfworld9b_20261205 — the probe IS
# GREEN; the gate pins formal runs to the pre-registered probe verdict).
# Smoke mode skips the check.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1dtrain_alfworld9B_8gpu_20261207_r1.sh"
MODE="${ROUND_B1DTRAIN_MODE:-smoke}"    # smoke | formal  (deliberate default smoke — 烟测铁律)
TAG="${ROUND_B1DTRAIN_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-roundb1d-train-alfworld9b-8gpu-20261207-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-roundb1d-train-smoke-alfworld9b-8gpu-20261207-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_B1DTRAIN_MODE must be smoke|formal"; exit 1;;
esac
test -f "${ENTRY}"

if [ "$SMOKE" = "0" ]; then
  REPORT="/mnt/songzijun/Capability_Evolution/RSI/runs/round_b1_probe_alfworld9b_20261205/probe/paired_probe_report.json"
  [ -f "$REPORT" ] || { echo "FATAL: formal B1-D train requires the FORMAL probe report at $REPORT (pre-registration gate)"; exit 1; }
  python3 - "$REPORT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
dec = d.get("decision") or {}
ident = d.get("identity") or {}
assert ident.get("n_tasks") == 96 and sorted(map(int, ident.get("seeds") or [])) == [42, 123], \
    f"probe report is NOT the formal run (n_tasks={ident.get('n_tasks')} seeds={ident.get('seeds')}) — refusing to gate formal training on it"
assert dec.get("gate_pass") is True and dec.get("verdict", "").startswith("GREEN"), \
    f"formal probe verdict is NOT GREEN: {dec} — B1-D training stays UNSCHEDULED (pre-registration, no gate moving)"
print("pre-registration gate PASS: formal probe GREEN (96t x seeds 42/123), verdict:", dec.get("verdict"))
PY
fi

DESC="场景标签: MemQA-General-V5。项目: RSI round B1-D ALFWorld 9B。目的: legacy-HarnessOPD信号臂(paired_differential, d_bank=guided−plain纯bank效应差, 隔离policy漂移)训一个epoch=42步(batches 0-41, 0-20与fmdlx三臂冻结调度逐位共享), 学生=9B基座残余bank, 教师=冻结轮首基座(overlay q视角), aux 0.01, lr 5e-6。训练前教师/学生=探针formal复用(old_full 40.625/old_min 25.521)。预估: smoke 2步 2h / formal 42步 5-8h。产出: runs/round_b1d_alfworld9b_20261207_r1/train(train_result+round_manifest+metrics+dump)。停止: pytest门或非零rc即FATAL; train-health全过收车。"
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
  --env ROUND_TRAIN_SMOKE="${SMOKE}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
