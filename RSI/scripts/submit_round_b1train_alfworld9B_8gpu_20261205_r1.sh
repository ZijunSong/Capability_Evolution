#!/usr/bin/env bash
# Submit the ALFWorld 9B round-B1 three-arm training job (2026-12-05, plan v2
# §5.1/§5.2).  Topology mirrors the proven B1 probe submit verbatim (queue
# 2334, priority 5, retry 5, 8-GPU node) — EXCEPT the image: military rule ㉓
# (clone the dep chain WITH its image) — the PROVEN ALFWorld TRAINING combo is
# the t3am 9B 42-step formal's image songzijun-cto:3050749-songzijun-cto
# (the training dep chain _deps_alfworld_chain.sh is proven on that image
# family; the probe's preset vllm image is the EVAL combo and is deliberately
# not reused here).
#
# PRE-REGISTRATION GATE: formal mode REFUSES to submit unless the FORMAL
# round probe report carries decision.gate_pass=true (E−R >= +2.0pp AND both
# seeds direction-consistent, judged on runs/round_b1_probe_alfworld9b_20261205
# — the smoke report never satisfies this).  Smoke mode skips the check.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1train_alfworld9B_8gpu_20261205_r1.sh"
MODE="${ROUND_B1TRAIN_MODE:-smoke}"    # smoke | formal  (deliberate default smoke — 烟测铁律)
TAG="${ROUND_B1TRAIN_TAG:-}"           # e.g. r2 on resubmit after a failed attempt
case "$MODE" in
  formal) JOB_NAME="rsi-roundb1-train-alfworld9b-8gpu-20261205-r1${TAG}"; SMOKE=0;;
  smoke)  JOB_NAME="rsi-roundb1-train-smoke-alfworld9b-8gpu-20261205-r1${TAG}"; SMOKE=1;;
  *) echo "FATAL: ROUND_B1TRAIN_MODE must be smoke|formal"; exit 1;;
esac
test -f "${ENTRY}"

if [ "$SMOKE" = "0" ]; then
  REPORT="/mnt/songzijun/Capability_Evolution/RSI/runs/round_b1_probe_alfworld9b_20261205/probe/paired_probe_report.json"
  [ -f "$REPORT" ] || { echo "FATAL: formal B1 train requires the FORMAL probe report at $REPORT (pre-registration gate)"; exit 1; }
  python3 - "$REPORT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
dec = d.get("decision") or {}
ident = d.get("identity") or {}
assert ident.get("n_tasks") == 96 and sorted(map(int, ident.get("seeds") or [])) == [42, 123], \
    f"probe report is NOT the formal run (n_tasks={ident.get('n_tasks')} seeds={ident.get('seeds')}) — refusing to gate formal training on it"
assert dec.get("gate_pass") is True and dec.get("verdict", "").startswith("GREEN"), \
    f"formal probe verdict is NOT GREEN: {dec} — B1 training stays UNSCHEDULED (pre-registration, no gate moving)"
print("pre-registration gate PASS: formal probe GREEN (96t x seeds 42/123), verdict:", dec.get("verdict"))
PY
fi

DESC="场景标签: MemQA-General-V5。项目: RSI round B1 ALFWorld 9B。目的: B1三臂部分内化训练(plan v2 §5.1/§5.2)——把finish_clear_pending职责从runtime压进9B权重, A=纯outcome/B=min教师差/C=q教师差, 每臂21有效步, 冻结42批调度共享, lr 5e-6。formal仅在formal探针GREEN后提交。预估: smoke 2步×3臂 2h / formal 3臂×21步 8-14h。产出: runs/round_b1_alfworld9b_20261205_r1_arm{A,B,C}/train(train_result+round_manifest+metrics)。停止: pytest门或任一臂非零rc即FATAL; 三臂train-health全过收车。"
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
