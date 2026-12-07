#!/usr/bin/env bash
# Submit WebShop 27B round-B1 baseline-cell panel (2026-12-07 r1).
# Smoke FIRST (BASELINE_MODE=smoke), formal after smoke green at priority 5.
# CLI shape = proven adapteval/round-train submit (queue_id/resource_configs/
# image_command pattern), 军规㉓: clone dep chain连同 image_url.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODE="${BASELINE_MODE:-smoke}"
TAG="${BASELINE_TAG:-}"
case "$MODE" in
  smoke)  JOB_NAME="rsi-b1baselines-smoke-webshop27b-8gpu-20261207-r1${TAG}";;
  formal) JOB_NAME="rsi-b1baselines-webshop27b-8gpu-20261207-r1${TAG}";;
  *) echo "FATAL: BASELINE_MODE must be smoke|formal"; exit 1;;
esac
ENTRY="$RSI_ROOT/scripts/entry_round_b1_baselines_webshop27B_8gpu_20261207_r1.sh"
DESC='场景标签: MemQA-General-V5。项目: RSI round B1 WebShop 27B 基线补测。目的: 教师和学生训前格补齐(用户指令)+seed2024增补, 同面板 decision_dev96(冻结manifest)xseed{42,123,2024}: M_0=父944c658d+residual(eba4106e)学生训前; E_full=父+合并bank(5bccafbd)教师训前=完整运行时harness E=R+q首次实测; T_R=B1训后adapter(2be0edc3)+residual与M_E=父+27bcal(8f5b7a4d) seeds42/123从o5e2c formal artifact跨campaign adopt(身份重门); 无pass/fail规则, 6组配对差+3run均值±std。expected digest硬门; smoke 8题4格先行。产出: runs/round_b1_baselines_webshop27b_<mode>_<tag>/。停止: 断言失败/非零rc即FATAL。'
LEN=$(python3 -c "print(len('''$DESC'''))")
echo "desc length: $LEN"
[ "$LEN" -le 500 ] || { echo "FATAL: desc >500 chars"; exit 1; }

# entry self-check before submit (军规: submit 前必自检)
python3 - "$ENTRY" <<'PY'
import pathlib, sys
txt = pathlib.Path(sys.argv[1]).read_text()
assert "BASELINE27B_DEPS_OK" in txt, "dep chain marker missing"
assert "decision_dev" in txt and "944c658d" in txt, "identity anchors missing"
assert "5bccafbdac37c42d" in pathlib.Path(sys.argv[1].replace(
    "entry_round_b1_baselines", "run_round_b1_baselines")).read_text(), \
    "merged-bank identity anchor missing in driver"
assert "round_b1_residual_plus_27bcal_20261207" in txt, "merged bank ref missing"
print("entry self-check OK")
PY

ENV_FLAGS=(--env BASELINE_MODE="${MODE}")
[ -n "${TAG}" ] && ENV_FLAGS+=(--env BASELINE_TAG="${TAG}")  # empty env value rejected by platform

cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "${DESC}" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  "${ENV_FLAGS[@]}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
