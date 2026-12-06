#!/usr/bin/env bash
# Submit WebShop 27B B1 adapter deployment acceptance (2026-12-06 r1).
# Smoke FIRST (ADAPTEVAL_MODE=smoke), formal after smoke green at priority 5.
# CLI shape = proven prose-eval/round-train submit (queue_id/resource_configs/
# image_command pattern), 军规㉓: clone dep chain连同 image_url.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODE="${ADAPTEVAL_MODE:-smoke}"
TAG="${ADAPTEVAL_TAG:-}"
case "$MODE" in
  smoke)  JOB_NAME="rsi-b1adapteval-smoke-webshop27b-8gpu-20261206-r1${TAG}";;
  formal) JOB_NAME="rsi-b1adapteval-webshop27b-8gpu-20261206-r1${TAG}";;
  *) echo "FATAL: ADAPTEVAL_MODE must be smoke|formal"; exit 1;;
esac
ENTRY="$RSI_ROOT/scripts/entry_round_b1_adapteval_webshop27B_8gpu_20261206_r1.sh"
DESC='场景标签: MemQA-General-V5。项目: RSI round B1 WebShop 27B 部分内化。目的: B1 训后部署验收(主线文档§7预登记): 双格同面板 decision_dev96(冻结manifest round_20261203_webshop_split)xseed{42,123}: T_R=训后adapter(2be0edc3)+residual bank(eba4106e) 剪除部署 vs M_E=父+校准overlay bank(8f5b7a4d) 运行时形态; 官方scorer, 任务+seed配对, bootstrap 10k, 规则=T_R-M_E>=-2.0pp→发布H_1=R_1, 否则保留运行时harness如实留档。expected policy/bank digest 硬门; smoke 8题先行。前置: B1 训练车 b4dpk succeed(21步 health OK)。产出: runs/round_b1_adapteval_webshop27b_<mode>_<tag>/。停止: 断言失败/非零rc即FATAL。'
LEN=$(python3 -c "print(len('''$DESC'''))")
echo "desc length: $LEN"
[ "$LEN" -le 500 ] || { echo "FATAL: desc >500 chars"; exit 1; }

# entry self-check before submit (军规: submit 前必自检)
python3 - "$ENTRY" <<'PY'
import pathlib, sys
txt = pathlib.Path(sys.argv[1]).read_text()
assert "BASELINE27B_DEPS_OK" in txt, "dep chain marker missing"
assert "decision_dev" in txt and "944c658d" in txt, "identity anchors missing"
print("entry self-check OK")
PY

ENV_FLAGS=(--env ADAPTEVAL_MODE="${MODE}")
[ -n "${TAG}" ] && ENV_FLAGS+=(--env ADAPTEVAL_TAG="${TAG}")  # empty env value rejected by platform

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
