#!/usr/bin/env bash
# Submit the 27B round-B2 adapteval acceptance (2026-12-07 r1).
# Pre-registered: B2 formal (ehjxl) green -> acceptance rerun of the §7
# deployment question with the B2 export (d257b2fd..., worker d45e1e26...):
#   T_R(B2 pruned deploy) vs M_E(runtime harness), pooled paired delta
#   >= -2.0pp -> PASS; plus read-only B2-vs-B1 head-to-head.
#
# 烟测铁律: submit BASELINE_MODE=smoke FIRST and let the entry go green
# end-to-end (8-task mini-panels, smoke-only campaign) before the formal
# submit.  ONE mode word; the entry parses smoke|formal itself.
#
# Topology = the proven 8-GPU eval shape (o5e2c/bulru): 1 node x 8 GPUs,
# RSI_PANEL_WORKERS=8.  queue 2334 / priority 5; retry 5 (own-campaign
# artifact adopt + M_E cross-adopt make retries resume, not re-pay).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b2_adapteval_webshop27B_8gpu_20261207_r1.sh"
SMOKE="${BASELINE_SMOKE:-1}"
TAG="${BASELINE_TAG:-}"
case "$SMOKE" in
  1) JOB_NAME="rsi-b2adapteval-smoke-webshop27b-8gpu-20261207-r1${TAG}";;
  0) JOB_NAME="rsi-b2adapteval-webshop27b-8gpu-20261207-r1${TAG}";;
  *) echo "FATAL: BASELINE_SMOKE must be 0|1"; exit 1;;
esac
test -f "${ENTRY}"
# self-check: the pinned driver really is the B2 variant with the right pins
python3 -c "
import sys, pathlib
p = pathlib.Path('$SCRIPT_DIR/run_round_b2_adapteval_webshop27b_20261207.py')
t = p.read_text()
assert 'd45e1e26ac52faf6' in t, 'B2 eval-worker digest pin missing'
assert 'd257b2fd384db80e' in t, 'B2 export policy pin missing'
assert 'round_b2_webshop27b_20261207_r1' in t, 'B2 export path missing'
assert 'b2_vs_b1_head_to_head' in t, 'head-to-head readout missing'
print('driver self-check ok: B2 adapteval variant, digests pinned')
"
DESC="场景标签: MemQA-General-V5。项目: RSI roundB2 §7部署验收重跑。目的: B2 formal(ehjxl 21步)绿后按预登记重跑验收: T_R=B2 export d257b2fd(剪除部署, worker d45e1e26)+residual bank eba4106e vs M_E=base 944c658d+overlay 8f5b7a4d(运行时harness, cross-adopt o5e2c s42/123)。decision_dev 96面板, seeds 42/123, 规则=pooled配对T_R-M_E>=-2.0pp→PASS放行剪除部署; 另附B2vsB1头对头只读比较。烟测先行(8题, 隔离campaign)。产出: runs/round_b2_adapteval_webshop27b_<mode>_<tag>/。停止: 身份digest拒绝/组件错误/驱动非零rc即FATAL。"
# 平台军规: 描述信息不能超过 500 字符 — 发车前自检
python3 -c "d=open('/dev/stdin').read(); assert len(d) <= 500, f'desc {len(d)} > 500 chars'" <<< "$DESC" \
  || { echo "FATAL: description exceeds 500 chars ($(echo -n "$DESC" | wc -m))"; exit 1; }
echo "desc length: $(echo -n "$DESC" | wc -m) chars (<=500 OK)"
MODE_ENV=$( [ "$SMOKE" = "1" ] && echo smoke || echo formal )
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "${DESC}" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":1,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  --env BASELINE_MODE="${MODE_ENV}" \
  --env BASELINE_TAG="${TAG}" \
  --env ATTEMPT_TAG="$(date +%Y%m%d_%H%M%S)" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
