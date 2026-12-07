#!/usr/bin/env bash
# Submit the 27B round-B1 FINAL-TEST baseline cells (2026-12-07 evening).
# User ask: "训练前的student和teacher在final test上的测评结果有吗？没有就补一下"
# — two cells (M_0 student-before, E_full teacher-before) on the frozen
# final_test 500-task panel, seeds 42/123/2024 (plan v2 line 38).
#
# 烟测铁律: submit BASELINE_MODE=smoke FIRST and let the entry go green
# end-to-end (8-task mini-panels, smoke-only campaign) before the formal
# submit.  ONE mode word; the entry parses smoke|formal itself.
#
# Topology = the proven 8-GPU eval shape (bulru baselines formal): 1 node x
# 8 GPUs, RSI_PANEL_WORKERS=8.  queue 2334 / priority 5; retry 5 (own-
# campaign artifact adopt makes retries resume instead of re-paying panels).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1_baselines_finaltest_webshop27B_8gpu_20261207_r1.sh"
SMOKE="${BASELINE_SMOKE:-1}"
TAG="${BASELINE_TAG:-}"
# Parallel-split support: FBASE_CELLS (subset of E_full,M_0) names the job
# distinctly and passes through to the entry (which isolates the campaign).
CELLS="${FBASE_CELLS:-all}"
CELL_TAG=""
if [ "$CELLS" != "all" ] && [ -n "$CELLS" ]; then
  CELL_TAG="-$(echo "$CELLS" | tr 'A-Z' 'a-z' | tr ',' '-' | tr '_' '-' | tr -cd 'a-z0-9-')"
fi
case "$SMOKE" in
  1) JOB_NAME="rsi-b1ftbase${CELL_TAG}-smoke-webshop27b-8gpu-20261207-r1${TAG}";;
  0) JOB_NAME="rsi-b1ftbase${CELL_TAG}-webshop27b-8gpu-20261207-r1${TAG}";;
  *) echo "FATAL: BASELINE_SMOKE must be 0|1"; exit 1;;
esac
test -f "${ENTRY}"
# self-check: the pinned driver really is the final_test variant
python3 -c "
import sys, pathlib
p = pathlib.Path('$SCRIPT_DIR/run_round_b1_baselines_webshop27b_finaltest_20261207.py')
t = p.read_text()
assert 'SPLIT = \"final_test\"' in t, 'driver is not the final_test variant'
assert '5bccafbdac37c42d' in t, 'merged bank digest pin missing'
assert 'eba4106e32d8631c' in t, 'residual bank digest pin missing'
print('driver self-check ok: final_test variant, banks pinned')
"
DESC="场景标签: MemQA-General-V5。项目: RSI roundB1 基线身份 final_test 补测。目的: 用户拍板(12-07)补训练前学生/教师在final test 500题上的测评: M_0=base 944c658d+residual bank eba4106e(学生训前), E_full=base+合并bank 5bccafbd(教师训前, 完整运行时harness E=R+q)。同一冻结final_test面板, 官方打分, seeds 42/123/2024(plan v2 line38), 每格3次均值±std+配对bootstrap。无adapter格。烟测先行(8题mini面板, 隔离campaign)。产出: runs/round_b1_baselines_finaltest_webshop27b_<mode>_<tag>/。停止: 身份digest拒绝/组件错误/驱动非零rc即FATAL。"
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
  --env FBASE_CELLS="${CELLS}" \
  --env ATTEMPT_TAG="$(date +%Y%m%d_%H%M%S)" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
