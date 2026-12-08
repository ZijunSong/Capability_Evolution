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
# Parallel-seed support: FBASE_SEEDS (comma subset of 42,123,2024) — one
# 8-GPU car per seed; passes through to the entry (campaign suffix s<seeds>).
SEEDS_F="${FBASE_SEEDS:-all}"
SEED_TAG=""
if [ "$SEEDS_F" != "all" ] && [ -n "$SEEDS_F" ]; then
  SEED_TAG="-s$(echo "$SEEDS_F" | tr ',' '-' | tr -cd 'a-z0-9-')"
fi
RUN_TAG="${BASELINE_TAG:-r1}"
case "$SMOKE" in
  1) JOB_NAME="rsi-b1ftbase${CELL_TAG}${SEED_TAG}-smoke-webshop27b-8gpu-20261208-${RUN_TAG}";;
  0) JOB_NAME="rsi-b1ftbase${CELL_TAG}${SEED_TAG}-webshop27b-8gpu-20261208-${RUN_TAG}";;
  *) echo "FATAL: BASELINE_SMOKE must be 0|1"; exit 1;;
esac
test -f "${ENTRY}"
# self-check: the pinned driver really is the final_test variant with both
# split filters
python3 -c "
import sys, pathlib
p = pathlib.Path('$SCRIPT_DIR/run_round_b1_baselines_webshop27b_finaltest_20261207.py')
t = p.read_text()
assert 'SPLIT = \"final_test\"' in t, 'driver is not the final_test variant'
assert '5bccafbdac37c42d' in t, 'merged bank digest pin missing'
assert 'eba4106e32d8631c' in t, 'residual bank digest pin missing'
assert 'FBASE_SEEDS' in t, 'seed-split filter missing'
assert 'FBASE_CELLS' in t, 'cell-split filter missing'
print('driver self-check ok: final_test variant, banks pinned, both split filters present')
"
DESC="场景标签: MemQA-General-V5。项目: RSI roundB1 final_test补测重提(student M_0 seed拆分, 三车并行各8卡)。目的: 12-08用户停车(业务部署优先)后指示3seed并行补训前学生final_test: M_0=base 944c658d+residual bank eba4106e, 无adapter, 冻结final_test 500题官方打分, 本车FBASE_CELLS=M_0+FBASE_SEEDS单seed(42|123|2024), RSI_PANEL_WORKERS=8满卡, 三车合计24卡。落齐后跨campaign合并配对E_full-M_0。旧脏s42不adopt(新campaign全fresh)。栈=fshjf烟测+r1正式面板实证。产出: runs/round_b1_baselines_finaltest_webshop27b_formal_r2_m-0-s<seed>/。停止: 身份digest拒绝/组件错误非零/驱动rc非0即FATAL。"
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
  --env FBASE_CELLS="${CELLS}" \
  --env FBASE_SEEDS="${SEEDS_F}" \
  --env ATTEMPT_TAG="$(date +%Y%m%d_%H%M%S)" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
