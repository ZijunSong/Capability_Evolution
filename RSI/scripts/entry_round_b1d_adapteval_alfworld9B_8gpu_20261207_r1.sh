#!/usr/bin/env bash
# ALFWorld 9B round-B1-D ADAPTER acceptance eval (2026-12-07).  Fork of the
# PROVEN 9B three-arm adapteval entry (entry_round_b1adapteval_alfworld9B_
# 8gpu_20261206_r1.sh — same dep chain, model, stale-namespace archiving)
# with the B1-D facts:
#
#   * arm     D = runs/round_b1d_alfworld9b_20261207_r1/train/export
#             (legacy-HarnessOPD paired_differential 42-step epoch,
#             export policy …d7331b95, parent 63eea503 verified offline)
#   * cells   D_R (new_min: D + residual bank) / D_E (new_full: D + full bank)
#   * baselines (formal, §7.2 reuse, identity re-gated, ZERO re-burn):
#       (M_parent,E) old_full — 9B probe formal, arm E
#       (M_parent,R) old_min  — 9B probe formal, arm R
#       A_R          — §7.1 adapteval formal rows (outcome-only, worker 3d370922)
#   * driver  scripts/run_round_b1_adapteval_d.py (D fork of the proven
#             three-arm driver; pre-registered four-gate matrix frozen in the
#             B1-D doc BEFORE training launched)
#   * worker identity offline lock: D eval worker = …e42dfb5b
#             (sha256(base 63eea503…|adig 1dc08a8a…), factory formula,
#             recomputed offline 2026-12-07)
#
# Env (queue imageCommand):
#   ADAPTEVAL_MODE  smoke (default) | formal
#   ADAPTEVAL_TAG   r1/r2/... job tag
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
cd "$RSI_ROOT"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODE="${ADAPTEVAL_MODE:-smoke}"
TAG="${ADAPTEVAL_TAG:-r1}"
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
BASE_CFG=configs/rsi_alfworld_react_9b_v3.yaml
SPLIT_MANIFEST="$RSI_ROOT/data/splits/round_20261202_alfworld_split.json"
DRIVER_LOCAL=/tmp/rsi_round_b1d_adapteval_driver.py
DEPS_LOCAL=/tmp/rsi_b1_adapteval_deps_chain.sh
OUT_DIR="$RSI_ROOT/runs/round_b1d_adapteval_alfworld9b_${MODE}_${TAG}"
RUNS_ROOT="$RSI_ROOT/runs"
ARM_PREFIX=63eea503   # 9B round-start M_0 (pod face; probe formal verified)
BASELINE_ROWS="$RUNS_ROOT/round_b1_probe_alfworld9b_20261205/probe/episode_probe.jsonl"
AR_ROWS="$RUNS_ROOT/round_b1_adapteval_alfworld9b_formal_r1/episode_adapteval.jsonl"
D_EXPORT="$RUNS_ROOT/round_b1d_alfworld9b_20261207_r1/train/export"
WORKER_D=e42dfb5b     # offline-locked D eval-worker digest prefix
case "$MODE" in
  smoke)  CAMPAIGN="eval_round_b1d_adapteval_alfworld9b_smoke"; PANEL=probe_dev;   MAXT=16; SEEDS="42";;
  formal) CAMPAIGN="eval_round_b1d_adapteval_alfworld9b_formal"; PANEL=decision_dev; MAXT=0; SEEDS="42 123";;
  *) echo "FATAL: ADAPTEVAL_MODE must be smoke|formal"; exit 1;;
esac
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }

step "STAGE 0: pin driver+deps copies (mid-run FS edits immune) + sha256 provenance"
mkdir -p "$OUT_DIR"
cp "$RSI_ROOT/scripts/run_round_b1_adapteval_d.py" "$DRIVER_LOCAL"
cp "$RSI_ROOT/scripts/_deps_alfworld_chain.sh" "$DEPS_LOCAL"
sha256sum "$DRIVER_LOCAL" "$DEPS_LOCAL" | tee "$OUT_DIR.sha256"

step "STAGE 1/5: alfworld dep chain (proven E1 chain, local copy)"
bash "$DEPS_LOCAL" || { step "FATAL: alfworld dep chain failed"; exit 1; }
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true
step "STAGE 1/5 DONE"

step "STAGE 2/5: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"
step "STAGE 2/5 DONE"

step "STAGE 3/5: runtime cfg + adapter identity pre-checks (fail-loud BEFORE eval)"
RUNTIME_CFG="/tmp/rsi_round_b1d_adapteval_alfworld9b_${MODE}_${TAG}.yaml"
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
python3 - "$RUNTIME_CFG" "$CAMPAIGN" "$SPLIT_MANIFEST" "$MODEL_LOCAL" "$RUNS_ROOT" << PYEOF
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/$BASE_CFG"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"   # base weights; adapters arrive via env per cell
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RUNS_ROOT"
cfg["suite"]["split_manifest"] = "$SPLIT_MANIFEST"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("adapteval cfg ready:", "$CAMPAIGN")
PYEOF
python3 -m rsi.cli data prepare --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  prepare ok')"
python3 -m rsi.cli data validate --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - << 'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
print(f"prewarm done: {time.time()-t0:.0f}s", flush=True)
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json
export RSI_PANEL_WORKERS="${RSI_PANEL_WORKERS:-7}"
# Adapter identity pre-check (cheap structural pass): the D export must exist,
# carry a policy_artifact with parent=9B M_0 (63eea503) and the offline-recorded
# faces, plus a matching adapter.pt.  The DIGEST-face check (eval worker
# identity = factory formula sha256(base|adigest)) happens in the driver
# BEFORE any episode — smoke qz5tb lesson: a structural-only pre-check passed
# while the digest gate failed after a full cell ran.
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
python3 - << 'PYCK'
import json, os
d = "/mnt/songzijun/Capability_Evolution/RSI/runs/round_b1d_alfworld9b_20261207_r1/train/export"
assert os.path.isfile(f"{d}/adapter.pt"), f"arm D: adapter.pt missing: {d}"
art = json.load(open(f"{d}/policy_artifact.json"))["artifact"]
pid, parent = art["policy_id"], art["parent_policy_id"]
assert len(pid) == 64 and len(parent) == 64, "arm D: digest lengths"
assert parent.startswith("63eea503"), f"arm D: parent {parent[:8]} != 9B M_0"
assert pid.startswith("d7331b95"), f"arm D: export policy {pid[:8]} != offline lock d7331b95 (wrong export?)"
print(f"  arm D: policy …{pid[:8]} parent …{parent[:8]} ok")
print("adapter identity pre-check PASS (D)")
PYCK
# Fresh-namespace guard (§7.5 assert_fresh_eval_dir): a previous attempt's
# aggregates in this campaign's eval dir would make every write fail AFTER
# its cell ran.  Archive the whole namespace up front — nothing is deleted,
# provenance preserved under a timestamped name.
EVAL_NS="$RUNS_ROOT/${CAMPAIGN}"
if [ -d "$EVAL_NS" ] && [ -n "$(ls -A "$EVAL_NS" 2>/dev/null)" ]; then
  ARCH_TS=$(date +%Y%m%d_%H%M%S)
  mv "$EVAL_NS" "${EVAL_NS}_archived_${ARCH_TS}"
  step "archived stale eval namespace -> $(basename "${EVAL_NS}_archived_${ARCH_TS}")"
fi
# Baseline artifacts must be present before formal spends pod time.
if [ "$MODE" = "formal" ]; then
  test -f "$BASELINE_ROWS" || { step "FATAL: probe baseline rows missing: $BASELINE_ROWS"; exit 1; }
  test -f "$AR_ROWS" || { step "FATAL: §7.1 A_R rows missing: $AR_ROWS"; exit 1; }
fi
step "STAGE 3/5 DONE"

step "STAGE 4/5: adapter eval cells panel=$PANEL max=$MAXT seeds=[$SEEDS] mode=$MODE"
set +e
ARGS=(--config "$RUNTIME_CFG" --mode "$MODE" --panel "$PANEL" --out "$OUT_DIR"
      --m-parent-prefix "$ARM_PREFIX"
      --baseline-rows "$BASELINE_ROWS"
      --baseline-rows-ar "$AR_ROWS"
      --arm-dir "D=$D_EXPORT")
if [ "$MAXT" -gt 0 ]; then ARGS+=(--max-tasks "$MAXT"); fi
python3 "$DRIVER_LOCAL" "${ARGS[@]}" \
  2>&1 | tee "$OUT_DIR.driver_console.log" | tail -60
RC=${PIPESTATUS[0]}
set -e
step "driver exit rc=$RC"
[ "$RC" = "0" ] || { step "FATAL: adapteval driver failed rc=$RC"; exit 1; }
# Worker-identity tripwire: the driver recomputed the eval-worker face from
# the factory formula — it must equal the offline-computed prefix to the
# nibble, or the runtime cfg/model drifted from the validated identity chain.
grep -q "eval worker identities:.*D=…${WORKER_D}" "$OUT_DIR.driver_console.log" \
  || { step "FATAL: arm D eval-worker identity drifted from offline lock …$WORKER_D"; exit 1; }
step "worker identity tripwire PASS (D=…$WORKER_D)"
step "STAGE 4/5 DONE"

step "STAGE 5/5: report presence gate"
test -f "$OUT_DIR/adapteval_report.json" || { step "FATAL: report missing"; exit 1; }
test -f "$OUT_DIR/episode_adapteval.jsonl" || { step "FATAL: episode rows missing"; exit 1; }
python3 - "$OUT_DIR" "$MODE" << 'PY'
import json, sys
out, mode = sys.argv[1], sys.argv[2]
rep = json.load(open(f"{out}/adapteval_report.json"))
assert rep.get("ok") is True, rep.get("problems", "report not ok")
n_rows = sum(1 for _ in open(f"{out}/episode_adapteval.jsonl"))
print(f"report ok; episode rows={n_rows}")
# formal must have carried all three reused baselines; smoke must not.
fp = rep.get("fingerprints") or {}
if mode == "formal":
    assert fp.get("baseline_rows_E"), "formal report missing baseline_rows_E fingerprint"
    assert fp.get("baseline_rows_R"), "formal report missing baseline_rows_R fingerprint"
    assert fp.get("baseline_rows_AR"), "formal report missing baseline_rows_AR fingerprint"
else:
    assert not fp.get("baseline_rows_E"), "smoke must not load the decision_dev baselines"
for k, v in (rep.get("matrix") or {}).items():
    p = v.get("pooled", {})
    if "mean_delta_pp" in p:
        print(f"  {k}: pooled={p.get('mean_delta_pp')}pp CI[{p.get('bootstrap',{}).get('lo_pp')},{p.get('bootstrap',{}).get('hi_pp')}] b2g/g2b={p.get('n_bad_to_good')}/{p.get('n_good_to_bad')}")
    else:
        print(f"  {k}: skipped ({v.get('skipped','n/a')})")
PY
step "round-B1-D adapteval $MODE DONE ($CAMPAIGN)"
echo "round b1d adapteval END"
