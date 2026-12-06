#!/bin/bash
# ROUND B1 TRAIN-ONLY entry — B1 partial internalization, 9B x ALFWorld, THREE
# arms A/B/C x 21 optimizer steps each, single node x 8 GPUs (2026-12-05,
# plan v2 §4.2/§5.1/§5.2; experiment doc
# docs/alfworld_roundB1_9B_probe_partial_internalization_20261205.md).
#
# Gate: formal submission is REFUSED by the submit script unless the round
# probe report (runs/round_b1_probe_alfworld9b_20261205/probe/
# paired_probe_report.json) carries decision.gate_pass=true — the
# pre-registered E-R >= +2.0pp + both-seeds rule judged on the FORMAL probe.
# Smoke mode skips that check by design.
#
# Arms (plan v2 §5.2, service _resolve_round_plan):
#   A — outcome-only:      train_arm=A, aux_weight=0.0
#   B — min-teacher gap:   train_arm=B, aux_weight=0.01 (consumes PLAIN view)
#   C — q-teacher gap:     train_arm=C, aux_weight=0.01 (consumes GUIDED view)
# All three share: harness_plan ON (student_bank=round_b1_residual
# 60495c0c..., teacher_overlay_bank=round_b1_overlay a99e6e7b...),
# auxiliary_mode=sampled_teacher_gap, teacher_sync=frozen_round_start, NO
# init_adapter (frozen base teacher, snapshot digest == "empty"), batch_start
# 0, ONE frozen schedule shared across arms (same episode sequence per step —
# cross-arm comparability), lr 5e-6 + eprps 2 (8 ranks x 2 = 16 eps/step).
#
# Derivation: dep chain + pytest gate + model pre-copy + backend probe +
# train-health mechanicals from entry_round_train_27B_16gpu_20261202_r1.sh
# (ALFWorld round line) and entry_round_train_webshop9B_8gpu_20261203_r1.sh
# (single-node B1 shape); the three-arm loop + ROUND_TRAIN_ARM/aux_weight
# per-arm substitution is NEW (no prior entry consumes train_arm — service
# validation is the single source of truth).
#
# DEP CHAIN (military rule ㉓: clone the chain WITH its image): the PROVEN
# ALFWorld TRAINING chain scripts/_deps_alfworld_chain.sh (E1/t3am lineage,
# staged /tmp copy with sentinel check) on the PROVEN TRAINING image
# songzijun-cto:3050749 (the t3am 9B 42-step formal combo).  The chain keeps
# tilelang DEAD (fla falls through to the TRITON backend) — the eval-side
# tilelang==0.1.15 pin of the probe entry is deliberately NOT used here:
# training runs the fla BACKWARD path where every tilelang version dies in
# cuModuleLoadData (20261128 e2line).  The backend probe below tripwires
# exactly that state.
#
# 烟测铁律 (webshop B1 precedent): the ALFWorld 9B three-arm wiring (arm
# substitution, prepare-launch per arm, funnel asserts) has NEVER executed —
# ROUND_TRAIN_SMOKE=1 runs 2 optimizer steps per arm under a SMOKE-ONLY cid
# so smoke artifacts can never mix into the formal run dirs.
TRAIN_SMOKE="${ROUND_TRAIN_SMOKE:-0}"
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
SRC_CFG="$RSI_ROOT/configs/round_20261202/alfworld_9b_roundB1.yaml"
RESIDUAL_BANK="$RSI_ROOT/banks/round_20261202/round_b1_residual"
OVERLAY_BANK="$RSI_ROOT/banks/round_20261202/round_b1_overlay"
if [ "$TRAIN_SMOKE" = "1" ]; then
  CID_BASE="round_b1_alfworld9b_smoke_20261205"
  BATCHES=2
else
  CID_BASE="round_b1_alfworld9b_20261205_r1"
  BATCHES=21
fi
RUNS_BASE="$RSI_ROOT/runs/$CID_BASE"
SCHED="$RUNS_BASE/schedule/episode_schedule.jsonl"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
export RSI_TRAIN_RESUME=1   # cross-attempt continuation (7zk8m postmortem)
# qk2il OOM playbook (e35be24): the fla gated_delta_rule backward autotune
# allocates many workspace configs in one burst (jbbr9 r3 died at step 1
# backward, "Triton Error [CUDA]: out of memory") — expandable segments give
# the allocator fragmentation headroom for that transient.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset RSI_PANEL_WORKERS 2>/dev/null || true   # env would override config=1; harness_plan refuses >=2
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round b1 train alfworld9b)"' EXIT

# ------------------------------------------------------- STAGE 1: dep chain (staged /tmp copy, sentinel)
step "STAGE 1/8: alfworld TRAINING dep chain (proven, staged /tmp copy)"
_RSI_SCRIPTS_LOCAL=/tmp/rsi_round_b1_alfworld9b_scripts
mkdir -p "$_RSI_SCRIPTS_LOCAL"
_ok=0
for _try in 1 2 3 4 5; do
  cp -f "$RSI_ROOT/scripts/_deps_alfworld_chain.sh" "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" 2>/dev/null || true
  if cmp -s "$RSI_ROOT/scripts/_deps_alfworld_chain.sh" "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" \
     && bash -n "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" \
     && grep -qF "ALFWORLD_DEPS_OK" "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh"; then
    _ok=1; break
  fi
  step "staging _deps_alfworld_chain.sh try $_try: copy mismatch/invalid/truncated — retrying"
  sleep 5
done
[ "$_ok" = "1" ] || { step "FATAL: staged _deps_alfworld_chain.sh corrupted after 5 tries (JuiceFS read stall)"; exit 1; }
bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
python3 -c "import torch; print('    torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| devices', torch.cuda.device_count())"
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

# ------------------------------------------------------- STAGE 2: pytest gate
step "STAGE 2/8: pytest gate — round B1 family + sampled_teacher_gap"
TESTS=(
  tests/unit/test_pre_sample_boundary.py
  tests/unit/test_decision_scoring.py
  tests/unit/test_actor_seed_namespace.py
  tests/unit/test_frozen_teacher_scoring.py
  tests/unit/test_paired_advantage.py
  tests/unit/test_opd_advantage.py
  tests/unit/test_aux_family_gate.py
  tests/unit/test_sampled_teacher_gap.py
  tests/unit/test_teacher_runtime_parity.py
  tests/unit/test_round_start_teacher.py
  tests/unit/test_capability_pair_scope.py
  tests/unit/test_finish_owner_split.py
  tests/unit/test_round_artifact_validity.py
  tests/integration/test_training_updates.py
)
PYTEST_RC=0
python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_round_b1_alfworld9b_pytest.log || PYTEST_RC=$?
if [ "$PYTEST_RC" != "0" ]; then
  step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started (烟测铁律)"
  tail -60 /tmp/rsi_round_b1_alfworld9b_pytest.log || true
  exit 1
fi
step "STAGE 2/8 DONE: pytest gate green"

# ------------------------------------------------------- STAGE 3: model pre-copy
step "STAGE 3/8: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/" && step "model copied: $(du -sh "$MODEL_LOCAL" | cut -f1)"
else
  step "model already staged: $(du -sh "$MODEL_LOCAL" | cut -f1)"
fi

# ------------------------------------------------------- STAGE 4: banks + frozen template sanity, ONE shared schedule
step "STAGE 4/8: bank digest pins + schedule export (shared across arms)"
python3 - <<PY
from rsi.harness.loader import load_bank_ref
r = load_bank_ref("$RESIDUAL_BANK")
o = load_bank_ref("$OVERLAY_BANK")
assert r.bank_digest == "60495c0c5ee9a13971e59bf0c273cc801faa1f58bd055aae46200dd8804c41b0", r.bank_digest
assert o.bank_digest == "a99e6e7bce4c6a3abc821768dba930316240c6b0af2c72bdfde494e54bb6ba5f", o.bank_digest
print("banks pinned: residual", r.bank_digest[:12], "overlay", o.bank_digest[:12])
PY
mkdir -p "$RUNS_BASE/schedule"
# The schedule depends ONLY on (seed, domains, split manifest) — identical for
# every arm, so export ONCE from a template copy and all three arms consume
# the same file (same episode sequence per step index).
SCHED_SRC=/tmp/rsi_b1_alfworld9b_sched_src.yaml
cp -f "$SRC_CFG" "$SCHED_SRC"
if [ -f "$SCHED" ]; then
  step "schedule already exported: $SCHED ($(wc -l < "$SCHED") steps) — idempotent skip"
else
  python3 scripts/run_round_pipeline.py export-schedule --config "$SCHED_SRC" \
    --out "$SCHED" --total-batches "$BATCHES" --episodes-per-step 16
fi
python3 - "$SCHED" "$BATCHES" <<'PY'
import json, sys
p, batches = sys.argv[1], int(sys.argv[2])
lines = [json.loads(l) for l in open(p) if l.strip()]
assert len(lines) == batches, f"schedule steps {len(lines)} != {batches}"
for i, row in enumerate(lines):
    assert row["step"] == i, row["step"]
    assert len(row["episodes"]) == 16, f"step {i}: {len(row['episodes'])} eps != 16"
seeds = {e["seed"] for row in lines for e in row["episodes"]}
print(f"schedule OK: {len(lines)} steps x 16 eps, seeds span {min(seeds)}..{max(seeds)}")
PY

# ------------------------------------------------------- STAGE 5: backend provenance probe (tripwires)
step "STAGE 5/8: backend provenance probe (triton backend, tilelang MUST be dead)"
mkdir -p "$RUNS_BASE"
set +e
python3 - "$RUNS_BASE" << 'PYVER'
import json, os, subprocess, sys, time
vd = sys.argv[1]
code = ("import importlib.util, json, triton, fla; "
        "_tl = importlib.util.find_spec('tilelang'); "
        "print(json.dumps({'triton': [triton.__version__, triton.__file__], "
        "'fla': [getattr(fla, '__version__', '?'), fla.__file__], "
        "'tilelang_spec': (_tl.origin if _tl else None)}))")
r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
try:
    info = json.loads(r.stdout)
except Exception:
    info = {"probe_error": (r.stderr or r.stdout)[-400:]}
info["host"] = os.uname().nodename
out = os.path.join(vd, f"env_versions_{int(time.time()*1000)}.json")
json.dump(info, open(out, "w"), indent=2)
tv = info.get("triton", ["?"])[0]
def _lt(a, b):
    try:
        return tuple(int(x) for x in str(a).split(".")[:3]) < tuple(int(x) for x in str(b).split("."))
    except Exception:
        return True
if _lt(tv, "3.7.1"):
    print(f"  FATAL: triton {tv} (< 3.7.1) in fla Hopper refusal range", flush=True); sys.exit(1)
if info.get("tilelang_spec"):
    print("  FATAL: tilelang importable — INVALID_IMAGE state (training backward dies in cuModuleLoadData)", flush=True); sys.exit(1)
if tv != "3.8.0":
    print(f"  FATAL: triton {tv} != 3.8.0 proven pin", flush=True); sys.exit(1)
print("  tripwires passed (triton 3.8.0 wins import, tilelang dead)", flush=True)
PYVER
PRC=$?
set -e
[ "$PRC" = "0" ] || { step "FATAL: backend probe failed rc=$PRC"; exit 1; }

# ------------------------------------------------------- STAGE 6: data prepare/validate
step "STAGE 6/8: data prepare/validate (round split manifest)"
RUNTIME_CFG0=/tmp/rsi_b1_alfworld9b_armA.yaml   # prepare with the arm-A copy (data layer is arm-independent)
python3 - "$SRC_CFG" "$RUNTIME_CFG0" "$CID_BASE" <<'PY'
import sys, yaml
src, dst, cid = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = yaml.safe_load(open(src))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
cfg["campaign_id"] = f"{cid}_armA"
assert cfg["suite"]["split_manifest"].endswith("round_20261202_alfworld_split.json")
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False, allow_unicode=True)
print("sched/data copy ready:", dst)
PY
python3 -m rsi.cli data prepare --config "$RUNTIME_CFG0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen')"
python3 -m rsi.cli data validate --config "$RUNTIME_CFG0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

# provider load-cache prewarm (probe-entry pattern: saves ~10 min on first load)
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - <<'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n1 = len(p.public_tasks("work_train"))
print(f"prewarm done: {time.time()-t0:.0f}s work_train={n1}", flush=True)
assert n1 > 0
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json

# ------------------------------------------------------- STAGE 7: three-arm sequential training
train_arm() {
  local ARM="$1"
  local AUX_W="$2"        # A -> 0.0, B/C -> 0.01
  local CID="${CID_BASE}_arm${ARM}"
  local OUT_ARM="$RSI_ROOT/runs/$CID"
  local LAUNCH_DIR="$OUT_ARM/launch"
  local SRC_ARM="/tmp/rsi_b1_alfworld9b_arm${ARM}_src.yaml"
  local CFG_RUNTIME="/tmp/rsi_b1_alfworld9b_arm${ARM}_runtime.yaml"

  step "---- ARM $ARM: cid=$CID aux_weight=$AUX_W ----"
  mkdir -p "$OUT_ARM" "$LAUNCH_DIR" "$OUT_ARM/dump"

  # per-arm source copy: substitute the arm identity keys (prepare-launch
  # only knows the 5 ROUND_* placeholders — train_arm / dump root / campaign
  # are substituted HERE, never silently).
  python3 - "$SRC_CFG" "$SRC_ARM" "$CID" "$ARM" "$AUX_W" "$OUT_ARM" <<'PY'
import sys, yaml
src, dst, cid, arm, aux_w, out_arm = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6]
cfg = yaml.safe_load(open(src))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
cfg["campaign_id"] = f"{cid}"
cfg["training"]["aux_weight"] = aux_w
hp = cfg["training"]["harness_plan"]
hp["train_arm"] = arm
# OVERWRITE the dump-dir placeholders FIRST — the round-placeholder asserts
# below only pass after every placeholder has been substituted (smoke fttds
# r1 postmortem: asserting before the overwrite re-found the template's
# ROUND_DUMP_ROOT and died at heredoc line 11, burning 5 platform retries).
cfg["training"]["decision_dump_dir"] = f"{out_arm}/dump/decisions"
cfg["training"]["dump_rows_dir"] = f"{out_arm}/dump/rows"
_s = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
assert "ROUND_TRAIN_ARM" not in _s, "ROUND_TRAIN_ARM placeholder still present after substitution"
assert "ROUND_DUMP_ROOT" not in _s, "ROUND_DUMP_ROOT placeholder still present after substitution"
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False, allow_unicode=True)
print(f"arm {arm} source copy: cid={cid} train_arm={arm} aux_weight={aux_w}")
PY
  [ -f "$SRC_ARM" ] || { step "FATAL: arm $ARM source copy missing"; exit 1; }

  # prepare-launch: resolves the remaining 5 placeholders + prints identity
  python3 scripts/run_round_pipeline.py prepare-launch --config "$SRC_ARM" \
    --bank "$RESIDUAL_BANK" --overlay "$OVERLAY_BANK" \
    --schedule "$SCHED" --capability-id finish_clear_pending \
    --batches "$BATCHES" \
    --out-dir "$LAUNCH_DIR" || { step "FATAL: prepare-launch failed for arm $ARM"; exit 1; }
  LAUNCH_CFG="$LAUNCH_DIR/$(basename "$SRC_ARM")"

  # runtime copy + identity assertions (per-arm, service contract mirrored)
  cp -f "$LAUNCH_CFG" "$CFG_RUNTIME"
  python3 - "$CFG_RUNTIME" "$ARM" "$AUX_W" "$BATCHES" "$SCHED" "$CID" <<'PY'
import sys, yaml
p, arm, aux_w, batches, sched, cid = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
cfg = yaml.safe_load(open(p))
t, pol, rt, ex = cfg["training"], cfg["policy"], cfg["runtime"], cfg["execution"]
assert float(t["learning_rate"]) == 5.0e-06, f"lr must be 5e-6 (9B ALFWorld precedent), got {t['learning_rate']}"
assert int(t["episodes_per_rank_per_step"]) == 2, "8 ranks x 2 = 16 eps/step (frozen schedule shape)"
assert int(t["max_rollout_batches"]) == batches and int(t["target_optimizer_steps"]) == batches, \
    f"config budget {t.get('max_rollout_batches')}/{t.get('target_optimizer_steps')} != entry BATCHES={batches} " \
    f"(prepare-launch --batches must override the template's 21; smoke r2 died here on 21==2)"
assert int(t["batch_start"]) == 0, f"batch_start {t.get('batch_start')} != 0 (frozen schedule starts at b1_batches[0])"
assert t["method"] == "harness_opd_adv_rl" and t["backend"] == "hf_reference", \
    f"method/backend {t.get('method')}/{t.get('backend')} changed"
assert pol["teacher_sync"] == "frozen_round_start", pol["teacher_sync"]
assert not t.get("init_adapter"), "B1 has NO init_adapter (frozen base teacher)"
_txt = open(p).read()
assert "ROUND_INIT_ADAPTER" not in _txt and "ROUND_TRAIN_BANK" not in _txt, \
    "ROUND_* placeholders survived prepare-launch substitution"
assert float(cfg["opd"]["lambda"]) == 0.0 and float(t.get("legacy_projected_gap_weight", 0.0)) == 0.0, \
    f"opd.lambda={cfg['opd'].get('lambda')} legacy={t.get('legacy_projected_gap_weight')} must both be 0"
assert cfg["suite"]["manifest_is_authoritative"] is True, "manifest_is_authoritative must be True"
assert cfg["suite"]["split_manifest"].endswith("round_20261202_alfworld_split.json"), \
    f"split manifest {cfg['suite']['split_manifest']} is not the round_20261202 manifest"
assert t["actor_seed_namespace"] == "pair-seed-17", t.get("actor_seed_namespace")
assert "aux_weight" in t and float(t["aux_weight"]) == aux_w, (t.get("aux_weight"), aux_w)
assert t["auxiliary_mode"] == "sampled_teacher_gap", t.get("auxiliary_mode")
assert t.get("aux_capability_gated") is True, "aux_capability_gated must be True"
hp = t["harness_plan"]
assert hp["train_arm"] == arm, (hp.get("train_arm"), arm)
assert hp["selected_capability_id"] == "finish_clear_pending", hp.get("selected_capability_id")
assert hp["student_bank"].endswith("round_b1_residual"), hp["student_bank"]
assert hp["teacher_overlay_bank"].endswith("round_b1_overlay"), hp["teacher_overlay_bank"]
assert not hp.get("teacher_base_bank"), "B1 leaves teacher_base_bank unset (min teacher = student residual view)"
assert t["episode_schedule"] == sched and "ROUND_SCHEDULE" not in t["episode_schedule"], t.get("episode_schedule")
assert pol["model_path"] == "/tmp/rsi_models/Qwen3.5-9B", pol.get("model_path")
assert int(rt["max_extra_llm_calls"]) == 2, "9B runtime contract"
assert int(ex["panel_workers"]) == 1, "harness_plan refuses pool mode (>=2)"
assert cfg["reward"]["outcome"] == "official", cfg["reward"].get("outcome")
assert cfg["campaign_id"] == cid, (cfg.get("campaign_id"), cid)
print(f"arm {arm} identity asserts PASS (lr=5e-6 eprps=2 batches={batches} train_arm={arm} aux={aux_w})")
PY

  # CLI bank MUST be the same residual bank the student rolls out under
  # (service refuses a digest conflict).
  if [ ! -f "$OUT_ARM/.train_done" ]; then
    unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
    METRICS_DIR="$OUT_ARM/train"
    (
      while true; do
        sleep 60
        if [ -f "$METRICS_DIR/metrics_global.jsonl" ]; then
          tail -1 "$METRICS_DIR/metrics_global.jsonl" | python3 -c "
import json,sys
try:
    d = json.loads(sys.stdin.read())
    rl = d.get('rl_metrics', {})
    print('    [metrics] step=%s mean_r=%.3f opt_done=%s d_bank=%.4g trigger=%s aux_used=%s skip=%s' % (
        d.get('step'), d.get('global_reward_mean', 0), d.get('optimizer_steps_done'),
        rl.get('d_bank_abs_mean', 0), d.get('funnel_n_trigger'),
        rl.get('n_aux_rows_used', rl.get('n_aux_rows_trigger')), d.get('skip_reason')))
except Exception:
    pass
" 2>/dev/null
        fi
      done
    ) &
    TAILER_PID=$!
    set +e
    torchrun \
      --nnodes=1 --nproc_per_node=8 \
      --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
      -m rsi.cli train --config "$CFG_RUNTIME" --bank "$RESIDUAL_BANK" 2>&1 \
      | tee "/tmp/rsi_b1_alfworld9b_${ARM}_train_full.log" \
      | tee "$OUT_ARM/train_full_stream.log" | tail -120
    RC=${PIPESTATUS[0]}
    set -e
    kill $TAILER_PID 2>/dev/null || true
    step "arm $ARM training exit rc=$RC"
    [ "$RC" = "0" ] || { step "FATAL: arm $ARM training failed rc=$RC — log: $OUT_ARM/train_full_stream.log"; exit 1; }
    touch "$OUT_ARM/.train_done"
  else
    step "arm $ARM: .train_done present — idempotent skip (retry inherits artifacts)"
  fi

  # train-health asserts (per arm; plan §6: skipped rollouts must NOT fill steps)
  python3 - "$OUT_ARM" "$BATCHES" "$ARM" "$RSI_ROOT" <<'PY'
import json, sys
out_arm, batches, arm, root = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
tr = json.load(open(f"{out_arm}/train/train_result.json"))
assert tr.get("ok") is True, tr
assert int(tr.get("rollout_batches_done") or 0) == batches, f"rollout {tr.get('rollout_batches_done')} != {batches}"
opt = int(tr.get("optimizer_steps_done") or 0)
assert opt == batches, f"optimizer_steps_done {opt} != {batches} — skipped rollouts must NOT fill steps (plan §6)"
rnd = tr.get("round", {})
assert rnd.get("teacher_mode") == "frozen_round_start", rnd
assert rnd.get("round_start_snapshot_digest") == "empty", rnd   # B1: frozen BASE teacher
rm = json.load(open(f"{out_arm}/train/round_manifest.json"))
assert rm.get("teacher_mode") == "frozen_round_start", rm
assert rm.get("role") == "B1", rm.get("role")            # no init adapter + harness_plan on
assert rm.get("harness_plan_enabled") is True, rm.get("harness_plan_enabled")
assert rm.get("teacher_plain_bank_digest", "x") == "", "B1 leaves teacher_base_bank unset"
assert rm.get("train_arm") == arm, f"round_manifest train_arm != {arm}: {rm.get('train_arm')}"
assert rm.get("auxiliary_mode") == "sampled_teacher_gap", rm.get("auxiliary_mode")
assert float(rm.get("aux_weight", -1)) == (0.0 if arm == "A" else 0.01)
mg = f"{out_arm}/train/metrics_global.jsonl"
lines = [json.loads(l) for l in open(mg) if l.strip()]
assert len(lines) >= batches, f"metrics rows {len(lines)} < {batches}"
last = lines[-1]
import math
g = last.get("global_reward_mean")
assert g is None or (isinstance(g, (int, float)) and math.isfinite(g)), f"reward not finite: {g}"
if arm in ("B", "C"):
    # the teacher-gap funnel must have actually run on the gated set
    tr_keys = set()
    for row in lines:
        tr_keys |= set((row.get("rl_metrics") or {}).keys())
    assert "n_aux_rows_used" in tr_keys or "n_aux_rows_trigger" in tr_keys, \
        f"aux funnel keys absent in metrics (arm {arm})"
    # arm identity probe: hf_reference stamps aux_uses_min_teacher = 1.0 iff
    # train_arm == B (C consumes the guided/q view).  All observed values must
    # match the arm — a mixed value would mean the launch identity drifted.
    vals = {row["rl_metrics"]["aux_uses_min_teacher"] for row in lines
            if isinstance((row.get("rl_metrics") or {}).get("aux_uses_min_teacher"), (int, float))}
    expect = 1.0 if arm == "B" else 0.0
    assert vals == {expect}, f"arm {arm} aux_uses_min_teacher observed {vals}, expected {{{expect}}}"
print(f"arm {arm} train-health PASS: batches={batches} opt={opt} teacher=frozen_round_start snapshot=empty")
PY
  step "---- ARM $ARM DONE ----"
}

train_arm A 0.0
train_arm B 0.01
train_arm C 0.01

# ------------------------------------------------------- STAGE 8: three-arm summary
step "STAGE 8/8: three-arm summary"
python3 - "$CID_BASE" "$BATCHES" "$RSI_ROOT" <<'PY'
import json, sys
cid, batches, root = sys.argv[1], int(sys.argv[2]), sys.argv[3]
for arm in ("A", "B", "C"):
    d = f"{root}/runs/{cid}_arm{arm}/train"
    tr = json.load(open(f"{d}/train_result.json"))
    lines = [json.loads(l) for l in open(f"{d}/metrics_global.jsonl") if l.strip()]
    rs = [x.get("global_reward_mean") for x in lines if x.get("global_reward_mean") is not None]
    ck = max((int(x["optimizer_steps_done"]) for x in lines
              if x.get("optimizer_steps_done") is not None), default="?")
    print(f"  arm {arm}: ok={tr.get('ok')} opt={tr.get('optimizer_steps_done')}/{batches} "
          f"last_reward={rs[-1] if rs else 'N/A'} ckpt_step={ck}")
print("B1 three-arm training complete — decision_dev acceptance is a SEPARATE stage-gated eval (plan §7)")
PY
step "round B1 train complete — cids: ${CID_BASE}_armA / _armB / _armC"
