#!/bin/bash
# ROUND B1-D TRAIN-ONLY entry — legacy-HarnessOPD signal arm ("D"), 9B x
# ALFWorld, ONE epoch = 42 optimizer steps (batches 0-41, the round's full
# 42-batch schedule), single node x 8 GPUs (2026-12-07, user-directed after
# the §7.1 three-arm acceptance failed its promotion gates).
#
# WHAT IS DIFFERENT FROM THE fmdlx THREE-ARM RUN (plan v2 §5.2):
#   fmdlx arms B/C used auxiliary_mode=sampled_teacher_gap — the aux
#   advantage compares ONE teacher view against the ROLLOUT ACTOR's own
#   frozen scores (lp_ref), so the signal conflates teacher-policy-vs-student
#   policy drift with the harness-view effect.
#   Arm D uses auxiliary_mode=paired_differential — the aux advantage is
#   d_bank = guided − plain (hf_reference.paired_d_bank_vector), the PURE
#   BANK EFFECT: the same frozen round-start teacher scoring the same
#   student-sampled action under (residual + q overlay) vs (residual).  This
#   is the 原 HarnessOPD 差分辅助项 signal form that WON the 12-02 t3am 1-ep
#   line (post-training beat the teacher +20.65pp on 9B) — isolated from
#   policy drift, exactly the +15.1pp E−R capability gap the probe measured.
#   Code path is the PROVEN v2 machinery (cispo_paired_aux_row_loss,
#   test_paired_advantage.py in the pytest gate) — NOT the legacy
#   aligned-target CE pipeline (opd.lambda and legacy_projected_gap_weight
#   both stay 0.0; service.py:594 forbids them under opd_as_advantage
#   methods, guide §9.2 no double counting).
#   Service contract (service.py:343): paired_differential + harness_plan ON
#   is legal iff harness_plan.train_arm / teacher_base_bank are UNSET — the
#   D cfg deletes train_arm from the template and never sets a base bank;
#   prepare-launch is invoked WITHOUT --arm (no arm derivation, no cid/aux
#   forcing; --batches budget override is unconditional).
#
# SHARED with fmdlx (proven): student = base Qwen3.5-9B on residual bank
# 60495c0c..., teacher = frozen round-start BASE (snapshot "empty"), guided
# view = residual + overlay a99e6e7b... (the full-E view), capability gate
# finish_clear_pending, aux_weight 0.01, lr 5e-6, eprps 2 (16 eps/step),
# seed 17 / pair-seed-17, ONE frozen schedule, dep chain + image + pytest
# gate + model pre-copy + backend probe + train-health mechanicals.
#
# PRE-TRAINING BASELINES (训练前教师/学生, reuse per plan §7.2 — the probe
# formal artifact IS the pre-training eval on decision_dev 96 x seeds
# 42/123): teacher old_full (M_parent, E) = 40.625%; student old_min
# (M_parent, R) = 25.521%; E−R = +15.1pp.  These are NOT re-burned.
#
# Schedule: 42-batch export from the same template; batches 0-20 are
# prefix-verified byte-identical to the fmdlx frozen schedule (deterministic
# exporter) so D shares task/seed sequence with the three arms on the first
# half-epoch (cross-arm comparability), batches 21-41 complete the epoch.
#
# 烟测铁律: ROUND_TRAIN_SMOKE=1 runs 2 optimizer steps under a SMOKE-ONLY
# cid; formal is a separate submission.
TRAIN_SMOKE="${ROUND_TRAIN_SMOKE:-0}"
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
SRC_CFG="$RSI_ROOT/configs/round_20261202/alfworld_9b_roundB1.yaml"
RESIDUAL_BANK="$RSI_ROOT/banks/round_20261202/round_b1_residual"
OVERLAY_BANK="$RSI_ROOT/banks/round_20261202/round_b1_overlay"
FMDLX_SCHED="$RSI_ROOT/runs/round_b1_alfworld9b_20261205_r1/schedule/episode_schedule.jsonl"
if [ "$TRAIN_SMOKE" = "1" ]; then
  CID_BASE="round_b1d_alfworld9b_smoke_20261207"
  BATCHES=2
else
  CID_BASE="round_b1d_alfworld9b_20261207_r1"
  BATCHES=42
fi
RUNS_BASE="$RSI_ROOT/runs/$CID_BASE"
SCHED="$RUNS_BASE/schedule/episode_schedule.jsonl"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
export RSI_TRAIN_RESUME=1   # cross-attempt continuation (7zk8m postmortem)
# qk2il OOM playbook (e35be24): fla gated_delta_rule backward autotune burst.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset RSI_PANEL_WORKERS 2>/dev/null || true   # env would override config=1; harness_plan refuses >=2
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round b1-d train alfworld9b)"' EXIT

# ------------------------------------------------------- STAGE 1: dep chain (staged /tmp copy, sentinel)
step "STAGE 1/8: alfworld TRAINING dep chain (proven, staged /tmp copy)"
_RSI_SCRIPTS_LOCAL=/tmp/rsi_round_b1d_alfworld9b_scripts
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
step "STAGE 2/8: pytest gate — round B1 family + paired_differential aux path"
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
python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_round_b1d_alfworld9b_pytest.log || PYTEST_RC=$?
if [ "$PYTEST_RC" != "0" ]; then
  step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started (烟测铁律)"
  tail -60 /tmp/rsi_round_b1d_alfworld9b_pytest.log || true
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

# ------------------------------------------------------- STAGE 4: banks + D-arm cfg sanity, ONE frozen schedule
step "STAGE 4/8: bank digest pins + 42-batch schedule export (prefix-verified vs fmdlx)"
python3 - <<PY
from rsi.harness.loader import load_bank_ref
r = load_bank_ref("$RESIDUAL_BANK")
o = load_bank_ref("$OVERLAY_BANK")
assert r.bank_digest == "60495c0c5ee9a13971e59bf0c273cc801faa1f58bd055aae46200dd8804c41b0", r.bank_digest
assert o.bank_digest == "a99e6e7bce4c6a3abc821768dba930316240c6b0af2c72bdfde494e54bb6ba5f", o.bank_digest
print("banks pinned: residual", r.bank_digest[:12], "overlay", o.bank_digest[:12])
PY
mkdir -p "$RUNS_BASE/schedule"
SCHED_SRC=/tmp/rsi_b1d_alfworld9b_sched_src.yaml
cp -f "$SRC_CFG" "$SCHED_SRC"
if [ -f "$SCHED" ]; then
  step "schedule already exported: $SCHED ($(wc -l < "$SCHED") steps) — idempotent skip"
else
  python3 scripts/run_round_pipeline.py export-schedule --config "$SCHED_SRC" \
    --out "$SCHED" --total-batches "$BATCHES" --episodes-per-step 16
fi
# schedule shape + (formal only) prefix identity vs the fmdlx frozen schedule:
# D must share the EXACT task/seed sequence with the three arms on batches
# 0-20 so the cross-arm comparison is same-task.
python3 - "$SCHED" "$BATCHES" "$FMDLX_SCHED" "$TRAIN_SMOKE" <<'PY'
import json, sys
p, batches, fmdlx, smoke = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
lines = [json.loads(l) for l in open(p) if l.strip()]
assert len(lines) == batches, f"schedule steps {len(lines)} != {batches}"
for i, row in enumerate(lines):
    assert row["step"] == i, row["step"]
    assert len(row["episodes"]) == 16, f"step {i}: {len(row['episodes'])} eps != 16"
seeds = {e["seed"] for row in lines for e in row["episodes"]}
print(f"schedule OK: {len(lines)} steps x 16 eps, seeds span {min(seeds)}..{max(seeds)}")
if smoke != "1":
    old = [json.loads(l) for l in open(fmdlx) if l.strip()]
    assert len(old) == 21, f"fmdlx schedule has {len(old)} steps, expected 21"
    for i in range(21):
        assert old[i] == lines[i], f"schedule prefix DRIFT at step {i} — D no longer shares the frozen task/seed sequence with the fmdlx arms"
    print("schedule prefix 0-20 byte-identical to fmdlx frozen schedule: OK")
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
RUNTIME_CFG0=/tmp/rsi_b1d_alfworld9b_src.yaml
python3 - "$SRC_CFG" "$RUNTIME_CFG0" "$CID_BASE" <<'PY'
import sys, yaml
src, dst, cid = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = yaml.safe_load(open(src))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
cfg["campaign_id"] = cid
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

# ------------------------------------------------------- STAGE 7: D-arm training (paired_differential = legacy-HarnessOPD signal)
step "STAGE 7/8: D-arm training (auxiliary_mode=paired_differential, $BATCHES steps)"
CID="$CID_BASE"
OUT_ARM="$RSI_ROOT/runs/$CID"
LAUNCH_DIR="$OUT_ARM/launch"
CFG_RUNTIME="/tmp/rsi_b1d_alfworld9b_runtime.yaml"
mkdir -p "$OUT_ARM" "$LAUNCH_DIR" "$OUT_ARM/dump"

# source copy: D-arm identity keys substituted HERE (never silently).
#  - campaign_id / model_path / runs_root
#  - auxiliary_mode -> paired_differential (template default is the B/C
#    sampled_teacher_gap — silently leaving it would train the WRONG signal)
#  - harness_plan.train_arm DELETED (service.py:343 forbids it under
#    paired_differential + harness_plan; teacher_base_bank never set)
#  - dump-dir placeholders overwritten before the placeholder asserts
#    (smoke fttds r1 postmortem: assert-after-substitute, not before)
python3 - "$SRC_CFG" "/tmp/rsi_b1d_alfworld9b_src_d.yaml" "$CID" "$OUT_ARM" "$RESIDUAL_BANK" "$OVERLAY_BANK" "$SCHED" <<'PY'
import sys, yaml
src, dst, cid, out_arm = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
res_bank, ovl_bank, sched = sys.argv[5], sys.argv[6], sys.argv[7]
cfg = yaml.safe_load(open(src))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
cfg["campaign_id"] = cid
t = cfg["training"]
t["aux_weight"] = 0.01
t["auxiliary_mode"] = "paired_differential"
hp = t["harness_plan"]
hp.pop("train_arm", None)          # paired_differential forbids train_arm
hp.pop("teacher_base_bank", None)  # legacy-form plain = student's own residual view
assert "train_arm" not in hp and "teacher_base_bank" not in hp
# bank/schedule refs substituted HERE (not left to prepare-launch): the
# offline service validation below runs BEFORE prepare-launch and
# load_bank_ref would die on the ROUND_TRAIN_BANK placeholder.
hp["student_bank"] = res_bank
hp["teacher_overlay_bank"] = ovl_bank
t["episode_schedule"] = sched
t["decision_dump_dir"] = f"{out_arm}/dump/decisions"
t["dump_rows_dir"] = f"{out_arm}/dump/rows"
_s = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
for _ph in ("ROUND_TRAIN_ARM", "ROUND_DUMP_ROOT", "ROUND_TRAIN_BANK",
            "ROUND_OVERLAY_BANK", "ROUND_SCHEDULE", "ROUND_INIT_ADAPTER",
            "ROUND_CAPABILITY_ID"):
    assert _ph not in _s, f"{_ph} placeholder still present after substitution"
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False, allow_unicode=True)
print(f"D-arm source copy: cid={cid} auxiliary_mode=paired_differential aux_weight=0.01 train_arm=<deleted>")
PY

# offline service-contract validation BEFORE prepare-launch (catch misconfig
# in seconds instead of after the dep chain + prewarm)
python3 - "/tmp/rsi_b1d_alfworld9b_src_d.yaml" <<'PY'
import sys, yaml
sys.path.insert(0, "src")
from rsi.training.service import _resolve_round_plan
cfg = yaml.safe_load(open(sys.argv[1]))
plan = _resolve_round_plan(cfg.get("training") or {}, cfg.get("policy") or {})
assert plan["harness_plan_on"] is True, plan
assert plan["auxiliary_mode"] == "paired_differential", plan
assert plan["train_arm"] == "", plan
assert plan["teacher_mode"] == "frozen_round_start", plan
assert plan["teacher_plain_bank"] is None, plan
print("service round-plan validation PASS: harness_plan ON + paired_differential + no train_arm + frozen_round_start")
PY

# prepare-launch: NO --arm (D is not an A/B/C arm) — budget override via
# --batches is unconditional; the cfg carries no ROUND_TRAIN_ARM placeholder.
python3 scripts/run_round_pipeline.py prepare-launch --config "/tmp/rsi_b1d_alfworld9b_src_d.yaml" \
  --bank "$RESIDUAL_BANK" --overlay "$OVERLAY_BANK" \
  --schedule "$SCHED" --capability-id finish_clear_pending \
  --batches "$BATCHES" \
  --out-dir "$LAUNCH_DIR" || { step "FATAL: prepare-launch failed for D arm"; exit 1; }
LAUNCH_CFG="$LAUNCH_DIR/$(basename "/tmp/rsi_b1d_alfworld9b_src_d.yaml")"

# runtime copy + identity asserts (service contract mirrored, D-specific)
cp -f "$LAUNCH_CFG" "$CFG_RUNTIME"
python3 - "$CFG_RUNTIME" "$BATCHES" "$SCHED" "$CID" <<'PY'
import sys, yaml
p, batches, sched, cid = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
cfg = yaml.safe_load(open(p))
t, pol, rt, ex = cfg["training"], cfg["policy"], cfg["runtime"], cfg["execution"]
assert float(t["learning_rate"]) == 5.0e-06, f"lr must be 5e-6 (9B ALFWorld precedent), got {t['learning_rate']}"
assert int(t["episodes_per_rank_per_step"]) == 2, "8 ranks x 2 = 16 eps/step (frozen schedule shape)"
assert int(t["max_rollout_batches"]) == batches and int(t["target_optimizer_steps"]) == batches, \
    f"config budget {t.get('max_rollout_batches')}/{t.get('target_optimizer_steps')} != entry BATCHES={batches}"
assert int(t["batch_start"]) == 0, f"batch_start {t.get('batch_start')} != 0"
assert t["method"] == "harness_opd_adv_rl" and t["backend"] == "hf_reference", \
    f"method/backend {t.get('method')}/{t.get('backend')} changed"
assert pol["teacher_sync"] == "frozen_round_start", pol["teacher_sync"]
assert not t.get("init_adapter"), "D has NO init_adapter (frozen base teacher)"
_txt = open(p).read()
assert "ROUND_INIT_ADAPTER" not in _txt and "ROUND_TRAIN_BANK" not in _txt, \
    "ROUND_* placeholders survived prepare-launch substitution"
assert float(cfg["opd"]["lambda"]) == 0.0 and float(t.get("legacy_projected_gap_weight", 0.0)) == 0.0, \
    f"opd.lambda={cfg['opd'].get('lambda')} legacy={t.get('legacy_projected_gap_weight')} must both be 0 " \
    "(v2 paired path, NOT the legacy aligned-target CE — guide §9.2)"
assert t["auxiliary_mode"] == "paired_differential", f"auxiliary_mode {t.get('auxiliary_mode')} != paired_differential (THE D-arm signal)"
assert "aux_weight" in t and float(t["aux_weight"]) == 0.01, t.get("aux_weight")
hp = t["harness_plan"]
assert "train_arm" not in hp, f"harness_plan.train_arm must be ABSENT under paired_differential, got {hp.get('train_arm')!r}"
assert "teacher_base_bank" not in hp, "harness_plan.teacher_base_bank must be ABSENT (plain = student residual view)"
assert hp["selected_capability_id"] == "finish_clear_pending", hp.get("selected_capability_id")
assert hp["student_bank"].endswith("round_b1_residual"), hp["student_bank"]
assert hp["teacher_overlay_bank"].endswith("round_b1_overlay"), hp["teacher_overlay_bank"]
assert t["episode_schedule"] == sched and "ROUND_SCHEDULE" not in t["episode_schedule"], t.get("episode_schedule")
assert pol["model_path"] == "/tmp/rsi_models/Qwen3.5-9B", pol.get("model_path")
assert int(rt["max_extra_llm_calls"]) == 2, "9B runtime contract"
assert int(ex["panel_workers"]) == 1, "harness_plan refuses pool mode (>=2)"
assert cfg["suite"]["manifest_is_authoritative"] is True, "manifest_is_authoritative must be True"
assert cfg["suite"]["split_manifest"].endswith("round_20261202_alfworld_split.json"), \
    f"split manifest {cfg['suite']['split_manifest']} is not the round_20261202 manifest"
assert t["actor_seed_namespace"] == "pair-seed-17", t.get("actor_seed_namespace")
assert cfg["reward"]["outcome"] == "official", cfg["reward"].get("outcome")
assert cfg["campaign_id"] == cid, (cfg.get("campaign_id"), cid)
print(f"D-arm identity asserts PASS (lr=5e-6 eprps=2 batches={batches} paired_differential aux=0.01 no-train-arm)")
PY

# CLI bank MUST be the same residual bank the student rolls out under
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
    print('    [metrics] step=%s mean_r=%.3f opt_done=%s d_bank=%.4g aux_used=%s skip=%s' % (
        d.get('step'), d.get('global_reward_mean', 0), d.get('optimizer_steps_done'),
        rl.get('d_bank_abs_mean', 0), rl.get('n_aux_rows_used', rl.get('n_aux_rows_trigger')), d.get('skip_reason')))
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
    | tee "/tmp/rsi_b1d_alfworld9b_D_train_full.log" \
    | tee "$OUT_ARM/train_full_stream.log" | tail -120
  RC=${PIPESTATUS[0]}
  set -e
  kill $TAILER_PID 2>/dev/null || true
  step "D-arm training exit rc=$RC"
  [ "$RC" = "0" ] || { step "FATAL: D-arm training failed rc=$RC — log: $OUT_ARM/train_full_stream.log"; exit 1; }
  touch "$OUT_ARM/.train_done"
else
  step "D-arm: .train_done present — idempotent skip (retry inherits artifacts)"
fi

# train-health asserts (plan §6: skipped rollouts must NOT fill steps)
python3 - "$OUT_ARM" "$BATCHES" "$RSI_ROOT" <<'PY'
import json, sys, math
out_arm, batches, root = sys.argv[1], int(sys.argv[2]), sys.argv[3]
tr = json.load(open(f"{out_arm}/train/train_result.json"))
assert tr.get("ok") is True, tr
assert int(tr.get("rollout_batches_done") or 0) == batches, f"rollout {tr.get('rollout_batches_done')} != {batches}"
opt = int(tr.get("optimizer_steps_done") or 0)
assert opt == batches, f"optimizer_steps_done {opt} != {batches} — skipped rollouts must NOT fill steps (plan §6)"
rnd = tr.get("round", {})
assert rnd.get("teacher_mode") == "frozen_round_start", rnd
assert rnd.get("round_start_snapshot_digest") == "empty", rnd   # frozen BASE teacher
rm = json.load(open(f"{out_arm}/train/round_manifest.json"))
assert rm.get("teacher_mode") == "frozen_round_start", rm
assert rm.get("role") == "B1", rm.get("role")
assert rm.get("harness_plan_enabled") is True, rm.get("harness_plan_enabled")
assert rm.get("teacher_plain_bank_digest", "x") == "", "D leaves teacher_base_bank unset"
assert rm.get("auxiliary_mode") == "paired_differential", rm.get("auxiliary_mode")
assert float(rm.get("aux_weight", -1)) == 0.01, rm.get("aux_weight")
mg = f"{out_arm}/train/metrics_global.jsonl"
lines = [json.loads(l) for l in open(mg) if l.strip()]
assert len(lines) >= batches, f"metrics rows {len(lines)} < {batches}"
last = lines[-1]
g = last.get("global_reward_mean")
assert g is None or (isinstance(g, (int, float)) and math.isfinite(g)), f"reward not finite: {g}"
# D-arm SIGNAL LIVENESS: the pure bank effect (guided − plain) must have
# actually flowed — nonzero d_bank mass and at least one aux row consumed.
db = [row["rl_metrics"]["d_bank_abs_mean"] for row in lines
      if isinstance((row.get("rl_metrics") or {}).get("d_bank_abs_mean"), (int, float))]
assert db and max(db) > 0.0, f"d_bank_abs_mean never nonzero — the paired teacher-gap signal is DEAD (rows: {len(db)})"
au = [row["rl_metrics"]["n_aux_rows_used"] for row in lines
      if isinstance((row.get("rl_metrics") or {}).get("n_aux_rows_used"), (int, float))]
au = au or [row["rl_metrics"]["n_aux_rows_trigger"] for row in lines
            if isinstance((row.get("rl_metrics") or {}).get("n_aux_rows_trigger"), (int, float))]
assert au and max(au) > 0, "no aux rows ever consumed — the legacy-HarnessOPD term never fired"
print(f"D-arm train-health PASS: batches={batches} opt={opt} teacher=frozen_round_start snapshot=empty "
      f"max_d_bank={max(db):.4g} max_aux_rows={max(au)}")
PY
step "STAGE 7/8 DONE"

# ------------------------------------------------------- STAGE 8: summary
step "STAGE 8/8: D-arm summary"
python3 - "$CID" "$BATCHES" "$RSI_ROOT" <<'PY'
import json, sys
cid, batches, root = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d = f"{root}/runs/{cid}/train"
tr = json.load(open(f"{d}/train_result.json"))
lines = [json.loads(l) for l in open(f"{d}/metrics_global.jsonl") if l.strip()]
rs = [x.get("global_reward_mean") for x in lines if x.get("global_reward_mean") is not None]
ck = max((int(x["optimizer_steps_done"]) for x in lines
          if x.get("optimizer_steps_done") is not None), default="?")
print(f"  arm D: ok={tr.get('ok')} opt={tr.get('optimizer_steps_done')}/{batches} "
      f"last_reward={rs[-1] if rs else 'N/A'} ckpt_step={ck}")
print("B1-D legacy-HarnessOPD 1-epoch training complete — decision_dev acceptance is a SEPARATE stage-gated eval")
PY
step "round B1-D train complete — cid: $CID"
