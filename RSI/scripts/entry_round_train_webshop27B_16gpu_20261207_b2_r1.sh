#!/bin/bash
# ROUND B TRAIN-ONLY entry — B2 epoch completion, 27B x WebShop, 21 optimizer
# steps (schedule batches 21-41), 2 nodes x 8 GPUs = 16 ranks (2026-12-07,
# user-directed: "就用当前的学生和教师，HarnessOPD 训练一个 epoch", doc
# iteration 35-27B).  NO final eval — decision_dev acceptance is stage-gated
# separately (plan §3.3/§7), same contract as B1.
#
# B2 semantics (plan v2 §4/§5.3; service.py _resolve_round_plan native role):
#   - B1 + B2 = ONE 42-batch epoch (plan §4: "B1 各臂共用 batch 0-20, B2 各臂
#     共用 21-41"; the batch_start comment in service.py says verbatim
#     "B2 continues B1's numbering at 21").
#   - init_adapter = B1 ACCEPTED export (runs/round_b1_webshop27b_20261204_r1/
#     train/export, policy_id 2be0edc3..., parent 944c658d...) — plan §5.3:
#     "B2 从 B1 验收模型加载".  adapter_mode: cumulative + cross_round_optimizer:
#     reset (fresh optimizer for the new round, already in the source config).
#   - teacher_sync: frozen_round_start (unchanged) -> the teacher is the FROZEN
#     ROUND-START model (base + B1 adapter, read-only CPU snapshot, scoped
#     swap) with the capability overlay guided view; the student drifts from
#     the same B1 adapter under the residual runtime.  The teacher-student
#     delta stays pure-overlay (same machinery as B1, where round-start = bare
#     base).
#   - harness_plan UNCHANGED: student_bank = round_b1_residual (eba4106e),
#     teacher_overlay_bank = round_b1_overlay (original 9B-compiled text,
#     e5caf6bb — B1's actual teacher text; keeping it makes the epoch one
#     fixed teacher definition; the calibrated variant stays the RUNTIME form
#     per the (b) probe line), selected_capability_id = finish_clear_pending.
#   - role auto-resolves to "B2" in round_manifest (init_adapter AND
#     harness_plan) — asserted in STAGE 7.
#
# Derivation: byte-level same contracts as the PROVEN
# scripts/entry_round_train_webshop27B_16gpu_20261205_r1.sh (b4dpk formal,
# 21/21 steps green).  Deltas: cid, source config, --init-adapter, batch_start
# 21 asserts, B2 identity asserts, log/pytest names.
#
# 烟测铁律: ROUND_TRAIN_SMOKE=1 runs 2 optimizer steps under a SMOKE-ONLY cid
# (artifacts isolated); formal submit stays gated on smoke green.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
BATCHES=21                      # B2 = 21 optimizer steps (schedule batches 21-41; epoch total 42)
EXPECT_CID="round_b2_webshop27b_20261207_r1"
TRAIN_SMOKE="${ROUND_TRAIN_SMOKE:-0}"
if [ "$TRAIN_SMOKE" = "1" ]; then
  BATCHES=2
  EXPECT_CID="round_b2_webshop27b_20261207_r1_smoke"
fi
SRC_CFG="$RSI_ROOT/configs/round_20261202/webshop_27b_roundB2.yaml"
# B1 ACCEPTED export (plan §5.3 "B2 从 B1 验收模型加载") — identity asserted below
INIT_ADAPTER="$RSI_ROOT/runs/round_b1_webshop27b_20261204_r1/train/export"
OVERLAY_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_overlay"
RESIDUAL_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_residual"
SCHEDULE="$RSI_ROOT/data/schedules/round_webshop_20261203_42batch.jsonl"
RUN_DIR="$RSI_ROOT/runs/$EXPECT_CID"
LAUNCH_DIR="$RUN_DIR/launch"
LAUNCH_CFG="$LAUNCH_DIR/webshop_27b_roundB2.yaml"
CFG_RUNTIME="/tmp/rsi_${EXPECT_CID}_n${NODE_RANK:-?}.yaml"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export FLA_TILELANG=0
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (round B2 train webshop27b cid=$EXPECT_CID node_rank=${NODE_RANK:-?})"' EXIT

# ------------------------------------------------------- multinode env
NODE_RANK="${NODE_RANK:-${PET_NODE_RANK:-${NODE_INDEX:-${NODE_NUMBER:-}}}}"
if [ -z "${NODE_RANK:-}" ]; then echo "FATAL: NODE_RANK is not set" >&2; exit 1; fi
if [ -z "${MASTER_ADDR:-}" ]; then echo "FATAL: MASTER_ADDR is not set" >&2; exit 1; fi
: "${MASTER_PORT:=29834}"
export MASTER_ADDR NODE_RANK MASTER_PORT
# ROLE: leader ELECTION via atomic shared-FS lock — NOT env NODE_RANK.
# ecsdm postmortem (2026-12-07): the platform injected NODE_RANK=0 on BOTH
# pods; both took the node0 branch and mutually rm -rf'd the shared barrier
# dir (STAGE 4b/6).  pwgza/b4dpk survived the same defect only because their
# pods co-started; ecsdm's 1.5h pod-start lag exposed it.  The elected leader
# runs pytest/launch-resolution/asserts; torchrun keeps env NODE_RANK (elastic
# rendezvous assigns real ranks — pwgza/b4dpk trained fine with it).
# ATTEMPT_TAG comes from the submit script (fresh per cml submit, shared by
# both pods of the same submission, survives pod restarts) so barrier dirs
# never collide across attempts of the same cid.
[ -n "${ATTEMPT_TAG:-}" ] || { echo "FATAL: ATTEMPT_TAG not set (submit script must pass it)" >&2; exit 1; }
BD="$RSI_ROOT/runs/.barrier/$EXPECT_CID/${ATTEMPT_TAG}"
mkdir -p "$BD"
IS_NODE0="0"
if mkdir "$BD/.leader" 2>/dev/null; then
  IS_NODE0="1"
  echo "$(hostname)" > "$BD/.leader/holder"
elif [ "$(cat "$BD/.leader/holder" 2>/dev/null)" = "$(hostname)" ]; then
  IS_NODE0="1"   # leader pod resumed after restart (its own lock holds)
fi

command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
export RSI_WEBSHOP_FULL_ALLOW=1
# webshop's WebAgentTextEnv import chain instantiates OpenAI SDK at import
# time — placeholder key only lets the import pass (round A evolve entry).
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
# harness_plan owns bank routing — a stale exported ADV_BANK would make the
# rollout-bank identity ambiguous (plan §6 identity audits).
[ -z "${ADV_BANK:-}" ] || { step "FATAL: ADV_BANK is exported ('$ADV_BANK') — round B2 forbids a CLI bank env; harness_plan owns bank routing"; exit 1; }

# ------------------------------------------------------- input preflight
[ -f "$SRC_CFG" ] || { step "FATAL: source config missing: $SRC_CFG"; exit 1; }
# prepare-launch contract: the ROUND_INIT_ADAPTER placeholder must appear in
# the frozen config (training.init_adapter) — B2 continues from the B1 export.
if ! grep -q 'ROUND_INIT_ADAPTER' "$SRC_CFG"; then
  step "FATAL: $SRC_CFG does not carry the ROUND_INIT_ADAPTER placeholder — B2 requires it in training.init_adapter"
  exit 1
fi
# B1 accepted-export identity gate (policy_artifact.json is the provenance
# record; adapter.pt is what load_init_adapter(strict=True) consumes).
[ -f "$INIT_ADAPTER/adapter.pt" ] || { step "FATAL: B1 export adapter.pt missing: $INIT_ADAPTER"; exit 1; }
[ -f "$INIT_ADAPTER/policy_artifact.json" ] || { step "FATAL: B1 export policy_artifact.json missing: $INIT_ADAPTER"; exit 1; }
python3 - "$INIT_ADAPTER" << 'PYEOF'
import json, sys
pa = json.load(open(f"{sys.argv[1]}/policy_artifact.json"))
a = pa.get("artifact", pa)
pid = str(a.get("policy_id", ""))
par = str(a.get("parent_policy_id", ""))
dg = str(a.get("adapter_digest", ""))
assert pid.startswith("2be0edc3"), f"B1 export policy_id mismatch: {pid}"
assert par.startswith("944c658d"), f"B1 export parent mismatch: {par}"
assert dg.startswith("f551853d"), f"B1 export adapter_digest mismatch: {dg}"
assert a.get("kind") == "trained", a.get("kind")
print(f"  B1 export identity OK: policy_id={pid[:16]}... parent={par[:16]}... adapter_digest={dg[:16]}...")
PYEOF
for _b in "$RESIDUAL_BANK" "$OVERLAY_BANK"; do
  [ -f "$_b/manifest.json" ] || { step "FATAL: compiled round bank missing manifest.json: $_b"; exit 1; }
done
[ -f "$RSI_ROOT/scripts/run_round_pipeline.py" ] || { step "FATAL: scripts/run_round_pipeline.py missing"; exit 1; }
[ -f "$SCHEDULE" ] || { step "FATAL: frozen 42-batch schedule missing: $SCHEDULE"; exit 1; }

# ------------------------------------------------------- idempotency (source (2))
train_valid() {
  [ -f "$RUN_DIR/train/train_result.json" ] || return 1
  python3 -c "
import json, sys
tr = json.load(open(sys.argv[1]))
assert tr.get('ok') is True, tr
assert int(tr.get('rollout_batches_done') or 0) == int(sys.argv[2]), tr.get('rollout_batches_done')
assert int(tr.get('optimizer_steps_done') or 0) == int(sys.argv[2]), tr.get('optimizer_steps_done')
" "$RUN_DIR/train/train_result.json" "$BATCHES" 2>/dev/null
}

step "START round B2 train cid=$EXPECT_CID attempt=$ATTEMPT_TAG batches=$BATCHES batch_start=21 model=27B node_rank=$NODE_RANK leader=$IS_NODE0 host=$(hostname)"

# ------------------------------------------------------- STAGE 1: dep chain (both nodes)
step "STAGE 1/7: webshop dep chain (proven TRAINING chain, staged /tmp copy)"
_RSI_SCRIPTS_LOCAL=/tmp/rsi_round_b2_webshop27b_scripts
mkdir -p "$_RSI_SCRIPTS_LOCAL"
_ok=0
for _try in 1 2 3 4 5; do
  cp -f "$RSI_ROOT/scripts/_deps_webshop_chain.sh" "$_RSI_SCRIPTS_LOCAL/_deps_webshop_chain.sh" 2>/dev/null
  if cmp -s "$RSI_ROOT/scripts/_deps_webshop_chain.sh" "$_RSI_SCRIPTS_LOCAL/_deps_webshop_chain.sh" \
     && bash -n "$_RSI_SCRIPTS_LOCAL/_deps_webshop_chain.sh" \
     && grep -qF "SPLIT_OK + deps ready" "$_RSI_SCRIPTS_LOCAL/_deps_webshop_chain.sh"; then
    _ok=1; break
  fi
  info "staging _deps_webshop_chain.sh try $_try: copy mismatch/invalid/truncated — retrying"
  sleep 3
done
[ "$_ok" = "1" ] || { step "FATAL: staged _deps_webshop_chain.sh corrupted after 5 tries (JuiceFS read stall)"; exit 1; }
bash "$_RSI_SCRIPTS_LOCAL/_deps_webshop_chain.sh" || { step "FATAL: webshop dep chain failed"; exit 1; }
python3 -c "import torch; print('    torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| devices', torch.cuda.device_count())"
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

# ------------------------------------------------------- STAGE 2: pytest gate (node0)
if [ "$IS_NODE0" = "1" ]; then
  step "STAGE 2/7: pytest gate (node0) — round additions included (烟测铁律: no training on red)"
  TESTS=(
    tests/unit/test_pre_sample_boundary.py
    tests/unit/test_decision_scoring.py
    tests/unit/test_actor_seed_namespace.py
    tests/unit/test_frozen_teacher_scoring.py
    tests/unit/test_paired_advantage.py
    tests/unit/test_opd_advantage.py
    tests/unit/test_aux_family_gate.py
    tests/unit/test_teacher_runtime_parity.py
    tests/unit/test_round_start_teacher.py
    tests/unit/test_capability_pair_scope.py
    tests/unit/test_finish_owner_split.py
    tests/unit/test_webshop_round_banks.py
    tests/unit/test_round_artifact_validity.py
    tests/integration/test_training_updates.py
  )
  PYTEST_RC=0
  python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_round_b2_webshop27b_pytest.log || PYTEST_RC=$?
  if [ "$PYTEST_RC" != "0" ]; then
    step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started"
    tail -60 /tmp/rsi_round_b2_webshop27b_pytest.log || true
    exit 1
  fi
  step "STAGE 2/7 DONE: pytest gate green"
else
  step "STAGE 2/7 skipped on node1"
fi

# ------------------------------------------------------- STAGE 3: model pre-copy (both nodes)
step "STAGE 3/7: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/" && info "model copied: $(du -sh "$MODEL_LOCAL" | cut -f1)"
else
  info "model already staged: $(du -sh "$MODEL_LOCAL" | cut -f1)"
fi

# ------------------------------------------------------- STAGE 4 (node0): schedule + launch config
if [ "$IS_NODE0" = "1" ]; then
  step "STAGE 4a/7 (node0): export-schedule (idempotent) + prepare-launch (idempotent)"
  mkdir -p "$LAUNCH_DIR" "$RUN_DIR/train"
  if [ -f "$SCHEDULE" ] && [ "$(wc -l < "$SCHEDULE")" -gt 0 ]; then
    info "SKIP: schedule already exported: $SCHEDULE ($(wc -l < "$SCHEDULE") lines)"
  else
    python3 scripts/run_round_pipeline.py export-schedule \
      --config "$SRC_CFG" \
      --total-batches 42 \
      --episodes-per-step 16 \
      --out "$SCHEDULE"
  fi
  if [ -s "$LAUNCH_CFG" ]; then
    info "SKIP: launch config already resolved (identity immutability) — reusing $LAUNCH_CFG"
  else
    # B2 = continue from the B1 accepted export (plan §5.3): --init-adapter
    # substitutes training.init_adapter=ROUND_INIT_ADAPTER and validates
    # adapter.pt (prepare-launch FATALs otherwise).  NO --arm: single C-arm
    # recipe carried verbatim from B1 (aux 0.01 capability-gated).
    python3 scripts/run_round_pipeline.py prepare-launch \
      --config "$SRC_CFG" \
      --bank "$RESIDUAL_BANK" \
      --overlay "$OVERLAY_BANK" \
      --schedule "$SCHEDULE" \
      --capability-id finish_clear_pending \
      --init-adapter "$INIT_ADAPTER" \
      --out-dir "$LAUNCH_DIR"
  fi
  [ -s "$LAUNCH_CFG" ] || { step "FATAL: launch config missing after prepare-launch: $LAUNCH_CFG"; exit 1; }
  step "STAGE 4a/7 DONE (node0)"
else
  step "STAGE 4a/7 skipped on node1 (waits at barrier for node0 launch resolution)"
fi

# ------------------------------------------------------- barrier (launch cfg must exist on shared FS)
# BD is defined at the role-election block: runs/.barrier/$EXPECT_CID/$ATTEMPT_TAG.
barrier_2node() {
  local BD="$1"
  if [ "$IS_NODE0" = "1" ]; then
    # clean ONCE per attempt, and only the ready files (the .leader lock and
    # holder survive) — mutually rm -rf'ing the whole dir was the ecsdm death.
    if [ ! -f "$BD/.cleaned" ]; then
      rm -rf "$BD"/ready_* 2>/dev/null
      touch "$BD/.cleaned"
    fi
  else
    local _i
    for _i in $(seq 1 720); do
      [ -f "$BD/.cleaned" ] && break
      sleep 10
    done
    [ -f "$BD/.cleaned" ] || { echo "FATAL: leader never resolved launch after 2h" >&2; return 1; }
  fi
  echo "barrier: wrote ready_$(hostname); waiting for 2/2"
  local _i _n
  for _i in $(seq 1 720); do
    [ -f "$BD/ready_$(hostname)" ] || touch "$BD/ready_$(hostname)"
    _n=$(ls "$BD" 2>/dev/null | grep -c '^ready_')
    [ "$_n" -ge 2 ] && { echo "barrier: all 2 nodes ready after ${_i}0s"; return 0; }
    sleep 10
  done
  echo "FATAL: barrier timeout" >&2; return 1
}
step "STAGE 4b/7: barrier after node0 launch resolution"
barrier_2node "$BD" || exit 1

# ------------------------------------------------------- STAGE 4c (both nodes): per-node config copy + recipe fixup + assertions
step "STAGE 4c/7: per-node /tmp config copy + recipe fixup + frozen assertions"
cp -f "$LAUNCH_CFG" "$CFG_RUNTIME"
if [ "$TRAIN_SMOKE" = "1" ]; then
  # Smoke-only runtime rewrite — the pristine launch resolution stays in the
  # smoke run dir; the /tmp runtime copy gets: 2 optimizer steps, the smoke
  # cid, and artifact dirs under the smoke run dir (results discipline).
  python3 - "$CFG_RUNTIME" "$EXPECT_CID" "$BATCHES" << 'PYEOF'
import sys, yaml
p, cid, batches = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = yaml.safe_load(open(p))
cfg["campaign_id"] = cid
cfg["training"]["target_optimizer_steps"] = batches
cfg["training"]["max_rollout_batches"] = batches
base = f"/mnt/songzijun/Capability_Evolution/RSI/runs/{cid}"
cfg["training"]["decision_dump_dir"] = f"{base}/decisions"
cfg["training"]["dump_rows_dir"] = f"{base}/rows"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print(f"smoke rewrite: cid={cid} batches={batches} dirs -> {base}")
PYEOF
fi
python3 - "$CFG_RUNTIME" "$EXPECT_CID" "$BATCHES" "$RESIDUAL_BANK" "$OVERLAY_BANK" "$SCHEDULE" "$MODEL_LOCAL" "$INIT_ADAPTER" << 'PYEOF'
import sys, yaml
p, cid, batches, residual, overlay, schedule, model_local, init_adapter = \
    sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7], sys.argv[8]
cfg = yaml.safe_load(open(p))
assert cfg["campaign_id"] == cid, f"campaign_id {cfg['campaign_id']} != {cid}"
assert int(cfg["seed"]) == 17, cfg["seed"]
cfg["policy"]["model_path"] = model_local
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
assert cfg["policy"]["teacher_sync"] == "frozen_round_start", cfg["policy"]["teacher_sync"]
t = cfg["training"]
assert t["method"] == "harness_opd_adv_rl", t.get("method")
assert "aux_weight" in t, "aux_weight key MISSING (WebShop 27B missing-key incident class)"
assert float(t["aux_weight"]) == 0.01, f"aux_weight {t['aux_weight']} != 0.01"
assert t.get("aux_capability_gated") is True, t.get("aux_capability_gated")
assert int(t["target_optimizer_steps"]) == batches, t["target_optimizer_steps"]
assert int(t["max_rollout_batches"]) == batches, t["max_rollout_batches"]
# ---- B2 identity (plan §4/§5.3): batch_start 21 + init adapter = B1 export
assert int(t["batch_start"]) == 21, f"B2 requires batch_start 21, got {t['batch_start']}"
assert t.get("init_adapter") == init_adapter, f"init_adapter {t.get('init_adapter')!r} != {init_adapter!r}"
assert cfg["policy"].get("adapter_mode") == "cumulative", cfg["policy"].get("adapter_mode")
assert cfg["policy"].get("cross_round_optimizer") == "reset", cfg["policy"].get("cross_round_optimizer")
# ---- 27B recipe (unchanged from B1 formal b4dpk; belt+braces assert)
assert float(t["learning_rate"]) == 5.0e-06, t["learning_rate"]
assert int(t["episodes_per_rank_per_step"]) == 1, t["episodes_per_rank_per_step"]
assert t["actor_seed_namespace"] == "pair-seed-17", t["actor_seed_namespace"]
# harness_plan owns bank routing — the resolved refs must be exactly the two
# compiled banks (absolute, after prepare-launch substitution)
hp = t["harness_plan"]
assert hp["student_bank"], "harness_plan.student_bank empty"
assert hp["teacher_overlay_bank"], "harness_plan.teacher_overlay_bank empty"
assert hp["student_bank"] == residual, f"student_bank {hp['student_bank']} != {residual}"
assert hp["teacher_overlay_bank"] == overlay, f"teacher_overlay_bank {hp['teacher_overlay_bank']} != {overlay}"
assert hp["selected_capability_id"] == "finish_clear_pending", hp["selected_capability_id"]
# frozen schedule must be resolved to the exact exported file
assert t.get("episode_schedule") == schedule, f"episode_schedule {t.get('episode_schedule')!r} != {schedule!r}"
assert cfg["suite"]["manifest_is_authoritative"] is True
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print(f"config ready (node copy): {p} | cid: {cid} | batches: {batches} | batch_start: {t['batch_start']}"
      f" | init_adapter: {t['init_adapter']}"
      f" | aux_weight: {t['aux_weight']} | lr: {t['learning_rate']} | eprps: {t['episodes_per_rank_per_step']}"
      f" | student_bank: {hp['student_bank']}")
PYEOF
step "STAGE 4c/7 DONE"

# ------------------------------------------------------- STAGE 5: data prepare/validate (both nodes)
step "STAGE 5/7: data prepare/validate (split manifest is authoritative; absolute paths)"
python3 -m rsi.cli data prepare --config "$CFG_RUNTIME" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen')"
python3 -m rsi.cli data validate --config "$CFG_RUNTIME" | python3 -c "import json,sys; assert json.load(sys.stdin).get('ok'), 'validate'; print('  validate ok')"

# ------------------------------------------------------- STAGE 6: torchrun train
export RSI_TRAIN_RESUME=1   # cross-attempt continuation (7zk8m postmortem)
if train_valid; then
  step "STAGE 6/7 SKIPPED: valid train artifacts (batches=$BATCHES) — retry idempotency"
else
  step "STAGE 6/7: barrier + torchrun 2x8=16 ranks ($BATCHES batches from global batch 21, --bank = residual bank, harness_plan owns routing)"
  barrier_2node "$BD" || exit 1
  unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK \
        GROUP_WORLD_SIZE TORCHELASTIC_RUN_ID TORCHELASTIC_RESTART_COUNT \
        PET_MASTER_ADDR PET_MASTER_PORT PET_NNODES PET_NPROC_PER_NODE PET_NODE_RANK 2>/dev/null || true
  METRICS_DIR="$RUN_DIR/train"
  mkdir -p "$METRICS_DIR"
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
  # --bank is REQUIRED by rsi.cli train; under harness_plan the service
  # cross-checks its digest against harness_plan.student_bank and REFUSES a
  # conflict — so it must be the SAME residual bank the student rolls out
  # under.  No ADV_BANK env anywhere (asserted unset in the preflight).
  torchrun \
    --nnodes=2 --nproc_per_node=8 \
    --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
    -m rsi.cli train --config "$CFG_RUNTIME" --bank "$RESIDUAL_BANK" 2>&1 \
    | tee "/tmp/rsi_${EXPECT_CID}_n${NODE_RANK}_train_full.log" \
    | tee "$RUN_DIR/train_full_n${NODE_RANK}.log" | tail -150
  RC=${PIPESTATUS[0]}
  set -e
  kill $TAILER_PID 2>/dev/null || true
  step "training exit rc=$RC (node_rank=$NODE_RANK)"
  [ "$RC" = "0" ] || { step "FATAL: round B2 training failed rc=$RC — log: $RUN_DIR/train_full_n${NODE_RANK}.log"; exit 1; }
fi

# ------------------------------------------------------- STAGE 7: train-health (node0)
if [ "$IS_NODE0" = "1" ]; then
  # metrics_global.jsonl is RANK0-ONLY (service.py guard against multi-writer
  # line tearing); funnel keys are top-level on every line.
  step "STAGE 7/7: train-health checks (optimizer steps + §5.2 funnel + B2 identity)"
  python3 - "$EXPECT_CID" "$BATCHES" "$RSI_ROOT" << 'PYEOF'
import glob, json, sys
cid, batches, root = sys.argv[1], int(sys.argv[2]), sys.argv[3]
tr = json.load(open(f"{root}/runs/{cid}/train/train_result.json"))
assert tr.get("ok") is True, tr
assert int(tr.get("rollout_batches_done") or 0) == batches, f"rollout {tr.get('rollout_batches_done')} != {batches}"
opt = int(tr.get("optimizer_steps_done") or 0)
assert opt == batches, f"optimizer_steps_done {opt} != {batches} — skipped rollouts must NOT fill steps (plan §6)"
rnd = tr.get("round", {})
assert rnd.get("teacher_mode") == "frozen_round_start", rnd
# B2 = frozen ROUND-START teacher = base + B1 adapter snapshot: NON-empty
rsd = str(rnd.get("round_start_snapshot_digest") or "")
assert rsd and rsd != "empty", f"B2 requires a non-empty round-start snapshot digest, got {rsd!r}"
assert rnd.get("harness_plan_enabled") is True, rnd
rm = json.load(open(f"{root}/runs/{cid}/train/round_manifest.json"))
assert rm.get("role") == "B2", f"role must resolve B2 (init_adapter + harness_plan), got {rm.get('role')!r}"
assert rm.get("teacher_mode") == "frozen_round_start", rm
assert rm.get("batch_start") == 21, f"round_manifest.batch_start {rm.get('batch_start')} != 21"
iad = str(rm.get("init_adapter_digest") or "")
assert iad.startswith("f551853d"), f"round_manifest.init_adapter_digest {iad!r} does not match B1 export f551853d..."
mg = f"{root}/runs/{cid}/train/metrics_global.jsonl"
lines = []
for _l in (open(mg) if glob.glob(mg) else []):
    _l = _l.strip()
    if not _l:
        continue
    try:
        lines.append(json.loads(_l))
    except Exception:
        pass  # torn append; rank0-only writer limits this
assert lines, "no metrics_global lines"
db_max = max(float(l.get("rl_metrics", {}).get("d_bank_abs_mean", 0) or 0) for l in lines)
assert db_max > 0.0, f"NO nonzero d_bank in {len(lines)} metric lines — paired teacher signal not firing"
db_trig_max = max(float(l.get("rl_metrics", {}).get("d_bank_abs_mean_trigger", 0) or 0) for l in lines)
n_trigger_max = max(int(l.get("funnel_n_trigger", 0) or 0) for l in lines)
n_differ_max = max(int(l.get("funnel_n_views_differ", 0) or 0) for l in lines)
n_nonzero_max = max(int(l.get("funnel_n_nonzero_trigger_pairs", 0) or 0) for l in lines)
n_used_max = max(int(float(l.get("rl_metrics", {}).get("n_aux_rows_used", 0) or 0)) for l in lines)
print(f"train health OK: batches={batches} opt={opt} d_bank_max={db_max:.4g} d_bank_trig_max={db_trig_max:.4g}")
print(f"  funnel: n_trigger_max={n_trigger_max} n_views_differ_max={n_differ_max} "
      f"n_nonzero_pairs_max={n_nonzero_max} n_aux_rows_used_max={n_used_max}")
assert n_trigger_max > 0, "capability never triggered on any batch (plan §5.2 funnel order)"
assert n_used_max > 0 or n_nonzero_max > 0, "no actual aux-consuming update observed"
PYEOF
  ls -la "$RUN_DIR/train/" || true
  step "STAGE 7/7 DONE: round B2 train complete — formal eval is stage-gated (decision_dev), NOT auto-run"
fi
step "round B2 train-only entry COMPLETE (cid=$EXPECT_CID node_rank=$NODE_RANK)"
exit 0
