#!/bin/bash
# ROUND B1 THREE-ARM train-only entry (2026-12-05, plan v2 §5.1/§5.2).
# Derived from entry_round_train_27B_16gpu_20261202_r1.sh — SAME dependency
# chain, pytest gate, model pre-copy, config fixup, 2-node barrier, OOM
# settings, torchrun shape (2 nodes x 8), train-health checks and cross-
# attempt resume.  DIFFERENCES (plan v2 three-arm design):
#   * per-arm launch configs derived by run_round_pipeline.py prepare-launch
#     --arm A|B|C (A = outcome-only aux_weight 0.0; B = min-teacher gap;
#     C = q-teacher gap; template default is C).
#   * formal: ONE arm per job (ROUND_ARM), 21 batches; artifacts under
#     runs/round_b1_27b_20261202_r1_arm{a,b,c}/ (per-arm campaign_id).
#   * smoke: ONE job loops all three arms sequentially (2 nodes x 8), each
#     arm on a --smoke launch config (3 batches), verifying the §5.2
#     sampled_teacher_gap plumbing end-to-end in the REAL torchrun path.
#   * train-health is arm-aware: A must show ZERO aux signal (outcome-only
#     routing, plan §6 row 5 acceptance); B must show nonzero min-teacher
#     d_bank; C must show a nonzero q-gap through the consumption gate.
#   * NO automatic final eval — the formal eval is stage-gated separately.
#
# Inputs (env):
#   ROUND_MODE            smoke | formal (default formal)
#   ROUND_LAUNCH_CONFIG   formal: the resolved per-arm launch yaml
#   ROUND_LAUNCH_CONFIGS  smoke: "pathA:pathB:pathC" (colon-separated)
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
ROUND_ROLE="B1"
ROUND_MODE="${ROUND_MODE:-formal}"
case "$ROUND_MODE" in smoke|formal) ;; *) echo "FATAL: ROUND_MODE must be smoke|formal, got '$ROUND_MODE'"; exit 1;; esac
if [ "$ROUND_MODE" = "formal" ]; then
  ROUND_ARM="${ROUND_ARM:-}"
  case "$ROUND_ARM" in A|B|C) ;; *) echo "FATAL: formal needs ROUND_ARM=A|B|C, got '$ROUND_ARM'"; exit 1;; esac
  ARMS="$ROUND_ARM"
  LAUNCH_CFG="${ROUND_LAUNCH_CONFIG:-}"
  [ -n "$LAUNCH_CFG" ] && [ -f "$LAUNCH_CFG" ] || { echo "FATAL: ROUND_LAUNCH_CONFIG missing: '$LAUNCH_CFG'"; exit 1; }
else
  ARMS="A B C"
  LAUNCH_CFG=""
fi
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export FLA_TILELANG=0
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (round b1train mode=$ROUND_MODE arms=$ARMS node_rank=${NODE_RANK:-?})"' EXIT

# per-arm campaign contract (prepare-launch --arm derives the cid suffix)
expect_cid() {
  case "$1:$2" in
    formal:A) echo "round_b1_27b_20261202_r1_arma";;
    formal:B) echo "round_b1_27b_20261202_r1_armb";;
    formal:C) echo "round_b1_27b_20261202_r1_armc";;
    smoke:A)  echo "round_b1_27b_20261202_r1_smoke_arma";;
    smoke:B)  echo "round_b1_27b_20261202_r1_smoke_armb";;
    smoke:C)  echo "round_b1_27b_20261202_r1_smoke_armc";;
    *) echo ""; return 1;;
  esac
}

# ------------------------------------------------------- multinode env
NODE_RANK="${NODE_RANK:-${PET_NODE_RANK:-${NODE_INDEX:-${NODE_NUMBER:-}}}}"
if [ -z "${NODE_RANK:-}" ]; then echo "FATAL: NODE_RANK is not set" >&2; exit 1; fi
if [ -z "${MASTER_ADDR:-}" ]; then echo "FATAL: MASTER_ADDR is not set" >&2; exit 1; fi
: "${MASTER_PORT:=29833}"
export MASTER_ADDR NODE_RANK MASTER_PORT
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK \
      GROUP_WORLD_SIZE TORCHELASTIC_RUN_ID TORCHELASTIC_RESTART_COUNT \
      PET_MASTER_ADDR PET_MASTER_PORT PET_NNODES PET_NPROC_PER_NODE PET_NODE_RANK 2>/dev/null || true
IS_NODE0="0"; [ "${NODE_RANK}" = "0" ] && IS_NODE0="1"
export RSI_TRAIN_RESUME=1   # cross-attempt continuation (7zk8m postmortem)
step "START round B1 three-arm train mode=$ROUND_MODE arms=$ARMS node_rank=$NODE_RANK"
command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
export RSI_WEBSHOP_FULL_ALLOW=1

# ------------------------------------------------------- dep-chain staging
_RSI_SCRIPTS_LOCAL=/tmp/rsi_round_b1train_20261205_scripts
mkdir -p "$_RSI_SCRIPTS_LOCAL"
for _s in _deps_alfworld_chain.sh; do
  _ok=0
  for _try in 1 2 3 4 5; do
    cp -f "$RSI_ROOT/scripts/$_s" "$_RSI_SCRIPTS_LOCAL/$_s" 2>/dev/null
    if cmp -s "$RSI_ROOT/scripts/$_s" "$_RSI_SCRIPTS_LOCAL/$_s" \
       && bash -n "$_RSI_SCRIPTS_LOCAL/$_s" \
       && grep -qF "ALFWORLD_DEPS_OK" "$_RSI_SCRIPTS_LOCAL/$_s" \
       && grep -qF "shadow-removed" "$_RSI_SCRIPTS_LOCAL/$_s"; then
      _ok=1; break
    fi
    sleep 3
  done
  [ "$_ok" = "1" ] || { step "FATAL: staged $_s corrupted after 5 tries"; exit 1; }
done

# ------------------------------------------------------- STAGE 1: deps
step "STAGE 1/7: alfworld dep chain"
bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
python3 -c "import torch; print('    torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| devices', torch.cuda.device_count())"
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

# ------------------------------------------------------- STAGE 2: pytest gate (node0)
if [ "$IS_NODE0" = "1" ]; then
  step "STAGE 2/7: pytest gate (node0) — round + sampled_teacher_gap additions included"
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
    tests/unit/test_round_artifact_validity.py
    tests/unit/test_sampled_teacher_gap.py
    tests/integration/test_training_updates.py
  )
  PYTEST_RC=0
  python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_round_b1train_20261205_pytest.log || PYTEST_RC=$?
  if [ "$PYTEST_RC" != "0" ]; then
    step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started (烟测铁律)"
    tail -60 /tmp/rsi_round_b1train_20261205_pytest.log || true
    exit 1
  fi
  step "STAGE 2/7 DONE: pytest gate green"
else
  step "STAGE 2/7 skipped on node1"
fi

# ------------------------------------------------------- STAGE 3: model pre-copy
step "STAGE 3/7: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/" && info "model copied: $(du -sh "$MODEL_LOCAL" | cut -f1)"
else
  info "model already staged: $(du -sh "$MODEL_LOCAL" | cut -f1)"
fi

# ------------------------------------------------------- STAGE 4.5: backend provenance probe (once per node)
VDIR="$RSI_ROOT/runs/round_b1_27b_20261202_r1"
mkdir -p "$VDIR"
step "STAGE 4.5/7: backend provenance probe"
set +e
python3 - "$VDIR" "$NODE_RANK" << 'PYVER'
import json, os, subprocess, sys, time
vd, nr = sys.argv[1], sys.argv[2]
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
info["node_rank"] = nr; info["host"] = os.uname().nodename
out = os.path.join(vd, f"env_versions_n{nr}_{int(time.time()*1000)}.json")
json.dump(info, open(out, "w"), indent=2)
tv = info.get("triton", ["?"])[0]
def _lt(a, b):
    try:
        return tuple(int(x) for x in str(a).split(".")[:3]) < tuple(int(x) for x in str(b).split(".")[:3])
    except Exception:
        return True
if _lt(tv, "3.7.1"):
    print(f"  FATAL: triton {tv} (< 3.7.1) in fla Hopper refusal range", flush=True); sys.exit(1)
if info.get("tilelang_spec"):
    print("  FATAL: tilelang importable — INVALID_IMAGE state", flush=True); sys.exit(1)
print("  tripwires passed", flush=True)
PYVER
PRC=$?
set -e
[ "$PRC" = "0" ] || { step "FATAL: backend probe failed rc=$PRC"; exit 1; }

# ------------------------------------------------------- STAGE 6 barrier (once, before the arm loop)
BD="$RSI_ROOT/runs/.barrier/round_b1train_20261205_${ROUND_MODE}/${MASTER_ADDR}"
barrier_2node() {
  local BD="$1"
  if [ "$IS_NODE0" = "1" ]; then
    rm -rf "$BD"; mkdir -p "$BD"; touch "$BD/.cleaned"; touch "$BD/ready_$(hostname)"
  else
    local _i
    for _i in $(seq 1 720); do
      [ -f "$BD/.cleaned" ] && break
      python3 -c "import torch; d=torch.tensor([1.0],device='cuda:0'); d+=1" 2>/dev/null || true
      sleep 10
    done
    [ -f "$BD/.cleaned" ] || { echo "FATAL: node0 never cleaned barrier after 2h" >&2; return 1; }
    mkdir -p "$BD"; touch "$BD/ready_$(hostname)"
  fi
  echo "barrier: wrote ready_$(hostname); waiting for 2/2"
  local _i _n
  for _i in $(seq 1 720); do
    mkdir -p "$BD"
    [ -f "$BD/ready_$(hostname)" ] || touch "$BD/ready_$(hostname)"
    _n=$(ls "$BD" 2>/dev/null | grep -c '^ready_')
    [ "$_n" -ge 2 ] && { echo "barrier: all 2 nodes ready after ${_i}0s"; return 0; }
    python3 -c "import torch; d=torch.tensor([1.0],device='cuda:0'); d+=1" 2>/dev/null || true
    sleep 10
  done
  echo "FATAL: barrier timeout" >&2; return 1
}
step "STAGE 6/7: barrier + torchrun 2x8=16 ranks (arm loop follows)"
barrier_2node "$BD" || exit 1

# ======================================================= per-arm loop
for ARM in $ARMS; do
  if [ "$ROUND_MODE" = "formal" ]; then
    CFG_SRC="$LAUNCH_CFG"; BATCHES=21
  else
    IFS=':' read -ra _CFG_LIST <<< "${ROUND_LAUNCH_CONFIGS:-}"
    case "$ARM" in
      A) CFG_SRC="${_CFG_LIST[0]:-}";;
      B) CFG_SRC="${_CFG_LIST[1]:-}";;
      C) CFG_SRC="${_CFG_LIST[2]:-}";;
    esac
    [ -n "$CFG_SRC" ] && [ -f "$CFG_SRC" ] || { step "FATAL: smoke ROUND_LAUNCH_CONFIGS entry for arm $ARM missing: '$CFG_SRC'"; exit 1; }
    BATCHES=$(python3 -c "import yaml,sys; t=yaml.safe_load(open(sys.argv[1]))['training']; print(int(t['target_optimizer_steps']))" "$CFG_SRC")
    [ "$BATCHES" -ge 2 ] || { step "FATAL: smoke arm $ARM budget too small: $BATCHES"; exit 1; }
  fi
  EXPECT_CID=$(expect_cid "$ROUND_MODE" "$ARM")
  TRAIN_CID=$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['campaign_id'])" "$CFG_SRC")
  [ "$TRAIN_CID" = "$EXPECT_CID" ] || { step "FATAL: arm $ARM launch campaign_id=$TRAIN_CID != expected $EXPECT_CID"; exit 1; }

  # idempotency: a VALID completed train of THIS arm skips symmetrically
  train_valid() {
    [ -f "$RSI_ROOT/runs/$TRAIN_CID/train/train_result.json" ] || return 1
    python3 -c "
import json, sys
tr = json.load(open(sys.argv[1]))
assert tr.get('ok') is True, tr
assert int(tr.get('rollout_batches_done') or 0) == int(sys.argv[2]), tr.get('rollout_batches_done')
assert int(tr.get('optimizer_steps_done') or 0) == int(sys.argv[2]), tr.get('optimizer_steps_done')
" "$RSI_ROOT/runs/$TRAIN_CID/train/train_result.json" "$BATCHES" 2>/dev/null
  }

  # ----------------------------------------------------- STAGE 4: per-arm config copy + assertions
  step "STAGE 4/7 [arm $ARM]: config fixup (per-node /tmp copy) + arm assertions"
  CFG_RUNTIME="/tmp/rsi_round_b1train_20261205_${ARM}_n${NODE_RANK}.yaml"
  cp -f "$CFG_SRC" "$CFG_RUNTIME"
  python3 - "$CFG_RUNTIME" "$ARM" "$ROUND_MODE" "$BATCHES" << 'PYEOF'
import sys, yaml
p, arm, mode, batches = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-27B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
t = cfg["training"]
assert float(t["learning_rate"]) == 2.0e-06, f"lr must be 2e-6, got {t['learning_rate']}"
assert int(t["episodes_per_rank_per_step"]) == 1, "16 ranks x 1 episode"
assert int(t["max_rollout_batches"]) == batches and int(t["target_optimizer_steps"]) == batches
assert int(t["batch_start"]) == 0, f"B1 starts at global batch 0, got {t['batch_start']}"
assert t["method"] == "harness_opd_adv_rl"
assert cfg["policy"]["teacher_sync"] == "frozen_round_start", cfg["policy"]["teacher_sync"]
assert float(cfg["opd"]["lambda"]) == 0.0 and float(t.get("legacy_projected_gap_weight", 0.0)) == 0.0
assert cfg["suite"]["manifest_is_authoritative"] is True
assert cfg["suite"]["split_manifest"].endswith("e1_alfworld_v2_confirm.json")
assert t["actor_seed_namespace"] == "pair-seed-17"
assert t.get("auxiliary_mode") == "sampled_teacher_gap", f"auxiliary_mode {t.get('auxiliary_mode')}"
assert t["harness_plan"]["train_arm"] == arm, f"train_arm {t['harness_plan']['train_arm']} != {arm}"
assert t.get("aux_capability_gated") is True
assert not t.get("init_adapter"), "B1 has NO init_adapter (frozen base teacher)"
hp = t["harness_plan"]
assert hp["student_bank"].endswith("round_b1_residual"), hp["student_bank"]
assert hp["teacher_overlay_bank"].endswith("round_b1_overlay"), hp["teacher_overlay_bank"]
assert hp["selected_capability_id"] == "finish_clear_pending"
assert "teacher_base_bank" not in hp, "B1 min teacher = student's own residual view (no override)"
if arm == "A":
    assert float(t["aux_weight"]) == 0.0, f"arm A is outcome-only, aux_weight {t['aux_weight']}"
else:
    assert float(t["aux_weight"]) == 0.01, f"arm {arm} aux_weight {t['aux_weight']} != 0.01"
assert t.get("episode_schedule") and not str(t["episode_schedule"]).startswith("ROUND_"), "frozen schedule must be resolved"
# resolve_path contract: a RELATIVE path in a /tmp runtime copy resolves
# against /tmp (config_dir), not RSI_ROOT — the 12-05 smoke death.  Refs
# reaching this entry must be absolute and exist on the shared FS.
import os
assert os.path.isabs(t["episode_schedule"]) and os.path.isfile(t["episode_schedule"]), \
    f"episode_schedule must be absolute + existing, got {t['episode_schedule']}"
for _bk in (hp["student_bank"], hp["teacher_overlay_bank"]):
    assert os.path.isabs(_bk), f"bank ref must be absolute (config-dir resolution trap), got {_bk}"
assert os.path.isabs(t["decision_dump_dir"]), "dump dir must be absolute"
assert os.path.isabs(t["dump_rows_dir"]), "rows dir must be absolute"
assert not str(t["decision_dump_dir"]).startswith("ROUND_"), f"dump dir unresolved: {t['decision_dump_dir']}"
assert not str(t["dump_rows_dir"]).startswith("ROUND_"), f"rows dir unresolved: {t['dump_rows_dir']}"
assert str(cfg["campaign_id"]).endswith(f"arm{arm.lower()}"), cfg["campaign_id"]
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print(f"config ready (node copy): {p} | arm: {arm} | mode: {mode} | batches: {batches}")
PYEOF
  step "STAGE 4/7 [arm $ARM] DONE"

  # ----------------------------------------------------- STAGE 5: data prepare/validate
  step "STAGE 5/7 [arm $ARM]: data prepare/validate"
  python3 -m rsi.cli data prepare --config "$CFG_RUNTIME" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen')"
  python3 -m rsi.cli data validate --config "$CFG_RUNTIME" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

  # ----------------------------------------------------- STAGE 6: torchrun this arm
  VDIR_ARM="$RSI_ROOT/runs/$TRAIN_CID/train"
  mkdir -p "$VDIR_ARM"
  if train_valid; then
    step "STAGE 6/7 [arm $ARM] SKIPPED: valid train artifacts — retry idempotency"
  else
    unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
    METRICS_DIR="$VDIR_ARM"
    (
      while true; do
        sleep 60
        if [ -f "$METRICS_DIR/metrics_global.jsonl" ]; then
          tail -1 "$METRICS_DIR/metrics_global.jsonl" | python3 -c "
import json,sys
try:
    d = json.loads(sys.stdin.read())
    rl = d.get('rl_metrics', {})
    print('    [metrics] step=%s mean_r=%.3f opt_done=%s arm=%s d_bank=%.4g q_gap=%.4g trigger=%s aux_used=%s skip=%s' % (
        d.get('step'), d.get('global_reward_mean', 0), d.get('optimizer_steps_done'),
        rl.get('aux_uses_min_teacher', '?'), rl.get('d_bank_abs_mean', 0), rl.get('q_gap_raw_mean', 0),
        d.get('funnel_n_trigger'), rl.get('n_aux_rows_used', rl.get('n_aux_rows_trigger')), d.get('skip_reason')))
except Exception:
    pass
" 2>/dev/null
        fi
      done
    ) &
    TAILER_PID=$!
    set +e
    # B1: the CLI bank IS the residual student bank (service cross-checks the
    # CLI bank digest against harness_plan.student_bank and refuses conflicts).
    TRAIN_BANK_ENV="${ROUND_TRAIN_BANK:-}"
    if [ -z "$TRAIN_BANK_ENV" ]; then
      TRAIN_BANK_ENV=$(python3 -c "
import sys, yaml
t = yaml.safe_load(open(sys.argv[1]))['training']
print(t.get('cli_bank') or t.get('harness_plan', {}).get('student_bank') or 'banks/empty')
" "$CFG_RUNTIME")
    fi
    info "CLI bank = $TRAIN_BANK_ENV"
    torchrun \
      --nnodes=2 --nproc_per_node=8 \
      --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
      --node_rank="${NODE_RANK}" \
      --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
      -m rsi.cli train --config "$CFG_RUNTIME" --bank "$TRAIN_BANK_ENV" 2>&1 \
      | tee "/tmp/rsi_round_b1train_20261205_${ARM}_n${NODE_RANK}_train_full.log" \
      | tee "$RSI_ROOT/runs/round_b1train_20261205_${ARM}_train_full.log" | tail -150
    RC=${PIPESTATUS[0]}
    set -e
    kill $TAILER_PID 2>/dev/null || true
    step "arm $ARM training exit rc=$RC (node_rank=$NODE_RANK)"
    [ "$RC" = "0" ] || { step "FATAL: arm $ARM training failed rc=$RC — log: $RSI_ROOT/runs/round_b1train_20261205_${ARM}_train_full.log"; exit 1; }
  fi

  # ----------------------------------------------------- STAGE 7: train-health (node0, arm-aware)
  if [ "$IS_NODE0" = "1" ]; then
    step "STAGE 7/7 [arm $ARM]: train-health checks"
    python3 - "$TRAIN_CID" "$BATCHES" "$ARM" "$RSI_ROOT" << 'PYEOF'
import glob, json, sys
cid, batches, arm, root = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
tr = json.load(open(f"{root}/runs/{cid}/train/train_result.json"))
assert tr.get("ok") is True, tr
assert int(tr.get("rollout_batches_done") or 0) == batches, f"rollout {tr.get('rollout_batches_done')} != {batches}"
opt = int(tr.get("optimizer_steps_done") or 0)
assert opt == batches, f"optimizer_steps_done {opt} != {batches} — skipped rollouts must NOT fill steps (plan §6)"
rnd = tr.get("round", {})
assert rnd.get("teacher_mode") == "frozen_round_start", rnd
assert rnd.get("round_start_snapshot_digest") == "empty", rnd  # B1: no init adapter
rm = json.load(open(f"{root}/runs/{cid}/train/round_manifest.json"))
assert rm.get("role") == "B1" and rm.get("teacher_mode") == "frozen_round_start", rm
assert rm.get("auxiliary_mode") == "sampled_teacher_gap", rm.get("auxiliary_mode")
assert str(rm.get("train_arm", "")).upper() == arm, f"round_manifest train_arm {rm.get('train_arm')} != {arm}"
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
rl = [l.get("rl_metrics", {}) for l in lines]
db_max = max(float(r.get("d_bank_abs_mean", 0) or 0) for r in rl)
n_dec_max = max(int(l.get("funnel_n_decisions", 0) or 0) for l in lines)
n_trigger_max = max(int(l.get("funnel_n_trigger", 0) or 0) for l in lines)
n_differ_max = max(int(l.get("funnel_n_views_differ", 0) or 0) for l in lines)
n_nonzero_max = max(int(l.get("funnel_n_nonzero_trigger_pairs", 0) or 0) for l in lines)
n_used_max = max(int(float(r.get("n_aux_rows_used", 0) or 0)) for r in rl)
aux_updates = max(int(l.get("optimizer_updates_with_aux", 0) or 0) for l in lines)
entered = [int(float(r.get("aux_entered_backward", 0) or 0)) for r in rl]
print(f"arm {arm} train health: batches={batches} opt={opt} d_bank_max={db_max:.4g} "
      f"n_decisions_max={n_dec_max} funnel: trig={n_trigger_max} differ={n_differ_max} "
      f"nonzero={n_nonzero_max} used={n_used_max} aux_updates={aux_updates}")
assert n_dec_max > 0, "no decisions recorded at all"
assert n_trigger_max > 0, "capability never triggered on any batch (plan v2 §5.3 funnel order)"
if arm == "A":
    assert not any(entered), "arm A must be OUTCOME-ONLY (aux_entered_backward must be 0 in every batch, plan §6 row 5)"
    assert n_used_max == 0 and aux_updates == 0, "arm A must consume no aux rows"
elif arm == "B":
    assert any(entered), "arm B aux never entered a real backward"
    assert db_max > 0.0, "arm B min-teacher gap d_bank never nonzero — sampled teacher signal not firing"
    assert all(float(r.get("aux_uses_min_teacher", 0) or 0) == 1.0 for r in rl if int(float(r.get("aux_entered_backward", 0) or 0)) == 1), \
        "arm B must consume the MIN teacher side only"
    assert aux_updates >= 1, "no optimizer update carried L_H in arm B"
elif arm == "C":
    assert any(entered), "arm C aux never entered a real backward"
    qmax = max(abs(float(r.get("q_gap_raw_mean", 0) or 0)) for r in rl)
    nz = max(float(r.get("n_nonzero_q_gap_rows", 0) or 0) for r in rl)
    assert qmax > 0.0, "arm C q-gap (lp_Tq - lp_Tmin) never nonzero — q teacher identical to min teacher?"
    assert nz >= 1.0, "arm C never saw a row with nonzero q gap through the consumption gate"
    assert aux_updates >= 1, "no optimizer update carried L_H in arm C"
print(f"arm {arm} train health OK")
PYEOF
    step "STAGE 7/7 [arm $ARM] DONE: round B1 arm $ARM train complete — formal eval is stage-gated, NOT auto-run"
  fi
done
step "round B1 three-arm train-only entry COMPLETE (mode=$ROUND_MODE arms=$ARMS)"
