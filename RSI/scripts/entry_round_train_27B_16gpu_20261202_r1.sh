#!/bin/bash
# ROUND TRAIN-ONLY entry (2026-12-02, plan HarnessOPD_RSI_Code_and_Experiment_Plan.md §6.6).
# Derived from entry_1ep_threearm_27B_16gpu_20261130_r1.sh — SAME dependency
# chain, pytest gate, model pre-copy, config fixup, 2-node barrier, OOM
# settings, torchrun shape (2 nodes x 8), train-health checks and cross-
# attempt resume.  DIFFERENCE: NO automatic final eval — the formal eval is
# triggered separately by the stage gate decision (plan §3.3/§7).
#
# Role (env ROUND_ROLE): A | B1 | B2
#   A  — 42 steps, batch_start 0, init_adapter = M_F, harness_plan OFF,
#        CLI bank = T_A projection, teacher_sync=frozen_round_start.
#   B1 — 21 steps, batch_start 0, NO init_adapter (empty snapshot = frozen
#        base), harness_plan ON (residual rollout bank + overlay guided side).
#   B2 — 21 steps, batch_start 21 (continues B1's global numbering), init
#        adapter = accepted B1 adapter, harness_plan ON.
#
# Inputs (env):
#   ROUND_LAUNCH_CONFIG  — launch yaml produced by
#       scripts/run_round_pipeline.py prepare-launch (placeholders resolved;
#       the frozen source config under configs/round_20261202/ is never
#       edited).  The entry copies it per-node to /tmp (multinode rule 2).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
ROUND_ROLE="${ROUND_ROLE:-}"
case "$ROUND_ROLE" in A) BATCHES=42;; B1|B2) BATCHES=21;; *) echo "FATAL: ROUND_ROLE must be A|B1|B2, got '$ROUND_ROLE'"; exit 1;; esac
LAUNCH_CFG="${ROUND_LAUNCH_CONFIG:-}"
[ -n "$LAUNCH_CFG" ] && [ -f "$LAUNCH_CFG" ] || { echo "FATAL: ROUND_LAUNCH_CONFIG missing: '$LAUNCH_CFG'"; exit 1; }
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export FLA_TILELANG=0
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (round train mode=$ROUND_ROLE node_rank=${NODE_RANK:-?})"' EXIT

TRAIN_CID=$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['campaign_id'])" "$LAUNCH_CFG")
case "$ROUND_ROLE" in
  A)  EXPECT_CID="round_a_27b_20261202_r1";;
  B1) EXPECT_CID="round_b1_27b_20261202_r1";;
  B2) EXPECT_CID="round_b2_27b_20261202_r1";;
esac
[ "$TRAIN_CID" = "$EXPECT_CID" ] || { echo "FATAL: launch config campaign_id=$TRAIN_CID != expected $EXPECT_CID"; exit 1; }

# idempotency: a VALID completed train of THIS round skips symmetrically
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
step "START round train role=$ROUND_ROLE cid=$TRAIN_CID batches=$BATCHES node_rank=$NODE_RANK"
command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
export RSI_WEBSHOP_FULL_ALLOW=1

# ------------------------------------------------------- dep-chain staging
_RSI_SCRIPTS_LOCAL=/tmp/rsi_round_20261202_scripts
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
  step "STAGE 2/7: pytest gate (node0) — round additions included"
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
    tests/integration/test_training_updates.py
  )
  PYTEST_RC=0
  python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_round_20261202_pytest.log || PYTEST_RC=$?
  if [ "$PYTEST_RC" != "0" ]; then
    step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started (烟测铁律)"
    tail -60 /tmp/rsi_round_20261202_pytest.log || true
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

# ------------------------------------------------------- STAGE 4: per-node config copy + assertions
step "STAGE 4/7: config fixup (per-node /tmp copy) + role assertions"
CFG_RUNTIME="/tmp/rsi_round_20261202_${ROUND_ROLE}_n${NODE_RANK}.yaml"
cp -f "$LAUNCH_CFG" "$CFG_RUNTIME"
python3 - "$CFG_RUNTIME" "$ROUND_ROLE" "$BATCHES" << 'PYEOF'
import sys, yaml
p, role, batches = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-27B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
t = cfg["training"]
assert float(t["learning_rate"]) == 2.0e-06, f"lr must be 2e-6, got {t['learning_rate']}"
assert int(t["episodes_per_rank_per_step"]) == 1, "16 ranks x 1 episode"
assert int(t["max_rollout_batches"]) == batches and int(t["target_optimizer_steps"]) == batches
assert int(t["batch_start"]) == (0 if role != "B2" else 21), f"batch_start {t['batch_start']} wrong for {role}"
assert t["method"] == "harness_opd_adv_rl"
assert cfg["policy"]["teacher_sync"] == "frozen_round_start", cfg["policy"]["teacher_sync"]
assert float(cfg["opd"]["lambda"]) == 0.0 and float(t.get("legacy_projected_gap_weight", 0.0)) == 0.0
assert cfg["suite"]["manifest_is_authoritative"] is True
assert cfg["suite"]["split_manifest"].endswith("e1_alfworld_v2_confirm.json")
assert t["actor_seed_namespace"] == "pair-seed-17"
assert float(t["aux_weight"]) == 0.01, f"aux_weight {t['aux_weight']} != 0.01"
assert "aux_weight" in t  # WebShop missing-key class guard (service preflights too)
assert float(t["alpha_adv"]) == 0.05 and t["outcome_advantage"] == "official"
assert t["opd_normalize"] == "action_mean"
if role == "A":
    assert t.get("init_adapter") and t["init_adapter"] != "ROUND_INIT_ADAPTER", "A needs the resolved M_F adapter"
    assert "harness_plan" not in t, "A must NOT carry a harness_plan"
    assert t.get("aux_capability_gated") is False
elif role == "B1":
    assert not t.get("init_adapter"), "B1 has NO init_adapter (frozen base teacher)"
    hp = t["harness_plan"]
    assert hp["student_bank"] and hp["teacher_overlay_bank"] and hp["selected_capability_id"]
    assert hp["selected_capability_id"] == "finish_clear_pending"
    assert t.get("aux_capability_gated") is True
else:
    assert t.get("init_adapter") and t["init_adapter"] != "ROUND_INIT_ADAPTER", "B2 needs the resolved B1 adapter"
    assert int(t["batch_start"]) == 21
    hp = t["harness_plan"]
    assert hp["student_bank"] and hp["teacher_overlay_bank"] and hp["selected_capability_id"]
assert t.get("episode_schedule") and t["episode_schedule"] != "ROUND_SCHEDULE", "frozen schedule must be resolved"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print(f"config ready (node copy): {p} | role: {role} | batches: {batches} | batch_start: {t['batch_start']}")
PYEOF
step "STAGE 4/7 DONE"

# ------------------------------------------------------- STAGE 4.5: backend provenance probe
VDIR="$RSI_ROOT/runs/$TRAIN_CID/train"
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

# ------------------------------------------------------- STAGE 5: data prepare/validate
step "STAGE 5/7: data prepare/validate"
python3 -m rsi.cli data prepare --config "$CFG_RUNTIME" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen')"
python3 -m rsi.cli data validate --config "$CFG_RUNTIME" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

# ------------------------------------------------------- barrier + STAGE 6: train
BD="$RSI_ROOT/runs/.barrier/round_20261202_${ROUND_ROLE}/${MASTER_ADDR}"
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
step "STAGE 6/7: barrier + torchrun 2x8=16 ranks"
barrier_2node "$BD" || exit 1
if train_valid; then
  step "STAGE 6/7 SKIPPED: valid train artifacts — retry idempotency"
else
  unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
  METRICS_DIR="$VDIR"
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
  # CLI bank: A = T_A projection bank (legacy injection path, read from the
  # launch config's training.cli_bank); B1/B2 = the residual student bank
  # itself (service cross-checks CLI bank digest against
  # harness_plan.student_bank and refuses a conflict).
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
    | tee "/tmp/rsi_round_20261202_${ROUND_ROLE}_n${NODE_RANK}_train_full.log" \
    | tee "$RSI_ROOT/runs/round_20261202_${ROUND_ROLE}_train_full.log" | tail -150
  RC=${PIPESTATUS[0]}
  set -e
  kill $TAILER_PID 2>/dev/null || true
  step "training exit rc=$RC (node_rank=$NODE_RANK)"
  [ "$RC" = "0" ] || { step "FATAL: round $ROUND_ROLE training failed rc=$RC — log: $RSI_ROOT/runs/round_20261202_${ROUND_ROLE}_train_full.log"; exit 1; }
fi

# ------------------------------------------------------- STAGE 7: train-health (node0)
if [ "$IS_NODE0" = "1" ]; then
  step "STAGE 7/7: train-health checks"
  python3 - "$TRAIN_CID" "$BATCHES" "$ROUND_ROLE" "$RSI_ROOT" << 'PYEOF'
import glob, json, sys
cid, batches, role, root = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
tr = json.load(open(f"{root}/runs/{cid}/train/train_result.json"))
assert tr.get("ok") is True, tr
assert int(tr.get("rollout_batches_done") or 0) == batches, f"rollout {tr.get('rollout_batches_done')} != {batches}"
opt = int(tr.get("optimizer_steps_done") or 0)
assert opt == batches, f"optimizer_steps_done {opt} != {batches} — skipped rollouts must NOT fill steps (plan §6)"
rnd = tr.get("round", {})
assert rnd.get("teacher_mode") == "frozen_round_start", rnd
if role in ("A", "B2"):
    assert rnd.get("round_start_snapshot_digest") and rnd["round_start_snapshot_digest"] != "empty", rnd
else:
    assert rnd.get("round_start_snapshot_digest") == "empty", rnd
rm = json.load(open(f"{root}/runs/{cid}/train/round_manifest.json"))
assert rm.get("role") == role and rm.get("teacher_mode") == "frozen_round_start", rm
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
  step "STAGE 7/7 DONE: round $ROUND_ROLE train complete — formal eval is stage-gated, NOT auto-run"
fi
step "round $ROUND_ROLE train-only entry COMPLETE"
