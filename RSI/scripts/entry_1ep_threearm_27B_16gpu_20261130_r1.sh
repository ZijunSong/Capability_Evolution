#!/bin/bash
# ALFWorld 1-epoch THREE-ARM x 27B (2026-11-30, user directive) — 16 GPUs =
# 2 nodes x 8 (CloudML multinode, the 4node32gpu-proven pattern also proven
# TODAY on this repo by the webshop_27b 16rank line).
# Arms: harnessopd / onlyopd / onlyrl — identical to the 9B entry except:
#   lr 2e-6 (r7 vcqij outcome-collapse engineering fix), bank
#   banks/alfworld_bank_adv_v1_27b (converted guidance bank — the champion veto
#   bank is structurally dead at the training port, r7 rule), and
#   episodes_per_rank_per_step=1 so 16 ranks x 1 == 8 ranks x 2 == 16
#   episodes/batch -> 42 batches = 1 epoch, identical effective batch and
#   optimizer-step count as the 9B arms.
# Multinode mechanics (bkrd9/szlwn postmortems, webshop_27b 16rank lineage):
#   (1) NODE_RANK/MASTER_ADDR injected per pod, FATAL-guarded;
#   (2) per-node /tmp runtime config copies (never concurrently mutate the
#       shared JuiceFS yaml);
#   (3) per-arm ready-marker barrier keyed on MASTER_ADDR (identical on all
#       pods of one job, unique per job) with GPU keepalive inside the wait;
#   (4) torchrun --nnodes=2 --node_rank --master_addr.
# Node roles: node0 runs the pytest gate, config assertions, train-health
# checks, the 134-task final_test eval (seeds 42/123/2024, RSI_PANEL_WORKERS=8
# on its own 8 GPUs) and the reports; node1 stages + trains + waits for the
# eval_done marker (GPU keepalive) so the platform never sees an early-exited
# pod while node0 still evals.
#   - formal: 1 arm per job -> runs/1ep_threearm_27b_<arm>_report.json; last
#     finisher merges all three into runs/1ep_threearm_27b_report.json.
#   - smoke: one job loops all 3 arms x (2-batch train + 134-task eval seed 42)
#     -> runs/1ep_threearm_27b_smoke_verdict.json (pipeline + train health only).
# Pre-registered: docs/alfworld_1ep_threearm_twomodel_20261130.md.  Never
# touches: E1/E2/M2 verdicts or artifacts, webshop line artifacts.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
MODE="${THREERARM_MODE:-formal}"
case "$MODE" in formal|smoke) ;; *) echo "FATAL: bad THREERARM_MODE=$MODE"; exit 1;; esac
if [ "$MODE" = "formal" ]; then
  ARM="${TRAINED_ARM:-}"
  case "$ARM" in harnessopd|onlyopd|onlyrl) ;; *) echo "FATAL: formal needs TRAINED_ARM=harnessopd|onlyopd|onlyrl, got '$ARM'"; exit 1;; esac
  ARMS="$ARM"; BATCHES=42; SEEDS="42 123 2024"
else
  ARMS="harnessopd onlyopd onlyrl"; BATCHES=2; SEEDS="42"
fi
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export FLA_TILELANG=0
# 27B OOM postmortem (5gpao): expandable_segments reduces allocator fragmentation
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (1ep threearm 27B mode=$MODE arms=$ARMS node_rank=${NODE_RANK:-?})"' EXIT

# top-of-entry idempotency (formal): this arm's report already recorded ->
# BOTH nodes exit 0 (symmetric, shared-FS state — a job whose pods disagree
# on the skip decision would strand one node at a rendezvous/barrier).
if [ "$MODE" = "formal" ] && [ -s "$RSI_ROOT/runs/1ep_threearm_27b_${ARM}_report.json" ] \
   && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('ok') is True" \
        "$RSI_ROOT/runs/1ep_threearm_27b_${ARM}_report.json" 2>/dev/null; then
  step "formal report already valid: runs/1ep_threearm_27b_${ARM}_report.json — idempotent skip"
  exit 0
fi

# ------------------------------------------------------- multinode env
# 4node32gpu-proven pattern: CloudML injects MASTER_ADDR (node0 IP) and a node
# index env per pod; torchrun --node_rank must be 0..1 here.
NODE_RANK="${NODE_RANK:-${PET_NODE_RANK:-${NODE_INDEX:-${NODE_NUMBER:-}}}}"
if [ -z "${NODE_RANK:-}" ]; then
  echo "FATAL: NODE_RANK is not set (each pod needs 0..1)" >&2; exit 1
fi
if [ -z "${MASTER_ADDR:-}" ]; then
  echo "FATAL: MASTER_ADDR is not set (CloudML must inject node0 IP)" >&2; exit 1
fi
: "${MASTER_PORT:=29831}"
export MASTER_ADDR NODE_RANK MASTER_PORT
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK \
      GROUP_WORLD_SIZE TORCHELASTIC_RUN_ID TORCHELASTIC_RESTART_COUNT \
      PET_MASTER_ADDR PET_MASTER_PORT PET_NNODES PET_NPROC_PER_NODE PET_NODE_RANK 2>/dev/null || true
echo "MULTINODE_ENV master_addr=${MASTER_ADDR} node_rank=${NODE_RANK} master_port=${MASTER_PORT} host=$(hostname)"
IS_NODE0="0"; [ "${NODE_RANK}" = "0" ] && IS_NODE0="1"

step "START 1ep threearm 27B mode=$MODE arms=$ARMS node_rank=$NODE_RANK"
step "host=$(hostname) uid=$(id -u)"
command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
info "python3=$(command -v python3) | torchrun=$(command -v torchrun || echo MISSING)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || echo "nvidia-smi FAILED"
export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"
# Cross-attempt resume (7zk8m postmortem 2026-12-01): a fresh platform attempt
# runs with TORCHELASTIC_RESTART_COUNT=0, so the in-service resume trigger
# (training/service.py:396) never fires and the run restarts from step 0 even
# though checkpoints sit on shared storage.  RSI_TRAIN_RESUME=1 makes every
# attempt continue from the latest step_* checkpoint instead (three NCCL
# aborts burned 7/6/18 batches this way).  Safe on first start too: with no
# checkpoint dirs present the resume block is a no-op.
export RSI_TRAIN_RESUME=1

bank_for() { case "$1" in onlyrl) echo "banks/empty";; *) echo "banks/alfworld_bank_adv_v1_27b";; esac; }
expect_for() { case "$1" in
  harnessopd) echo "0.01 official True";;
  onlyopd)    echo "0.01 zero False";;
  onlyrl)     echo "0.0 official True";;
esac; }

# ------------------------------------------------------- JuiceFS-hardened staging
_RSI_SCRIPTS_LOCAL=/tmp/rsi_1ep_threearm_27b_scripts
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
    info "staging $_s try $_try: copy mismatch/invalid — retrying"
    sleep 3
  done
  [ "$_ok" = "1" ] || { step "FATAL: staged $_s corrupted after 5 tries"; exit 1; }
done

# ------------------------------------------------------- STAGE 1: dep chain
step "STAGE 1/8: alfworld dep chain"
bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
step "STAGE 1/8 DONE: deps ready"
python3 -c "import torch; print('    torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| devices', torch.cuda.device_count())"
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

# ------------------------------------------------------- STAGE 2: pytest gate (node0 only)
if [ "$IS_NODE0" = "1" ]; then
  step "STAGE 2/8: pytest gate (node0)"
  TESTS=(
    tests/unit/test_pre_sample_boundary.py
    tests/unit/test_decision_scoring.py
    tests/unit/test_actor_seed_namespace.py
    tests/unit/test_frozen_teacher_scoring.py
    tests/unit/test_paired_advantage.py
    tests/unit/test_opd_advantage.py
    tests/unit/test_aux_family_gate.py
    tests/unit/test_teacher_runtime_parity.py
    tests/integration/test_training_updates.py
  )
  PYTEST_RC=0
  python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_1ep_threearm_27b_pytest.log || PYTEST_RC=$?
  if [ "$PYTEST_RC" != "0" ]; then
    step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started (烟测铁律)"
    tail -60 /tmp/rsi_1ep_threearm_27b_pytest.log || true
    exit 1
  fi
  step "STAGE 2/8 DONE: pytest gate green"
else
  step "STAGE 2/8 skipped on node1 (pytest runs on node0)"
fi

# ------------------------------------------------------- STAGE 3: model pre-copy (both)
step "STAGE 3/8: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/" && info "model copied: $(du -sh "$MODEL_LOCAL" | cut -f1)"
else
  info "model already staged: $(du -sh "$MODEL_LOCAL" | cut -f1)"
fi
step "STAGE 3/8 DONE"

# ------------------------------------------------------- helpers
train_valid() {  # $1=cid $2=expected batches AND optimizer steps
  [ -f "$RSI_ROOT/runs/$1/train/train_result.json" ] || return 1
  python3 -c "
import json, sys
tr = json.load(open(sys.argv[1]))
assert tr.get('ok') is True, tr
assert int(tr.get('rollout_batches_done') or 0) == int(sys.argv[2]), tr.get('rollout_batches_done')
assert int(tr.get('optimizer_steps_done') or 0) == int(sys.argv[2]), tr.get('optimizer_steps_done')
" "$RSI_ROOT/runs/$1/train/train_result.json" "$2" 2>/dev/null
}
eval_valid() {  # $1=cid — at least one valid eval artifact exists
  local f
  for f in "$RSI_ROOT/runs/$1/eval/"eval_final_test_*.json; do
    [ -f "$f" ] || continue
    eval_file_valid "$f" && return 0
  done
  return 1
}
eval_file_valid() {  # $1=eval json path — THIS file must be ok=true
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('ok') is True" "$1" 2>/dev/null
}
report_valid() {
  [ -s "$1" ] || return 1
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('ok') is True" "$1" 2>/dev/null
}
barrier_2node() {  # $1=barrier dir — per-arm, attempt-fresh, GPU keepalive
  local BD="$1"
  if [ "$IS_NODE0" = "1" ]; then
    # node0 owns the attempt namespace: a retry (same MASTER_ADDR key, new
    # hosts) must not see stale ready markers of dead pods, or node1 would
    # enter torchrun rendezvous while node0 is still staging (901s store
    # timeout, bkrd9). Recreating the dir invalidates every old marker.
    rm -rf "$BD"; mkdir -p "$BD"
    touch "$BD/.cleaned"
    touch "$BD/ready_$(hostname)"
  else
    # node1 must not write its marker before node0's clean (it would be
    # deleted): gate on the fresh .cleaned marker (node0 creates it in its
    # first seconds at this arm).
    local _i
    for _i in $(seq 1 720); do
      [ -f "$BD/.cleaned" ] && break
      python3 -c "import torch; d=torch.tensor([1.0],device='cuda:0'); d+=1" 2>/dev/null || true
      sleep 10
    done
    if [ ! -f "$BD/.cleaned" ]; then
      echo "FATAL: node0 never cleaned barrier dir $(basename "$BD") after 2h (node0 staging/pytest dead?)" >&2
      return 1
    fi
    mkdir -p "$BD"
    touch "$BD/ready_$(hostname)"
  fi
  echo "barrier[$(basename "$BD")]: wrote ready_$(hostname); waiting for 2/2 (host=$(hostname))"
  local _i _n
  for _i in $(seq 1 720); do
    # self-heal: a racing node0 rm could have consumed this node's marker
    mkdir -p "$BD"
    [ -f "$BD/ready_$(hostname)" ] || touch "$BD/ready_$(hostname)"
    _n=$(ls "$BD" 2>/dev/null | grep -c '^ready_')
    if [ "$_n" -ge 2 ]; then
      echo "barrier[$(basename "$BD")]: all 2 nodes ready after ${_i}0s"
      return 0
    fi
    python3 -c "import torch; d=torch.tensor([1.0],device='cuda:0'); d+=1" 2>/dev/null || true
    sleep 10
  done
  echo "FATAL: barrier timeout ($(basename "$BD")) — only $(ls "$BD" 2>/dev/null | grep -c '^ready_')/2 nodes ready after 2h" >&2
  return 1
}
wait_for_marker() {  # $1=marker path $2=timeout_minutes $3=label — GPU keepalive
  local MP="$1" TMO="$2" LABEL="$3"
  local _i
  for _i in $(seq 1 $((TMO * 6))); do
    if [ -f "$MP" ]; then
      echo "marker[$LABEL] present after ${_i}0s"
      return 0
    fi
    python3 -c "import torch; d=torch.tensor([1.0],device='cuda:0'); d+=1" 2>/dev/null || true
    sleep 10
  done
  echo "FATAL: marker[$LABEL] timeout after ${TMO}min: $MP" >&2
  return 1
}

# ------------------------------------------------------- per-arm pipeline
run_arm() {  # $1=arm  (executes on BOTH nodes; node roles differ inside)
  local ARM="$1"
  local SUF="" TS=$(date +%Y%m%d_%H%M%S)
  [ "$MODE" = "smoke" ] && SUF="_smoke"
  local TRAIN_CID="harnessopd_adv_alfworld_1ep27b_${ARM}${SUF}"
  # config generator (make_1ep_threearm_configs_20261130.py) names formal cids
  # with _r1 — all other artifact names stay on SUF ("")
  if [ "$MODE" = "formal" ]; then TRAIN_CID="harnessopd_adv_alfworld_1ep27b_${ARM}_r1"; fi
  local EVAL_CID="eval_1ep_threearm_27b_${ARM}${SUF}"
  local ADAPTER="$RSI_ROOT/runs/$TRAIN_CID/train/export"
  local BANK; BANK=$(bank_for "$ARM")
  local EXP; EXP=$(expect_for "$ARM")
  read -r EXP_W EXP_OUTCOME EXP_SKIP <<< "$EXP"
  local BD="$RSI_ROOT/runs/.barrier/1ep27b_${ARM}${SUF}/${MASTER_ADDR}"

  step "ARM $ARM node_rank=$NODE_RANK: train_cid=$TRAIN_CID bank=$BANK batches=$BATCHES"

  # symmetric skip decision (shared FS state): both nodes must agree, or one
  # strands the other at a barrier/rendezvous.  eval_done is touched so a
  # half-retried job can never block on a skipped arm's marker.
  if [ -s "$RSI_ROOT/runs/1ep_threearm_27b_${ARM}${SUF}_report.json" ] \
     && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('ok') is True" \
          "$RSI_ROOT/runs/1ep_threearm_27b_${ARM}${SUF}_report.json" 2>/dev/null; then
    step "ARM $ARM SKIPPED: report already valid (retry idempotency, symmetric on both nodes)"
    mkdir -p "$BD"; touch "$BD/eval_done" 2>/dev/null || true
    return 0
  fi

  # ---- STAGE 4 (both nodes): per-node /tmp config copy + fixup + assertions
  step "ARM $ARM STAGE 4/8: config fixup (per-node /tmp copy) + assertions"
  local SRC_CFG="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_1ep27b_${ARM}${SUF}.yaml"
  test -f "$SRC_CFG" || { echo "FATAL: config missing: $SRC_CFG" >&2; exit 1; }
  local CFG_RUNTIME="/tmp/rsi_cfg_1ep27b_${ARM}${SUF}_${NODE_RANK}.yaml"
  cp -f "$SRC_CFG" "$CFG_RUNTIME"
  python3 - "$CFG_RUNTIME" "$TRAIN_CID" "$BATCHES" "$EXP_W" "$EXP_OUTCOME" "$EXP_SKIP" << 'PYEOF'
import sys, yaml
p, cid, batches, w, outcome, skip = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6] == "True"
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-27B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
assert cfg["campaign_id"] == cid, f"campaign mismatch: {cfg['campaign_id']} != {cid}"
t = cfg["training"]
assert float(t["learning_rate"]) == 2.0e-06, f"27B lr must be 2e-6 (r7 fix), got {t['learning_rate']}"
assert int(t["episodes_per_rank_per_step"]) == 1, f"16 ranks need eprps=1 (16 eps/batch), got {t['episodes_per_rank_per_step']}"
assert float(t["aux_weight"]) == w, f"aux_weight {t['aux_weight']} != {w}"
assert t["outcome_advantage"] == outcome, f"outcome_advantage {t['outcome_advantage']} != {outcome}"
assert bool(t["aux_skip_zero_outcome_batches"]) == skip, f"aux_skip {t['aux_skip_zero_outcome_batches']} != {skip}"
assert int(t["max_rollout_batches"]) == batches and int(t["target_optimizer_steps"]) == batches, \
    f"dual batch keys {t['max_rollout_batches']}/{t['target_optimizer_steps']} != {batches}"
assert float(t["alpha_adv"]) == 0.05 and t["actor_seed_namespace"] == "pair-seed-17"
assert t["method"] == "harness_opd_adv_rl"
assert cfg["suite"]["manifest_is_authoritative"] is True
assert cfg["suite"]["split_manifest"].endswith("e1_alfworld_v2_confirm.json")
assert t.get("aux_task_id_prefixes") is None
for k in ("decision_dump_dir", "dump_rows_dir"):
    assert cid in t[k], f"{k} must point inside {cid}: {t[k]}"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print(f"config ready (node copy): {p} | cid: {cid} | lr: {t['learning_rate']} | eprps: {t['episodes_per_rank_per_step']} | aux_w: {w} | outcome: {outcome} | aux_skip: {skip} | batches: {batches}")
PYEOF
  # quarantine invalid prior artifacts (node0 only — one mover, no races)
  # 2026-12-01 postmortem: this archiver DEFEATS the service-level resume —
  # it moves the whole run dir (incl. step_* checkpoints) to .prev_* before
  # every job start on a partial run, so RSI_TRAIN_RESUME never finds a
  # checkpoint and every resubmission retrains from scratch (iknu3 burned a
  # full restart this way; the "deleted" step_0010 was here: .prev_TS/train/).
  # When RSI_TRAIN_RESUME=1 the operator explicitly wants continuation: keep
  # the dir in place and let training/service.py:396 resume from step_*.
  if [ "$IS_NODE0" = "1" ] && [ -z "${RSI_TRAIN_RESUME:-}" ] && [ -d "$RSI_ROOT/runs/$TRAIN_CID" ] && ! train_valid "$TRAIN_CID" "$BATCHES"; then
    mv "$RSI_ROOT/runs/$TRAIN_CID" "$RSI_ROOT/runs/${TRAIN_CID}.prev_${TS}"
    info "moved invalid prior artifacts: $TRAIN_CID -> ${TRAIN_CID}.prev_${TS}"
  fi
  step "ARM $ARM STAGE 4/8 DONE"

  # ---- STAGE 4.5 (both): kernel backend provenance probe (27B HV=48 tripwires)
  step "ARM $ARM STAGE 4.5/8: backend provenance probe"
  local VDIR="$RSI_ROOT/runs/$TRAIN_CID/train"
  mkdir -p "$VDIR"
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
info["node_rank"] = nr
info["host"] = os.uname().nodename
info["fla_tilelang_env"] = os.environ.get("FLA_TILELANG", "(unset)")
info["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
out = os.path.join(vd, f"env_versions_n{nr}_{int(time.time()*1000)}.json")
json.dump(info, open(out, "w"), indent=2)
print("  kernel backend provenance:", json.dumps(info, ensure_ascii=False)[:300])
tv = info.get("triton", ["?"])[0]
def _lt(a, b):
    try:
        return tuple(int(x) for x in str(a).split(".")[:3]) < tuple(int(x) for x in str(b).split(".")[:3])
    except Exception:
        return True
if _lt(tv, "3.7.1"):
    print(f"  FATAL: triton {tv} (< 3.7.1) is in fla's Hopper refusal range", flush=True)
    sys.exit(1)
if info.get("tilelang_spec"):
    print(f"  FATAL: tilelang still importable ({info['tilelang_spec']}) — INVALID_IMAGE state (legh5/4ddzx/5gpao)", flush=True)
    sys.exit(1)
print("  tilelang unimportable as designed — tripwires passed", flush=True)
PYVER
  local PRC=$?
  set -e
  [ "$PRC" = "0" ] || { step "FATAL: backend provenance probe failed (node_rank=$NODE_RANK) rc=$PRC"; exit 1; }
  step "ARM $ARM STAGE 4.5/8 DONE"

  # ---- STAGE 5 (both): data prepare/validate
  step "ARM $ARM STAGE 5/8: data prepare/validate"
  python3 -m rsi.cli data prepare --config "$CFG_RUNTIME" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  train prepare frozen')"
  python3 -m rsi.cli data validate --config "$CFG_RUNTIME" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  train validate ok')"
  step "ARM $ARM STAGE 5/8 DONE"

  # ---- barrier (both) then STAGE 6: train
  barrier_2node "$BD" || exit 1
  if train_valid "$TRAIN_CID" "$BATCHES"; then
    step "ARM $ARM STAGE 6/8 SKIPPED: valid train artifacts (batches=$BATCHES) — retry idempotency"
  else
    step "ARM $ARM STAGE 6/8: torchrun 2x8=16 ranks (bank=$BANK)"
    unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
    local METRICS_DIR="$RSI_ROOT/runs/$TRAIN_CID/train"
    (
      while true; do
        sleep 60
        if [ -f "$METRICS_DIR/metrics_global.jsonl" ]; then
          tail -1 "$METRICS_DIR/metrics_global.jsonl" | python3 -c "
import json,sys
try:
    d = json.loads(sys.stdin.read())
    rl = d.get('rl_metrics', {})
    print('    [metrics] step=%s mean_r=%.3f opt_done=%s d_bank=%.4g skip=%s' % (
        d.get('step'), d.get('global_reward_mean', 0), d.get('optimizer_steps_done'),
        rl.get('d_bank_abs_mean', 0), d.get('skip_reason')))
except Exception:
    pass
" 2>/dev/null
        fi
      done
    ) &
    local TAILER_PID=$!
    set +e
    torchrun \
      --nnodes=2 --nproc_per_node=8 \
      --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
      --node_rank="${NODE_RANK}" \
      --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
      -m rsi.cli train --config "$CFG_RUNTIME" --bank "$BANK" 2>&1 \
      | tee "/tmp/rsi_1ep27b_${ARM}${SUF}_n${NODE_RANK}_train_full.log" \
      | tee "$RSI_ROOT/runs/1ep_threearm_27b_${ARM}${SUF}_train_full.log" | tail -150
    local RC=${PIPESTATUS[0]}
    set -e
    kill $TAILER_PID 2>/dev/null || true
    step "ARM $ARM training exit rc=$RC (node_rank=$NODE_RANK)"
    [ "$RC" = "0" ] || { step "FATAL: arm=$ARM training failed rc=$RC — full log: $RSI_ROOT/runs/1ep_threearm_27b_${ARM}${SUF}_train_full.log"; exit 1; }
  fi
  # final summary digest (both nodes read the shared train_result.json)
  local RESULT="$RSI_ROOT/runs/$TRAIN_CID/train/train_result.json"
  if [ -f "$RESULT" ]; then
    python3 - "$RESULT" << 'PYSUM'
import json, sys, statistics
d = json.load(open(sys.argv[1]))
tr = d.get("reward_trace", [])
print("  ok:", d.get("ok"), "| opt_done:", d.get("optimizer_steps_done"),
      "| rollout_batches:", d.get("rollout_batches_done"))
print("  reward_trace n=%d mean=%.4f min=%.4f max=%.4f" % (
    len(tr), statistics.fmean(tr) if tr else 0,
    min(tr) if tr else 0, max(tr) if tr else 0))
print("  export:", (d.get("export", {}) or {}).get("adapter_digest", "(none)"))
PYSUM
  fi

  if [ "$IS_NODE0" = "1" ]; then
    # ---- STAGE 7 (node0): train-health checks + trained-adapter eval
    python3 - "$TRAIN_CID" "$BATCHES" "$ARM" << 'PYEOF'
import glob, json, sys
cid, batches, arm = sys.argv[1], int(sys.argv[2]), sys.argv[3]
tr = json.load(open(f"runs/{cid}/train/train_result.json"))
assert tr.get("ok") is True, tr
assert int(tr.get("rollout_batches_done") or 0) == batches, f"rollout {tr.get('rollout_batches_done')} != {batches}"
opt = int(tr.get("optimizer_steps_done") or 0)
assert opt == batches, f"optimizer_steps_done {opt} != {batches} (skipped batches consume rollout budget)"
mg = f"runs/{cid}/train/metrics_global.jsonl"
db, _torn = [], 0
for _l in (open(mg) if glob.glob(mg) else []):
    _l = _l.strip()
    if not _l:
        continue
    try:
        db.append(float(json.loads(_l).get("rl_metrics", {}).get("d_bank_abs_mean", 0) or 0))
    except Exception:
        _torn += 1  # multi-node append tearing; root fix = rank0-only writer (service.py)
db_max = max(db) if db else 0.0
if arm == "onlyrl":
    assert db_max == 0.0, f"onlyrl must have structurally-zero d_bank, got max={db_max}"
else:
    assert db_max > 0.0, f"bank arm {arm} shows NO nonzero d_bank in {len(db)} metric lines — signal not firing (r7 rule)"
print(f"train health OK: batches={batches} opt_steps={opt} d_bank_max={db_max:.4g} ({len(db)} lines, torn-skipped={_torn})")
PYEOF
    local RUNTIME_CFG="/tmp/rsi_1ep_threearm_27b_${ARM}${SUF}.yaml"
    export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
    python3 - "$RUNTIME_CFG" "$EVAL_CID" << PYEOF
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_alfworld_react_27b_v3.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "$EVAL_CID"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
cfg["suite"]["split_manifest"] = "$RSI_ROOT/data/splits/e1_alfworld_v2_confirm.json"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("eval cfg ready:", "$EVAL_CID", "profile:", cfg["runtime"]["profile"])
PYEOF
    python3 -m rsi.cli data prepare --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  eval prepare ok')"
    python3 -m rsi.cli data validate --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  eval validate ok')"
    RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - << 'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n = len(p.public_tasks("final_test"))
print(f"prewarm done: {time.time()-t0:.0f}s n_final_test={n}", flush=True)
assert n > 0
PY
    export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json
    export RSI_PANEL_WORKERS="${RSI_PANEL_WORKERS:-8}"
    export RSI_ALFWORLD_OUT="/tmp/rsi_alfworld_out_1ep_27b_${ARM}${SUF}"
    mkdir -p "$RSI_ALFWORLD_OUT"
    test -f "$ADAPTER/adapter.pt" || { step "FATAL: trained adapter missing: $ADAPTER"; exit 1; }
    export RSI_POLICY_ADAPTER="$ADAPTER"
    export RSI_POLICY_ADAPTER_RANK=32
    export RSI_POLICY_ADAPTER_ALPHA=64
    for SEED in $SEEDS; do
      local EF="$RSI_ROOT/runs/$EVAL_CID/eval/eval_final_test_${SEED}.json"
      if [ -f "$EF" ] && eval_file_valid "$EF"; then
        step "ARM $ARM seed $SEED eval artifact already valid — skipping (retry idempotency)"
        continue
      fi
      set +e
      step "ARM $ARM: eval seed $SEED (134 final_test, minimal harness, trained adapter, no bank)"
      python3 -m rsi.cli eval --config "$RUNTIME_CFG" --harness minimal --split final_test --seed "$SEED" \
        2>&1 | tee "/tmp/rsi_1ep27b_${ARM}${SUF}_eval_s${SEED}.log" | tail -6
      local RC=${PIPESTATUS[0]}
      set -e
      step "ARM $ARM seed $SEED eval exit rc=$RC"
      [ "$RC" = "0" ] || { step "FATAL: arm=$ARM seed=$SEED eval failed"; unset RSI_POLICY_ADAPTER; exit 1; }
    done
    unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true

    # ---- STAGE 8 (node0): collect + per-arm report
    step "ARM $ARM STAGE 8/8: collect + report"
    python3 - "$EVAL_CID" "$ARM" "$MODE" "$TRAIN_CID" "$BATCHES" "$RSI_ROOT" << 'PYEOF'
import glob, json, os, statistics, sys
eval_cid, arm, mode, train_cid, batches, root = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
base = f"{root}/runs/{eval_cid}/eval/"
rows = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    d = json.load(open(fp))
    r = d.get("result", d)
    s = r.get("suite", {})
    for dom in s.get("domains", []):
        pt = dom.get("per_task", {})
        rows.append({"file": os.path.basename(fp), "harness": d.get("harness"), "seed": d.get("seed"),
                     "n": dom.get("n"), "score": round(dom.get("score", 0), 4),
                     "nonzero": sum(1 for v in pt.values() if v > 0)})
skipped = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    d = json.load(open(fp))
    for dom_name, reason in (d.get("result", {}).get("skipped_domains", {}) or {}).items():
        skipped.append(f"{os.path.basename(fp)}: {dom_name}: {str(reason)[:120]}")
if skipped:
    print("[FATAL] skipped domains present:", *skipped, sep="\n  ", file=sys.stderr); sys.exit(1)
expect_seeds = 1 if mode == "smoke" else 3
if len(rows) != expect_seeds or any(r_["n"] == 0 for r_ in rows):
    print(f"[FATAL] hard gate failed: rows={len(rows)} (need {expect_seeds}, all n>0)", file=sys.stderr); sys.exit(1)
if rows[0]["n"] != 134:
    print(f"[FATAL] pool-size gate failed: eval ran on n={rows[0]['n']} tasks, final_test must be 134 "
          "(wrong manifest/role = uncomparable numbers)", file=sys.stderr); sys.exit(1)
scores = [r_["score"] for r_ in rows]
mean = statistics.fmean(scores)
std = statistics.stdev(scores) if len(scores) > 1 else 0.0
tr = json.load(open(f"{root}/runs/{train_cid}/train/train_result.json"))
mg = f"{root}/runs/{train_cid}/train/metrics_global.jsonl"
db = []
for _l in (open(mg) if os.path.exists(mg) else []):
    _l = _l.strip()
    if not _l:
        continue
    try:
        db.append(float(json.loads(_l).get("rl_metrics", {}).get("d_bank_abs_mean", 0) or 0))
    except Exception:
        pass  # torn line (multi-node append); rank0-only writer is the root fix
rep = {
    "ok": True, "model": "27B", "mode": mode, "arm": arm,
    "arm_definition": {"aux_weight": {"harnessopd": 0.01, "onlyopd": 0.01, "onlyrl": 0.0}[arm],
                       "outcome_advantage": {"harnessopd": "official", "onlyopd": "zero", "onlyrl": "official"}[arm],
                       "bank": None if arm == "onlyrl" else "banks/alfworld_bank_adv_v1_27b",
                       "lr": 2.0e-06, "episodes_per_rank_per_step": 1,
                       "rationale": "converted guidance bank (champion veto bank structurally dead at training port, r7 rule); lr 2e-6 = r7 outcome-collapse fix"},
    "train_cid": train_cid, "eval_cid": eval_cid,
    "train": {"ok": tr.get("ok"), "rollout_batches_done": tr.get("rollout_batches_done"),
              "optimizer_steps_done": tr.get("optimizer_steps_done"), "batches_expected": batches,
              "d_bank_abs_mean_max": max(db) if db else 0.0,
              "adapter_digest": (tr.get("export", {}) or {}).get("adapter_digest")},
    "eval": {"harness": rows[0]["harness"], "n_tasks": rows[0]["n"], "seeds": [r_["seed"] for r_ in rows],
             "per_seed": rows, "mean": round(mean, 4), "std_sample": round(std, 4)},
    "old_matrix_reference": {"note": "27B training internalization has NO prior formal value — this is the first (base 58.33% confirm / +12.5pp runtime is the only 27B reference)",
                             "source": "runs/alfworld_confirm_27b_r1_formal (runtime, not training)"},
    "provenance": {"pre_registration": "docs/alfworld_1ep_threearm_twomodel_20261130.md",
                   "eval_protocol": "runtime config from configs/rsi_alfworld_react_27b_v3.yaml, 134 final_test, minimal harness, no bank, LoRA r32/alpha64",
                   "train_seed": 17, "eval_seeds": [42, 123, 2024] if mode == "formal" else [42],
                   "multinode": "2 nodes x 8 GPUs, episodes_per_rank_per_step=1 (16 eps/batch)"},
}
out_dir = f"{root}/runs/{eval_cid}"
os.makedirs(out_dir, exist_ok=True)
with open(f"{out_dir}/trained_eval_summary.json", "w") as f:
    json.dump(rows, f, indent=1)
rp = f"{root}/runs/1ep_threearm_27b_{arm}{'_smoke' if mode == 'smoke' else ''}_report.json"
with open(rp, "w") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
for r_ in rows:
    print("seed", r_["seed"], "score=%.4f" % r_["score"], "nz=%s/%s" % (r_["nonzero"], r_["n"]))
print(f"ARM {arm} {mode}: mean={mean:.4f} std={std:.4f} over {len(rows)} seeds (n={rows[0]['n']})")
print("report:", rp)
PYEOF
    # release node1 (and future arms) — ALWAYS touched on node0, even on skip paths
    mkdir -p "$BD"; touch "$BD/eval_done"
    step "ARM $ARM STAGE 8/8 DONE (node0)"
  else
    # node1: wait for node0's eval (GPU keepalive) before any next arm / exit
    local TMO=300; [ "$MODE" = "formal" ] && TMO=360
    wait_for_marker "$BD/eval_done" "$TMO" "arm=$ARM eval_done" || exit 1
    step "ARM $ARM DONE on node1 (eval artifacts produced by node0)"
  fi
}

# ------------------------------------------------------- run arms
for A in $ARMS; do
  run_arm "$A"
done

# ------------------------------------------------------- aggregate (node0, formal only)
if [ "$IS_NODE0" = "1" ] && [ "$MODE" = "formal" ]; then
  step "AGGREGATE: try merging all three arm reports (last finisher wins)"
  python3 - << 'PYEOF'
import json, os
root = "/mnt/songzijun/Capability_Evolution/RSI/runs"
arms = {}
for arm in ("harnessopd", "onlyopd", "onlyrl"):
    p = f"{root}/1ep_threearm_27b_{arm}_report.json"
    if not os.path.exists(p):
        print(f"  aggregate: {arm} report missing — skipping merge (another arm still running)")
        raise SystemExit(0)
    d = json.load(open(p))
    if not d.get("ok"):
        print(f"  aggregate: {arm} report not ok — skipping merge")
        raise SystemExit(0)
    arms[arm] = d
def key(a):
    e = a["eval"]
    return {"mean": e["mean"], "std": e["std_sample"], "seeds": e["seeds"], "n": e["n_tasks"]}
rep = {
    "ok": True, "model": "27B", "experiment": "1-epoch three-arm comparison (fixed code, full budget, first 27B training)",
    "arms": {a: key(d) for a, d in arms.items()},
    "ordering_mean_desc": sorted(arms, key=lambda a: -arms[a]["eval"]["mean"]),
    "provenance": {"pre_registration": "docs/alfworld_1ep_threearm_twomodel_20261130.md",
                   "note": "record-only comparison; no §6.1 gates by user directive (full-budget exam)",
                   "merged_from": [f"1ep_threearm_27b_{a}_report.json" for a in arms]},
}
tmp = f"{root}/.1ep_threearm_27b_report.json.tmp"
with open(tmp, "w") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
os.replace(tmp, f"{root}/1ep_threearm_27b_report.json")
print("  aggregate written: runs/1ep_threearm_27b_report.json")
for a in sorted(arms, key=lambda a: -arms[a]["eval"]["mean"]):
    e = arms[a]["eval"]
    print(f"    {a}: {e['mean']:.4f} ± {e['std_sample']:.4f} (seeds {e['seeds']})")
PYEOF
fi

if [ "$IS_NODE0" = "1" ] && [ "$MODE" = "smoke" ]; then
  step "SMOKE VERDICT assembly"
  python3 - << 'PYEOF'
import json, os
root = "/mnt/songzijun/Capability_Evolution/RSI/runs"
checks, ok = [], True
for arm in ("harnessopd", "onlyopd", "onlyrl"):
    p = f"{root}/1ep_threearm_27b_{arm}_smoke_report.json"
    good = os.path.exists(p)
    d = json.load(open(p)) if good else {}
    tr_ok = d.get("train", {}).get("ok") is True and d.get("train", {}).get("optimizer_steps_done") == 2
    ev_ok = d.get("eval", {}).get("n_tasks") == 134 and len(d.get("eval", {}).get("seeds", [])) == 1
    db = d.get("train", {}).get("d_bank_abs_mean_max", 0.0)
    db_ok = (db > 0) if arm != "onlyrl" else (db == 0.0)
    arm_ok = good and tr_ok and ev_ok and db_ok and d.get("ok") is True
    ok = ok and arm_ok
    checks.append({"arm": arm, "report_exists": good, "train_ok_2_steps": tr_ok,
                   "eval_ok_134_1seed": ev_ok, f"d_bank_{'nonzero' if arm != 'onlyrl' else 'structural_zero'}": db_ok,
                   "d_bank_max": db, "ok": arm_ok})
    print(f"  {'PASS' if arm_ok else 'FAIL'} arm={arm} report={good} train={tr_ok} eval={ev_ok} d_bank_max={db}")
verdict = {"ok": bool(ok), "mode": "smoke", "model": "27B", "checks": checks,
           "note": "2-batch smoke on 2 nodes: pipeline + multinode rendezvous + train health only; eval scores meaningless by design",
           "provenance": {"pre_registration": "docs/alfworld_1ep_threearm_twomodel_20261130.md"}}
with open(f"{root}/1ep_threearm_27b_smoke_verdict.json", "w") as f:
    json.dump(verdict, f, indent=1, ensure_ascii=False)
print("SMOKE VERDICT:", "GREEN" if ok else "RED", "->", f"{root}/1ep_threearm_27b_smoke_verdict.json")
PYEOF
fi

step "ALL DONE node_rank=$NODE_RANK (mode=$MODE arms=$ARMS)"
echo "1ep threearm 27B END"
