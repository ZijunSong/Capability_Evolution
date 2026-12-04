#!/bin/bash
# ROUND B TRAIN-ONLY entry — B1 partial internalization, 9B x WebShop, 21
# optimizer steps, single node x 8 GPUs (2026-12-03, "WebShop round B — probe
# + partial internalization, Qwen3.5-9B").  NO final eval — the decision_dev
# acceptance is stage-gated separately (plan §3.3/§7, same split as the 27B
# round train entry).
#
# Derivation: mechanical skeleton (env gates, model precopy, data
# prepare/validate, OPENAI placeholder) from the freshest proven 9B WebShop
# entry scripts/entry_round_evolve_webshop9B_8gpu_20261203_r1.sh; train
# mechanical (pytest gate, config assertions, launch-config substitution,
# torchrun, RSI_TRAIN_RESUME, train-health checks) from
# scripts/entry_round_train_27B_16gpu_20261202_r1.sh, adapted to single node.
#
# DEP-CHAIN DELIBERATE DEVIATION (differs from the evolve entry's inline eval
# block): training runs the fla BACKWARD path, so the entry uses the PROVEN
# webshop TRAINING dep chain scripts/_deps_webshop_chain.sh (staged to /tmp
# with sentinel check — entry_adv_pilot_t0t2t3_8gpu_* pattern, the line that
# produced the very adapter round A references).  That chain provides what the
# inline eval block lacks and training provably needs: flash-linear-attention
# ==0.6.0, triton==3.8.0 pin + tilelang shadow-removal (canonical e2line
# block), numpy/scipy clean reinstall, JVM for pyserini.  The MILITARY RULE is
# untouched: the chain's head runs the pip need-loop BEFORE any torch import /
# CUDA probe.
#
# B1 identity (service.py _resolve_round_plan): NO init_adapter (empty
# snapshot = frozen base teacher, round_start_snapshot_digest == "empty") +
# harness_plan ON (residual rollout bank R_r + overlay guided side),
# aux_capability_gated=true, aux_weight=0.01.  Bank routing is owned by
# training.harness_plan — NO ADV_BANK env may be exported; the CLI --bank is
# still REQUIRED by rsi.cli train and must name the SAME residual bank
# (service refuses a CLI/harness_plan digest conflict).
#
# Launch config: scripts/run_round_pipeline.py prepare-launch substitutes the
# ROUND_* placeholders of the frozen source config
# configs/round_20261202/webshop_9b_roundB1.yaml (never edited) into
# runs/<cid>/launch/webshop_9b_roundB1.yaml; every rank reads the same /tmp
# copy of it.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
BATCHES=21                      # B1 = 21 optimizer steps (continues to B2 at batch 21)
EXPECT_CID="round_b1_webshop9b_20261203_r1"
# 烟测铁律 (2026-12-04): the B1 train entry had NEVER executed one step in
# this exact form (skeleton proven from the 27B round train entry, but the
# WebShop B1 wiring — launch substitution, harness_plan bank routing, funnel
# keys — is fresh).  ROUND_TRAIN_SMOKE=1 runs 2 optimizer steps under a
# SMOKE-ONLY cid so smoke artifacts can never mix into the formal run dir
# (results discipline); the formal submit stays gated on smoke green.
TRAIN_SMOKE="${ROUND_TRAIN_SMOKE:-0}"
if [ "$TRAIN_SMOKE" = "1" ]; then
  BATCHES=2
  EXPECT_CID="round_b1_webshop9b_20261203_r1_smoke"
fi
SRC_CFG="$RSI_ROOT/configs/round_20261202/webshop_9b_roundB1.yaml"
OVERLAY_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_overlay"
RESIDUAL_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_residual"
SCHEDULE="$RSI_ROOT/data/schedules/round_webshop_20261203_42batch.jsonl"
RUN_DIR="$RSI_ROOT/runs/$EXPECT_CID"
LAUNCH_DIR="$RUN_DIR/launch"
LAUNCH_CFG="$LAUNCH_DIR/webshop_9b_roundB1.yaml"
CFG_RUNTIME="/tmp/rsi_${EXPECT_CID}.yaml"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export FLA_TILELANG=0
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (round B1 train webshop9b cid=$EXPECT_CID)"' EXIT

command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
export RSI_WEBSHOP_FULL_ALLOW=1
# webshop's WebAgentTextEnv import chain instantiates OpenAI SDK at import
# time — no key kills env build with OpenAIError.  Training rollouts are
# offline; placeholder key only lets the import pass (round A evolve entry).
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
# harness_plan owns bank routing — a stale exported ADV_BANK would make the
# rollout-bank identity ambiguous (round B brief, plan §6 identity audits).
[ -z "${ADV_BANK:-}" ] || { step "FATAL: ADV_BANK is exported ('$ADV_BANK') — round B1 forbids a CLI bank env; harness_plan owns bank routing"; exit 1; }

# ------------------------------------------------------- input preflight
[ -f "$SRC_CFG" ] || { step "FATAL: source config missing: $SRC_CFG"; exit 1; }
# prepare-launch contract (scripts/run_round_pipeline.py cmd_prepare_launch):
# a placeholder present in the config AND an empty flag value is FATAL
# ("requires values for ...").  B1 has NO init adapter, so the ROUND_INIT_ADAPTER
# placeholder must NOT appear anywhere in the frozen config — express
# empty-init by omitting the key (exactly how configs/round_20261202/alfworld_27b_roundB1.yaml does it).
if grep -q 'ROUND_INIT_ADAPTER' "$SRC_CFG"; then
  step "FATAL: $SRC_CFG contains the ROUND_INIT_ADAPTER placeholder — prepare-launch FATALs on placeholder+empty --init-adapter; B1 must express no-init by omitting the key (see alfworld_27b_roundB1.yaml)"
  exit 1
fi
for _b in "$RESIDUAL_BANK" "$OVERLAY_BANK"; do
  [ -f "$_b/manifest.json" ] || { step "FATAL: compiled round bank missing manifest.json: $_b (run scripts/build_round_banks.py first — prepare-launch digests the banks)"; exit 1; }
done
[ -f "$RSI_ROOT/scripts/run_round_pipeline.py" ] || { step "FATAL: scripts/run_round_pipeline.py missing"; exit 1; }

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

step "START round B1 train cid=$EXPECT_CID batches=$BATCHES model=9B host=$(hostname)"

# ------------------------------------------------------- STAGE 1: dep chain
step "STAGE 1/7: webshop dep chain (proven TRAINING chain, staged /tmp copy)"
_RSI_SCRIPTS_LOCAL=/tmp/rsi_round_b1_webshop9b_scripts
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

# ------------------------------------------------------- STAGE 2: pytest gate
step "STAGE 2/7: pytest gate — round additions included (烟测铁律: no training on red)"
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
python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_round_b1_webshop9b_pytest.log || PYTEST_RC=$?
if [ "$PYTEST_RC" != "0" ]; then
  step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started"
  tail -60 /tmp/rsi_round_b1_webshop9b_pytest.log || true
  exit 1
fi
step "STAGE 2/7 DONE: pytest gate green"

# ------------------------------------------------------- STAGE 3: model pre-copy
step "STAGE 3/7: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/" && info "model copied: $(du -sh "$MODEL_LOCAL" | cut -f1)"
else
  info "model already staged: $(du -sh "$MODEL_LOCAL" | cut -f1)"
fi

# ------------------------------------------------------- STAGE 4: schedule + launch config + assertions
step "STAGE 4/7: export-schedule (idempotent) + prepare-launch + frozen assertions"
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
[ -f "$SCHEDULE" ] && [ "$(wc -l < "$SCHEDULE")" -gt 0 ] || { step "FATAL: schedule export produced an empty file: $SCHEDULE"; exit 1; }
if [ -s "$LAUNCH_CFG" ]; then
  info "SKIP: launch config already resolved (identity immutability) — reusing $LAUNCH_CFG"
else
  # NO --init-adapter: B1 trains from the raw base.  Safe iff the config does
  # not carry the ROUND_INIT_ADAPTER placeholder (asserted in the preflight) —
  # cmd_prepare_launch FATALs on placeholder+empty flag value.
  python3 scripts/run_round_pipeline.py prepare-launch \
    --config "$SRC_CFG" \
    --bank "$RESIDUAL_BANK" \
    --overlay "$OVERLAY_BANK" \
    --schedule "$SCHEDULE" \
    --capability-id finish_clear_pending \
    --out-dir "$LAUNCH_DIR"
fi
[ -s "$LAUNCH_CFG" ] || { step "FATAL: launch config missing after prepare-launch: $LAUNCH_CFG"; exit 1; }
# per-node /tmp copy (multinode rule 2, single-node form): every rank of THIS
# node reads the SAME /tmp file; fix model path + runs root on the copy.
cp -f "$LAUNCH_CFG" "$CFG_RUNTIME"
if [ "$TRAIN_SMOKE" = "1" ]; then
  # Smoke-only runtime rewrite — the pristine launch resolution stays in the
  # smoke run dir; the /tmp runtime copy gets: 2 optimizer steps, the smoke
  # cid, and artifact dirs under the smoke run dir, so smoke artifacts can
  # never mix into the formal run dir (results discipline).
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
python3 - "$CFG_RUNTIME" "$EXPECT_CID" "$BATCHES" "$RESIDUAL_BANK" "$OVERLAY_BANK" "$SCHEDULE" "$MODEL_LOCAL" << 'PYEOF'
import sys, yaml
p, cid, batches, residual, overlay, schedule, model_local = \
    sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]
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
assert int(t["batch_start"]) == 0, t["batch_start"]
assert int(t["episodes_per_rank_per_step"]) == 2, f"8 ranks x 2 = 16 episodes/step, got {t['episodes_per_rank_per_step']}"
assert float(t["learning_rate"]) == 1.0e-05, t["learning_rate"]
assert t["actor_seed_namespace"] == "pair-seed-17", t["actor_seed_namespace"]
# B1 = raw base: no init adapter (absent or empty, never a placeholder)
assert not t.get("init_adapter"), f"B1 must NOT carry init_adapter, got {t.get('init_adapter')!r}"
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
print(f"config ready: {p} | cid: {cid} | batches: {batches} | batch_start: {t['batch_start']}"
      f" | aux_weight: {t['aux_weight']} | lr: {t['learning_rate']} | eprps: {t['episodes_per_rank_per_step']}"
      f" | student_bank: {hp['student_bank']}")
PYEOF
step "STAGE 4/7 DONE"

# ------------------------------------------------------- STAGE 5: data prepare/validate
step "STAGE 5/7: data prepare/validate (split manifest is authoritative; absolute paths)"
python3 -m rsi.cli data prepare --config "$CFG_RUNTIME" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen')"
python3 -m rsi.cli data validate --config "$CFG_RUNTIME" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

# ------------------------------------------------------- STAGE 6: torchrun train
export RSI_TRAIN_RESUME=1   # cross-attempt continuation (7zk8m postmortem)
if train_valid; then
  step "STAGE 6/7 SKIPPED: valid train artifacts (batches=$BATCHES) — retry idempotency"
else
  step "STAGE 6/7: torchrun 1x8=8 ranks ($BATCHES batches, --bank = residual bank, harness_plan owns routing)"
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
    --nnodes=1 --nproc_per_node=8 \
    --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
    --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT:-29833}" \
    -m rsi.cli train --config "$CFG_RUNTIME" --bank "$RESIDUAL_BANK" 2>&1 \
    | tee "/tmp/rsi_${EXPECT_CID}_train_full.log" \
    | tee "$RUN_DIR/train_full.log" | tail -150
  RC=${PIPESTATUS[0]}
  set -e
  kill $TAILER_PID 2>/dev/null || true
  step "training exit rc=$RC"
  [ "$RC" = "0" ] || { step "FATAL: round B1 training failed rc=$RC — log: $RUN_DIR/train_full.log"; exit 1; }
fi

# ------------------------------------------------------- STAGE 7: train-health
# metrics_global.jsonl is RANK0-ONLY (service.py guard against multi-writer
# line tearing); funnel keys are top-level on every line:
#   funnel_n_trigger / funnel_n_views_differ / funnel_n_nonzero_trigger_pairs
#   (collector-side pre-gate); rl_metrics.n_aux_rows_used is post-gate.
step "STAGE 7/7: train-health checks (optimizer steps + §5.2 funnel)"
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
# B1 = frozen BASE teacher: empty round-start snapshot (residual-disable path)
assert rnd.get("round_start_snapshot_digest") == "empty", rnd
assert rnd.get("harness_plan_enabled") is True, rnd
rm = json.load(open(f"{root}/runs/{cid}/train/round_manifest.json"))
assert rm.get("role") == "B1", rm.get("role")
assert rm.get("teacher_mode") == "frozen_round_start", rm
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
step "STAGE 7/7 DONE: round B1 train complete — formal eval is stage-gated (decision_dev), NOT auto-run"
step "round B1 train-only entry COMPLETE (cid=$EXPECT_CID)"
