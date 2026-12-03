#!/bin/bash
# ALFWorld 1-epoch THREE-ARM x 9B (2026-11-30, user directive) — 8 GPUs, 1 node.
# Arms: harnessopd (bank aux lambda=0.01 + outcome official) / onlyopd (bank aux
# lambda=0.01 + outcome_advantage=zero + aux_skip_zero_outcome_batches=false) /
# onlyrl (aux_weight=0 + outcome official, banks/empty).  All other keys
# identical (alpha_adv 0.05, seed 17 pair-seed-17, lr 5e-6, 42 batches = 1 epoch
# of the 664-task work_train pool at 16 episodes/batch).
# This is the FULL-BUDGET redo of the old-code-era matrix (T3am 53.49 /
# Only-OPD 28.85 / Only-RL 66.67, 134-task final_test) under the fixed code.
# Pre-registered: docs/alfworld_1ep_threearm_twomodel_20261130.md.  NOT gated by
# the §6.1 screening doors (user explicitly ordered the full-budget exam).
#   - formal (THREERARM_MODE=formal, TRAINED_ARM=<arm>): 1 arm per job —
#     42-batch train -> 134-task final_test x seeds 42/123/2024 (no bank at
#     eval; minimal harness; RSI_POLICY_ADAPTER inject) ->
#     runs/1ep_threearm_9b_<arm>_report.json; last finisher also merges all
#     three per-arm reports into runs/1ep_threearm_9b_report.json.
#   - smoke (THREERARM_MODE=smoke): one job loops all 3 arms x (2-batch train +
#     134-task eval seed 42) -> runs/1ep_threearm_9b_smoke_verdict.json.
#     Judges PIPELINE + train health only (d_bank nonzero for bank arms,
#     structural-zero d_bank for onlyrl, optimizer_steps_done == batches);
#     2-batch scores are meaningless by design.
# Eval protocol = the proven trained-eval template
# (entry_trained_eval_alfworld_9B_8gpu_20261127_onlyrl_r1.sh): runtime config
# from configs/rsi_alfworld_react_9b_v3.yaml + ABSOLUTE split manifest
# (e1_alfworld_v2_confirm.json, final_test=134) + provider prewarm +
# RSI_PANEL_WORKERS.  Never touches: E1/E2/M2 verdicts or artifacts.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
MODE="${THREERARM_MODE:-formal}"
case "$MODE" in formal|smoke) ;; *) echo "FATAL: bad THREERARM_MODE=$MODE"; exit 1;; esac
if [ "$MODE" = "formal" ]; then
  ARM="${TRAINED_ARM:-}"
  case "$ARM" in harnessopd|onlyopd|onlyrl) ;; *) echo "FATAL: formal needs TRAINED_ARM=harnessopd|onlyopd|onlyrl, got '$ARM'"; exit 1;; esac
  ARMS="$ARM"
  BATCHES=42
  SEEDS="42 123 2024"
else
  ARMS="harnessopd onlyopd onlyrl"
  BATCHES=2
  SEEDS="42"
fi
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export FLA_TILELANG=0
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (1ep threearm 9B mode=$MODE arms=$ARMS)"' EXIT

# top-of-entry idempotency (formal): this arm's report already recorded -> nothing to do
if [ "$MODE" = "formal" ] && [ -s "$RSI_ROOT/runs/1ep_threearm_9b_${ARM}_report.json" ] \
   && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('ok') is True" \
        "$RSI_ROOT/runs/1ep_threearm_9b_${ARM}_report.json" 2>/dev/null; then
  step "formal report already valid: runs/1ep_threearm_9b_${ARM}_report.json — idempotent skip"
  exit 0
fi

command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || echo "nvidia-smi FAILED"
export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"

# arm -> bank (9B converted guidance bank = the live E2 signal; banks/empty is
# the A0-proven empty bank so onlyrl's opd channel is structurally zero).
bank_for() { case "$1" in onlyrl) echo "banks/empty";; *) echo "banks/alfworld_bank_adv_v1";; esac; }
# arm -> expected config triple (aux_weight, outcome_advantage, aux_skip)
expect_for() { case "$1" in
  harnessopd) echo "0.01 official True";;
  onlyopd)    echo "0.01 zero False";;
  onlyrl)     echo "0.0 official True";;
esac; }

# ------------------------------------------------------- JuiceFS-hardened staging
_RSI_SCRIPTS_LOCAL=/tmp/rsi_1ep_threearm_scripts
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
step "STAGE 1/8: alfworld dep chain (mode=$MODE arms=$ARMS)"
bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
step "STAGE 1/8 DONE: deps ready"
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

# ------------------------------------------------------- STAGE 2: pytest gate
step "STAGE 2/8: pytest gate (same green set as the P0/P2 + M2 smoke)"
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
python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_1ep_threearm_pytest.log || PYTEST_RC=$?
if [ "$PYTEST_RC" != "0" ]; then
  step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started (烟测铁律)"
  tail -60 /tmp/rsi_1ep_threearm_pytest.log || true
  exit 1
fi
step "STAGE 2/8 DONE: pytest gate green"

# ------------------------------------------------------- STAGE 3: model pre-copy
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
report_valid() {  # $1=report path
  [ -s "$1" ] || return 1
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('ok') is True" "$1" 2>/dev/null
}

# ------------------------------------------------------- per-arm pipeline
run_arm() {  # $1=arm
  local ARM="$1"
  local SUF="" ARMOOD="formal"
  local TS=$(date +%Y%m%d_%H%M%S)
  if [ "$MODE" = "smoke" ]; then SUF="_smoke"; fi
  local TRAIN_CID="harnessopd_adv_alfworld_1ep9b_${ARM}${SUF}"
  # config generator (make_1ep_threearm_configs_20261130.py) names formal cids
  # with _r1 — all other artifact names stay on SUF ("")
  if [ "$MODE" = "formal" ]; then TRAIN_CID="harnessopd_adv_alfworld_1ep9b_${ARM}_r1"; fi
  local TRAIN_CFG="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_1ep9b_${ARM}${SUF}.yaml"
  local EVAL_CID="eval_1ep_threearm_9b_${ARM}${SUF}"
  local ADAPTER="$RSI_ROOT/runs/$TRAIN_CID/train/export"
  local BANK; BANK=$(bank_for "$ARM")
  local EXP; EXP=$(expect_for "$ARM")
  read -r EXP_W EXP_OUTCOME EXP_SKIP <<< "$EXP"
  local TLOG="$RSI_ROOT/runs/1ep_threearm_9b_${ARM}${SUF}_train_full.log"

  step "ARM $ARM: train_cid=$TRAIN_CID bank=$BANK expect(aux_w=$EXP_W outcome=$EXP_OUTCOME aux_skip=$EXP_SKIP) batches=$BATCHES"

  # idempotency: this arm already fully reported -> skip (single-node job, no
  # barrier to strand — asymmetric skip is safe here)
  if [ "$MODE" = "smoke" ]; then
    if report_valid "$RSI_ROOT/runs/1ep_threearm_9b_${ARM}_smoke_report.json"; then
      step "ARM $ARM SKIPPED: smoke report already valid (retry idempotency)"
      return 0
    fi
  fi

  # ---- config fixup + frozen assertions (STAGE 4, per arm) ----
  step "ARM $ARM STAGE 4/8: config fixup + assertions"
  test -f "$TRAIN_CFG" || { echo "FATAL: train config missing: $TRAIN_CFG" >&2; exit 1; }
  python3 - "$TRAIN_CFG" "$TRAIN_CID" "$BATCHES" "$EXP_W" "$EXP_OUTCOME" "$EXP_SKIP" << 'PYEOF'
import sys, yaml
p, cid, batches, w, outcome, skip = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6] == "True"
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
assert cfg["campaign_id"] == cid, f"campaign mismatch: {cfg['campaign_id']} != {cid}"
t = cfg["training"]
assert float(t["aux_weight"]) == w, f"aux_weight {t['aux_weight']} != {w}"
assert t["outcome_advantage"] == outcome, f"outcome_advantage {t['outcome_advantage']} != {outcome}"
assert bool(t["aux_skip_zero_outcome_batches"]) == skip, f"aux_skip {t['aux_skip_zero_outcome_batches']} != {skip}"
assert int(t["max_rollout_batches"]) == batches and int(t["target_optimizer_steps"]) == batches, \
    f"42-batch dual keys: {t['max_rollout_batches']}/{t['target_optimizer_steps']} != {batches}"
assert float(t["alpha_adv"]) == 0.05 and t["actor_seed_namespace"] == "pair-seed-17"
assert t["method"] == "harness_opd_adv_rl"
assert cfg["suite"]["manifest_is_authoritative"] is True
assert cfg["suite"]["split_manifest"].endswith("e1_alfworld_v2_confirm.json"), cfg["suite"]["split_manifest"]
assert t.get("aux_task_id_prefixes") is None, "M2 family gate must not leak into three-arm runs"
for k in ("decision_dump_dir", "dump_rows_dir"):
    assert cid in t[k], f"{k} must point inside {cid}: {t[k]}"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print(f"train config ready: {p} | campaign: {cid} | aux_weight: {w} | outcome: {outcome} | aux_skip: {skip} | batches: {batches}")
PYEOF
  # retry idempotency: quarantine only invalid prior artifacts of THIS arm
  if [ -d "$RSI_ROOT/runs/$TRAIN_CID" ] && ! train_valid "$TRAIN_CID" "$BATCHES"; then
    mv "$RSI_ROOT/runs/$TRAIN_CID" "$RSI_ROOT/runs/${TRAIN_CID}.prev_${TS}"
    info "moved invalid prior artifacts: $TRAIN_CID -> ${TRAIN_CID}.prev_${TS}"
  fi
  step "ARM $ARM STAGE 4/8 DONE"

  # ---- STAGE 5: data prepare/validate ----
  step "ARM $ARM STAGE 5/8: data prepare/validate"
  python3 -m rsi.cli data prepare --config "$TRAIN_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  train prepare frozen')"
  python3 -m rsi.cli data validate --config "$TRAIN_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  train validate ok')"
  step "ARM $ARM STAGE 5/8 DONE"

  # ---- STAGE 6: train ----
  if train_valid "$TRAIN_CID" "$BATCHES"; then
    step "ARM $ARM STAGE 6/8 SKIPPED: valid train artifacts (batches=$BATCHES) — retry idempotency"
  else
    step "ARM $ARM STAGE 6/8: torchrun train ($BATCHES batches, bank=$BANK)"
    unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
    METRICS_DIR="$RSI_ROOT/runs/$TRAIN_CID/train"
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
      --nnodes=1 --nproc_per_node=8 \
      --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
      --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT:-29799}" \
      -m rsi.cli train --config "$TRAIN_CFG" --bank "$BANK" 2>&1 \
      | tee "/tmp/rsi_1ep_${ARM}${SUF}_train_full.log" "$TLOG" | tail -40
    local RC=${PIPESTATUS[0]}
    set -e
    kill $TAILER_PID 2>/dev/null || true
    step "ARM $ARM training exit rc=$RC"
    [ "$RC" = "0" ] || { step "FATAL: arm=$ARM training failed rc=$RC — full log: $TLOG"; exit 1; }
  fi
  python3 - "$TRAIN_CID" "$BATCHES" "$ARM" << 'PYEOF'
import glob, json, sys
cid, batches, arm = sys.argv[1], int(sys.argv[2]), sys.argv[3]
tr = json.load(open(f"runs/{cid}/train/train_result.json"))
assert tr.get("ok") is True, tr
assert int(tr.get("rollout_batches_done") or 0) == batches, f"rollout {tr.get('rollout_batches_done')} != {batches}"
opt = int(tr.get("optimizer_steps_done") or 0)
assert opt == batches, f"optimizer_steps_done {opt} != {batches} (skipped batches consume rollout budget)"
# bank-signal health: bank arms must show a nonzero d_bank somewhere;
# onlyrl (empty bank) must be structurally zero (A0-pattern check).
mg = f"runs/{cid}/train/metrics_global.jsonl"
db, _torn = [], 0
for _l in (open(mg) if glob.glob(mg) else []):
    _l = _l.strip()
    if not _l:
        continue
    try:
        db.append(float(json.loads(_l).get("rl_metrics", {}).get("d_bank_abs_mean", 0) or 0))
    except Exception:
        _torn += 1  # torn line (multi-node append tearing); rank0-only writer is the root fix
db_max = max(db) if db else 0.0
if arm == "onlyrl":
    assert db_max == 0.0, f"onlyrl must have structurally-zero d_bank, got max={db_max}"
else:
    assert db_max > 0.0, f"bank arm {arm} shows NO nonzero d_bank in {len(db)} metric lines — signal not firing (r7 rule)"
print(f"train health OK: batches={batches} opt_steps={opt} d_bank_max={db_max:.4g} ({len(db)} lines, torn-skipped={_torn})")
PYEOF
  step "ARM $ARM STAGE 6/8 DONE: trained"

  # ---- STAGE 7: trained-adapter eval (134-task final_test, minimal, no bank) ----
  local RUNTIME_CFG="/tmp/rsi_1ep_threearm_9b_${ARM}${SUF}.yaml"
  export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
  python3 - "$RUNTIME_CFG" "$EVAL_CID" << PYEOF
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_alfworld_react_9b_v3.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "$EVAL_CID"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
# absolute split path: relative paths resolve against the /tmp cfg dir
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
  export RSI_ALFWORLD_OUT="/tmp/rsi_alfworld_out_1ep_9b_${ARM}${SUF}"
  mkdir -p "$RSI_ALFWORLD_OUT"
  test -f "$ADAPTER/adapter.pt" || { step "FATAL: trained adapter missing: $ADAPTER"; exit 1; }
  export RSI_POLICY_ADAPTER="$ADAPTER"
  export RSI_POLICY_ADAPTER_RANK=32
  export RSI_POLICY_ADAPTER_ALPHA=64
  local EVAL_RC_TOTAL=0
  for SEED in $SEEDS; do
    local EF="$RSI_ROOT/runs/$EVAL_CID/eval/eval_final_test_${SEED}.json"
    if [ -f "$EF" ] && eval_file_valid "$EF"; then
      step "ARM $ARM seed $SEED eval artifact already valid — skipping (retry idempotency)"
      continue
    fi
    set +e
    step "ARM $ARM: eval seed $SEED (134 final_test, minimal harness, trained adapter, no bank)"
    python3 -m rsi.cli eval --config "$RUNTIME_CFG" --harness minimal --split final_test --seed "$SEED" \
      2>&1 | tee "/tmp/rsi_1ep_${ARM}${SUF}_eval_s${SEED}.log" | tail -6
    local RC=${PIPESTATUS[0]}
    set -e
    step "ARM $ARM seed $SEED eval exit rc=$RC"
    [ "$RC" = "0" ] || { step "FATAL: arm=$ARM seed=$SEED eval failed"; unset RSI_POLICY_ADAPTER; exit 1; }
  done
  unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true

  # ---- collect + per-arm report (STAGE 8) ----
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
# hard gate (hipmg lineage): all seeds present, all n>0, no skipped domains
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
# old-code-era formal matrix (docs/alfworld_experiment_record_20261127.md) —
# record-only reference, NOT a gate: the whole point is whether the FIXED code
# reproduces/changes this ordering at full budget.
old_ref = {"t3am_harnessopd": 0.5349, "only_opd": 0.2885, "only_rl": 0.6667, "base_zero": 0.2071,
           "source": "docs/alfworld_experiment_record_20261127.md (OLD-code-era matrix, 134 final_test)"}
rep = {
    "ok": True, "model": "9B", "mode": mode, "arm": arm,
    "arm_definition": {"aux_weight": {"harnessopd": 0.01, "onlyopd": 0.01, "onlyrl": 0.0}[arm],
                       "outcome_advantage": {"harnessopd": "official", "onlyopd": "zero", "onlyrl": "official"}[arm],
                       "bank": None if arm == "onlyrl" else "banks/alfworld_bank_adv_v1",
                       "lambda_rationale": "0.01 = only positive dose in fixed-code screen"},
    "train_cid": train_cid, "eval_cid": eval_cid,
    "train": {"ok": tr.get("ok"), "rollout_batches_done": tr.get("rollout_batches_done"),
              "optimizer_steps_done": tr.get("optimizer_steps_done"), "batches_expected": batches,
              "d_bank_abs_mean_max": max(db) if db else 0.0,
              "adapter_digest": (tr.get("export", {}) or {}).get("adapter_digest")},
    "eval": {"harness": rows[0]["harness"], "n_tasks": rows[0]["n"], "seeds": [r_["seed"] for r_ in rows],
             "per_seed": rows, "mean": round(mean, 4), "std_sample": round(std, 4)},
    "old_matrix_reference": old_ref,
    "provenance": {"pre_registration": "docs/alfworld_1ep_threearm_twomodel_20261130.md",
                   "eval_protocol": "entry_trained_eval_alfworld_9B_8gpu_20261127_onlyrl_r1.sh (134 final_test, minimal harness, no bank, LoRA r32/alpha64)",
                   "train_seed": 17, "eval_seeds": [42, 123, 2024] if mode == "formal" else [42]},
}
out_dir = f"{root}/runs/{eval_cid}"
os.makedirs(out_dir, exist_ok=True)
with open(f"{out_dir}/trained_eval_summary.json", "w") as f:
    json.dump(rows, f, indent=1)
rp = f"{root}/runs/1ep_threearm_9b_{arm}{'_smoke' if mode == 'smoke' else ''}_report.json"
with open(rp, "w") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
for r_ in rows:
    print("seed", r_["seed"], "score=%.4f" % r_["score"], "nz=%s/%s" % (r_["nonzero"], r_["n"]))
print(f"ARM {arm} {mode}: mean={mean:.4f} std={std:.4f} over {len(rows)} seeds (n={rows[0]['n']})")
print("report:", rp)
PYEOF
  step "ARM $ARM STAGE 8/8 DONE"
}

# ------------------------------------------------------- run arms
for A in $ARMS; do
  run_arm "$A"
done

# ------------------------------------------------------- aggregate (formal only)
if [ "$MODE" = "formal" ]; then
  step "AGGREGATE: try merging all three arm reports (last finisher wins)"
  python3 - << 'PYEOF'
import json, os, statistics
root = "/mnt/songzijun/Capability_Evolution/RSI/runs"
arms = {}
for arm in ("harnessopd", "onlyopd", "onlyrl"):
    p = f"{root}/1ep_threearm_9b_{arm}_report.json"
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
    "ok": True, "model": "9B", "experiment": "1-epoch three-arm comparison (fixed code, full budget)",
    "arms": {a: key(d) for a, d in arms.items()},
    "ordering_mean_desc": sorted(arms, key=lambda a: -arms[a]["eval"]["mean"]),
    "old_matrix_reference": arms["onlyrl"]["old_matrix_reference"],
    "provenance": {"pre_registration": "docs/alfworld_1ep_threearm_twomodel_20261130.md",
                   "note": "record-only comparison; no §6.1 gates by user directive (full-budget exam)",
                   "merged_from": [f"1ep_threearm_9b_{a}_report.json" for a in arms]},
}
tmp = f"{root}/.1ep_threearm_9b_report.json.tmp"
with open(tmp, "w") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
os.replace(tmp, f"{root}/1ep_threearm_9b_report.json")
print("  aggregate written: runs/1ep_threearm_9b_report.json")
for a in sorted(arms, key=lambda a: -arms[a]["eval"]["mean"]):
    e = arms[a]["eval"]
    print(f"    {a}: {e['mean']:.4f} ± {e['std_sample']:.4f} (seeds {e['seeds']})")
PYEOF
fi

if [ "$MODE" = "smoke" ]; then
  # smoke verdict: pipeline + train health only (scores meaningless at 2 batches)
  step "SMOKE VERDICT assembly"
  python3 - << 'PYEOF'
import json, os
root = "/mnt/songzijun/Capability_Evolution/RSI/runs"
checks, ok = [], True
for arm in ("harnessopd", "onlyopd", "onlyrl"):
    p = f"{root}/1ep_threearm_9b_{arm}_smoke_report.json"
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
verdict = {"ok": bool(ok), "mode": "smoke", "model": "9B", "checks": checks,
           "note": "2-batch smoke: pipeline + train health only; eval scores are meaningless by design",
           "provenance": {"pre_registration": "docs/alfworld_1ep_threearm_twomodel_20261130.md"}}
with open(f"{root}/1ep_threearm_9b_smoke_verdict.json", "w") as f:
    json.dump(verdict, f, indent=1, ensure_ascii=False)
print("SMOKE VERDICT:", "GREEN" if ok else "RED", "->", f"{root}/1ep_threearm_9b_smoke_verdict.json")
PYEOF
fi

step "ALL DONE (mode=$MODE arms=$ARMS)"
echo "1ep threearm 9B END"
