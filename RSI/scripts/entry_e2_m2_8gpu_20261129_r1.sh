#!/bin/bash
# E2-M2 family-conditional aux screen (2026-11-29) — single-arm retrain + paired eval.
# Context: the λ dose ladder closed RED at all three doses (0.05 −5.21pp /
# 0.01 +6.25pp-but-truncation-FAIL / 0.005 −1.04pp), and the three-dose family
# decomposition pinned WHERE the signal helps: two_obj is the ONLY family with
# a benefit (succΔ +6@0.01, +4@0.005, truncation DOWN) while the other 5
# families show pure drag (truncation +1~+3, success flat/−1 each).  M2 applies
# the bank term to two_obj rows ONLY (aux_task_id_prefixes =
# [pick_two_obj_and_place], λ=0.01) with the |D_H| normalization UNCHANGED —
# eligible rows keep the exact per-decision weight they had under uniform
# λ=0.01.  Pre-registered: docs/e2_m2_family_conditional_lambda_20261129.md.
# §6.1 gates UNCHANGED.  A0 is NOT rerun (aux=0 + empty bank; 4th reuse of the
# same artifacts, structurally zero d_bank verified 0/3954 rows).
#   - formal: train a2(M2) 10 batches -> 788-task eval (identical enum/seeds
#     as the A0 artifact) -> mechanism-fire check + verifier -> runs/e2_m2_verdict.json
#   - smoke (E2_M2_MODE=smoke): 2 batches -> 12-task smoke panel eval of BOTH
#     arms (A0 reuses the real adapter; A2 uses the smoke-trained one) -> full
#     verifier path -> runs/e2_m2_smoke_verdict.json
# Never touches: e2_screen_verdict.json, e2_lam01/e2_lam005 verdicts, A0/A2 r1
# train dirs, eval_e2_dev_* dirs.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
MODE="${E2_M2_MODE:-formal}"
LAMBDA="${E2_LAMBDA:-0.01}"
case "$MODE" in formal|smoke) ;; *) echo "FATAL: bad E2_M2_MODE=$MODE"; exit 1;; esac
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (e2 m2 mode=$MODE)"' EXIT

if [ "$MODE" = "formal" ]; then
  TRAIN_CFG="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e2_a2_m2_r1.yaml"
  TRAIN_CID="harnessopd_adv_alfworld_e2_a2_m2_r1"
  EVAL_CFG="$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_m2_a2_r1.yaml"
  EVAL_CID="eval_e2_m2_a2_r1"
  VERDICT="$RSI_ROOT/runs/e2_m2_verdict.json"
  BATCHES=10
else
  TRAIN_CFG="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e2_a2_m2_smoke.yaml"
  TRAIN_CID="harnessopd_adv_alfworld_e2_a2_m2_smoke"
  EVAL_CFG_A0="$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_m2_a0_smoke.yaml"
  EVAL_CFG_A2="$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_m2_a2_smoke.yaml"
  VERDICT="$RSI_ROOT/runs/e2_m2_smoke_verdict.json"
  BATCHES=2
fi
A0_ADAPTER="$RSI_ROOT/runs/harnessopd_adv_alfworld_e2_a0_r1/train/export"
A2_ADAPTER="$RSI_ROOT/runs/$TRAIN_CID/train/export"
# Incident-4 defense (data prepare regenerates-on-mismatch and clobbers the live
# panel manifest in formal mode): verifier reads FROZEN canonical copies only,
# and the live files are restored from them at the end of the run.
FROZEN_PANEL="$RSI_ROOT/data/splits/frozen_panels/e2_dev_panel_96_manifest.digest_b188a57f.json"
FROZEN_PANEL_12="$RSI_ROOT/data/splits/frozen_panels/e2_27b_smoke_panel_12_manifest.digest_faee4eda.json"
LIVE_PANEL="$RSI_ROOT/data/splits/e2_dev_panel_96_manifest.json"
LIVE_PANEL_12="$RSI_ROOT/data/splits/e2_27b_smoke_panel_12_manifest.json"

# Idempotency: verdict already recorded -> nothing to do (verifier rerun is the
# only safe re-entry; artifacts are never overwritten).
if [ -f "$VERDICT" ]; then
  step "verdict exists: $VERDICT — idempotent skip"
  exit 0
fi

command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || echo "nvidia-smi FAILED"
export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"

# ------------------------------------------------------- JuiceFS-hardened staging
_RSI_SCRIPTS_LOCAL=/tmp/rsi_e2_m2_scripts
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
step "STAGE 1/8: alfworld dep chain (mode=$MODE lambda=$LAMBDA)"
bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
step "STAGE 1/8 DONE: deps ready"
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

# ------------------------------------------------------- STAGE 2: pytest gate
step "STAGE 2/8: pytest gate (same green set as the P0/P2 smoke)"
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
python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_e2_m2_pytest.log || PYTEST_RC=$?
if [ "$PYTEST_RC" != "0" ]; then
  step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started (烟测铁律)"
  tail -60 /tmp/rsi_e2_m2_pytest.log || true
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

# ------------------------------------------------------- STAGE 4: config fixup + assertions
TS=$(date +%Y%m%d_%H%M%S)
step "STAGE 4/8: config fixup + pre-registered assertions"
test -f "$TRAIN_CFG" || { echo "FATAL: train config missing: $TRAIN_CFG" >&2; exit 1; }
python3 - "$TRAIN_CFG" "$LAMBDA" "$TRAIN_CID" << 'PYEOF'
import sys, yaml
p, lam, cid = sys.argv[1], float(sys.argv[2]), sys.argv[3]
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
assert cfg["campaign_id"] == cid, f"campaign mismatch: {cfg['campaign_id']} != {cid}"
assert float(cfg["training"]["aux_weight"]) == lam, f"aux_weight != {lam}"
pf = cfg["training"].get("aux_task_id_prefixes")
assert pf == ["pick_two_obj_and_place"], (
    f"M2 must carry aux_task_id_prefixes=['pick_two_obj_and_place'], got {pf!r}"
)
for k in ("decision_dump_dir", "dump_rows_dir"):
    assert cid in cfg["training"][k], f"{k} must point inside {cid}: {cfg['training'][k]}"
assert cfg["training"]["actor_seed_namespace"] == "pair-seed-17"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print("train config ready:", p, "| campaign:", cid, "| aux_weight:", lam)
PYEOF
if [ "$MODE" = "formal" ]; then
  test -f "$EVAL_CFG" || { echo "FATAL: eval config missing: $EVAL_CFG" >&2; exit 1; }
  python3 - "$EVAL_CFG" "$EVAL_CID" << 'PYEOF'
import sys, yaml
p, cid = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
assert cfg["campaign_id"] == cid, f"campaign mismatch: {cfg['campaign_id']}"
# deliberate: NO manifest_is_authoritative — identical shape to the A0 artifact
# (788-task pool, same episode seed enumeration) for exact per-task pairing.
assert "manifest_is_authoritative" not in cfg.get("suite", {}), \
    "formal m2 eval config must NOT carry manifest_is_authoritative (A0 pairing)"
assert cfg["suite"]["split_manifest"].endswith("e2_dev_panel_96_manifest.json")
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print("eval config ready:", p, "| campaign:", cid, "| panel:", cfg["suite"]["split_manifest"])
PYEOF
else
  for ECFG in "$EVAL_CFG_A0" "$EVAL_CFG_A2"; do
    test -f "$ECFG" || { echo "FATAL: smoke eval config missing: $ECFG" >&2; exit 1; }
  done
  python3 - "$EVAL_CFG_A0" "$EVAL_CFG_A2" << 'PYEOF'
import sys, yaml
for p in sys.argv[1:]:
    cfg = yaml.safe_load(open(p))
    cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
    cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
    assert cfg["suite"]["manifest_is_authoritative"] is True, f"smoke eval must narrow to 12: {p}"
    assert cfg["suite"]["split_manifest"].endswith("e2_27b_smoke_panel_12_manifest.json"), p
    yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
    print("smoke eval config ready:", p, "| campaign:", cfg["campaign_id"])
PYEOF
fi
# quarantine ONLY this mode's own campaign dirs (never A0/A2 r1 artifacts).
# Retry idempotency: a campaign with VALID final artifacts is NOT quarantined,
# so a queue retry (maxRetryTimes=5) after a train-success/eval-failure skips
# retraining instead of burning 1.7h again.
train_valid() {  # $1=cid $2=expected_batches
  [ -f "$RSI_ROOT/runs/$1/train/train_result.json" ] || return 1
  python3 -c "import json,sys; tr=json.load(open(sys.argv[1])); assert tr.get('ok') is True and int(tr.get('rollout_batches_done') or 0)==int(sys.argv[2])" \
    "$RSI_ROOT/runs/$1/train/train_result.json" "$2" 2>/dev/null
}
eval_valid() {  # $1=cid
  local f
  for f in "$RSI_ROOT/runs/$1/eval/"eval_*.json; do
    [ -f "$f" ] || continue
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('ok') is True" "$f" 2>/dev/null && return 0
  done
  return 1
}
if [ "$MODE" = "formal" ]; then
  DIRS="$TRAIN_CID $EVAL_CID"
else
  DIRS="$TRAIN_CID eval_e2_m2_a0_smoke eval_e2_m2_a2_smoke"
fi
for CID in $DIRS; do
  if [ -d "$RSI_ROOT/runs/$CID" ]; then
    if train_valid "$CID" "$BATCHES"; then
      info "$CID has valid train artifacts (batches=$BATCHES) — NOT quarantined (retry idempotency)"
      continue
    fi
    if eval_valid "$CID"; then
      info "$CID has a valid ok=true eval artifact — NOT quarantined (retry idempotency)"
      continue
    fi
    mv "$RSI_ROOT/runs/$CID" "$RSI_ROOT/runs/${CID}.prev_${TS}"
    info "moved prior artifacts: $CID -> ${CID}.prev_${TS}"
  fi
done
# frozen canonical panel manifests: digest+count assertions (incident-4 defense)
for FP in "$FROZEN_PANEL:b188a57f:96" "$FROZEN_PANEL_12:faee4eda:12"; do
  FPATH="${FP%%:*}"; REST="${FP#*:}"; FDIG="${REST%%:*}"; FN="${REST##*:}"
  test -f "$FPATH" || { echo "FATAL: frozen panel manifest missing: $FPATH" >&2; exit 1; }
  python3 -c "
import json, sys
d = json.load(open(sys.argv[1])); m = d['manifests']['alfworld']
ids = [a for a in m['assignments'] if a['role'] == 'weight_dev'][0]['task_ids']
assert m['digest'].startswith(sys.argv[2]), f\"digest {m['digest'][:8]} != {sys.argv[2]}\"
assert len(ids) == int(sys.argv[3]), f\"n {len(ids)} != {sys.argv[3]}\"
print('  frozen panel ok:', sys.argv[1].split('/')[-1], m['digest'][:8], len(ids))
" "$FPATH" "$FDIG" "$FN" || { echo "FATAL: frozen panel manifest assertion failed: $FPATH" >&2; exit 1; }
done
step "STAGE 4/8 DONE: configs ready"

# ------------------------------------------------------- STAGE 5: data prepare
step "STAGE 5/8: data prepare/validate (train manifest + eval panel manifest)"
python3 -m rsi.cli data prepare --config "$TRAIN_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  train prepare frozen')"
python3 -m rsi.cli data validate --config "$TRAIN_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  train validate ok')"
if [ "$MODE" = "formal" ]; then EVAL_CFGS=("$EVAL_CFG"); else EVAL_CFGS=("$EVAL_CFG_A0" "$EVAL_CFG_A2"); fi
for ECFG in "${EVAL_CFGS[@]}"; do
  python3 -m rsi.cli data prepare --config "$ECFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  eval prepare ok')"
  python3 -m rsi.cli data validate --config "$ECFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  eval validate ok')"
done
step "STAGE 5/8 DONE"

# ------------------------------------------------------- STAGE 6: train A2(λ)
if train_valid "$TRAIN_CID" "$BATCHES"; then
  step "STAGE 6/8 SKIPPED: $TRAIN_CID already has valid train artifacts (batches=$BATCHES) — retry idempotency"
else
step "STAGE 6/8: torchrun train A2 lambda=$LAMBDA ($BATCHES batches, bank=alfworld_bank_adv_v1)"
unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
set +e
torchrun \
  --nnodes=1 --nproc_per_node=8 \
  --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
  --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT:-29795}" \
  -m rsi.cli train --config "$TRAIN_CFG" --bank banks/alfworld_bank_adv_v1 2>&1 \
  | tee "/tmp/rsi_e2_m2_${MODE}_train_full.log" "$RSI_ROOT/runs/e2_m2_${MODE}_train_full.log" | tail -40
RC=${PIPESTATUS[0]}
set -e
step "A2 training exit rc=$RC"
[ "$RC" = "0" ] || { step "FATAL: A2 training failed rc=$RC — full log: $RSI_ROOT/runs/e2_m2_${MODE}_train_full.log"; exit 1; }
test -f "$RSI_ROOT/runs/$TRAIN_CID/train/train_result.json" \
  || { step "FATAL: train_result.json missing after successful torchrun"; exit 1; }
fi
python3 - "$TRAIN_CID" "$BATCHES" "$LAMBDA" << 'PYEOF'
import json, sys
cid, batches, lam = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
tr = json.load(open(f"runs/{cid}/train/train_result.json"))
assert tr.get("ok") is True, tr
assert int(tr.get("rollout_batches_done") or 0) == batches, f"batches {tr.get('rollout_batches_done')} != {batches}"
print(f"train_result ok: batches={batches} (lambda={lam} asserted at config stage)")
PYEOF
step "STAGE 6/8 DONE: A2(λ=$LAMBDA) trained"

# ------------------------------------------------------- STAGE 7: parallel eval
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - << 'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n = len(p.public_tasks("weight_dev"))
print(f"prewarm done: {time.time()-t0:.0f}s n_weight_dev={n}", flush=True)
assert n > 0
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json
export RSI_PANEL_WORKERS="${RSI_PANEL_WORKERS:-8}"
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
export RSI_POLICY_ADAPTER_RANK=32
export RSI_POLICY_ADAPTER_ALPHA=64
set +e
if [ "$MODE" = "formal" ]; then
  test -f "$A2_ADAPTER/adapter.pt" || { step "FATAL: trained adapter missing: $A2_ADAPTER"; exit 1; }
  if eval_valid "$EVAL_CID"; then
    step "STAGE 7/8 SKIPPED: $EVAL_CID already has a valid ok=true eval artifact — retry idempotency"
    RC=0
  else
    export RSI_POLICY_ADAPTER="$A2_ADAPTER"
    export RSI_ALFWORLD_OUT="/tmp/rsi_alfworld_out_e2_m2_a2"
    mkdir -p "$RSI_ALFWORLD_OUT"
    step "STAGE 7/8: parallel eval A2(λ=$LAMBDA) — full weight_dev pool (A0-identical enumeration)"
    python3 -m rsi.cli eval --config "$EVAL_CFG" --harness minimal --split weight_dev --seed 42 \
      2>&1 | tee "/tmp/rsi_e2_m2_eval_a2.log" "$RSI_ROOT/runs/e2_m2_a2_eval_full.log" | tail -20
    RC=${PIPESTATUS[0]}
    step "A2 eval exit rc=$RC"
  fi
else
  test -f "$A0_ADAPTER/adapter.pt" || { step "FATAL: A0 adapter missing: $A0_ADAPTER"; exit 1; }
  test -f "$A2_ADAPTER/adapter.pt" || { step "FATAL: A2 smoke adapter missing: $A2_ADAPTER"; exit 1; }
  for ARM in a0 a2; do
    if [ "$ARM" = "a0" ]; then export RSI_POLICY_ADAPTER="$A0_ADAPTER"; EVAL="$EVAL_CFG_A0"; ECID="eval_e2_m2_a0_smoke"; \
      else export RSI_POLICY_ADAPTER="$A2_ADAPTER"; EVAL="$EVAL_CFG_A2"; ECID="eval_e2_m2_a2_smoke"; fi
    if eval_valid "$ECID"; then
      step "smoke arm=$ARM eval artifact already valid — skipping (retry idempotency)"
      continue
    fi
    export RSI_ALFWORLD_OUT="/tmp/rsi_alfworld_out_e2_m2_smoke_${ARM}"
    mkdir -p "$RSI_ALFWORLD_OUT"
    step "STAGE 7/8: parallel smoke eval arm=$ARM on 12-task panel (adapter reused from its own train export)"
    python3 -m rsi.cli eval --config "$EVAL" --harness minimal --split weight_dev --seed 42 \
      2>&1 | tee "/tmp/rsi_e2_m2_smoke_eval_${ARM}.log" "$RSI_ROOT/runs/e2_m2_smoke_eval_${ARM}.log" | tail -20
    RC=${PIPESTATUS[0]}
    step "smoke arm=$ARM eval exit rc=$RC"
    [ "$RC" = "0" ] || { step "FATAL: smoke arm=$ARM eval failed"; unset RSI_POLICY_ADAPTER; exit 1; }
  done
  unset RSI_POLICY_ADAPTER
  RC=0
fi
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
set -e
[ "$RC" = "0" ] || { step "FATAL: eval failed"; exit 1; }
step "STAGE 7/8 DONE: eval artifacts ready"

# ------------------------------------------------------- STAGE 8: verifier (inline, torch-free)
step "STAGE 8/8: pre-registered verifier -> $VERDICT"
# M2 mechanism-fire check (pre-registered PIPELINE check, not a §6.1 gate):
# the family gate must have actually fired in this run — every dumped decision
# row carries aux_family_allowed (proves the new code ran), excluded rows have
# zero d_bank, and at least one two_obj row shows a nonzero d_bank.
python3 - "$RSI_ROOT/runs/$TRAIN_CID/decisions" << 'PYEOF'
import glob, json, os, sys
d = sys.argv[1]
files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
assert files, f"FATAL: no decision dumps under {d}"
n_rows = n_fired = n_violation = 0
for fp in files:
    for line in open(fp):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        n_rows += 1
        assert "aux_family_allowed" in r, (
            f"stale code: dump lacks aux_family_allowed ({fp})"
        )
        allowed = bool(r["aux_family_allowed"])
        nonzero = abs(float(r.get("d_bank_mean") or 0.0)) > 0.0
        if not allowed and nonzero:
            n_violation += 1
        elif allowed and nonzero:
            n_fired += 1
assert n_violation == 0, f"FATAL: aux fired on {n_violation} non-two_obj rows"
assert n_fired > 0, "FATAL: no two_obj row shows nonzero d_bank — family gate did not fire"
print(f"  M2 mechanism-fire OK: {n_rows} rows, {n_fired} two_obj rows with nonzero d_bank, 0 violations")
PYEOF
# NOTE: a RED verdict is a legitimate formal RESULT (gates rejected), not a job
# failure — the verifier exits rc=1 on ok=false, so guard it out of set -e.
set +e
if [ "$MODE" = "formal" ]; then
  python3 scripts/verify_e2_screen_20261128.py --runs-root runs \
    --manifest "$FROZEN_PANEL" \
    --a0-cid eval_e2_dev_a0_r1 --a2-cid eval_e2_m2_a2_r1 \
    --a0-train-cid harnessopd_adv_alfworld_e2_a0_r1 --a2-train-cid "$TRAIN_CID" \
    --expected-tasks 96 --expected-batches 10 \
    --mode m2-formal \
    --note "M2 family-conditional aux screen (pre-registered in docs/e2_m2_family_conditional_lambda_20261129.md): bank term on two_obj rows ONLY (aux_task_id_prefixes=[pick_two_obj_and_place], lambda=0.01, |D_H| normalization unchanged — eligible rows keep the exact uniform-run weight). A0 artifacts reused from E2 (4th reuse; aux=0 is invariant). Gates identical to §6.1, no relaxation. lambda ladder verdicts untouched: runs/e2_screen_verdict.json (0.05), runs/e2_lam01_verdict.json (0.01), runs/e2_lam005_verdict.json (0.005)." \
    --out "$VERDICT"
else
  python3 scripts/verify_e2_screen_20261128.py --runs-root runs \
    --manifest "$FROZEN_PANEL_12" \
    --a0-cid eval_e2_m2_a0_smoke --a2-cid eval_e2_m2_a2_smoke \
    --a0-train-cid harnessopd_adv_alfworld_e2_a0_r1 --a2-train-cid "$TRAIN_CID" \
    --expected-tasks 12 --expected-batches 2 --a0-expected-batches 10 \
    --mode m2-smoke \
    --note "SMOKE for the M2 family-conditional aux screen: pipeline green check on the 12-task panel. A0 arm = real adapter on smoke panel; A2 = 2-batch M2 train (two_obj-only aux). 12-task gates are noise-strict (1 task = 8.3pp); judge pipeline + train-side checks + mechanism-fire." \
    --out "$VERDICT"
fi
VRC=$?
set -e
if [ "$VRC" != "0" ]; then
  step "verdict produced with ok=false (gates rejected) — recording result, job succeeds"
fi
python3 -c "import json,sys; v=json.load(open(sys.argv[1])); print('VERDICT', 'GREEN' if v['ok'] else 'RED', '| delta_pp:', round(v.get('paired',{}).get('delta_pp',0),2))" "$VERDICT"
step "STAGE 8/8 DONE"
# incident-4 hygiene: restore live panel manifests from the frozen canonical
# copies (STAGE 5 data prepare may have regenerated them in formal mode).
cp "$FROZEN_PANEL" "$LIVE_PANEL" && info "live 96-panel manifest restored from frozen copy"
cp "$FROZEN_PANEL_12" "$LIVE_PANEL_12" && info "live 12-panel manifest restored from frozen copy"
echo "e2 m2 END"
