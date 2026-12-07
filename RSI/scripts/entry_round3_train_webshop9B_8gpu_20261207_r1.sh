#!/bin/bash
# ROUND 3 HARNESSOPD THREE-ARM COMPARISON entry — 9B x WebShop, arms B+C
# sequential in ONE car (arm A = round 2, already formal-proven GREEN +5.73pp,
# NOT re-run; its acceptance artifacts are the A side of every comparison).
# (2026-12-07, doc webshop_round3_harnessopd_threearm_9B_20261207.md, user
# directive: "outcome能力训练有效,那我们HarnessOPD训练肯定也有效呀" -> B+C 对比拍板)
#
#   arm B — min-teacher gap: train_arm=B, aux_weight=0.01, consumes PLAIN view,
#           identity probe aux_uses_min_teacher == {1.0}
#   arm C — q-teacher gap:   train_arm=C, aux_weight=0.01, consumes GUIDED/q
#           view, identity probe aux_uses_min_teacher == {0.0}
#
# Both arms train UNDER THE SAME CHAMPION DEPLOYMENT as round 2 (student bank
# round_b0_w1_only 23e1b316, W1 veto LIVE in-loop — train where you fight),
# SAME frozen schedule window (batch_start 0, 21 steps, seed 17) so A/B/C are
# strictly comparable batch-for-batch.  Teacher = frozen_round_start bare base
# + overlay e5caf6bb; teacher_plain_bank unset (ALFWorld B1 precedent).
#
# DEPLOYMENT IS NOT CHANGED BY THIS LINE (no internalization: B1 internali-
# zation stays probe-killed; the champion candidate from round 2 is untouched).
#
# Derivation: mechanical skeleton byte-cloned from
# scripts/entry_round2_train_webshop9B_8gpu_20261206_r1.sh (round-2 = arm A,
# formal 3gdau GREEN); the per-arm substitution + arm-B/C health semantics are
# cloned from scripts/entry_round_b1train_alfworld9B_8gpu_20261205_r1.sh (the
# fmdlx formal-proven three-arm entry).  The native prepare-launch --arm flag
# is deliberately NOT used (no formal-run user yet; the manual per-arm source
# copy is the fmdlx-proven path — 军规: stay on formal-proven machinery).
# Identity keys live in the frozen template config
# configs/round_20261202/webshop_9b_round3.yaml (train_arm: ROUND_TRAIN_ARM
# placeholder; aux_weight 0.01 template default; entry substitutes per arm).
# NO final eval — acceptance is stage-gated separately (doc §三).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
BATCHES=21                      # round 3 = 21 optimizer steps per arm (same frozen window as round 2)
CID_BASE="round3_webshop9b_20261207_r1"
# 烟测铁律: the arm-B/C wiring (teacher-gap consumption under champion bank)
# has NEVER executed one step — ROUND_TRAIN_SMOKE=1 runs 2 optimizer steps per
# arm under SMOKE-ONLY cids (..._smoke_armB / _smoke_armC).
TRAIN_SMOKE="${ROUND_TRAIN_SMOKE:-0}"
if [ "$TRAIN_SMOKE" = "1" ]; then
  BATCHES=2
  CID_BASE="round3_webshop9b_20261207_r1_smoke"
fi
SRC_CFG="$RSI_ROOT/configs/round_20261202/webshop_9b_round3.yaml"
OVERLAY_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_overlay"
STUDENT_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b0_w1_only"
SCHEDULE="$RSI_ROOT/data/schedules/round_webshop_20261203_42batch.jsonl"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export FLA_TILELANG=0
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (round3 train webshop9b base cid=$CID_BASE smoke=$TRAIN_SMOKE)"' EXIT

command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
# harness_plan owns bank routing — a stale exported ADV_BANK would make the
# rollout-bank identity ambiguous (round B brief, plan §6 identity audits).
[ -z "${ADV_BANK:-}" ] || { step "FATAL: ADV_BANK is exported ('$ADV_BANK') — round B1 forbids a CLI bank env; harness_plan owns bank routing"; exit 1; }

# ------------------------------------------------------- input preflight
[ -f "$SRC_CFG" ] || { step "FATAL: source config missing: $SRC_CFG"; exit 1; }
# template sanity: the round-3 template must carry the arm placeholder (the
# entry substitutes it per arm — prepare-launch never sees it) and the B/C
# aux default; it must NOT carry ROUND_INIT_ADAPTER (prepare-launch FATALs on
# placeholder+empty flag; B1 expresses no-init by omitting the key).
grep -q 'ROUND_TRAIN_ARM' "$SRC_CFG" || { step "FATAL: $SRC_CFG missing ROUND_TRAIN_ARM placeholder (entry substitutes it per arm)"; exit 1; }
grep -q 'ROUND_INIT_ADAPTER' "$SRC_CFG" && { step "FATAL: $SRC_CFG carries ROUND_INIT_ADAPTER — no-init must be expressed by omitting the key"; exit 1; }
# NOTE: the yaml-importing template-sanity heredoc moved AFTER STAGE 1 — the
# base pod image python3 has NO PyYAML; only the dep chain installs it
# (kxmhz smoke postmortem 12-07: yaml import before STAGE 1 = instant death).
for _b in "$STUDENT_BANK" "$OVERLAY_BANK"; do
  [ -f "$_b/manifest.json" ] || { step "FATAL: compiled round bank missing manifest.json: $_b"; exit 1; }
done
# deployment pin (both arms): the student rollout bank IS the champion bank
python3 - "$STUDENT_BANK" << 'PYEOF'
import sys
sys.path.insert(0, "/mnt/songzijun/Capability_Evolution/RSI/src")
from rsi.harness.loader import load_bank_ref
got = load_bank_ref(sys.argv[1]).bank_digest[:8]
assert got == "23e1b316", f"student bank digest {got} != champion 23e1b316 (round_b0_w1_only)"
print(f"  student bank identity PIN OK: {got} (round_b0_w1_only champion)")
PYEOF
[ -f "$RSI_ROOT/scripts/run_round_pipeline.py" ] || { step "FATAL: scripts/run_round_pipeline.py missing"; exit 1; }

step "START round3 train cid_base=$CID_BASE batches=$BATCHES arms=B,C model=9B host=$(hostname)"

# ------------------------------------------------------- STAGE 1: dep chain
step "STAGE 1/8: webshop dep chain (proven TRAINING chain, staged /tmp copy)"
_RSI_SCRIPTS_LOCAL=/tmp/rsi_round3_webshop9b_scripts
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

# template sanity (yaml heredoc — AFTER dep chain: pod python3 has no PyYAML
# until _deps_webshop_chain.sh installs it; kxmhz postmortem 12-07)
python3 - "$SRC_CFG" << 'PYEOF'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
t = cfg["training"]
assert t["harness_plan"]["train_arm"] == "ROUND_TRAIN_ARM", "template train_arm must be the placeholder"
assert float(t["aux_weight"]) == 0.01, f"template aux_weight {t['aux_weight']} != 0.01 (arms B/C consume the teacher gap)"
assert t.get("auxiliary_mode") == "sampled_teacher_gap", t.get("auxiliary_mode")
assert float(t["learning_rate"]) == 1.0e-05 and int(t["episodes_per_rank_per_step"]) == 2
print(f"  round-3 template sanity OK: aux={t['aux_weight']} mode={t['auxiliary_mode']} train_arm=placeholder")
PYEOF

# ------------------------------------------------------- STAGE 2: pytest gate
step "STAGE 2/8: pytest gate (烟测铁律: no training on red)"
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
python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_round3_webshop9b_pytest.log || PYTEST_RC=$?
if [ "$PYTEST_RC" != "0" ]; then
  step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started"
  tail -60 /tmp/rsi_round3_webshop9b_pytest.log || true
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

# ------------------------------------------------------- STAGE 4: schedule export (shared, idempotent)
step "STAGE 4/8: export-schedule (idempotent, frozen 42-batch window shared with round 2)"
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

# ------------------------------------------------------- STAGE 5-7 per arm (fmdlx-proven manual substitution path)
train_arm() {
  local ARM="$1"          # B | C
  local AUX_W="0.01"      # arms B/C consume the teacher gap (service.py:333 contract)
  local ARM_PORT="$2"     # per-arm torchrun master port
  local CID="${CID_BASE}_arm${ARM}"
  local OUT_ARM="$RSI_ROOT/runs/$CID"
  local LAUNCH_DIR="$OUT_ARM/launch"
  local SRC_ARM="/tmp/rsi_round3_webshop9b_arm${ARM}_src.yaml"
  local CFG_RUNTIME="/tmp/rsi_${CID}.yaml"

  step "---- ARM $ARM: cid=$CID aux_weight=$AUX_W batches=$BATCHES ----"
  mkdir -p "$OUT_ARM" "$LAUNCH_DIR"

  # per-arm source copy (fmdlx pattern): substitute the arm identity keys HERE
  # (prepare-launch only resolves the 5 standard ROUND_* placeholders; train_arm
  # / campaign / dump dirs are the entry's job — never silently).
  python3 - "$SRC_CFG" "$SRC_ARM" "$CID" "$ARM" "$AUX_W" "$OUT_ARM" "$MODEL_LOCAL" <<'PY'
import sys, yaml
src, dst, cid, arm, aux_w, out_arm, model_local = sys.argv[1:8]
cfg = yaml.safe_load(open(src))
cfg["policy"]["model_path"] = model_local
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
cfg["campaign_id"] = cid
t = cfg["training"]
t["aux_weight"] = float(aux_w)
t["harness_plan"]["train_arm"] = arm
# dump dirs FIRST (fttds postmortem: overwrite before any placeholder asserts)
t["decision_dump_dir"] = f"{out_arm}/dump/decisions"
t["dump_rows_dir"] = f"{out_arm}/dump/rows"
_s = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
assert "ROUND_TRAIN_ARM" not in _s, "ROUND_TRAIN_ARM still present after substitution"
assert arm in ("B", "C"), f"round-3 runs arms B/C only, got {arm}"
assert float(t["aux_weight"]) > 0.0, "arms B/C must consume the teacher gap (service.py:333)"
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False, allow_unicode=True)
print(f"arm {arm} source copy: cid={cid} train_arm={arm} aux_weight={t['aux_weight']} dumps={out_arm}/dump")
PY
  [ -f "$SRC_ARM" ] || { step "FATAL: arm $ARM source copy missing"; exit 1; }

  # prepare-launch: resolves banks/schedule/capability + optimizer budget
  # (--batches is fmdlx-formal-proven; k5gjf postmortem: budget must ride the
  # launch copy, not a post-hoc rewrite)
  python3 scripts/run_round_pipeline.py prepare-launch \
    --config "$SRC_ARM" \
    --bank "$STUDENT_BANK" \
    --overlay "$OVERLAY_BANK" \
    --schedule "$SCHEDULE" \
    --capability-id finish_clear_pending \
    --batches "$BATCHES" \
    --out-dir "$LAUNCH_DIR" || { step "FATAL: prepare-launch failed for arm $ARM"; exit 1; }
  LAUNCH_CFG="$LAUNCH_DIR/$(basename "$SRC_ARM")"

  # runtime copy + identity assertions (per arm, service contract mirrored)
  cp -f "$LAUNCH_CFG" "$CFG_RUNTIME"
  python3 - "$CFG_RUNTIME" "$ARM" "$AUX_W" "$BATCHES" "$SCHEDULE" "$CID" "$STUDENT_BANK" "$OVERLAY_BANK" "$MODEL_LOCAL" <<'PY'
import sys, yaml
p, arm, aux_w, batches, sched, cid, student_bank, overlay, model_local = sys.argv[1:10]
aux_w, batches = float(aux_w), int(batches)
cfg = yaml.safe_load(open(p))
assert cfg["campaign_id"] == cid, f"campaign_id {cfg['campaign_id']} != {cid}"
assert int(cfg["seed"]) == 17, cfg["seed"]
t = cfg["training"]
assert t["method"] == "harness_opd_adv_rl" and t["backend"] == "hf_reference"
assert "aux_weight" in t and float(t["aux_weight"]) == aux_w, (t.get("aux_weight"), aux_w)
assert t.get("auxiliary_mode") == "sampled_teacher_gap", t.get("auxiliary_mode")
assert int(t["target_optimizer_steps"]) == batches and int(t["max_rollout_batches"]) == batches
assert int(t["batch_start"]) == 0, t["batch_start"]
assert int(t["episodes_per_rank_per_step"]) == 2, "8 ranks x 2 = 16 eps/step"
assert float(t["learning_rate"]) == 1.0e-05, t["learning_rate"]
assert t["actor_seed_namespace"] == "pair-seed-17", t.get("actor_seed_namespace")
assert not t.get("init_adapter"), f"round-3 must NOT carry init_adapter, got {t.get('init_adapter')!r}"
hp = t["harness_plan"]
assert hp["train_arm"] == arm, (hp.get("train_arm"), arm)
assert hp["selected_capability_id"] == "finish_clear_pending", hp.get("selected_capability_id")
assert hp["student_bank"] == student_bank and "round_b0_w1_only" in hp["student_bank"], hp["student_bank"]
assert hp["teacher_overlay_bank"] == overlay, hp["teacher_overlay_bank"]
assert not hp.get("teacher_base_bank"), "teacher_base_bank stays unset (frozen base teacher)"
assert t["episode_schedule"] == sched and "ROUND_SCHEDULE" not in t["episode_schedule"]
_txt = open(p).read()
assert "ROUND_TRAIN_ARM" not in _txt and "ROUND_TRAIN_BANK" not in _txt, "ROUND_* placeholders survived"
assert t["decision_dump_dir"].startswith("/mnt/songzijun/Capability_Evolution/RSI/runs/"), t["decision_dump_dir"]
assert f"_arm{arm}" in cfg["campaign_id"], cfg["campaign_id"]
assert cfg["policy"]["teacher_sync"] == "frozen_round_start", cfg["policy"]["teacher_sync"]
assert cfg["policy"]["model_path"] == model_local
assert cfg["suite"]["manifest_is_authoritative"] is True
assert cfg["reward"]["outcome"] == "official", cfg["reward"]["outcome"]
assert float(cfg["opd"]["lambda"]) == 0.0 and float(t.get("legacy_projected_gap_weight", 0.0)) == 0.0
print(f"arm {arm} identity asserts PASS (batches={batches} train_arm={arm} aux={aux_w} cid={cid})")
PY

  # idempotency: retry inherits per-arm artifacts
  if [ -f "$OUT_ARM/.train_done" ]; then
    step "arm $ARM: .train_done present — idempotent skip (retry inherits artifacts)"
  else
    unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK \
          PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
    METRICS_DIR="$OUT_ARM/train"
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
    print('    [metrics arm] step=%s mean_r=%.3f opt_done=%s d_bank=%.4g trigger=%s aux_used=%s skip=%s' % (
        d.get('step'), d.get('global_reward_mean', 0), d.get('optimizer_steps_done'),
        rl.get('d_bank_abs_mean', 0), d.get('funnel_n_trigger'),
        rl.get('n_aux_rows_used', rl.get('n_aux_rows_trigger')), d.get('skip_reason')))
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
      --master_addr=127.0.0.1 --master_port="$ARM_PORT" \
      -m rsi.cli train --config "$CFG_RUNTIME" --bank "$STUDENT_BANK" 2>&1 \
      | tee "/tmp/rsi_${CID}_train_full.log" \
      | tee "$OUT_ARM/train_full.log" | tail -150
    local RC=${PIPESTATUS[0]}
    set -e
    kill $TAILER_PID 2>/dev/null || true
    step "arm $ARM training exit rc=$RC"
    [ "$RC" = "0" ] || { step "FATAL: arm $ARM training failed rc=$RC — log: $OUT_ARM/train_full.log"; exit 1; }
    touch "$OUT_ARM/.train_done"
  fi

  # train-health asserts per arm: opt==batches (plan §6) + arm-B/C identity
  # (fmdlx semantics: aux funnel keys present; uses_min EXACT — mixed value =
  # launch identity drift = FATAL; NO pure-outcome asserts here, those are arm-A)
  python3 - "$OUT_ARM" "$BATCHES" "$ARM" "$RSI_ROOT" "$CID" <<'PY'
import glob, json, math, sys
out_arm, batches, arm, root, cid = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
tr = json.load(open(f"{out_arm}/train/train_result.json"))
assert tr.get("ok") is True, tr
assert int(tr.get("rollout_batches_done") or 0) == batches, f"rollout {tr.get('rollout_batches_done')} != {batches}"
opt = int(tr.get("optimizer_steps_done") or 0)
assert opt == batches, f"optimizer_steps_done {opt} != {batches} — skipped rollouts must NOT fill steps (plan §6)"
rnd = tr.get("round", {})
assert rnd.get("teacher_mode") == "frozen_round_start", rnd
assert rnd.get("round_start_snapshot_digest") == "empty", rnd   # frozen BASE teacher
assert rnd.get("harness_plan_enabled") is True, rnd
rm = json.load(open(f"{out_arm}/train/round_manifest.json"))
assert rm.get("role") == "B1", rm.get("role")            # stamp = no-init + harness_plan
assert rm.get("teacher_mode") == "frozen_round_start", rm
assert rm.get("teacher_plain_bank_digest", "x") == "", "teacher_base_bank stays unset"
assert rm.get("train_arm") == arm, f"round_manifest train_arm != {arm}: {rm.get('train_arm')}"
assert rm.get("auxiliary_mode") == "sampled_teacher_gap", rm.get("auxiliary_mode")
assert float(rm.get("aux_weight", -1)) == 0.01, f"round_manifest aux_weight {rm.get('aux_weight')} != 0.01"
assert rm.get("student_bank_digest", "").startswith("23e1b316"), rm.get("student_bank_digest")
mg = f"{out_arm}/train/metrics_global.jsonl"
lines = []
for _l in (open(mg) if glob.glob(mg) else []):
    _l = _l.strip()
    if not _l:
        continue
    try:
        lines.append(json.loads(_l))
    except Exception:
        pass  # torn append; rank0-only writer limits this
assert len(lines) >= batches, f"metrics rows {len(lines)} < {batches}"
# arm-B/C identity probes (fmdlx semantics)
tr_keys = set()
for row in lines:
    tr_keys |= set((row.get("rl_metrics") or {}).keys())
assert "n_aux_rows_used" in tr_keys or "n_aux_rows_trigger" in tr_keys, \
    f"aux funnel keys absent in metrics (arm {arm})"
vals = {row["rl_metrics"]["aux_uses_min_teacher"] for row in lines
        if isinstance((row.get("rl_metrics") or {}).get("aux_uses_min_teacher"), (int, float))}
expect = 1.0 if arm == "B" else 0.0
assert vals == {expect}, f"arm {arm} aux_uses_min_teacher observed {vals}, expected {{{expect}}}"
last = lines[-1]
g = last.get("global_reward_mean")
assert g is None or (isinstance(g, (int, float)) and math.isfinite(g)), f"reward not finite: {g}"
rs = [x.get("global_reward_mean") for x in lines if isinstance(x.get("global_reward_mean"), (int, float))]
print(f"arm {arm} train-health PASS: batches={batches} opt={opt} uses_min={vals} "
      f"(reward n={len(rs)} first={rs[0]:.3f} last={rs[-1]:.3f})" if rs else
      f"arm {arm} train-health PASS: batches={batches} opt={opt} uses_min={vals}")
# export must exist (acceptance input)
exp = f"{out_arm}/train/export/policy_artifact.json"
import os
assert os.path.isfile(exp), f"arm {arm} export missing: {exp}"
m = json.load(open(exp)); art = m.get("artifact") or m
assert str(art.get("parent_policy_id")).startswith("63eea503"), art.get("parent_policy_id")
print(f"arm {arm} export OK: parent {str(art.get('parent_policy_id'))[:8]} adapter {str(art.get('adapter_digest'))[:8]}")
PY
  step "---- ARM $ARM DONE ----"
}

train_arm B 29833
train_arm C 29834

# ------------------------------------------------------- STAGE 8: two-arm summary
step "STAGE 8/8: two-arm summary (arm A = round-2 formal artifacts, NOT re-run)"
python3 - "$CID_BASE" "$BATCHES" "$RSI_ROOT" <<'PY'
import json, sys, os
cid_base, batches, root = sys.argv[1], int(sys.argv[2]), sys.argv[3]
for arm in ("B", "C"):
    d = f"{root}/runs/{cid_base}_arm{arm}/train"
    tr = json.load(open(f"{d}/train_result.json"))
    lines = [json.loads(l) for l in open(f"{d}/metrics_global.jsonl") if l.strip()]
    rs = [x.get("global_reward_mean") for x in lines if x.get("global_reward_mean") is not None]
    ck = max((int(x["optimizer_steps_done"]) for x in lines
              if x.get("optimizer_steps_done") is not None), default="?")
    print(f"  arm {arm}: ok={tr.get('ok')} opt={tr.get('optimizer_steps_done')}/{batches} "
          f"last_reward={rs[-1] if rs else 'N/A'} ckpt_step={ck}")
print("round-3 arms B+C training complete — decision_dev acceptance is a SEPARATE stage-gated eval (doc §三)")
PY
step "round-3 two-arm train entry COMPLETE (cid_base=$CID_BASE)"
