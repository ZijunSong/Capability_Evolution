#!/bin/bash
# 27B short run (plan §6.3.4, 2026-11-28) — the 9B E1/E2 design applied at 27B
# scale, one seed, with 27B's own verified rules and controls:
#   A0    harness_opd_adv_rl + aux_weight=0      + banks/empty                 (Only-RL twin)
#   A2    harness_opd_adv_rl + aux_weight=$LAMBDA + banks/alfworld_bank_adv_v1_27b
# The converted bank (alfworld_bank_adv_v1_27b) is the live signal verified by
# the 27B prerequisite audit (t-20261127192824-u2eqk formal: guid delta
# 0.022761 > 0, ok=true); the champion bank is veto_dead at the pre-decision
# boundary and is NOT a training signal — it appears only as a record-only
# runtime eval arm (its runtime benefit is already formally confirmed by
# t-20261127125014-o2cox: ΔH=+0.125 over 24 paired groups).
# 42 rollout batches per arm (full schedule, single seed).  Eval arms on the
# FROZEN 96-task dev panel (seed 42, max_actions=48, profile
# react_zero_shot_v1): A0-adapter, A2-adapter, plus two record-only arms
# (base-H0 plain, champion-runtime bank) so the short-run report carries both
# §6.3.4 deliverables: runtime-champion benefit AND post-training H0 benefit.
# Acceptance (pre-registered §6.1, same semantics as the 9B E2 screen):
#   A2 − A0 paired dev delta ≥ +3pp, ≥1 task-family failure rate strictly
#   down, A2 truncation rate up ≤ 2pp, A2 bank signal present, same init
#   adapter digest, A2 adapter differs from A0.
# SMOKE mode (RSI_SHORTRUN_SMOKE=1): same path at 2 batches with a frozen
# 12-task smoke panel (data/splits/e2_27b_smoke_panel_12*, digest faee4edaf897);
# verdict lands in runs/e2_27b_shortrun_smoke_verdict.json.  Run the smoke
# green BEFORE the formal job (烟测军规).
# Eval parallelism: RSI_PANEL_WORKERS=8 + provider load-cache prewarm
# (bwozi r7-proven pattern from entry_e1_paireval_alfworld_9B_8gpu) — the 9B
# E2 entry shipped WITHOUT this and its evals run serially on one GPU.
# Verifier writes runs/e2_27b_shortrun{,_smoke}_verdict.json; rc=0 ONLY if
# every pre-registered point holds.  Record-only arm failures do NOT flip the
# verdict — they are reported inside it (no skip-trap, no result-shopping).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
E2_LAMBDA="${E2_LAMBDA:-0.05}"
SMOKE="${RSI_SHORTRUN_SMOKE:-0}"
CHAMPION_BANK="$RSI_ROOT/runs/e1_alfworld_27b_r5/evolve/champion.json"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (e2 27B shortrun smoke=$SMOKE)"' EXIT

if [ "$SMOKE" = "1" ]; then
  MODE=smoke; SUF="_smoke3"; ESUF="_smoke"
  TRAIN_ARMS=(harnessopd_adv_alfworld_e2_27b_a0_smoke3 harnessopd_adv_alfworld_e2_27b_a2_smoke3)
  EVAL_ARMS=(eval_e2_27b_smoke_a0_r1 eval_e2_27b_smoke_a2_r1 eval_e2_27b_smoke_base_r1 eval_e2_27b_smoke_champ_r1)
  EXPECT_BATCHES=2; EXPECT_TASKS=12
  VERDICT="$RSI_ROOT/runs/e2_27b_shortrun_smoke_verdict.json"
else
  MODE=dev; SUF="_r1"; ESUF="_dev"
  TRAIN_ARMS=(harnessopd_adv_alfworld_e2_27b_a0_r1 harnessopd_adv_alfworld_e2_27b_a2_r1)
  EVAL_ARMS=(eval_e2_27b_dev_a0_r1 eval_e2_27b_dev_a2_r1 eval_e2_27b_dev_base_r1 eval_e2_27b_dev_champ_r1)
  EXPECT_BATCHES=42; EXPECT_TASKS=96
  VERDICT="$RSI_ROOT/runs/e2_27b_shortrun_verdict.json"
fi
TRAIN_CFG_A0="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e2_27b_a0${SUF}.yaml"
TRAIN_CFG_A2="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e2_27b_a2${SUF}.yaml"
EVAL_CFG_A0="$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_27b_${ESUF}_a0_r1.yaml"

# Idempotency: the verdict file is the authoritative result of the run
# (same semantics as the 9B E2 / detprobe / E1 guards — a queue retry must
# not re-burn GPU-days to reproduce a recorded outcome, and rerunning a
# marginal pre-registered verdict in plain mode would be result-shopping).
if [ -s "$VERDICT" ]; then
  step "verdict already recorded ($VERDICT) — idempotent skip"
  cat "$VERDICT"
  echo "e2 27B shortrun END"
  exit 0
fi

step "START E2 27B shortrun mode=$MODE lambda=$E2_LAMBDA expect_batches=$EXPECT_BATCHES"
step "host=$(hostname) uid=$(id -u)"
command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || echo "nvidia-smi FAILED"

test -e "$CHAMPION_BANK" || { echo "FATAL: champion bank not found: $CHAMPION_BANK" >&2; exit 1; }
test -e "$RSI_ROOT/banks/alfworld_bank_adv_v1_27b/manifest.json" || { echo "FATAL: converted bank missing" >&2; exit 1; }
[ -f /mnt/songzijun/mify_api.env ] && . /mnt/songzijun/mify_api.env || true
export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"

# ------------------------------------------------------- JuiceFS-hardened staging
_RSI_SCRIPTS_LOCAL=/tmp/rsi_e2_27b_shortrun_scripts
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
step "STAGE 1/9: alfworld dep chain"
bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
step "STAGE 1/9 DONE: deps ready"
python3 -c "import torch; print('    torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| devices', torch.cuda.device_count())"
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

# ------------------------------------------------------- STAGE 2: pytest gate
step "STAGE 2/9: pytest gate (same green set as the P0/P2 smoke)"
TESTS=(
  tests/unit/test_pre_sample_boundary.py
  tests/unit/test_decision_scoring.py
  tests/unit/test_actor_seed_namespace.py
  tests/unit/test_frozen_teacher_scoring.py
  tests/unit/test_paired_advantage.py
  tests/unit/test_opd_advantage.py
  tests/unit/test_teacher_runtime_parity.py
  tests/integration/test_training_updates.py
)
PYTEST_RC=0
python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_e2_27b_pytest.log || PYTEST_RC=$?
if [ "$PYTEST_RC" != "0" ]; then
  step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started (烟测铁律)"
  tail -60 /tmp/rsi_e2_27b_pytest.log || true
  exit 1
fi
step "STAGE 2/9 DONE: pytest gate green"

# ------------------------------------------------------- STAGE 3: model pre-copy
step "STAGE 3/9: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/" && info "model copied: $(du -sh "$MODEL_LOCAL" | cut -f1)"
else
  info "model already staged: $(du -sh "$MODEL_LOCAL" | cut -f1)"
fi
step "STAGE 3/9 DONE"

# ------------------------------------------------------- STAGE 4: config fixup
TS=$(date +%Y%m%d_%H%M%S)
for CFG in "$TRAIN_CFG_A0" "$TRAIN_CFG_A2"; do
  test -f "$CFG" || { echo "FATAL: config missing: $CFG" >&2; exit 1; }
  python3 - "$CFG" "$E2_LAMBDA" << 'PYEOF'
import sys, yaml
p, lam = sys.argv[1], float(sys.argv[2])
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-27B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
if float(cfg["training"].get("aux_weight", 0.0)) > 0:
    cfg["training"]["aux_weight"] = lam
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
t = cfg["training"]
print("train config ready:", p, "| campaign:", cfg["campaign_id"],
      "| aux_weight:", t.get("aux_weight"), "| steps:", t.get("target_optimizer_steps"),
      "| namespace:", t.get("actor_seed_namespace"))
PYEOF
done
for CFG in "$EVAL_CFG_A0" \
           "$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_27b_${ESUF}_a2_r1.yaml" \
           "$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_27b_${ESUF}_base_r1.yaml" \
           "$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_27b_${ESUF}_champ_r1.yaml"; do
  test -f "$CFG" || { echo "FATAL: eval config missing: $CFG" >&2; exit 1; }
  python3 - "$CFG" << 'PYEOF'
import sys, yaml
p = sys.argv[1]
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-27B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
rt = cfg.get("runtime", {})
print("eval config ready:", p, "| campaign:", cfg["campaign_id"],
      "| profile:", rt.get("profile"), "| env_doc:", rt.get("environment_doc"),
      "| manifest:", cfg.get("suite", {}).get("split_manifest"))
PYEOF
done
# preserve any prior attempt's artifacts (never silently overwrite)
for CID in "${TRAIN_ARMS[@]}" "${EVAL_ARMS[@]}"; do
  if [ -d "$RSI_ROOT/runs/$CID" ]; then
    mv "$RSI_ROOT/runs/$CID" "$RSI_ROOT/runs/${CID}.prev_${TS}"
    info "moved prior artifacts: $CID -> ${CID}.prev_${TS}"
  fi
done
step "STAGE 4/9 DONE: configs ready"

# ------------------------------------------------------- STAGE 5: data prepare
step "STAGE 5/9: data prepare (train manifest + panel manifest)"
python3 -m rsi.cli data prepare --config "$TRAIN_CFG_A0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  train prepare frozen:', list(d.get('domains', {}).keys()))"
python3 -m rsi.cli data validate --config "$TRAIN_CFG_A0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  train validate ok')"
python3 -m rsi.cli data prepare --config "$EVAL_CFG_A0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  panel prepare ok')"
python3 -m rsi.cli data validate --config "$EVAL_CFG_A0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  panel validate ok')"
step "STAGE 5/9 DONE"

run_arm () {  # $1=arm  $2=bank
  local ARM="$1" BANK="$2"
  local CFG="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e2_27b_${ARM}${SUF}.yaml"
  step "STAGE 6/9: torchrun arm=$ARM bank=$BANK ($EXPECT_BATCHES rollout batches, lambda=$E2_LAMBDA)"
  unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
  set +e
  torchrun \
    --nnodes=1 --nproc_per_node=8 \
    --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
    --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT:-29817}" \
    -m rsi.cli train --config "$CFG" --bank "$BANK" 2>&1 \
    | tee "/tmp/rsi_e2_27b_${MODE}_${ARM}_full.log" "$RSI_ROOT/runs/e2_27b_${MODE}_${ARM}_train_full.log" | tail -40
  local RC=${PIPESTATUS[0]}
  set -e
  step "arm=$ARM training exit rc=$RC"
  [ "$RC" = "0" ] || { step "FATAL: arm=$ARM training failed rc=$RC — full log: $RSI_ROOT/runs/e2_27b_${MODE}_${ARM}_train_full.log"; exit 1; }
}

run_arm a0 banks/empty
run_arm a2 banks/alfworld_bank_adv_v1_27b

# ------------------------------------------------------- STAGE 7: panel eval
# Parallel eval (bwozi r7-proven pattern): prewarm the provider load cache in
# ONE process first, then 8 panel workers each pinned to its own GPU rebuild
# the policy from config (trained adapters reach workers via the inherited
# RSI_POLICY_ADAPTER env).  The 9B E2 entry shipped without these two exports
# and silently fell back to a serial one-GPU eval — do not repeat that here.
step "STAGE 7/9: provider load-cache prewarm + 4 panel evals (arms a0/a2/base/champ)"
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

eval_arm () {  # $1=tag  $2=cfg  $3=harness  $4=bank-or-empty  $5=adapter-or-empty
  local TAG="$1" CFG="$2" HARNESS="$3" BANK="$4" ADAPTER="$5"
  export RSI_ALFWORLD_OUT="/tmp/rsi_alfworld_out_27b_${MODE}_${TAG}"
  mkdir -p "$RSI_ALFWORLD_OUT"
  if [ -n "$ADAPTER" ]; then
    test -f "$ADAPTER/adapter.pt" || { step "FATAL: adapter missing for arm=$TAG: $ADAPTER"; exit 1; }
    export RSI_POLICY_ADAPTER="$ADAPTER"
    export RSI_POLICY_ADAPTER_RANK=32
    export RSI_POLICY_ADAPTER_ALPHA=64
  else
    unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
  fi
  set +e
  if [ -n "$BANK" ]; then
    python3 -m rsi.cli eval --config "$CFG" --harness bank --bank "$BANK" --split weight_dev --seed 42 \
      2>&1 | tee "/tmp/rsi_e2_27b_${MODE}_eval_${TAG}.log" "$RSI_ROOT/runs/e2_27b_${MODE}_${TAG}_eval_full.log" | tail -20
  else
    python3 -m rsi.cli eval --config "$CFG" --harness "$HARNESS" --split weight_dev --seed 42 \
      2>&1 | tee "/tmp/rsi_e2_27b_${MODE}_eval_${TAG}.log" "$RSI_ROOT/runs/e2_27b_${MODE}_${TAG}_eval_full.log" | tail -20
  fi
  local RC=${PIPESTATUS[0]}
  set -e
  unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
  step "arm=$TAG eval exit rc=$RC"
  [ "$RC" = "0" ] || { step "FATAL: arm=$TAG eval failed"; exit 1; }
}

eval_arm a0 "$EVAL_CFG_A0" minimal "" "$RSI_ROOT/runs/harnessopd_adv_alfworld_e2_27b_a0${SUF}/train/export"
eval_arm a2 "$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_27b_${ESUF}_a2_r1.yaml" minimal "" "$RSI_ROOT/runs/harnessopd_adv_alfworld_e2_27b_a2${SUF}/train/export"
# record-only arms (§6.3.4 reportables): base-H0 plain and champion-runtime bank
eval_arm base "$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_27b_${ESUF}_base_r1.yaml" minimal "" ""
eval_arm champ "$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_27b_${ESUF}_champ_r1.yaml" bank "$CHAMPION_BANK" ""

# ------------------------------------------------------- STAGE 8: verifier
step "STAGE 8/9: 27B shortrun verifier (pre-registered §6.1 thresholds)"
python3 - "$MODE" "$EXPECT_BATCHES" "$EXPECT_TASKS" << 'PYVERIFY'
import json, glob, sys
from collections import defaultdict
from pathlib import Path

MODE = sys.argv[1]; EXPECT_BATCHES = int(sys.argv[2]); EXPECT_TASKS = int(sys.argv[3])
ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI/runs")
SUF = "_smoke3" if MODE == "smoke" else "_r1"
ESUF = "smoke" if MODE == "smoke" else "dev"
verdict = {"ok": False, "mode": MODE, "checks": [], "paired": {}, "report_only": {}}

def check(name, cond, detail=""):
    verdict["checks"].append({"name": name, "ok": bool(cond), "detail": str(detail)[:400]})
    print(("  PASS " if cond else "  FAIL ") + name + (" | " + str(detail)[:200] if detail else ""))
    return bool(cond)

def record(name, detail):
    verdict["report_only"][name] = detail
    print("  RECORD " + name + " | " + str(detail)[:200])

def fam(task_id):
    parts = task_id.split("/")
    return parts[3].split("-")[0] if len(parts) > 3 else "?"

def load_eval(arm):
    cid = f"eval_e2_27b_{ESUF}_{arm}_r1"
    files = sorted(glob.glob(str(ROOT / cid / "eval" / "eval_*.json")))
    if not files:
        raise FileNotFoundError(f"no eval output under {cid}")
    return json.loads(Path(files[-1]).read_text())

def load_train(cid):
    return json.loads((ROOT / cid / "train" / "train_result.json").read_text())

ok = True
try:
    ev0, ev2 = load_eval("a0"), load_eval("a2")
except Exception as e:  # noqa: BLE001
    print("FATAL: eval artifacts missing:", repr(e)); sys.exit(1)

# record-only §6.3.4 arms: missing artifacts are recorded, never gate the
# pre-registered verdict (no skip-trap; the report shows what ran)
for arm, label in (("base", "base-H0 (plain runtime, no adapter)"),
                   ("champ", "champion runtime (bank harness)")):
    try:
        ev = load_eval(arm)
        pt = (ev.get("result") or {}).get("per_task") or {}
        sr = sum(1 for v in pt.values() if v.get("success")) / max(1, len(pt))
        record(f"{arm}_eval", {"label": label, "ok": ev.get("ok") is True,
                               "n_tasks": len(pt), "success_rate": sr})
    except Exception as e:  # noqa: BLE001
        record(f"{arm}_eval", {"label": label, "ok": False, "error": repr(e)})

pt0 = (ev0.get("result") or {}).get("per_task") or {}
pt2 = (ev2.get("result") or {}).get("per_task") or {}
ok &= check("A0 eval artifact ok=true", ev0.get("ok") is True, ev0.get("ok"))
ok &= check("A2 eval artifact ok=true", ev2.get("ok") is True, ev2.get("ok"))
ok &= check(f"A0 eval has {EXPECT_TASKS} tasks", len(pt0) == EXPECT_TASKS, len(pt0))
ok &= check(f"A2 eval has {EXPECT_TASKS} tasks", len(pt2) == EXPECT_TASKS, len(pt2))
common = sorted(set(pt0) & set(pt2))
ok &= check("paired task sets identical", len(common) == EXPECT_TASKS, len(common))
ok &= check("evals non-synthetic",
            not ev0.get("result", {}).get("suite", {}).get("synthetic", False)
            and not ev2.get("result", {}).get("suite", {}).get("synthetic", False))

s0 = {t: bool(pt0[t].get("success")) for t in common}
s2 = {t: bool(pt2[t].get("success")) for t in common}
wins_a2 = sum(1 for t in common if s2[t] and not s0[t])
wins_a0 = sum(1 for t in common if s0[t] and not s2[t])
delta = (sum(s2.values()) - sum(s0.values())) / len(common)
verdict["paired"] = {
    "a0_success_rate": sum(s0.values()) / len(common),
    "a2_success_rate": sum(s2.values()) / len(common),
    "delta_pp": delta * 100, "a2_only_wins": wins_a2, "a0_only_wins": wins_a0,
}
print(f"  paired: A0={verdict['paired']['a0_success_rate']:.4f} A2={verdict['paired']['a2_success_rate']:.4f} "
      f"delta={delta*100:+.2f}pp | A2-only wins {wins_a2} vs A0-only wins {wins_a0}")
ok &= check("A2 − A0 ≥ +3pp (pre-registered)", delta >= 0.03, f"{delta*100:+.2f}pp")

fams = defaultdict(lambda: [0, 0, 0])  # [n, fails0, fails2]
for t in common:
    f = fam(t); fams[f][0] += 1
    fams[f][1] += (not s0[t]); fams[f][2] += (not s2[t])
fam_improved = {f: (v[2] < v[1]) for f, v in fams.items()}
verdict["paired"]["families"] = {f: {"n": v[0], "a0_fails": v[1], "a2_fails": v[2]} for f, v in sorted(fams.items())}
ok &= check("≥1 family failure rate strictly down", any(fam_improved.values()),
            {f: f"{v[1]}->{v[2]}" for f, v in sorted(fams.items())})

tr0 = sum(1 for t in common if pt0[t].get("terminated_reason") == "max_actions")
tr2 = sum(1 for t in common if pt2[t].get("terminated_reason") == "max_actions")
verdict["paired"]["truncation"] = {"a0": tr0 / len(common), "a2": tr2 / len(common)}
ok &= check("A2 truncation rate up ≤ 2pp", (tr2 - tr0) / len(common) <= 0.02,
            f"{tr0}/{len(common)} -> {tr2}/{len(common)}")

try:
    t0 = load_train(f"harnessopd_adv_alfworld_e2_27b_a0{SUF}")
    t2 = load_train(f"harnessopd_adv_alfworld_e2_27b_a2{SUF}")
except Exception as e:  # noqa: BLE001
    print("FATAL: train_result missing:", repr(e)); sys.exit(1)
ok &= check("A0 train ok", t0.get("ok") is True)
ok &= check("A2 train ok", t2.get("ok") is True)
ok &= check(f"A0/A2 {EXPECT_BATCHES} batches consumed",
            int(t0.get("rollout_batches_done") or 0) == EXPECT_BATCHES
            and int(t2.get("rollout_batches_done") or 0) == EXPECT_BATCHES,
            f"{t0.get('rollout_batches_done')}/{t2.get('rollout_batches_done')}")
d0 = t0["export"]["adapter_digest"]; d2 = t2["export"]["adapter_digest"]
ok &= check("A2 adapter differs from A0", d2 != d0, f"{d0[:12]} vs {d2[:12]}")
verdict["paired"]["init_adapters_match"] = (
    t0.get("lora", {}).get("init_adapter_digest") == t2.get("lora", {}).get("init_adapter_digest")
)
ok &= check("same init adapter digest (P1 §4)", verdict["paired"]["init_adapters_match"])
mg = ROOT / f"harnessopd_adv_alfworld_e2_27b_a2{SUF}" / "train" / "metrics_global.jsonl"
metrics2 = [json.loads(l) for l in mg.read_text().splitlines() if l.strip()] if mg.exists() else []
db = [float(m.get("rl_metrics", {}).get("d_bank_abs_mean", 0)) for m in metrics2]
ok &= check("A2 bank signal present (d_bank>0 somewhere)", any(v > 0 for v in db), db)

# §6.3.4 reportables computed from whatever record arms produced artifacts
rep = verdict["report_only"]
if rep.get("base_eval", {}).get("ok") and rep.get("champ_eval", {}).get("ok") \
   and "success_rate" in rep.get("base_eval", {}) and "success_rate" in rep.get("champ_eval", {}):
    record("runtime_champion_benefit_pp",
           (rep["champ_eval"]["success_rate"] - rep["base_eval"]["success_rate"]) * 100)
base_ok = rep.get("base_eval", {}).get("ok") and "success_rate" in rep.get("base_eval", {})
if base_ok:
    record("post_training_H0_gain_pp",
           (verdict["paired"]["a2_success_rate"] - rep["base_eval"]["success_rate"]) * 100)
record("provenance", {
    "converted_bank": "banks/alfworld_bank_adv_v1_27b (u2eqk formal: guid delta 0.022761, ok=true)",
    "champion_runtime_reference": "o2cox t-20261127125014 confirm ΔH=+0.125 (24 groups, formal)",
    "lambda": 0.05, "design": "plan §6.3.4: 9B E1/E2 design at 27B, single seed pair-seed-17",
    "panel": "frozen e2_dev_panel_96 (dev) / e2_27b_smoke_panel_12 digest faee4edaf897 (smoke)",
})

verdict["ok"] = bool(ok)
vname = "e2_27b_shortrun_verdict.json" if MODE == "dev" else "e2_27b_shortrun_smoke_verdict.json"
out = ROOT / vname
out.write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
print("verdict written:", out, "| ok =", verdict["ok"])
sys.exit(0 if verdict["ok"] else 1)
PYVERIFY
VERIFY_RC=$?
step "STAGE 8/9 verifier rc=$VERIFY_RC"
[ "$VERIFY_RC" = "0" ] || { step "FATAL: 27B shortrun verifier FAILED — did NOT pass"; exit 1; }

step "STAGE 9/9 DONE — 27B SHORTRUN GREEN"
echo "e2 27B shortrun END"
