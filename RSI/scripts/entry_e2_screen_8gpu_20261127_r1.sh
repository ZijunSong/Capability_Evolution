#!/bin/bash
# E2 9B ~10-step screen (plan §6.1, 2026-11-27) — 8 ranks, 10 rollout batches,
# then dev-panel eval (96 frozen tasks, seed 42) for both arms.
#   A0  harness_opd_adv_rl + aux_weight=0 + banks/empty      (Only-RL twin)
#   A2  harness_opd_adv_rl + aux_weight=$E2_LAMBDA + banks/alfworld_bank_adv_v1
#   Acceptance (pre-registered §6.1): A2 − A0 paired dev delta ≥ +3pp,
#   ≥1 task-family failure rate strictly down, A2 truncation rate up ≤ 2pp.
#   Verifier writes e2_verdict.json; rc=0 ONLY if every point holds.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
E2_LAMBDA="${E2_LAMBDA:-0.05}"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (e2 screen)"' EXIT

# Idempotency: the verdict file is the authoritative result of the screen.
# A queue retry must not re-burn ~8 GPU-hours to reproduce a recorded
# outcome, nor overwrite it — the §6.1 thresholds are pre-registered, and
# rerunning in plain mode until a marginal verdict flips would be
# result-shopping (same semantics as the detprobe/E1 guards).
if [ -s "$RSI_ROOT/runs/e2_screen_verdict.json" ]; then
  step "E2 verdict already recorded — idempotent skip"
  cat "$RSI_ROOT/runs/e2_screen_verdict.json"
  echo "e2 screen END"
  exit 0
fi

step "START E2 screen (lambda=$E2_LAMBDA)"
step "host=$(hostname) uid=$(id -u)"
command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || echo "nvidia-smi FAILED"

export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"

# ------------------------------------------------------- JuiceFS-hardened staging
_RSI_SCRIPTS_LOCAL=/tmp/rsi_e2_screen_scripts
mkdir -p "$_RSI_SCRIPTS_LOCAL"
for _s in _deps_alfworld_chain.sh; do
  _ok=0
  for _try in 1 2 3 4 5; do
    cp -f "$RSI_ROOT/scripts/$_s" "$_RSI_SCRIPTS_LOCAL/$_s" 2>/dev/null
    if cmp -s "$RSI_ROOT/scripts/$_s" "$_RSI_SCRIPTS_LOCAL/$_s" \
       && bash -n "$_RSI_SCRIPTS_LOCAL/$_s" \
       && grep -qF "ALFWORLD_DEPS_OK" "$_RSI_SCRIPTS_LOCAL/$_s"; then
      _ok=1; break
    fi
    info "staging $_s try $_try: copy mismatch/invalid — retrying"
    sleep 3
  done
  [ "$_ok" = "1" ] || { step "FATAL: staged $_s corrupted after 5 tries"; exit 1; }
done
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
python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_e2_pytest.log || PYTEST_RC=$?
if [ "$PYTEST_RC" != "0" ]; then
  step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started (烟测铁律)"
  tail -60 /tmp/rsi_e2_pytest.log || true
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
for ARM in a0 a2; do
  CFG="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e2_${ARM}_r1.yaml"
  test -f "$CFG" || { echo "FATAL: config missing: $CFG" >&2; exit 1; }
  python3 - "$CFG" "$E2_LAMBDA" << 'PYEOF'
import sys, yaml
p, lam = sys.argv[1], float(sys.argv[2])
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
if float(cfg["training"].get("aux_weight", 0.0)) > 0:
    cfg["training"]["aux_weight"] = lam
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print("config ready:", p, "| campaign:", cfg["campaign_id"], "| aux_weight:", cfg["training"]["aux_weight"])
PYEOF
done
for ARM in a0 a2; do
  CFG="$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_dev_${ARM}_r1.yaml"
  test -f "$CFG" || { echo "FATAL: eval config missing: $CFG" >&2; exit 1; }
  python3 - "$CFG" << 'PYEOF'
import sys, yaml
p = sys.argv[1]
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print("eval config ready:", p, "| campaign:", cfg["campaign_id"])
PYEOF
done
# preserve any prior attempt's artifacts (never silently overwrite)
for CID in harnessopd_adv_alfworld_e2_a0_r1 harnessopd_adv_alfworld_e2_a2_r1 eval_e2_dev_a0_r1 eval_e2_dev_a2_r1; do
  if [ -d "$RSI_ROOT/runs/$CID" ]; then
    mv "$RSI_ROOT/runs/$CID" "$RSI_ROOT/runs/${CID}.prev_${TS}"
    info "moved prior artifacts: $CID -> ${CID}.prev_${TS}"
  fi
done
step "STAGE 4/9 DONE: configs ready"

# data prepare: training manifest + the 96-task eval panel manifest
CFG_A0="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e2_a0_r1.yaml"
EVAL_A0="$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_dev_a0_r1.yaml"
step "STAGE 5/9: data prepare (train manifest + dev-panel manifest)"
python3 -m rsi.cli data prepare --config "$CFG_A0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  train prepare frozen:', list(d.get('domains', {}).keys()))"
python3 -m rsi.cli data validate --config "$CFG_A0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  train validate ok')"
python3 -m rsi.cli data prepare --config "$EVAL_A0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  panel prepare ok')"
python3 -m rsi.cli data validate --config "$EVAL_A0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  panel validate ok (96-task panel manifest)')
"
step "STAGE 5/9 DONE"

run_arm () {  # $1=arm  $2=bank
  local ARM="$1" BANK="$2"
  local CFG="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e2_${ARM}_r1.yaml"
  step "STAGE 6/9: torchrun arm=$ARM bank=$BANK (10 rollout batches, lambda=$E2_LAMBDA)"
  unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
  # r2 fix (01:1x): set -e + pipefail made a failing torchrun exit the script
  # BEFORE the RC check — no FATAL line, and the tail -40 window swallowed the
  # traceback (elastic summary alone is ~44 lines).  Guard the pipeline, and
  # tee the FULL log to JuiceFS so diagnostics survive pod recycling.
  set +e
  torchrun \
    --nnodes=1 --nproc_per_node=8 \
    --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
    --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT:-29795}" \
    -m rsi.cli train --config "$CFG" --bank "$BANK" 2>&1 \
    | tee "/tmp/rsi_e2_${ARM}_full.log" "$RSI_ROOT/runs/e2_${ARM}_train_full.log" | tail -40
  local RC=${PIPESTATUS[0]}
  set -e
  step "arm=$ARM training exit rc=$RC"
  [ "$RC" = "0" ] || { step "FATAL: arm=$ARM training failed rc=$RC — full log: $RSI_ROOT/runs/e2_${ARM}_train_full.log"; exit 1; }
}

run_arm a0 banks/empty
run_arm a2 banks/alfworld_bank_adv_v1

# ------------------------------------------------------- STAGE 7: dev-panel eval
eval_arm () {  # $1=arm
  local ARM="$1"
  local EVAL_CFG="$RSI_ROOT/configs/adv_pilot_20261122/eval_e2_dev_${ARM}_r1.yaml"
  local ADAPTER="$RSI_ROOT/runs/harnessopd_adv_alfworld_e2_${ARM}_r1/train/export"
  test -f "$ADAPTER/adapter.pt" || { step "FATAL: adapter missing for arm=$ARM: $ADAPTER"; exit 1; }
  step "STAGE 7/9: eval arm=$ARM on the frozen 96-task dev panel (seed 42)"
  export RSI_ALFWORLD_OUT="/tmp/rsi_alfworld_out_e2_${ARM}"
  mkdir -p "$RSI_ALFWORLD_OUT"
  export RSI_POLICY_ADAPTER="$ADAPTER"
  export RSI_POLICY_ADAPTER_RANK=32
  export RSI_POLICY_ADAPTER_ALPHA=64
  set +e
  python3 -m rsi.cli eval --config "$EVAL_CFG" --harness minimal --split weight_dev --seed 42 \
    2>&1 | tee "/tmp/rsi_e2_eval_${ARM}.log" "$RSI_ROOT/runs/e2_${ARM}_eval_full.log" | tail -20
  local RC=${PIPESTATUS[0]}
  set -e
  unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA
  step "arm=$ARM eval exit rc=$RC"
  [ "$RC" = "0" ] || { step "FATAL: arm=$ARM eval failed"; exit 1; }
}

# 20261128 fix (hkoeq lesson): without RSI_PANEL_WORKERS the panel eval falls
# back to the SERIAL one-GPU path — 96 tasks × 2 arms take many hours with 7
# GPUs idle.  Prewarm the provider load cache in ONE process first (bwozi
# r7-proven pattern), then let 8 panel workers rebuild policies per GPU
# (trained adapters reach workers via the inherited RSI_POLICY_ADAPTER env).
# Safe edit: the running attempt executes its own /tmp copy, not this file.
step "STAGE 7/9 fix: provider load-cache prewarm + parallel panel eval"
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

eval_arm a0
eval_arm a2

# ------------------------------------------------------- STAGE 8: verifier
step "STAGE 8/9: E2 verifier (pre-registered §6.1 thresholds)"
python3 - << 'PYVERIFY'
import json, glob, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI/runs")
verdict = {"ok": False, "checks": [], "paired": {}}

def check(name, cond, detail=""):
    verdict["checks"].append({"name": name, "ok": bool(cond), "detail": str(detail)[:400]})
    print(("  PASS " if cond else "  FAIL ") + name + (" | " + str(detail)[:200] if detail else ""))
    return bool(cond)

def fam(task_id):
    parts = task_id.split("/")
    return parts[3].split("-")[0] if len(parts) > 3 else "?"

def load_eval(arm):
    cid = f"eval_e2_dev_{arm}_r1"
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

# schema verified 2026-11-27 against real alfworld eval artifacts
# (runs/e1_alfworld_*_pair/eval/*.json): per_task lives at result.per_task
# (dict task_id -> {success: bool, terminated_reason, details.won, ...});
# there is NO top-level per_task key.
pt0 = (ev0.get("result") or {}).get("per_task") or {}
pt2 = (ev2.get("result") or {}).get("per_task") or {}
ok &= check("A0 eval artifact ok=true", ev0.get("ok") is True, ev0.get("ok"))
ok &= check("A2 eval artifact ok=true", ev2.get("ok") is True, ev2.get("ok"))
ok &= check("A0 eval has 96 tasks", len(pt0) == 96, len(pt0))
ok &= check("A2 eval has 96 tasks", len(pt2) == 96, len(pt2))
common = sorted(set(pt0) & set(pt2))
ok &= check("paired task sets identical", len(common) == 96, len(common))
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

# training identity + aux machinery evidence
try:
    t0 = load_train("harnessopd_adv_alfworld_e2_a0_r1")
    t2 = load_train("harnessopd_adv_alfworld_e2_a2_r1")
except Exception as e:  # noqa: BLE001
    print("FATAL: train_result missing:", repr(e)); sys.exit(1)
ok &= check("A0 train ok", t0.get("ok") is True)
ok &= check("A2 train ok", t2.get("ok") is True)
ok &= check("A0/A2 10 batches consumed",
            int(t0.get("rollout_batches_done") or 0) == 10
            and int(t2.get("rollout_batches_done") or 0) == 10,
            f"{t0.get('rollout_batches_done')}/{t2.get('rollout_batches_done')}")
d0 = t0["export"]["adapter_digest"]; d2 = t2["export"]["adapter_digest"]
ok &= check("A2 adapter differs from A0", d2 != d0, f"{d0[:12]} vs {d2[:12]}")
verdict["paired"]["init_adapters_match"] = (
    t0.get("lora", {}).get("init_adapter_digest") == t2.get("lora", {}).get("init_adapter_digest")
)
ok &= check("same init adapter digest (P1 §4)", verdict["paired"]["init_adapters_match"])
mg = ROOT / "harnessopd_adv_alfworld_e2_a2_r1" / "train" / "metrics_global.jsonl"
metrics2 = [json.loads(l) for l in mg.read_text().splitlines() if l.strip()] if mg.exists() else []
db = [float(m.get("rl_metrics", {}).get("d_bank_abs_mean", 0)) for m in metrics2]
ok &= check("A2 bank signal present (d_bank>0 somewhere)", any(v > 0 for v in db), db)

verdict["ok"] = bool(ok)
out = ROOT / "e2_screen_verdict.json"
out.write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
print("verdict written:", out, "| ok =", verdict["ok"])
sys.exit(0 if verdict["ok"] else 1)
PYVERIFY
VERIFY_RC=$?
step "STAGE 8/9 verifier rc=$VERIFY_RC"
[ "$VERIFY_RC" = "0" ] || { step "FATAL: E2 verifier FAILED — screen did NOT pass"; exit 1; }

step "STAGE 9/9 DONE — E2 SCREEN GREEN"
echo "e2 screen END"
