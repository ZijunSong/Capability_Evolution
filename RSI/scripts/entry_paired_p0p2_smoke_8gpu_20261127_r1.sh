#!/bin/bash
# P0/P1/P2 paired-scoring SMOKE (2026-11-27) — 9B, 8 ranks, 3 rollout batches.
#   STAGE 2  pytest gate: all new P0/P1/P2 regression tests + the plan §7.1
#            existing trio must pass BEFORE any training starts.
#   STAGE 5  A2 arm: harness_opd_adv_rl + REAL bank (banks/alfworld_bank_adv_v1)
#            — d_bank must be non-zero somewhere; rows dumped per batch.
#   STAGE 6  A1 arm: same config + EMPTY bank (banks/empty) — d_bank ≡ 0,
#            aux_loss ≡ 0, outcome/RL term unchanged.
#   STAGE 7  verifier writes smoke_verdict.json; rc=0 ONLY if every
#            acceptance point holds (CLAUDE.md: 烟测完美通过才进正式).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (paired p0p2 smoke)"' EXIT

step "START paired p0p2 smoke"
step "host=$(hostname) uid=$(id -u)"
command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || echo "nvidia-smi FAILED"

export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"

# ------------------------------------------------------- JuiceFS-hardened staging
_RSI_SCRIPTS_LOCAL=/tmp/rsi_paired_smoke_scripts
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
step "STAGE 1/7: alfworld dep chain"
bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
step "STAGE 1/7 DONE: deps ready"
python3 -c "import torch; print('    torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| devices', torch.cuda.device_count())"
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

# ------------------------------------------------------- STAGE 2: pytest gate
step "STAGE 2/7: pytest gate (P0/P1/P2 regression + plan §7.1 trio)"
python3 -c "import pytest" 2>/dev/null || pip install --quiet pytest || { step "FATAL: pytest unavailable"; exit 1; }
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
python3 -m pytest -q "${TESTS[@]}" 2>&1 | tee /tmp/rsi_smoke_pytest.log || PYTEST_RC=$?
if [ "$PYTEST_RC" != "0" ]; then
  step "FATAL: pytest gate FAILED (rc=$PYTEST_RC) — training NOT started (烟测铁律)"
  tail -60 /tmp/rsi_smoke_pytest.log || true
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
step "STAGE 3/7 DONE"

# shared config fixup: point policy at the local copy + runs root
for ARM in a2 a1; do
  CFG="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_paired_${ARM}_smoke3.yaml"
  test -f "$CFG" || { echo "FATAL: config missing: $CFG" >&2; exit 1; }
  python3 - "$CFG" << 'PYEOF'
import sys, yaml
p = sys.argv[1]
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
print("config ready:", p, "| campaign:", cfg["campaign_id"])
PYEOF
done
step "STAGE 4/7 DONE: configs ready"

# data prepare once (A2 config; A1 shares the frozen split manifest)
CFG_A2="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_paired_a2_smoke3.yaml"
step "STAGE 4/7: data prepare (frozen split manifest)"
python3 -m rsi.cli data prepare --config "$CFG_A2" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', list(d.get('domains', {}).keys()))"
python3 -m rsi.cli data validate --config "$CFG_A2" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
step "STAGE 4/7 DONE"

run_arm () {  # $1=arm  $2=bank
  local ARM="$1" BANK="$2"
  local CFG="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_paired_${ARM}_smoke3.yaml"
  step "STAGE 5/7: torchrun arm=$ARM bank=$BANK (3 rollout batches)"
  unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
  torchrun \
    --nnodes=1 --nproc_per_node=8 \
    --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
    --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT:-29781}" \
    -m rsi.cli train --config "$CFG" --bank "$BANK" 2>&1 | tee "/tmp/rsi_smoke_${ARM}_full.log" | tail -60
  local RC=${PIPESTATUS[0]}
  step "arm=$ARM training exit rc=$RC"
  [ "$RC" = "0" ] || { step "FATAL: arm=$ARM training failed"; exit 1; }
}

run_arm a2 banks/alfworld_bank_adv_v1
run_arm a1 banks/empty

# ------------------------------------------------------- STAGE 6/7: verifier
step "STAGE 6/7: smoke verifier"
python3 - << 'PYVERIFY'
import json, glob, statistics, sys
from pathlib import Path

ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI/runs")
verdict = {"ok": False, "checks": []}

def check(name, cond, detail=""):
    verdict["checks"].append({"name": name, "ok": bool(cond), "detail": str(detail)[:400]})
    print(("  PASS " if cond else "  FAIL ") + name + (" | " + str(detail)[:200] if detail else ""))
    return bool(cond)

def load_batches(cid):
    out = {}
    for f in sorted(glob.glob(str(ROOT / cid / "rows" / "batch_*.json"))):
        p = json.loads(Path(f).read_text())
        out.setdefault(p["batch_index"], []).append(p)
    return out

ok = True

# ---- A2: real bank ---------------------------------------------------------
a2_batches = load_batches("harnessopd_adv_alfworld_paired_smoke_a2_r1")
res = ROOT / "harnessopd_adv_alfworld_paired_smoke_a2_r1" / "train" / "train_result.json"
a2_res = json.loads(res.read_text()) if res.exists() else {}
ok &= check("A2 train_result ok", a2_res.get("ok") is True, res)
ok &= check("A2 three batches dumped", len(a2_batches) == 3, list(a2_batches))
a2_rows = [r for pl in a2_batches.values() for sh in pl for r in sh["rows"]]
ok &= check("A2 rows non-empty", len(a2_rows) > 0, f"n={len(a2_rows)}")
ok &= check("A2 rows carry teacher_status field", all("teacher_status" in r for r in a2_rows))
n_ok = sum(1 for r in a2_rows if r.get("teacher_status") == "ok")
ok &= check("A2 paired scorer produced ok rows", n_ok > 0, f"ok={n_ok}/{len(a2_rows)}")
n_diff = sum(1 for r in a2_rows
             if r.get("teacher_status") == "ok" and r.get("guided_prefix_hash") != r.get("plain_prefix_hash"))
ok &= check("A2 real bank changed SOME prefixes", n_diff > 0, f"changed={n_diff}")
metrics_a2 = [json.loads(l) for l in (ROOT / "harnessopd_adv_alfworld_paired_smoke_a2_r1" / "train" / "metrics_global.jsonl").read_text().splitlines() if l.strip()]
aux_pos = [m for m in metrics_a2 if float(m.get("global_aux_decisions", 0)) > 0]
ok &= check("A2 aux decisions counted globally", len(aux_pos) > 0, f"batches={len(aux_pos)}")
aux_loss_vals = [float(m.get("rl_metrics", {}).get("aux_loss", 0)) for m in metrics_a2]
ok &= check("A2 aux term was non-zero on some batch", any(v != 0.0 for v in aux_loss_vals), aux_loss_vals)
d_bank_vals = [float(m.get("rl_metrics", {}).get("d_bank_abs_mean", 0)) for m in metrics_a2]
ok &= check("A2 d_bank_abs_mean > 0 somewhere", any(v > 0 for v in d_bank_vals), d_bank_vals)

# ---- A1: empty bank --------------------------------------------------------
a1_batches = load_batches("harnessopd_adv_alfworld_paired_smoke_a1_r1")
res1 = ROOT / "harnessopd_adv_alfworld_paired_smoke_a1_r1" / "train" / "train_result.json"
a1_res = json.loads(res1.read_text()) if res1.exists() else {}
ok &= check("A1 train_result ok", a1_res.get("ok") is True, res1)
ok &= check("A1 three batches dumped", len(a1_batches) == 3, list(a1_batches))
a1_rows = [r for pl in a1_batches.values() for sh in pl for r in sh["rows"]]
ok &= check("A1 rows non-empty", len(a1_rows) > 0, f"n={len(a1_rows)}")
n_diff1 = sum(1 for r in a1_rows
              if r.get("teacher_status") == "ok" and r.get("guided_prefix_hash") != r.get("plain_prefix_hash"))
ok &= check("A1 empty bank: guided==plain on ALL ok rows", n_diff1 == 0, f"changed={n_diff1}")
metrics_a1 = [json.loads(l) for l in (ROOT / "harnessopd_adv_alfworld_paired_smoke_a1_r1" / "train" / "metrics_global.jsonl").read_text().splitlines() if l.strip()]
aux_loss_1 = [float(m.get("rl_metrics", {}).get("aux_loss", 0)) for m in metrics_a1]
ok &= check("A1 aux_loss ≡ 0 on every batch", all(v == 0.0 for v in aux_loss_1), aux_loss_1)
d_bank_1 = [float(m.get("rl_metrics", {}).get("d_bank_abs_mean", 0)) for m in metrics_a1]
ok &= check("A1 d_bank_abs_mean ≡ 0", all(v == 0.0 for v in d_bank_1), d_bank_1)

# ---- pairing: same namespace, same episode plan ----------------------------
pa = ROOT / "harnessopd_adv_alfworld_paired_smoke_a2_r1" / "train" / "episode_plan.json"
pb = ROOT / "harnessopd_adv_alfworld_paired_smoke_a1_r1" / "train" / "episode_plan.json"
if pa.exists() and pb.exists():
    da, db = json.loads(pa.read_text()), json.loads(pb.read_text())
    ok &= check("A1/A2 episode plan digests MATCH", da.get("digest") == db.get("digest"),
                f"{da.get('digest','')[:16]} vs {db.get('digest','')[:16]}")
    ok &= check("A1/A2 same actor seed namespace", da.get("namespace") == db.get("namespace") == "pair-seed-17",
                da.get("namespace"))
else:
    ok &= check("episode_plan.json present for both arms", False, f"{pa.exists()} {pb.exists()}")

# ---- reward sanity: not all-zero -------------------------------------------
tr_a2 = a2_res.get("reward_trace", [])
ok &= check("A2 reward trace non-degenerate", len(tr_a2) > 0 and (max(tr_a2) > 0 or min(tr_a2) > 0),
            f"n={len(tr_a2)} mean={statistics.fmean(tr_a2) if tr_a2 else 0:.3f}")

steps_a2 = a2_res.get("optimizer_steps_done", 0)
ok &= check("A2 optimizer steps > 0", int(steps_a2 or 0) > 0, steps_a2)
steps_a1 = a1_res.get("optimizer_steps_done", 0)
ok &= check("A1 optimizer steps > 0", int(steps_a1 or 0) > 0, steps_a1)

verdict["ok"] = bool(ok)
out = ROOT / "harnessopd_adv_alfworld_paired_smoke_a2_r1" / "smoke_verdict.json"
out.write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
print("verdict written:", out, "| ok =", verdict["ok"])
sys.exit(0 if verdict["ok"] else 1)
PYVERIFY
VERIFY_RC=$?
step "STAGE 6/7 verifier rc=$VERIFY_RC"
[ "$VERIFY_RC" = "0" ] || { step "FATAL: smoke verifier FAILED — NOT a passing smoke"; exit 1; }

step "STAGE 7/7 DONE — PAIRED P0/P2 SMOKE GREEN"
step "paired p0p2 smoke END"
