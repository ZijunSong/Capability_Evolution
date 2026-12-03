#!/bin/bash
# E1 fixed-batch replay (plan §6.1, 2026-11-27) — 9B, 8 ranks, 3 replay batches.
#   All three arms replay the A2 smoke run's dumped rows (identical row set;
#   only the aux config differs):
#     A0  aux_weight=0                      -> pure outcome CISPO
#     A1  aux_weight=0.05 + zero_guided     -> aux machinery runs, d_bank ≡ 0
#     A2  aux_weight=0.05, original rows    -> real bank signal
#   Rank-ALIGNED sharding: rank r owns exactly its online rows/rewards, so
#   every all-reduced normalizer is bit-identical to the online batch.
#   STAGE 8  λ probe (§5.2) on the same staged rows, 4 λ values in parallel
#            on cuda:0-3.
#   STAGE 9  verifier writes e1_verdict.json; rc=0 ONLY if every acceptance
#            point holds (A0/A1 digests equal, A2 differs and matches the
#            ONLINE A2 smoke digest, A1 aux is a structural no-op).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (e1 replay)"' EXIT

# Idempotency (2026-11-27): the r1 verdict is a DIAGNOSTIC outcome — once
# e1_verdict.json is on disk this job is complete.  Queue retries must not
# re-burn 3 x 8-GPU arm runs only to reproduce the same verdict (plain-mode
# run-to-run divergence is proven by the detprobe; E1-r2 with the F12 det
# bundle supersedes this run).
if [ -s runs/harnessopd_adv_alfworld_e1replay_a2_r1/e1_verdict.json ]; then
  step "E1 r1 verdict already recorded — idempotent skip (diagnostic outcome preserved)"
  cat runs/harnessopd_adv_alfworld_e1replay_a2_r1/e1_verdict.json
  echo "E1 replay END"
  exit 0
fi

step "START E1 replay"
step "host=$(hostname) uid=$(id -u)"
command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || echo "nvidia-smi FAILED"

export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"

# ------------------------------------------------------- JuiceFS-hardened staging
_RSI_SCRIPTS_LOCAL=/tmp/rsi_e1_replay_scripts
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

# ------------------------------------------------------- STAGE 2: compile gate
step "STAGE 2/9: compile gate (service replay path + probe)"
python3 -m py_compile "$RSI_ROOT/src/rsi/training/service.py" "$RSI_ROOT/scripts/e1_gradient_probe.py" \
  || { step "FATAL: py_compile failed"; exit 1; }
step "STAGE 2/9 DONE"

# ------------------------------------------------------- STAGE 3: model pre-copy
step "STAGE 3/9: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/" && info "model copied: $(du -sh "$MODEL_LOCAL" | cut -f1)"
else
  info "model already staged: $(du -sh "$MODEL_LOCAL" | cut -f1)"
fi
step "STAGE 3/9 DONE"

# shared config fixup: point policy at the local copy + runs root
for ARM in a0 a1 a2; do
  CFG="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e1replay_${ARM}_r1.yaml"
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
step "STAGE 4/9 DONE: configs ready"

# ------------------------------------------------------- STAGE 5: stage rows
SMOKE_A2="$RSI_ROOT/runs/harnessopd_adv_alfworld_paired_smoke_a2_r1"
step "STAGE 5/9: stage A2-smoke rows into each arm's replay_source_rows"
N_SRC=$(ls "$SMOKE_A2/rows"/batch_*.json 2>/dev/null | wc -l)
[ "$N_SRC" = "24" ] || { step "FATAL: expected 24 dumped row files (3 batches x 8 ranks), got $N_SRC"; exit 1; }
for ARM in a0 a1 a2; do
  DST="$RSI_ROOT/runs/harnessopd_adv_alfworld_e1replay_${ARM}_r1/replay_source_rows"
  rm -rf "$DST"; mkdir -p "$DST"
  for f in "$SMOKE_A2/rows"/batch_*.json; do
    cp -f "$f" "$DST/"
    cmp -s "$f" "$DST/$(basename "$f")" || { step "FATAL: staged row corrupted: $f"; exit 1; }
  done
  info "arm=$ARM staged $(ls "$DST" | wc -l) files"
done
step "STAGE 5/9 DONE"

# data prepare once (a0 config; all arms share the frozen split manifest)
CFG_A0="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e1replay_a0_r1.yaml"
step "STAGE 6/9: data prepare (frozen split manifest)"
python3 -m rsi.cli data prepare --config "$CFG_A0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', list(d.get('domains', {}).keys()))"
python3 -m rsi.cli data validate --config "$CFG_A0" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
step "STAGE 6/9 DONE"

run_arm () {  # $1=arm  $2=bank
  local ARM="$1" BANK="$2"
  local CFG="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e1replay_${ARM}_r1.yaml"
  step "STAGE 7/9: torchrun arm=$ARM bank=$BANK (3 replay batches)"
  unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
  torchrun \
    --nnodes=1 --nproc_per_node=8 \
    --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
    --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT:-29791}" \
    -m rsi.cli train --config "$CFG" --bank "$BANK" 2>&1 | tee "/tmp/rsi_e1replay_${ARM}_full.log" | tail -40
  local RC=${PIPESTATUS[0]}
  step "arm=$ARM replay exit rc=$RC"
  [ "$RC" = "0" ] || { step "FATAL: arm=$ARM replay failed"; exit 1; }
}

run_arm a0 banks/empty
run_arm a1 banks/empty
run_arm a2 banks/alfworld_bank_adv_v1

# ------------------------------------------------------- STAGE 8: λ probe
step "STAGE 8/9: λ gradient probe (§5.2) — 4 λ values in parallel, cuda:0-3"
STAGED_A2="$RSI_ROOT/runs/harnessopd_adv_alfworld_e1replay_a2_r1/replay_source_rows"
CFG_A2="$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e1replay_a2_r1.yaml"
PROBE_PIDS=()
_i=0
for LAM in 0.01 0.05 0.1 0.5; do
  python3 "$RSI_ROOT/scripts/e1_gradient_probe.py" \
    --rows-dir "$STAGED_A2" --config "$CFG_A2" \
    --out "$RSI_ROOT/runs/harnessopd_adv_alfworld_e1replay_a2_r1/lambda_probe_l${LAM}.json" \
    --device "cuda:$_i" --lambdas "$LAM" --max-batches 3 \
    > "/tmp/rsi_probe_l${LAM}.log" 2>&1 &
  PROBE_PIDS+=($!)
  _i=$((_i + 1))
done
_PROBE_RC=0
for pid in "${PROBE_PIDS[@]}"; do
  wait "$pid" || _PROBE_RC=1
done
[ "$_PROBE_RC" = "0" ] || { step "FATAL: λ probe failed"; tail -20 /tmp/rsi_probe_l*.log; exit 1; }
python3 - << 'PYMERGE'
import json, glob
from pathlib import Path
out = {"summary": {}}
for f in sorted(glob.glob("/mnt/songzijun/Capability_Evolution/RSI/runs/harnessopd_adv_alfworld_e1replay_a2_r1/lambda_probe_l*.json")):
    d = json.loads(Path(f).read_text())
    for lam, s in d.get("lambda_summary", {}).items():
        out["summary"][lam] = s
    out.setdefault("in_band", []).extend(d.get("lambda_in_5_10pct_band") or [])
Path("/mnt/songzijun/Capability_Evolution/RSI/runs/harnessopd_adv_alfworld_e1replay_a2_r1/lambda_probe_summary.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
for lam, s in sorted(out["summary"].items()):
    print(f"  λ={lam}: ratio={s['ratio_mean']:.4f} cosine={s['cosine_mean']:.4f}")
print("  in 5-10% band:", out["in_band"])
PYMERGE
step "STAGE 8/9 DONE"

# ------------------------------------------------------- STAGE 9: verifier
step "STAGE 9/9: E1 verifier"
python3 - << 'PYVERIFY'
import json, glob, sys
from pathlib import Path

ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI/runs")
verdict = {"ok": False, "checks": []}

def check(name, cond, detail=""):
    verdict["checks"].append({"name": name, "ok": bool(cond), "detail": str(detail)[:400]})
    print(("  PASS " if cond else "  FAIL ") + name + (" | " + str(detail)[:200] if detail else ""))
    return bool(cond)

def load_arm(arm):
    cid = f"harnessopd_adv_alfworld_e1replay_{arm}_r1"
    res = json.loads((ROOT / cid / "train" / "train_result.json").read_text())
    metrics = [json.loads(l) for l in (ROOT / cid / "train" / "metrics_global.jsonl").read_text().splitlines() if l.strip()]
    plan = json.loads((ROOT / cid / "train" / "episode_plan.json").read_text())
    return res, metrics, plan

ok = True
arms = {}
for arm in ("a0", "a1", "a2"):
    try:
        arms[arm] = load_arm(arm)
    except Exception as e:  # noqa: BLE001
        ok &= check(f"{arm} artifacts present", False, repr(e))
        arms[arm] = None

if all(arms.values()):
    for arm in ("a0", "a1", "a2"):
        res, metrics, plan = arms[arm]
        ok &= check(f"{arm} train_result ok", res.get("ok") is True)
        ok &= check(f"{arm} 3 replay batches consumed", int(res.get("rollout_batches_done") or 0) == 3,
                    res.get("rollout_batches_done"))
        n_steps = int(res.get("optimizer_steps_done") or 0)
        ok &= check(f"{arm} optimizer steps > 0", n_steps > 0, n_steps)

    # ---- core gate 1: A0 and A1 must be bit-identical updates ---------------
    da = arms["a0"][0]["export"]["adapter_digest"]
    db = arms["a1"][0]["export"]["adapter_digest"]
    ok &= check("A0/A1 adapter digests IDENTICAL (empty bank = structural no-op)", da == db,
                f"{da[:16]} vs {db[:16]}")
    ok &= check("A0/A1 same optimizer step count",
                arms["a0"][0]["optimizer_steps_done"] == arms["a1"][0]["optimizer_steps_done"])

    # ---- core gate 2: A1 aux machinery ran but contributed exactly zero -----
    _, m1, _ = arms["a1"]
    aux_d_1 = [float(m.get("global_aux_decisions", 0)) for m in m1]
    ok &= check("A1 aux decisions counted (machinery ran)", any(v > 0 for v in aux_d_1), aux_d_1)
    aux_l_1 = [float(m.get("rl_metrics", {}).get("aux_loss", 0)) for m in m1]
    ok &= check("A1 aux_loss ≡ 0 on every batch", all(v == 0.0 for v in aux_l_1), aux_l_1)
    d_bank_1 = [float(m.get("rl_metrics", {}).get("d_bank_abs_mean", 0)) for m in m1]
    ok &= check("A1 d_bank_abs_mean ≡ 0", all(v == 0.0 for v in d_bank_1), d_bank_1)
    _, m0, _ = arms["a0"]
    aux_l_0 = [float(m.get("rl_metrics", {}).get("aux_loss", 0)) for m in m0]
    ok &= check("A0 aux_loss ≡ 0 (aux_weight=0)", all(v == 0.0 for v in aux_l_0), aux_l_0)

    # ---- core gate 3: A2 differs, with real bank signal ---------------------
    d0 = arms["a0"][0]["export"]["adapter_digest"]
    d2 = arms["a2"][0]["export"]["adapter_digest"]
    ok &= check("A2 adapter digest DIFFERS from A0", d2 != d0, f"{d0[:16]} vs {d2[:16]}")
    _, m2, _ = arms["a2"]
    d_bank_2 = [float(m.get("rl_metrics", {}).get("d_bank_abs_mean", 0)) for m in m2]
    ok &= check("A2 d_bank_abs_mean > 0 somewhere", any(v > 0 for v in d_bank_2), d_bank_2)
    aux_l_2 = [float(m.get("rl_metrics", {}).get("aux_loss", 0)) for m in m2]
    ok &= check("A2 aux_loss > 0 somewhere", any(v > 0 for v in aux_l_2), aux_l_2)

    # ---- core gate 4: A2 replay reproduces the ONLINE A2 smoke run ---------
    online = json.loads(
        (ROOT / "harnessopd_adv_alfworld_paired_smoke_a2_r1" / "train" / "train_result.json").read_text()
    )
    d_online = online["export"]["adapter_digest"]
    ok &= check("A2 replay digest == A2 ONLINE smoke digest (bit-exact)", d2 == d_online,
                f"{d2[:16]} vs {d_online[:16]}")
    ok &= check("A2 replay/online same optimizer step count",
                int(arms["a2"][0].get("optimizer_steps_done") or 0)
                == int(online.get("optimizer_steps_done") or 0))

    # ---- pairing identity ----------------------------------------------------
    plans = [arms[a][2] for a in ("a0", "a1", "a2")]
    ok &= check("3-arm episode plan digests MATCH", plans[0]["digest"] == plans[1]["digest"] == plans[2]["digest"])
    ok &= check("actor seed namespace = pair-seed-17", all(p.get("namespace") == "pair-seed-17" for p in plans))

verdict["ok"] = bool(ok)
out = ROOT / "harnessopd_adv_alfworld_e1replay_a2_r1" / "e1_verdict.json"
out.write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
print("verdict written:", out, "| ok =", verdict["ok"])
sys.exit(0 if verdict["ok"] else 1)
PYVERIFY
VERIFY_RC=$?
step "STAGE 9/9 verifier rc=$VERIFY_RC"
[ "$VERIFY_RC" = "0" ] || { step "FATAL: E1 verifier FAILED"; exit 1; }

step "E1 REPLAY GREEN"
echo "e1 replay END"
