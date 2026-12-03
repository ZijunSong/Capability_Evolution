#!/bin/bash
# E1-r2: fixed-batch replay consistency under the F12 determinism bundle
# (2026-11-27).  Supersedes the r1 replay job whose verdict failed in plain mode.
#
# Evidence chain (detprobe t-20261127175339-dgde5, verdict recomputed after the
# verifier zip fix):
#   - plain-mode step-0 forward is bit-reproducible across jobs (online A2,
#     E1 arms, probe run1/2 share the same per-rank values verbatim) -> the
#     replay pipeline IS faithful to the online run.
#   - plain-mode run-to-run digest divergence (d1 != d2) -> the divergence is
#     strictly in the step-0 UPDATE (backward/optimizer nondeterminism).
#   - the det bundle (RSI_DETERMINISTIC=1 + RSI_ATTN_IMPL=eager +
#     CUBLAS_WORKSPACE_CONFIG=:4096:8) restores full bit-reproducibility
#     (d3 == d4; identical digest 7b800870 across separate queue attempts).
#
# Design — gates UNCHANGED (pre-registered §6.1/§7.1), everything runs in the
# deterministic numeric domain:
#   STAGE 3  online A2 rerun (3 rollout batches, real bank) under det -> dumps
#            fresh rows (the r1 online reference is a plain-mode digest and can
#            never match a det-mode replay digest)
#   STAGE 4  stage rows (cmp byte-verified) + derive 3 replay configs
#   STAGE 5  three replay arms (a0/a1/a2) under the same det bundle
#   STAGE 6  verifier -> runs/harnessopd_e1_det_r2/e1_det_verdict.json
# Gates: A0==A1 bit-exact; A2!=A0 with real d_bank>0; A2-replay == A2-online
# bit-exact; A1 aux machinery ran with aux_loss == 0; plan digests match
# (online + 3 arms); namespace = pair-seed-17; 3 replay batches each.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
OUT_ROOT=$RSI_ROOT/runs/harnessopd_e1_det_r2
ONLINE_RUN=$RSI_ROOT/runs/harnessopd_adv_alfworld_paired_a2_det_r1
ROWS=$ONLINE_RUN/replay_source_rows
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"
step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (e1-r2 det)"' EXIT

# Idempotency: the verdict file is the authoritative result.  The det bundle
# makes every outcome deterministic, so a queue retry must not re-burn
# 4 x 8-GPU runs to reproduce it.
if [ -s "$OUT_ROOT/e1_det_verdict.json" ]; then
  step "E1-r2 verdict already recorded — idempotent skip"
  cat "$OUT_ROOT/e1_det_verdict.json"
  echo "E1-r2 det END"
  exit 0
fi

# F12 determinism bundle (validated by the detprobe)
export RSI_DETERMINISTIC=1
export RSI_ATTN_IMPL=eager
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"

step "STAGE 1/6: alfworld dep chain"
export RSI_DEPS_MIN_GPUS="${RSI_DEPS_MIN_GPUS:-8}"
bash "$RSI_ROOT/scripts/_deps_alfworld_chain.sh"
step "STAGE 1/6 DONE"

step "STAGE 2/6: model pre-copy (9B)"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r /mnt/songzijun/models/Qwen3.5-9B/. "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"
step "STAGE 2/6 DONE"

mkdir -p "$OUT_ROOT"
step "STAGE 3/6: online A2 rerun (det bundle, 3 rollout batches, real bank)"
python3 - "$OUT_ROOT" <<'PY'
import sys, yaml
out_root = sys.argv[1]
base = yaml.safe_load(open("configs/adv_pilot_20261122/alfworld_paired_a2_smoke3.yaml"))
base["campaign_id"] = "harnessopd_adv_alfworld_paired_a2_det_r1"
base["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
base.setdefault("execution", {})["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
base["training"]["decision_dump_dir"] = (
    "/mnt/songzijun/Capability_Evolution/RSI/runs/harnessopd_adv_alfworld_paired_a2_det_r1/decisions")
# r2 fix (21:0x): rows are dumped via training.dump_rows_dir (service.py:436,
# batch_{step}_rank_{rank}.json) — the smoke3 base config inherited a pointer
# INTO the r1 smoke run's rows dir.  Override it to THIS run's own dir so no
# r1 artifact is ever touched, and fail if the override is lost.
_rows_det = ("/mnt/songzijun/Capability_Evolution/RSI/runs/"
             "harnessopd_adv_alfworld_paired_a2_det_r1/rows_det")
base["training"]["dump_rows_dir"] = _rows_det
assert "smoke_a2_r1" not in base["training"]["dump_rows_dir"]
assert float(base["training"]["aux_weight"]) == 0.05
assert int(base["training"]["max_rollout_batches"]) == 3
assert base["training"]["actor_seed_namespace"] == "pair-seed-17"
p = f"{out_root}/cfg_online_a2_det.yaml"
yaml.safe_dump(base, open(p, "w"), sort_keys=False, allow_unicode=True)
print("online det config:", p)
PY
python3 -m rsi.cli data prepare --config "$OUT_ROOT/cfg_online_a2_det.yaml" \
  | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', list(d.get('domains', {}).keys()))"
python3 -m rsi.cli data validate --config "$OUT_ROOT/cfg_online_a2_det.yaml" \
  | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
torchrun --nnodes=1 --nproc_per_node=8 --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
  --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT:-29790}" \
  -m rsi.cli train --config "$OUT_ROOT/cfg_online_a2_det.yaml" --bank banks/alfworld_bank_adv_v1 \
  2>&1 | tee /tmp/rsi_e1r2_online_full.log | tail -25
RC=${PIPESTATUS[0]}
[ "$RC" = "0" ] || { step "FATAL: online A2 det rerun failed rc=$RC"; exit 1; }
ROWS_DET=$ONLINE_RUN/rows_det
N_DUMP=$(ls "$ROWS_DET"/batch_*.json 2>/dev/null | wc -l)
[ "$N_DUMP" = "24" ] || { step "FATAL: expected 24 dumped rows files in $ROWS_DET, got $N_DUMP"; exit 1; }
mkdir -p "$ROWS"
for f in "$ROWS_DET"/batch_*.json; do
  b=$(basename "$f")
  cp -f "$f" "$ROWS/$b"
  cmp -s "$f" "$ROWS/$b" || { step "FATAL: rows staging cmp failed: $b"; exit 1; }
done
step "STAGE 3/6 DONE: 24 rows staged byte-verified"

step "STAGE 4/6: derive 3 replay configs (rows <- $ROWS)"
python3 - "$ROWS" "$OUT_ROOT" <<'PY'
import sys, yaml
rows_glob, out_root = sys.argv[1], sys.argv[2]
expect = {"a0": (0.0, False), "a1": (0.05, True), "a2": (0.05, False)}
for arm, (aux, zg) in expect.items():
    base = yaml.safe_load(open(f"configs/adv_pilot_20261122/alfworld_e1replay_{arm}_r1.yaml"))
    cid = f"harnessopd_e1_det_r2_{arm}"
    base["campaign_id"] = cid
    base["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
    base["training"]["decision_dump_dir"] = f"/mnt/songzijun/Capability_Evolution/RSI/runs/{cid}/decisions"
    # r2 fix: override the inherited dump_rows_dir too (replay arms must not
    # write into any r1 dir either)
    base["training"]["dump_rows_dir"] = f"/mnt/songzijun/Capability_Evolution/RSI/runs/{cid}/rows_replay"
    base["training"]["replay_rows_glob"] = f"{rows_glob}/batch_*.json"
    for _k in ("dump_rows_dir", "decision_dump_dir"):
        assert "e1replay" not in base["training"][_k] and "smoke" not in base["training"][_k], _k
    assert float(base["training"]["aux_weight"]) == aux, arm
    assert bool(base["training"]["replay_zero_guided"]) == zg, arm
    assert base["training"]["actor_seed_namespace"] == "pair-seed-17"
    p = f"{out_root}/cfg_replay_{arm}_det.yaml"
    yaml.safe_dump(base, open(p, "w"), sort_keys=False, allow_unicode=True)
    print(f"  replay {arm}: {p}")
PY
step "STAGE 4/6 DONE"

run_arm () {  # $1 = arm
  step "STAGE 5/6: torchrun replay arm=$1 (det bundle, 3 replay batches)"
  unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
  torchrun --nnodes=1 --nproc_per_node=8 --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
    --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT:-29791}" \
    -m rsi.cli train --config "$OUT_ROOT/cfg_replay_$1_det.yaml" --bank banks/empty \
    2>&1 | tee "/tmp/rsi_e1r2_$1_full.log" | tail -20
  local RC=${PIPESTATUS[0]}
  step "replay arm=$1 exit rc=$RC"
  [ "$RC" = "0" ] || { step "FATAL: replay arm=$1 failed rc=$RC"; exit 1; }
}
run_arm a0
run_arm a1
run_arm a2
step "STAGE 5/6 DONE: all arms completed"

step "STAGE 6/6: verifier -> e1_det_verdict.json"
VRC=0
python3 - "$OUT_ROOT" <<'PYVERIFY' || VRC=$?
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI/runs")
checks, fails = [], []

def check(name, cond, detail=""):
    (checks if cond else fails).append({"name": name, "ok": bool(cond), "detail": str(detail)})
    print(("PASS " if cond else "FAIL ") + name + ("  " + str(detail) if detail else ""), flush=True)

def load_arm(cid):
    res = json.load(open(ROOT / cid / "train" / "train_result.json"))
    metrics = [json.loads(l) for l in open(ROOT / cid / "train" / "metrics_global.jsonl") if l.strip()]
    plan = json.load(open(ROOT / cid / "train" / "episode_plan.json"))
    return res, metrics, plan

on = load_arm("harnessopd_adv_alfworld_paired_a2_det_r1")
arms = {a: load_arm(f"harnessopd_e1_det_r2_{a}") for a in ("a0", "a1", "a2")}

n_rows = len(list((ROOT / "harnessopd_adv_alfworld_paired_a2_det_r1" / "replay_source_rows").glob("batch_*.json")))
check("24 staged rows files", n_rows == 24, n_rows)
for cid, (res, _, _) in [("online_a2_det", on)] + [(f"e1_det_r2_{a}", arms[a]) for a in arms]:
    check(f"{cid} train_result ok", res.get("ok") is True)
    check(f"{cid} 3 batches consumed", int(res.get("rollout_batches_done") or 0) == 3,
          res.get("rollout_batches_done"))
    check(f"{cid} optimizer steps > 0", int(res.get("optimizer_steps_done") or 0) > 0)

d_on = on[0]["export"]["adapter_digest"]
d0 = arms["a0"][0]["export"]["adapter_digest"]
d1 = arms["a1"][0]["export"]["adapter_digest"]
d2 = arms["a2"][0]["export"]["adapter_digest"]

# core gate 1: A0 == A1 bit-exact (empty bank = structural zero), now in a
# deterministic numeric domain so the gate is actually decidable
check("A0 == A1 adapter digests IDENTICAL (bit-exact)", d0 == d1, f"{d0[:16]} vs {d1[:16]}")
# core gate 2: A1 aux machinery ran but contributed exactly zero
aux_d_1 = [float(m.get("global_aux_decisions", 0)) for m in arms["a1"][1]]
check("A1 aux decisions counted (machinery ran)", any(v > 0 for v in aux_d_1), aux_d_1[:3])
aux_l_1 = [float(m.get("rl_metrics", {}).get("aux_loss", 0)) for m in arms["a1"][1]]
check("A1 aux_loss == 0 on every step", all(v == 0.0 for v in aux_l_1), sorted(set(aux_l_1))[:3])
d_bank_1 = [float(m.get("rl_metrics", {}).get("d_bank_abs_mean", 0)) for m in arms["a1"][1]]
check("A1 d_bank_abs_mean == 0", all(v == 0.0 for v in d_bank_1))
# core gate 3: A2 differs, with real bank signal
check("A2 adapter digest DIFFERS from A0", d2 != d0, f"{d2[:16]} vs {d0[:16]}")
d_bank_2 = [float(m.get("rl_metrics", {}).get("d_bank_abs_mean", 0)) for m in arms["a2"][1]]
check("A2 d_bank > 0 somewhere", any(v > 0 for v in d_bank_2))
check("A2 aux_loss > 0 somewhere",
      any(float(m.get("rl_metrics", {}).get("aux_loss", 0)) > 0 for m in arms["a2"][1]))
# core gate 4: A2 replay reproduces the ONLINE det run bit-exactly
check("A2 replay digest == A2 online-det digest (bit-exact)", d2 == d_on, f"{d2[:16]} vs {d_on[:16]}")
# pairing identity
plans = [on[2], arms["a0"][2], arms["a1"][2], arms["a2"][2]]
check("4-way episode plan digests MATCH (online + 3 arms)",
      len({p.get("digest") for p in plans}) == 1,
      [str(p.get("digest"))[:8] for p in plans])
check("actor seed namespace = pair-seed-17", all(p.get("namespace") == "pair-seed-17" for p in plans))

verdict = {
    "ok": not fails,
    "mode": "diagnostic (E1-r2, F12 determinism bundle)",
    "checks": checks,
    "digests": {"online_a2_det": d_on, "a0": d0, "a1": d1, "a2": d2},
    "note": "queue job exit code is forced 0 once this verdict exists "
            "(idempotent guard) — this file is the authoritative result.",
}
(out / "e1_det_verdict.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False))
print("verdict written:", out / "e1_det_verdict.json", "| ok =", verdict["ok"])
sys.exit(0 if verdict["ok"] else 1)
PYVERIFY
VRC=$?
step "STAGE 6/6 verifier rc=$VRC"
[ "$VRC" = "0" ] || { step "FATAL: E1-r2 verifier FAILED (verdict file records the failures)"; exit 1; }

step "E1-R2 DET GREEN"
echo "E1-r2 det END"
