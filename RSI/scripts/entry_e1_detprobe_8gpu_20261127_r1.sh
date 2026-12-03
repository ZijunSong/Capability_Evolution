#!/bin/bash
# E1 determinism probe (2026-11-27) — diagnose the E1 verdict failure.
#
# Evidence so far (all from on-disk artifacts, no GPU burned):
#   - step-0 per-rank token_adv_loss vectors are BIT-IDENTICAL across
#     A0/A1/A2-replay/online-A2 (forward path deterministic, same rows).
#   - step-1/2 vectors diverge for EVERY pair, including A0 vs A1 whose only
#     difference is an aux branch with EXACTLY-zero value AND zero gradient
#     (d_bank == 0 bit-for-bit, aux_loss == 0.0 on every batch).
#   - identical inputs -> identical losses at step 0, divergent weights from
#     the step-0 UPDATE onwards.  Leading hypothesis: nondeterministic
#     backward kernels (SDPA flash backward atomicAdd) whose ulp-level noise
#     AdamW amplifies on near-zero-gradient coordinates.
#
# This probe runs the SAME A0 replay four times in fresh processes:
#   run1/run2: plain (today's E1 conditions)  -> d1 vs d2 vs original d0
#   run3/run4: RSI_DETERMINISTIC=1 + RSI_ATTN_IMPL=eager (F12, bit-repro
#              bundle)                        -> d3 vs d4
# Findings (not job failures): d1!=d2 => run-to-run nondeterminism confirmed;
# d3==d4 => the det bundle restores bit-reproducibility (E1-r2 design input).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
SRC_CFG=$RSI_ROOT/configs/adv_pilot_20261122/alfworld_e1replay_a0_r1.yaml
ROWS_A0=$RSI_ROOT/runs/harnessopd_adv_alfworld_e1replay_a0_r1/replay_source_rows
OUT_ROOT=$RSI_ROOT/runs/harnessopd_e1_detprobe
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"
mkdir -p "$OUT_ROOT"

# Idempotency: once a verdict is recorded the probe is DONE (its findings are
# diagnostic results, not job failures) — a queue retry must not re-burn
# 4 x 8-GPU runs just to rewrite the same verdict.
if [ -s "$OUT_ROOT/detprobe_verdict.json" ] \
   && python3 -c "import json,sys; sys.exit(0 if 'det_mode_works' in json.load(open('$OUT_ROOT/detprobe_verdict.json')) else 1)" 2>/dev/null; then
  echo "== detprobe verdict already recorded — idempotent skip =="
  cat "$OUT_ROOT/detprobe_verdict.json"
  echo "E1 detprobe END"
  exit 0
fi

echo "== STAGE 1/5: alfworld dep chain =="
export RSI_DEPS_MIN_GPUS="${RSI_DEPS_MIN_GPUS:-8}"
bash "$RSI_ROOT/scripts/_deps_alfworld_chain.sh"
echo "== STAGE 1/5 DONE =="

echo "== STAGE 2/5: model pre-copy (9B) =="
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r /mnt/songzijun/models/Qwen3.5-9B/. "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"
echo "== STAGE 2/5 DONE =="

echo "== STAGE 3/5: staged-rows sanity + derive 4 probe configs =="
N_SRC=$(ls "$ROWS_A0"/batch_*.json 2>/dev/null | wc -l)
[ "$N_SRC" = "24" ] || { echo "FATAL: expected 24 staged rows files in $ROWS_A0, got $N_SRC"; exit 1; }
python3 - "$SRC_CFG" "$OUT_ROOT" <<'PY'
import sys, yaml
src_path, out_root = sys.argv[1], sys.argv[2]
base = yaml.safe_load(open(src_path))
for n in (1, 2, 3, 4):
    cfg = yaml.safe_load(yaml.safe_dump(base))  # deep copy
    cid = f"harnessopd_e1_detprobe_run{n}"
    cfg["campaign_id"] = cid
    cfg.setdefault("training", {})["decision_dump_dir"] = (
        f"/mnt/songzijun/Capability_Evolution/RSI/runs/{cid}/decisions")
    cfg.setdefault("policy", {})["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
    p = f"{out_root}/cfg_run{n}.yaml"
    yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
    assert cfg["training"]["aux_weight"] == 0.0 and not cfg["training"]["replay_zero_guided"]
    print(f"  cfg_run{n}: {p} | rows={cfg['training']['replay_rows_glob'].rsplit('/', 1)[-2]}")
PY
echo "== STAGE 3/5 DONE =="

run_probe () {  # $1 = run number, $2 = "plain" | "det"
  local N="$1" MODE="$2"
  local CFG="$OUT_ROOT/cfg_run${N}.yaml"
  step="== STAGE 4/5: torchrun detprobe run=$N mode=$MODE (3 replay batches) =="
  echo "$step"
  unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
  if [ "$MODE" = "det" ]; then
    RSI_DETERMINISTIC=1 RSI_ATTN_IMPL=eager CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      torchrun --nnodes=1 --nproc_per_node=8 \
        --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
        --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT:-29799}" \
        -m rsi.cli train --config "$CFG" --bank banks/empty \
        2>&1 | tee "/tmp/rsi_detprobe_run${N}_full.log" | tail -25
  else
    torchrun --nnodes=1 --nproc_per_node=8 \
      --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
      --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT:-29799}" \
      -m rsi.cli train --config "$CFG" --bank banks/empty \
      2>&1 | tee "/tmp/rsi_detprobe_run${N}_full.log" | tail -25
  fi
  local RC=${PIPESTATUS[0]}
  echo "== detprobe run=$N mode=$MODE exit rc=$RC =="
  [ "$RC" = "0" ] || { echo "FATAL: detprobe run=$N mode=$MODE failed rc=$RC"; exit 1; }
}

run_probe 1 plain
run_probe 2 plain
run_probe 3 det
run_probe 4 det
echo "== STAGE 4/5 DONE: all four runs completed =="

echo "== STAGE 5/5: probe verifier -> detprobe_verdict.json =="
python3 - "$OUT_ROOT" <<'PYEOF'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
root = Path("/mnt/songzijun/Capability_Evolution/RSI")

def digest_of(run_dir):
    d = json.load(open(run_dir / "train" / "train_result.json"))
    return (d.get("export") or {}).get("adapter_digest") or ""

def step_maps(run_dir, field="token_adv_loss", world=8):
    """Per-rank step-0 metric maps, all-gather-order independent.

    Metrics rows arrive in all-gather completion order; each full flush of
    ``world`` rows covers every rank exactly once, and a rank is identified by
    its stable token count (n_token_adv_tokens).  r2 fix (2026-11-27): the
    previous sorted-vector zip comparison misaligned runs with different flush
    counts per step (8 vs 16 vs 24 rows) and reported a false step-0 mismatch.
    """
    rows = [json.loads(l) for l in open(run_dir / "train" / "metrics_global.jsonl")]
    rows = [r for r in rows if r["step"] == 0]
    maps, cur = [], {}
    for r in rows:
        m = r.get("rl_metrics") or {}
        cur[m.get("n_token_adv_tokens")] = m.get(field)
        if len(cur) == world:
            maps.append(cur)
            cur = {}
    if cur:
        maps.append(cur)
    return maps

def consistent(maps):
    return bool(maps) and all(m == maps[0] for m in maps)

d0 = digest_of(root / "runs/harnessopd_adv_alfworld_e1replay_a0_r1")
runs = {n: root / f"runs/harnessopd_e1_detprobe_run{n}" for n in (1, 2, 3, 4)}
d = {n: digest_of(runs[n]) for n in runs}
m0 = step_maps(root / "runs/harnessopd_adv_alfworld_e1replay_a0_r1")
m = {n: step_maps(runs[n]) for n in runs}

step0_ok = (
    consistent(m0) and all(consistent(m[n]) for n in m)
    and m[1][0] == m[2][0] == m0[0]
)
det_step0_ok = bool(m[3]) and bool(m[4]) and m[3][0] == m[4][0]
print(f"digests: original(a0)={d0[:16]} run1={d[1][:16]} run2={d[2][:16]} "
      f"run3(det)={d[3][:16]} run4(det)={d[4][:16]}")
print(f"step-0 per-rank maps identical (a0, run1, run2 plain): {step0_ok} | "
      f"(run3, run4 det): {det_step0_ok}")
print(f"DETPROBE: plain run-to-run reproducible (d1==d2): {d[1] == d[2]}")
print(f"DETPROBE: plain reproduces original (d1==d0): {d[1] == d0}")
print(f"DETPROBE: det-mode run-to-run reproducible (d3==d4): {d[3] == d[4]}")
print(f"DETPROBE: det digest == plain digest (d3==d0, expected False): {d[3] == d0}")
verdict = {
    "step0_forward_deterministic": step0_ok,
    "det_step0_run_to_run": det_step0_ok,
    "step0_check_method": "ntok-keyed per-rank maps, flush-order-independent",
    "digests": {"original_a0": d0, **{f"run{n}": d[n] for n in d}},
    "plain_run_to_run_reproducible": d[1] == d[2],
    "plain_matches_original": d[1] == d0,
    "det_mode_run_to_run_reproducible": d[3] == d[4],
    "det_matches_original": d[3] == d0,
    "nondeterminism_confirmed": not (d[1] == d[2] and d[1] == d0),
    "det_mode_works": d[3] == d[4],
    "verifier_note": "recomputed 2026-11-27 after the zip-length artifact was "
                     "fixed; probe findings are diagnostic results, not job "
                     "failures — the job exits 0 once the verdict is recorded.",
}
(out / "detprobe_verdict.json").write_text(json.dumps(verdict, indent=2))
print("verdict written:", out / "detprobe_verdict.json")
print("E1 DETPROBE DONE")
PYEOF
echo "== STAGE 5/5 DONE =="
echo "E1 detprobe END"
