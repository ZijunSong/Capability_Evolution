#!/usr/bin/env bash
# Round B1 probe — seed-7 supplement, ALFWorld 9B (2026-12-07, user request:
# 补测第三组 so the pre-training teacher/student numbers get an n=3
# mean±std).  Fork of the 12-05 formal probe entry VERBATIM except:
#   - SEEDS=(7) single seed, new campaign/runs root (no artifact collision)
#   - same three arms min/R/E (minimal kept: analyzer's arms x seeds
#     completeness gate + a free third cell; R-min==0 re-checked on s7)
#   - NEW n=3 aggregation block (formal only): reads the 12-05 formal eval
#     JSONs (frozen task_success counts asserted — 12-05 report cannot drift
#     under this summary) + this run's seed-7 eval JSONs, emits
#     probe/n3_summary.json (per-seed pp, mean, sample std ddof=1).
# The frozen 2-seed four-gate acceptance (B1-D doc §四) is NOT touched —
# seed 7 is an additional measurement, not a gate re-registration.
#
# Arms identical to the 12-05 formal probe (doc:
# alfworld_roundB1_probe_partial_internalization_20261205.md):
#   min — H0 minimal harness (floor reference, empty bank 1beba6d6)
#   R   — banks/round_20261202/round_b1_residual (60495c0c) = student cell
#   E   — banks/round_20261202/round_b1_full (a8107d83) = teacher cell
# Same frozen decision_dev panel (96, digest 62f9b00cfd142c27), same round
# split manifest, same M_0 bare base (no adapter), official scorer.
#
# Smoke (ROUND_B1PROBES7_SMOKE=1): decision_dev capped to 6 tasks, seed 7 —
# validates dep chain, bank loading, the seed-7 path and the report end to
# end.  n=3 block is formal-only (needs 96-task artifacts).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
RUNTIME_CFG=/tmp/rsi_round_b1_probe_alfworld9b_s7_cfg.yaml
SMOKE="${ROUND_B1PROBES7_SMOKE:-0}"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round b1 probe s7 alfworld9b)"' EXIT

if [ "$SMOKE" = "1" ]; then
  CAMPAIGN="round_b1_probe_alfworld9b_s7smoke_20261207"
  MAX_TASKS_FLAG="--max-per-domain 6"
  SEEDS=(7)
  EXPECT_TASKS=6
  OUT_ROOT="$RSI_ROOT/runs/round_b1_probe_alfworld9b_s7smoke_20261207"
else
  CAMPAIGN="round_b1_probe_alfworld9b_s7_20261207"
  MAX_TASKS_FLAG=""
  SEEDS=(7)
  EXPECT_TASKS=96
  OUT_ROOT="$RSI_ROOT/runs/round_b1_probe_alfworld9b_s7_20261207"
fi
mkdir -p "$OUT_ROOT/probe"

step "identity: compiled bank digests (loader口径) vs plan-designated constants"
BANK_DIGESTS=$(PYTHONPATH="$RSI_ROOT/src" python3 - <<PY
from rsi.harness.loader import load_bank, load_empty_bank
r = load_bank("$RSI_ROOT/banks/round_20261202/round_b1_residual")
f = load_bank("$RSI_ROOT/banks/round_20261202/round_b1_full")
print(r.bank_digest)
print(f.bank_digest)
print(load_empty_bank().bank_digest)
PY
)
RESIDUAL_DIGEST=$(echo "$BANK_DIGESTS" | sed -n 1p)
FULL_DIGEST=$(echo "$BANK_DIGESTS" | sed -n 2p)
EMPTY_DIGEST=$(echo "$BANK_DIGESTS" | sed -n 3p)
# plan-designated compiled products — loud refuse if the banks drifted
test "$RESIDUAL_DIGEST" = "60495c0c5ee9a13971e59bf0c273cc801faa1f58bd055aae46200dd8804c41b0" \
  || { echo "[FATAL] residual bank digest drifted: $RESIDUAL_DIGEST"; exit 1; }
test "$FULL_DIGEST" = "a8107d83161f6295ee33d1fe2958665744588a1771409b78bd4fa80e6dfe141b" \
  || { echo "[FATAL] full bank digest drifted: $FULL_DIGEST"; exit 1; }
echo "R=$RESIDUAL_DIGEST"; echo "E=$FULL_DIGEST"; echo "min=$EMPTY_DIGEST"

echo "== dep preflight (alfworld chain, t3am-proven) =="
python3 - <<'PY'
import importlib, subprocess, sys
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
def pip(*args, limit=900):
    print("pip", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR, *args], timeout=limit)
    return r.returncode

pip("--upgrade", "packaging>=23", limit=300)
TORCH_PIN = "torch==2.10.0"
TF_PIN = "transformers==5.17.0"
MIN_GPUS = int(__import__("os").environ.get("RSI_DEPS_MIN_GPUS", "8"))

need = []
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy==2.2.6"), ("torch", TORCH_PIN), ("transformers", TF_PIN)):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    pip(*need)
import importlib.metadata as _md
try:
    _nv = _md.version("numpy")
    if _nv.startswith("2.3") or _nv.startswith("2.4"):
        print("downgrading numpy", _nv, "-> 2.2.6", flush=True)
        pip("numpy==2.2.6")
except Exception:
    pass
pip("scipy==1.15.3", limit=600)
import glob as _gh, os as _osh, shutil as _shh, site as _siteh
def _fresh_cuda_probe():
    _v = subprocess.run([sys.executable, "-c",
        "import torch; n=torch.cuda.device_count() if torch.cuda.is_available() else 0; "
        "print(torch.__version__, n)"], capture_output=True, text=True, timeout=300)
    _out = _v.stdout.strip()
    _parts = (_out.split() + ["?", "0"])[:2]
    try: _n = int(_parts[1])
    except ValueError: _n = -1
    return _v.returncode, _parts[0], _n, (_v.stderr.strip()[-200:] if _v.returncode else _out)
_rc, _tv, _n, _diag = _fresh_cuda_probe()
print("fresh-proc CUDA probe:", _rc, _tv, _n, _diag, flush=True)
if _rc != 0 or _n < MIN_GPUS or not _tv.startswith("2.10"):
    print("enforcing proven torch family: torch==2.10.0 + torchvision==0.25.0", flush=True)
    _sp = _siteh.getsitepackages()[0]
    for _pkg in ("torchaudio",):
        for _d in _gh.glob(_osh.path.join(_sp, _pkg + "*")):
            if _osh.path.isdir(_d): _shh.rmtree(_d, ignore_errors=True)
            else:
                try: _osh.remove(_d)
                except OSError: pass
    pip("torch==2.10.0", "torchvision==0.25.0", limit=1800)
    _rc2, _tv2, _n2, _diag2 = _fresh_cuda_probe()
    print("post-enforce CUDA probe:", _rc2, _tv2, _n2, flush=True)
    if _rc2 != 0 or _n2 < MIN_GPUS or not _tv2.startswith("2.10"):
        sys.exit(f"[FATAL] torch unusable after enforce: {_tv2} n={_n2}")
from transformers.models import qwen3_5  # noqa: F401
pip("flash-linear-attention==0.6.0", limit=600)
pip("triton==3.8.0", limit=600)
# 12-05 smoke attempt-1 postmortem (z01pj): PIN tilelang==0.1.15 (9B HV=32)
# with its real deps; explicit rc gate per the 5gpao lesson.
_rc_tl = pip("tilelang==0.1.15", limit=900)
if _rc_tl != 0:
    sys.exit(f"[FATAL] tilelang==0.1.15 install failed rc={_rc_tl}")
pip("cuda-bindings~=13.3", limit=600)
pip("accelerate", limit=300)
_vfla = subprocess.run([sys.executable, "-c",
    "import fla; print('fla ok', bool(fla))"], capture_output=True, text=True, timeout=180)
print(_vfla.stdout.strip() or _vfla.stderr.strip()[-300:], flush=True)
if _vfla.returncode != 0:
    sys.exit("[FATAL] fla unavailable (fresh-proc probe)")
pip("termcolor", "tqdm", "nltk", "networkx", limit=900)
import os, shutil
_pybin = os.path.dirname(sys.executable)
if not os.path.exists("/usr/local/bin/python") and shutil.which("python") is None:
    for _d in (_pybin, "/usr/local/bin"):
        try:
            os.symlink(sys.executable, os.path.join(_d, "python"))
            print("python symlink ->", os.path.join(_d, "python"), flush=True)
            break
        except OSError:
            pass
if shutil.which("python") is None:
    sys.exit("[FATAL] no bare python on PATH")
if pip("fast-downward-textworld", limit=1800) != 0:
    sys.exit("[FATAL] fast-downward-textworld pip install failed")
if importlib.util.find_spec("textworld") is None:
    pip("textworld", limit=1800)
for _try in range(2):
    if pip("--no-deps", "-e", "/mnt/songzijun/datasets/alfworld_src", limit=1800) == 0:
        break
_vcb = subprocess.run([sys.executable, "-c",
    "import cuda.bindings.nvrtc, tilelang, fla; print('cuda-bindings+tilelang+fla ok')"],
    capture_output=True, text=True, timeout=180)
print(_vcb.stdout.strip() or _vcb.stderr.strip()[-300:], flush=True)
if _vcb.returncode != 0:
    sys.exit("[FATAL] cuda.bindings/tilelang import probe failed")
_v = subprocess.run([sys.executable, "-c",
    "import textworld, alfworld, fast_downward; fast_downward.load_lib(); print('tw+aw+fd ok')"],
    capture_output=True, text=True, timeout=180)
print(_v.stdout.strip() or _v.stderr.strip()[-300:], flush=True)
if _v.returncode != 0:
    sys.exit("[FATAL] fresh-process tw+aw+fd import probe failed")
_sp3 = subprocess.run([sys.executable, "-c",
    "import numpy, numpy.testing, scipy; from transformers import AutoTokenizer, AutoModelForCausalLM; "
    "print('hf+np imports clean')"], capture_output=True, text=True, timeout=300)
print((_sp3.stdout or _sp3.stderr[-300:]).strip(), flush=True)
if _sp3.returncode != 0 or "hf+np imports clean" not in _sp3.stdout:
    sys.exit(f"[FATAL] numpy/hf import broken: {_sp3.stderr.strip()[-300:]}")
_t = subprocess.run([sys.executable, "-c",
    "import torch; print(torch.__version__, torch.cuda.is_available())"],
    capture_output=True, text=True, timeout=300)
_t_v = (_t.stdout.strip().split() + ["?"])[0]
if not (_t_v.startswith("2.10.") and _t.stdout.strip().endswith("True")):
    sys.exit(f"[FATAL] torch drifted: {_t.stdout.strip()} (need 2.10.x + cuda)")
print("alfworld deps ok")
PY

echo "== model pre-copy =="
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"

echo "== runtime config (probe s7 campaign on the ROUND split manifest) =="
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_alfworld_react_9b_v3.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
# rrijb postmortem: absolute split path (relative resolves against /tmp cfg dir)
# round split manifest: decision_dev 96 / probe_dev 32 / search_dev 48 (fe6d3b76)
cfg["suite"]["split_manifest"] = "/mnt/songzijun/Capability_Evolution/RSI/data/splits/round_20261202_alfworld_split.json"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"], "split:", cfg["suite"]["split_manifest"])
PY

echo "== data prepare / validate (frozen round manifest) =="
python3 -m rsi.cli data prepare --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', d['domains']['alfworld'])"
python3 -m rsi.cli data validate --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

echo "== provider load-cache prewarm =="
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - <<'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n1 = len(p.public_tasks("work_train"))
n2 = len(p.public_tasks("final_test"))
print(f"prewarm done: {time.time()-t0:.0f}s work_train={n1} final_test={n2}", flush=True)
assert n1 > 0 and n2 > 0
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json

export RSI_PANEL_WORKERS=7
export RSI_PROBE_OUT="$OUT_ROOT"
mkdir -p "$OUT_ROOT"

# NOTE: no RSI_POLICY_ADAPTER — same as the 12-05 formal probe, the round-1
# head model M_0 (bare Qwen3.5-9B base).  Only the seed differs (7).
# Idempotent per-arm skip (platform retries inherit disk artifacts).
run_arm() {
  local KIND="$1" HARNESS="$2" BANKARG="$3" DIG8="$4" SEED="$5"
  local existing
  existing=$(ls "$OUT_ROOT"/eval/eval_decision_dev_${HARNESS}_${DIG8}_${SEED}_*.json 2>/dev/null | head -1 || true)
  if [ -n "$existing" ]; then
    step "arm $KIND seed $SEED: eval artifact already present — idempotent skip"
    return 0
  fi
  step "-- arm $KIND: seed $SEED --"
  if [ "$HARNESS" = "minimal" ]; then
    python3 -m rsi.cli eval --config $RUNTIME_CFG --harness minimal --split decision_dev --seed $SEED $MAX_TASKS_FLAG \
      2>&1 | tee "$OUT_ROOT/arm_${KIND}_s$SEED.log" | tail -3
  else
    python3 -m rsi.cli eval --config $RUNTIME_CFG --harness bank --bank "$BANKARG" --split decision_dev --seed $SEED $MAX_TASKS_FLAG \
      2>&1 | tee "$OUT_ROOT/arm_${KIND}_s$SEED.log" | tail -3
  fi
}
for SEED in "${SEEDS[@]}"; do
  run_arm minimal minimal "" "${EMPTY_DIGEST:0:8}" "$SEED"
  run_arm R bank "$RSI_ROOT/banks/round_20261202/round_b1_residual" "${RESIDUAL_DIGEST:0:8}" "$SEED"
  run_arm E bank "$RSI_ROOT/banks/round_20261202/round_b1_full" "${FULL_DIGEST:0:8}" "$SEED"
done

echo "== paired probe analysis (identity hard gates + bootstrap, seed 7) =="
SEED_ARGS=("--seeds" "${SEEDS[@]}")
PYTHONPATH="$RSI_ROOT/src" python3 "$RSI_ROOT/scripts/analyze_round_b1_probe_alfworld9b.py" \
  --eval-dir "$OUT_ROOT/eval" \
  --out-dir "$OUT_ROOT/probe" \
  --residual-digest "$RESIDUAL_DIGEST" \
  --full-digest "$FULL_DIGEST" \
  --panel-digest "62f9b00cfd142c27" \
  --expected-tasks "$EXPECT_TASKS" \
  "${SEED_ARGS[@]}"

echo "== probe telemetry presence gate (round B1 fields must land) =="
python3 - <<PY
import glob, json, sys
bad = []
n_files = 0
for fp in glob.glob("$OUT_ROOT/eval/eval_decision_dev_*.json"):
    n_files += 1
    d = json.load(open(fp))
    pt = (d.get("result") or {}).get("per_task") or {}
    if not pt:
        bad.append(fp + ": empty per_task")
        continue
    v = next(iter(pt.values()))
    for k in ("component_triggers", "component_effects", "budget", "cost"):
        if k not in v:
            bad.append(f"{fp}: per_task missing {k}")
    if "_bank_" in fp and "finish_owner_gate" not in (v.get("component_effects") or {}):
        bad.append(f"{fp}: finish_owner_gate telemetry absent (bank not loaded?)")
if n_files != ${#SEEDS[@]} * 3:
    bad.append(f"expected ${#SEEDS[@]} * 3 eval files, found {n_files}")
if bad:
    print("[FATAL] telemetry gate failed:", *bad, sep="\n  ", file=sys.stderr)
    sys.exit(1)
print(f"telemetry gate PASS: {n_files} files, fields present")
PY

if [ "$SMOKE" = "0" ]; then
echo "== n=3 supplement summary (12-05 formal seeds 42/123 frozen-count-asserted + this run seed 7) =="
python3 - <<PY
import glob, json, math, os
BASE = "$RSI_ROOT/runs/round_b1_probe_alfworld9b_20261205/eval"
S7 = os.environ["RSI_PROBE_OUT"] + "/eval"
CELLS = {"R": "bank_60495c0c", "E": "bank_a8107d83", "min": "minimal_1beba6d6"}
# frozen 12-05 formal counts (identity lock — the summary refuses to build
# if the 12-05 artifacts no longer carry these exact numbers)
FROZEN = {("R", 42): 23, ("R", 123): 26,
          ("E", 42): 33, ("E", 123): 45,
          ("min", 42): 23, ("min", 123): 26}
per = {c: {} for c in CELLS}
for (cell, s), cnt in sorted(FROZEN.items()):
    fs = glob.glob(f"{BASE}/eval_decision_dev_{CELLS[cell]}_{s}_*.json")
    assert len(fs) == 1, (cell, s, fs)
    c = json.load(open(fs[0]))["result"]["costs"]
    assert c["n_tasks"] == 96 and c["task_success"] == cnt, (cell, s, c)
    per[cell][s] = 100.0 * c["task_success"] / c["n_tasks"]
for cell, tok in CELLS.items():
    fs = glob.glob(f"{S7}/eval_decision_dev_{tok}_7_*.json")
    assert len(fs) == 1, (cell, fs)
    c = json.load(open(fs[0]))["result"]["costs"]
    assert c["n_tasks"] == 96, (cell, c)
    per[cell][7] = 100.0 * c["task_success"] / c["n_tasks"]
def _mstd(v):
    n = len(v); m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    return m, sd
seeds_all = [42, 123, 7]
cells_out = {}
for cell in ("min", "R", "E"):
    v = [per[cell][s] for s in seeds_all]
    m, sd = _mstd(v)
    cells_out[cell] = {
        "per_seed_pp": {str(s): round(per[cell][s], 6) for s in seeds_all},
        "n_seeds": 3, "mean_pp": round(m, 6), "sample_std_pp": round(sd, 6),
    }
g = [per["E"][s] - per["R"][s] for s in seeds_all]
gm, gsd = _mstd(g)
out = {
    "kind": "n3_supplement_summary",
    "basis": "12-05 formal eval JSONs (seeds 42/123, frozen task_success counts asserted) + s7 run eval JSONs (seed 7)",
    "panel": "decision_dev 96 (digest 62f9b00cfd142c27), official scorer, M_parent 63eea503, banks R=60495c0c E=a8107d83",
    "cells": cells_out,
    "gap_E_minus_R": {
        "per_seed_pp": {str(s): round(per["E"][s] - per["R"][s], 6) for s in seeds_all},
        "n_seeds": 3, "mean_pp": round(gm, 6), "sample_std_pp": round(gsd, 6),
    },
}
dst = os.environ["RSI_PROBE_OUT"] + "/probe/n3_summary.json"
json.dump(out, open(dst, "w"), indent=1)
print("n3_summary written:", dst)
for cell in ("min", "R", "E"):
    c = cells_out[cell]
    print(f"  {cell:4s} per-seed {c['per_seed_pp']}  mean {c['mean_pp']:.3f} ± {c['sample_std_pp']:.3f} pp (n=3)")
print(f"  E-R  per-seed {out['gap_E_minus_R']['per_seed_pp']}  mean {gm:.3f} ± {gsd:.3f} pp (n=3)")
PY
fi

step "round B1 probe seed-7 supplement complete — report: $OUT_ROOT/probe/paired_probe_report.json (formal also: probe/n3_summary.json)"
