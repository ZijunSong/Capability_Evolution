#!/usr/bin/env bash
# Round B1 probe — ALFWorld 9B (plan v2 §4.2/§9.4, doc iteration 1).
#
# Question: on the 9B round-1 head model M_0 (bare Qwen3.5-9B base), how much
# ROUND-LEVEL (full-episode) value does the finish_clear_pending scope of the
# first-generation CompletionGate runtime carry, paired on the frozen
# decision_dev panel (96 tasks, seeds 42/123, official scorer)?
#
# Arms (same model, component on/off per plan §1 "同 checkpoint 开关组件"):
#   min — H0 minimal harness (floor reference)
#   R   — banks/round_20261202/round_b1_residual  (finish_clear_pending scope
#         REMOVED; verify_other = champion verbatim) — the deployment candidate
#   E   — banks/round_20261202/round_b1_full      (champion delegate on BOTH
#         scopes, owner-instrumented; per plan §5.1 E = R+q)
#
# The compiled products were built by scripts/build_round_banks.py from the
# E1 27B runtime champion (83ae9fdf, files digest 48dac8fe...) exactly as
# plan §2.1.4 designates; the owner-split boundary is the plan-confirmed one
# (tests/unit/test_finish_owner_split.py).  Banks are model-agnostic
# text/logic components (WebShop 27B transplant precedent).
#
# Pre-registration: primary = E − R paired; gate to B1 three-arm training =
# point estimate >= +2.0 pp AND both seeds direction-consistent.  Analysis
# via scripts/analyze_round_b1_probe_alfworld9b.py (identity hard gates +
# 10k task-level paired bootstrap).
#
# Smoke (ROUND_B1PROBE_SMOKE=1): decision_dev capped to 6 tasks, seed 42
# only — validates dep chain, bank loading, manifest role resolution, the
# NEW per-episode telemetry fields, and the paired report end to end.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
RUNTIME_CFG=/tmp/rsi_round_b1_probe_alfworld9b_cfg.yaml
SMOKE="${ROUND_B1PROBE_SMOKE:-0}"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round b1 probe alfworld9b)"' EXIT

if [ "$SMOKE" = "1" ]; then
  CAMPAIGN="round_b1_probe_alfworld9b_smoke_20261205"
  MAX_TASKS_FLAG="--max-per-domain 6"
  SEEDS=(42)
  EXPECT_TASKS=6
  OUT_ROOT="$RSI_ROOT/runs/round_b1_probe_alfworld9b_smoke_20261205"
else
  CAMPAIGN="round_b1_probe_alfworld9b_20261205"
  MAX_TASKS_FLAG=""
  SEEDS=(42 123)
  EXPECT_TASKS=96
  OUT_ROOT="$RSI_ROOT/runs/round_b1_probe_alfworld9b_20261205"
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
# 12-05 smoke attempt-1 postmortem (z01pj): unpinned tilelang now resolves to
# 0.1.16 (mirror gained it after 11-27 — then it did not exist) whose bundled
# tvm needs tvm_ffi, and the cloned "--no-deps" skipped the dependency ->
# ModuleNotFoundError.  Fix per the 11-28 proven 9B chain: PIN tilelang==0.1.15
# (9B HV=32 verified) and let pip install its real deps — 0.1.15 requires
# apache-tvm-ffi<0.1.13 (verified present on the mirror, 0.1.12 wheel).  Its
# torch dep is satisfied by the installed 2.10.0 so no torch churn.  Explicit
# rc gate per the 5gpao lesson (ignored rc = silent drift).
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

echo "== runtime config (probe campaign on the ROUND split manifest) =="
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

# NOTE: no RSI_POLICY_ADAPTER — the probe runs the ROUND-1 HEAD model M_0
# (bare Qwen3.5-9B base, the B1共同起点 per plan table), never M_F.
# Idempotent per-arm skip (platform retries inherit disk artifacts — an
# existing complete eval JSON for the same identity is NOT re-run; 军规:
# 重试恢复同一身份, 幂等跳过按期望产物存在性).
run_arm() {
  # run_eval tags files eval_{split}_{harness}_{bank8}_{seed}_{policy16}.json
  # where the harness token is literally "minimal" or "bank" (NOT the arm
  # label) — the arm is disambiguated by the bank digest8 (60495c0c=R,
  # a8107d83=E, 1beba6d6=min floor).  Glob on the REAL token or the
  # idempotent skip misses bank arms and a platform retry hits the
  # exclusive-create ProtocolViolation.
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

echo "== paired probe analysis (identity hard gates + bootstrap) =="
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

step "round B1 probe complete — report: $OUT_ROOT/probe/paired_probe_report.json"