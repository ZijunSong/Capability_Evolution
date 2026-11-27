#!/usr/bin/env bash
# RSI alfworld TRAINED-adapter harness eval: step_0042 1-epoch adapter
# (Only-OPD ablation (outcome_advantage=zero, gap-only channel); campaign harnessopd_adv_alfworld_v1_s17_t3am_1ep_onlyopd,
# LoRA r32/alpha64, lr 5e-6, same T3am lineage) under H0 minimal harness,
# frozen final_test 134-task panel, seeds 42/123/2024 — SAME protocol as
# eval_trained_alfworld_9b_20261126 (main T3 run, 53.49±0.86) for a paired
# 3-point decomposition.  Same dep-chain postmortem lineage as the baseline
# entry (zc1mg/4gfp0 fixes baked in; dcjct-proven entry).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
ADAPTER=$RSI_ROOT/runs/harnessopd_adv_alfworld_v1_s17_t3am_1ep_onlyopd/train/step_0042/adapter.pt
RUNTIME_CFG=/tmp/rsi_trained_eval_alfworld_cfg.yaml
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (trained eval alfworld)"' EXIT
test -f "$ADAPTER" || { echo "[FATAL] adapter missing: $ADAPTER"; exit 1; }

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
# 4gfp0 postmortem: scipy probe needs scipy — pin before probes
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
# zc1mg postmortem: the old condition (enforce only when probe UNHEALTHY) let
# a healthy 2.13 probe SKIP enforcement, then later pip pulls drifted the tree
# back to 2.13 and the tail guard died.  Enforce whenever the tree is not
# already the proven 2.10 family — health is checked AFTER enforcement.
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
pip("--no-deps", "tilelang", limit=300)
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

echo "== runtime config (dedicated trained-eval campaign) =="
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_alfworld_react_9b_v3.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "eval_trained_alfworld_9b_20261127_onlyopd"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
# rrijb postmortem: absolute split path (relative resolves against /tmp cfg dir)
cfg["suite"]["split_manifest"] = "/mnt/songzijun/Capability_Evolution/RSI/data/splits/e1_alfworld_v2_confirm.json"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"], "profile:", cfg["runtime"]["profile"])
PY

echo "== data prepare / validate =="
python3 -m rsi.cli data prepare --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', d['domains']['alfworld'])"
python3 -m rsi.cli data validate --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

echo "== provider load-cache prewarm =="
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - <<'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n = len(p.public_tasks("final_test"))
print(f"prewarm done: {time.time()-t0:.0f}s n_final_test={n}", flush=True)
assert n > 0
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json

export RSI_PANEL_WORKERS=7
export RSI_ALFWORLD_OUT="$RSI_ROOT/runs/eval_trained_alfworld_9b_20261127_onlyopd/final_artifacts"
mkdir -p "$RSI_ALFWORLD_OUT"

# trained adapter: LoRA r=32 / alpha=64 (training defaults, service.py:107-108)
export RSI_POLICY_ADAPTER="$ADAPTER"
export RSI_POLICY_ADAPTER_RANK=32
export RSI_POLICY_ADAPTER_ALPHA=64
for SEED in 42 123 2024; do
  step "-- arm TRAINED: H0 + step_0042 adapter, seed $SEED --"
  python3 -m rsi.cli eval --config $RUNTIME_CFG --harness minimal --split final_test --seed $SEED \
    2>&1 | tee /tmp/trained_aw_s$SEED.log | tail -4
done
unset RSI_POLICY_ADAPTER

echo "== trained eval done; collecting =="
python3 - <<PY
import json, glob, os
base = "$RSI_ROOT/runs/eval_trained_alfworld_9b_20261127_onlyopd/eval/"
rows = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    d = json.load(open(fp))
    r = d.get("result", d)
    s = r.get("suite", {})
    for dom in s.get("domains", []):
        pt = dom.get("per_task", {})
        rows.append({
            "file": os.path.basename(fp),
            "harness": d.get("harness"),
            "seed": d.get("seed"),
            "n": dom.get("n"),
            "score": round(dom.get("score", 0), 4),
            "nonzero": sum(1 for v in pt.values() if v > 0),
        })
out = "$RSI_ROOT/runs/eval_trained_alfworld_9b_20261127_onlyopd/trained_eval_summary.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(rows, open(out, "w"), indent=1)
scores = [r_["score"] for r_ in rows]
for r_ in rows:
    print("seed", r_["seed"], "score=%.4f" % r_["score"], "nz=%s/%s" % (r_["nonzero"], r_["n"]))
if scores:
    print("3-seed mean = %.4f" % (sum(scores)/len(scores)))
# HARD GATE (hipmg lineage): 3 arms, all n>0, no skipped domains
import sys as _sys
_skipped = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    d = json.load(open(fp))
    sk = d.get("result", {}).get("skipped_domains", {})
    for dom_name, reason in sk.items():
        _skipped.append(f"{os.path.basename(fp)}: {dom_name}: {str(reason)[:120]}")
if _skipped:
    print("[FATAL] skipped domains present:", *_skipped, sep="\n  ", file=_sys.stderr)
    _sys.exit(1)
if len(rows) != 3 or any(r_["n"] == 0 for r_ in rows):
    print(f"[FATAL] hard gate failed: rows={len(rows)} (need 3, all n>0)", file=_sys.stderr)
    _sys.exit(1)
print("HARD GATE PASS: 3 seeds, all n>0, no skipped domains")
PY
step "trained eval complete"
