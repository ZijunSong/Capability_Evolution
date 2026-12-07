#!/usr/bin/env bash
# ALFWorld 9B round-B1/D FINAL_TEST alignment eval (2026-12-07, user request:
# 训练前后都测 final test，对齐 /mnt/songzijun/HarnessOPD_results.md).
#
# Doc alignment contract (t3am evalonly chain, proven 12-01/12-02):
#   * panel      final_test, provider pool, HARD gate n==134 (t3am collector)
#   * seeds      42 / 123 / 2024 (3 formal seeds, doc口径)
#   * metric     official task_success; per-seed score -> mean±sample-std;
#                token/episode = actor_output_tokens / n_tasks
#   * split      data/splits/e1_alfworld_v2_confirm.json (t3am final_test manifest)
#
# Five cells (bank faces are THIS line's round-B1 compiled banks; adapter is
# the B1-D export — identities offline-locked, same chain as the adapteval):
#   pre_min : M_parent 63eea503, minimal harness (no bank)   = doc "Student before/min"
#   pre_R   : M_parent, residual bank 60495c0c               = this line's student face
#   pre_E   : M_parent, full bank a8107d83                   = doc "Teacher before/full"
#   d_min   : B1-D adapter d7331b95 (worker e42dfb5b), min   = doc "Trained HarnessOPD/min"
#   d_R     : B1-D adapter + residual bank                   = this line's deployment face
# Pre cells run with RSI_POLICY_ADAPTER explicitly UNSET; D cells set it.
#
# Smoke (FINALTEST_SMOKE=1): seed 42 only, cells pre_min + d_min, cap 6
# tasks — validates the adapter face, final_test split and collector E2E.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
RUNTIME_CFG=/tmp/rsi_round_b1d_finaltest_alfworld9b_cfg.yaml
SMOKE="${FINALTEST_SMOKE:-0}"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round b1d finaltest alfworld9b)"' EXIT

if [ "$SMOKE" = "1" ]; then
  CAMPAIGN="eval_round_b1d_finaltest_alfworld9b_smoke"
  MAXFLAG="--max-per-domain 6"
  SEEDS=(42)
  CELLS=(pre_min d_min)
  EXPECT_N=6
  OUT_ROOT="$RSI_ROOT/runs/round_b1d_finaltest_alfworld9b_smoke_20261207"
else
  CAMPAIGN="eval_round_b1d_finaltest_alfworld9b_20261207"
  MAXFLAG=""
  SEEDS=(42 123 2024)
  CELLS=(pre_min pre_R pre_E d_min d_R)
  EXPECT_N=134
  OUT_ROOT="$RSI_ROOT/runs/round_b1d_finaltest_alfworld9b_20261207"
fi
mkdir -p "$OUT_ROOT"

step "identity: bank digests (loader口径) vs plan-designated constants"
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
test "$RESIDUAL_DIGEST" = "60495c0c5ee9a13971e59bf0c273cc801faa1f58bd055aae46200dd8804c41b0" \
  || { echo "[FATAL] residual bank digest drifted: $RESIDUAL_DIGEST"; exit 1; }
test "$FULL_DIGEST" = "a8107d83161f6295ee33d1fe2958665744588a1771409b78bd4fa80e6dfe141b" \
  || { echo "[FATAL] full bank digest drifted: $FULL_DIGEST"; exit 1; }
echo "R=$RESIDUAL_DIGEST"; echo "E=$FULL_DIGEST"; echo "min=$EMPTY_DIGEST"

# B1-D export identity (offline-locked, same chain as the adapteval tripwire)
D_EXPORT="$RSI_ROOT/runs/round_b1d_alfworld9b_20261207_r1/train/export"
P16_PRE="63eea503707c6dc0"   # M_0 pod-face policy prefix16 (probe formal verified)
P16_D="e42dfb5bceeb220a"     # D eval-worker face prefix16 (offline lock)
python3 - <<PYCK
import json
art = json.load(open("$D_EXPORT/policy_artifact.json"))["artifact"]
pid, parent = art["policy_id"], art["parent_policy_id"]
assert parent.startswith("63eea503"), f"D parent {parent[:8]} != 9B M_0"
assert pid.startswith("d7331b95"), f"D export policy {pid[:8]} != offline lock d7331b95"
import os
assert os.path.isfile("$D_EXPORT/adapter.pt"), "D adapter.pt missing"
print(f"D export identity OK: policy …{pid[:8]} parent …{parent[:8]}")
PYCK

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

echo "== runtime cfg (final_test campaign, t3am e1 confirm split manifest) =="
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_alfworld_react_9b_v3.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
# t3am final_test proven manifest (134-task pool; relative path resolves
# against /tmp cfg dir — absolute per the rrijb lesson)
cfg["suite"]["split_manifest"] = "$RSI_ROOT/data/splits/e1_alfworld_v2_confirm.json"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"], "split:", cfg["suite"]["split_manifest"])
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
n1 = len(p.public_tasks("work_train"))
n2 = len(p.public_tasks("final_test"))
print(f"prewarm done: {time.time()-t0:.0f}s work_train={n1} final_test={n2}", flush=True)
assert n1 > 0 and n2 > 0
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json

export RSI_PANEL_WORKERS=7
export RSI_FINALTEST_OUT="$OUT_ROOT"
mkdir -p "$OUT_ROOT"
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true

# Idempotent per-cell-per-seed skip; policy16 face differs pre (63eea503) vs
# D (e42dfb5b) so pre and D artifacts never collide on the same bank face.
run_cell() {
  local CELL="$1" HARNESS="$2" BANKARG="$3" DIG8="$4" P16="$5" SEED="$6" WITH_ADAPTER="$7"
  local existing
  existing=$(ls "$OUT_ROOT"/eval/eval_final_test_${HARNESS}_${DIG8}_${SEED}_${P16}*.json 2>/dev/null | head -1 || true)
  if [ -n "$existing" ]; then
    step "cell $CELL seed $SEED: eval artifact already present — idempotent skip"
    return 0
  fi
  step "-- cell $CELL: seed $SEED (adapter=$WITH_ADAPTER) --"
  if [ "$WITH_ADAPTER" = "1" ]; then
    export RSI_POLICY_ADAPTER="$D_EXPORT"
    export RSI_POLICY_ADAPTER_RANK=32
    export RSI_POLICY_ADAPTER_ALPHA=64
  else
    unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
  fi
  if [ "$HARNESS" = "minimal" ]; then
    python3 -m rsi.cli eval --config $RUNTIME_CFG --harness minimal --split final_test --seed $SEED $MAXFLAG \
      2>&1 | tee "$OUT_ROOT/cell_${CELL}_s$SEED.log" | tail -3
  else
    python3 -m rsi.cli eval --config $RUNTIME_CFG --harness bank --bank "$BANKARG" --split final_test --seed $SEED $MAXFLAG \
      2>&1 | tee "$OUT_ROOT/cell_${CELL}_s$SEED.log" | tail -3
  fi
}

for SEED in "${SEEDS[@]}"; do
  for CELL in "${CELLS[@]}"; do
    case "$CELL" in
      pre_min) run_cell "$CELL" minimal "" "${EMPTY_DIGEST:0:8}" "$P16_PRE" "$SEED" 0;;
      pre_R)   run_cell "$CELL" bank "$RSI_ROOT/banks/round_20261202/round_b1_residual" "${RESIDUAL_DIGEST:0:8}" "$P16_PRE" "$SEED" 0;;
      pre_E)   run_cell "$CELL" bank "$RSI_ROOT/banks/round_20261202/round_b1_full" "${FULL_DIGEST:0:8}" "$P16_PRE" "$SEED" 0;;
      d_min)   run_cell "$CELL" minimal "" "${EMPTY_DIGEST:0:8}" "$P16_D" "$SEED" 1;;
      d_R)     run_cell "$CELL" bank "$RSI_ROOT/banks/round_20261202/round_b1_residual" "${RESIDUAL_DIGEST:0:8}" "$P16_D" "$SEED" 1;;
      *) echo "[FATAL] unknown cell $CELL"; exit 1;;
    esac
  done
done
unset RSI_POLICY_ADAPTER RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true

echo "== final_test collector (n-gate + identity gates + mean±std table) =="
python3 - <<PY
import glob, json, os, statistics, sys
out_root = os.environ["RSI_FINALTEST_OUT"]
cells = "${CELLS[*]}".split()
seeds = [int(s) for s in "${SEEDS[*]}".split()]
expect_n = ${EXPECT_N}
P16_PRE, P16_D = "$P16_PRE", "$P16_D"
BANK8 = {"pre_min": "1beba6d6", "pre_R": "60495c0c", "pre_E": "a8107d83",
         "d_min": "1beba6d6", "d_R": "60495c0c"}
HARNESS = {"pre_min": "minimal", "pre_R": "bank", "pre_E": "bank",
           "d_min": "minimal", "d_R": "bank"}
P16 = {"pre_min": P16_PRE, "pre_R": P16_PRE, "pre_E": P16_PRE,
       "d_min": P16_D, "d_R": P16_D}
def valid(fp):
    try:
        d = json.load(open(fp))
        return d.get("ok") is True
    except Exception:
        return False
rows = {}
skipped = []
for fp in sorted(glob.glob(out_root + "/eval/eval_final_test_*.json")):
    if not valid(fp):
        continue
    d = json.load(open(fp))
    r = d["result"]
    for dom_name, reason in (r.get("skipped_domains", {}) or {}).items():
        skipped.append(f"{os.path.basename(fp)}: {dom_name}: {str(reason)[:120]}")
    dom = (r.get("suite", {}).get("domains") or [{}])[0]
    n = dom.get("n", 0)
    score = dom.get("score", 0.0)
    nz = sum(1 for v in (dom.get("per_task") or {}).values() if v > 0)
    costs = r.get("costs", {})
    tok = (costs.get("actor_output_tokens") or 0) / max(costs.get("n_tasks") or 1, 1)
    pd = str(d.get("policy_digest") or "")
    bd = str(d.get("bank_digest") or "")
    rows[os.path.basename(fp)] = {"n": n, "score": score, "nz": nz, "tok": tok,
                                  "policy": pd[:16], "bank": bd[:8],
                                  "component_errors": any(
                                      (tv.get("component_errors") for tv in (r.get("per_task") or {}).values()))}
if skipped:
    print("[FATAL] skipped domains present:", *skipped, sep="\n  ", file=sys.stderr)
    sys.exit(1)
# coverage + hard gates per cell per seed
missing = []
for cell in cells:
    for s in seeds:
        want = f"eval_final_test_{HARNESS[cell]}_{BANK8[cell]}_{s}_{P16[cell]}"
        got = [k for k in rows if k.startswith(want)]
        if len(got) != 1:
            missing.append(f"{cell} s{s}: {len(got)} artifacts (want {want}*)")
for name, rr in rows.items():
    if rr["n"] != expect_n:
        print(f"[FATAL] pool-size gate failed: {name} n={rr['n']} != {expect_n}", file=sys.stderr)
        sys.exit(1)
    if rr["component_errors"]:
        print(f"[FATAL] component_errors present: {name}", file=sys.stderr)
        sys.exit(1)
    cell = None
    for c in cells:
        if name.startswith(f"eval_final_test_{HARNESS[c]}_{BANK8[c]}_") and f"_{P16[c]}" in name:
            cell = c
            break
    if cell and not rr["policy"].startswith(P16[cell][:16]):
        print(f"[FATAL] policy identity {name}: {rr['policy']} != {P16[cell]}", file=sys.stderr)
        sys.exit(1)
if missing:
    print("[FATAL] missing eval artifacts:", *missing, sep="\n  ", file=sys.stderr)
    sys.exit(1)
table = {}
for cell in cells:
    sc = [next(rr["score"] for k, rr in rows.items()
               if k.startswith(f"eval_final_test_{HARNESS[cell]}_{BANK8[cell]}_{s}_{P16[cell]}"))
          for s in seeds]
    tk = [next(rr["tok"] for k, rr in rows.items()
               if k.startswith(f"eval_final_test_{HARNESS[cell]}_{BANK8[cell]}_{s}_{P16[cell]}"))
          for s in seeds]
    mean = statistics.fmean(sc)
    std = statistics.stdev(sc) if len(sc) > 1 else 0.0
    tmean = statistics.fmean(tk)
    tstd = statistics.stdev(tk) if len(tk) > 1 else 0.0
    table[cell] = {"per_seed_score": {str(s): round(v, 4) for s, v in zip(seeds, sc)},
                   "mean": round(mean, 4), "std_sample": round(std, 4),
                   "per_seed_tok": {str(s): round(v, 1) for s, v in zip(seeds, tk)},
                   "tok_mean": round(tmean, 1), "tok_std_sample": round(tstd, 1)}
    print(f"  {cell:8s} per-seed {[round(v,4) for v in sc]}  mean={mean:.4f}±{std:.4f}  tok/ep={tmean:.0f}±{tstd:.0f}")
rep = {
    "ok": True,
    "mode": "${SMOKE}" ,
    "campaign": "${CAMPAIGN}",
    "panel": "final_test", "n_tasks": expect_n, "seeds": seeds, "cells": cells,
    "identity": {"p16_pre": P16_PRE, "p16_d": P16_D,
                 "banks": {"residual": "$RESIDUAL_DIGEST", "full": "$FULL_DIGEST", "empty": "$EMPTY_DIGEST"},
                 "d_export": "$D_EXPORT"},
    "table": table,
    "files": sorted(rows.keys()),
}
dst = out_root + "/finaltest_report.json"
json.dump(rep, open(dst, "w"), indent=1, ensure_ascii=False)
print("report written:", dst)
PY

step "round B1/D final_test alignment complete — report: $OUT_ROOT/finaltest_report.json"
