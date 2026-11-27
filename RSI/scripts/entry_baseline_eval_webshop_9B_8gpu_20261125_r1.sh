#!/usr/bin/env bash
# RSI webshop BASELINE harness eval (multi-seed): zero (empty bank) + all
# (champion bank) arms on the official final_test 500-goal panel, seeds
# 42/123/2024.  Runs alongside fnw20 (T3am 1-epoch training) so the trained
# adapter has a fresh multi-seed baseline to compare against.
# Isolation: dedicated campaign_id eval_baseline_webshop_9b_20261125 — the
# 11-22 3arm run lost its arm1 artifact to a filename collision (same
# identity overwrote); a fresh campaign dir cannot collide with any old file.
set -uo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
CHAMPION_BANK=$RSI_ROOT/runs/e1_webshop_9b_trace_r11/candidates/bd397b10f7984c02d9e80b4f3179c26316f13097006cc92d2ec6544194d6a89e/bank
RUNTIME_CFG=/tmp/rsi_baseline_eval_cfg.yaml
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (baseline eval)"' EXIT

echo "== dep preflight (eval3arm-proven block) =="
python3 - <<'PY'
import importlib, subprocess, sys
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
TORCH_PIN = "torch==2.10.0"
TF_PIN = "transformers==5.17.0"
MIN_GPUS = 8

def pip(*args, limit=900):
    print("pip", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR, *args], timeout=limit)
    return r.returncode

need = []
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy"), ("torch", TORCH_PIN), ("transformers", TF_PIN)):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    pip(*need)

import torch, transformers
n = torch.cuda.device_count() if torch.cuda.is_available() else 0
print("torch", torch.__version__, "devices", n, flush=True)
if not (torch.cuda.is_available() and n >= MIN_GPUS):
    sys.exit("[FATAL] CUDA unusable")
from transformers.models import qwen3_5  # noqa: F401
pip("flash-linear-attention==0.6.0", limit=600)
pip("accelerate", limit=300)
from transformers.utils import is_flash_linear_attention_available
if not is_flash_linear_attention_available():
    sys.exit("[FATAL] fla unavailable")
import os, site
fm = "/mnt/songzijun/datasets/webshop/frozen_goals.json"
if not os.path.isfile(fm):
    sys.exit(f"[FATAL] webshop frozen goals missing: {fm}")
pip("--ignore-installed", "beautifulsoup4", "thefuzz", "spacy", "flask",
    "pyserini==2.0.0", "rank_bm25==0.2.2", "rich", "tqdm", "gym==0.26.2",
    "emoji", "unidecode", "nltk", "selenium",
    "torch==2.10.0", "transformers==5.17.0", limit=900)
SP_DIR = site.getsitepackages()[0]
DEPS_TGZ = "/mnt/songzijun/datasets/webshop/_deps/cleantext-1.1.4-sitepkg.tgz"
if os.path.isfile(DEPS_TGZ):
    import tarfile
    with tarfile.open(DEPS_TGZ) as tf:
        tf.extractall(SP_DIR)
    print("cleantext unpacked from _deps")
else:
    sys.exit(f"[FATAL] cleantext site-packages tgz missing: {DEPS_TGZ}")
import bs4, thefuzz, spacy, cleantext, rank_bm25  # noqa
import torch as _t
print("torch after chain:", _t.__version__, "cuda_ok", _t.cuda.is_available(), flush=True)
if not (_t.__version__.startswith("2.10.") and _t.cuda.is_available()):
    sys.exit(f"[FATAL] torch drifted during dep chain: {_t.__version__} (need 2.10.x + cuda)")
print("webshop deps ok")
try:
    spacy.load("en_core_web_sm")
except Exception:
    import glob
    cand = sorted(glob.glob("/mnt/songzijun/datasets/webshop/_deps/en_core_web_sm-*.tgz"))
    if not cand:
        sys.exit("[FATAL] spacy model en_core_web_sm unavailable and no _deps tgz staged")
    import tarfile
    with tarfile.open(cand[-1]) as tf:
        tf.extractall(SP_DIR)
    spacy.load("en_core_web_sm")
    print(f"spacy model installed from {cand[-1]}")
try:
    import web_agent_site  # noqa
except ImportError:
    WS_ROOT = "/mnt/songzijun/datasets/webshop"
    if not os.path.isfile(os.path.join(WS_ROOT, "pyproject.toml")):
        sys.exit(f"[FATAL] prepared webshop tree missing pyproject.toml at {WS_ROOT}")
    import tarfile
    with tarfile.open("/tmp/web_agent_site_src.tar.gz", "w:gz") as tf:
        tf.add(os.path.join(WS_ROOT, "web_agent_site"), arcname="web_agent_site")
    with tarfile.open("/tmp/web_agent_site_src.tar.gz") as tf:
        tf.extractall(SP_DIR)
    _chk = subprocess.run([sys.executable, "-c", "import web_agent_site"],
                          capture_output=True, text=True)
    if _chk.returncode != 0:
        sys.exit(f"[FATAL] web_agent_site still unimportable: {_chk.stderr.strip()[-300:]}")
    print("web_agent_site installed from prepared tree")
for _name in ("search_engine", "data"):
    _dst = os.path.join(SP_DIR, _name)
    if not os.path.exists(_dst):
        os.symlink(os.path.join("/mnt/songzijun/datasets/webshop", _name), _dst)
        print(f"{_name} symlinked into site-packages")
if not (os.path.isdir(os.path.join(SP_DIR, "data")) and os.path.isdir(os.path.join(SP_DIR, "search_engine"))):
    sys.exit("[FATAL] BASE_DIR-external symlinks missing after setup")
find_so = subprocess.run(["bash", "-c",
    "find /usr/lib/jvm -name libjvm.so 2>/dev/null | head -1"], capture_output=True, text=True)
if find_so.stdout.strip():
    os.environ.setdefault("JVM_PATH", find_so.stdout.strip())
    print("JVM_PATH=", os.environ["JVM_PATH"])
else:
    print("[WARN] no libjvm.so — Lucene search will fail loudly on first search()")
print("SPLIT_OK + deps ready", flush=True)
PY

echo "== model pre-copy =="
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"

echo "== runtime config (dedicated baseline campaign) =="
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_webshop_react_9b_v3.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "eval_baseline_webshop_9b_20261125"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
cfg["suite"]["split_manifest"] = "data/splits/eval_h0_webshop_qwen35_9b.json"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"])
PY

python3 -m rsi.cli data prepare --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen')"
python3 -m rsi.cli data validate --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
export RSI_PANEL_WORKERS=7

# seeds: 42/123/2024 (TRIM convention) — arm2 seed-17 artifact already exists
# from the 11-22 3arm run; arm1 seed-17 was lost to the overwrite, so re-run
# it here under the isolated campaign.
for SEED in 17 42 123 2024; do
  step "-- arm ZERO: H0 minimal + empty bank, seed $SEED --"
  python3 -m rsi.cli eval --config $RUNTIME_CFG --harness minimal --split final_test --seed $SEED \
    2>&1 | tee /tmp/baseline_zero_s$SEED.log | tail -4
  step "-- arm ALL: H0 + champion bank a691cf12, seed $SEED --"
  python3 -m rsi.cli eval --config $RUNTIME_CFG --harness bank --bank "$CHAMPION_BANK" --split final_test --seed $SEED \
    2>&1 | tee /tmp/baseline_all_s$SEED.log | tail -4
done

echo "== baseline eval done; collecting =="
python3 - <<PY
import json, glob, os
base = "$RSI_ROOT/runs/eval_baseline_webshop_9b_20261125/eval/"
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
            "bank": (d.get("bank_digest") or "")[:8],
            "seed": d.get("seed"),
            "n": dom.get("n"),
            "score": round(dom.get("score", 0), 4),
            "nonzero": sum(1 for v in pt.values() if v > 0),
        })
out = "$RSI_ROOT/runs/eval_baseline_webshop_9b_20261125/baseline_summary.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(rows, open(out, "w"), indent=1)
for r_ in rows:
    print(r_["harness"], "s%s" % r_["seed"], "score=%.4f" % r_["score"], "nz=%s/%s" % (r_["nonzero"], r_["n"]))
print("summary:", out)
PY
step "baseline eval END"
exit 0
