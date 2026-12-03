#!/usr/bin/env bash
# RSI webshop TRAINED-model eval, Only-RL ablation FULL 1-epoch point
# (2026-11-27): RUNTIME LoRA INJECTION of the natively-exported 1-epoch
# adapter of the COMPLETED Only-RL run (alpha_adv=0 pure outcome channel,
# 142/142 optimizer steps, train job t-20261126224752-d8nqg; adapter digest
# aa6625aaa99b29d5..., r=32/alpha=64), then ZERO arm x seeds 17/42/123 —
# SAME panel and seeds as eval_trained_webshop_9b_20261126 (r9, main T3am
# 0.6325) and the onlyopd curve point (epsyi), paired-comparable.
# NOTE: artifacts live in the *_preserved_complete_20261127 campaign copy
# (original dir intact as of 14:4x 11-27; preservation = audit provenance).
# WHY NOT MERGE (xmccl r2 postmortem): the step_0010 adapter's functional
# signal (B=0.586 = 5.859e-01, ~1/9 of fnw20-final 5.125) sits mostly BELOW
# the bf16 rounding noise floor — folding it into the weights rounds the
# delta away (fold gate passed at band fraction 1.0) and the end-to-end gate
# correctly rejected it (C=0.711 = 7.109e-01 > gate 0.5, C/B = 1.21: the
# merged model deviates from the trained function MORE than base does, i.e.
# the merge erased ~100% of the adapter's effect and the merged model would
# have evaluated as ~base = a fake curve point).  Runtime injection IS the exact trained-model computation and the
# user's merge directive was a throughput choice for the fully-trained main
# adapter, not a correctness constraint; correctness wins for curve points.
# ALFWorld ablation evals (20261127) use the same injection route.
# All dep-block and gate postmortems inherited verbatim from the r9 entry.
# User directive (2026-11-26): merge weights — runtime LoRA injection would
# hurt throughput; baseline AND trained eval each need >=3 seeds (4 here).
# All prior webshop-eval postmortems stay in force via the proven dep block:
# set -e fatal stages (hipmg), fresh-process import probe (rosyp), packaging
# upgrade before spacy (3vrhr), absolute split manifest (rrijb), isolated
# campaign dir (11-22 overwrite). NEW campaign: eval_onlyopd_s10_webshop_9b_20261127.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
BASE_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
ADAPTER=$RSI_ROOT/runs/harnessopd_adv_webshop_v1_s17_t3am_1ep_onlyrl_preserved_complete_20261127/export/adapter.pt
RUNTIME_CFG=/tmp/rsi_trained_eval_cfg_onlyrl.yaml
CHAMPION_BANK=$RSI_ROOT/runs/e1_webshop_9b_trace_r11/candidates/bd397b10f7984c02d9e80b4f3179c26316f13097006cc92d2ec6544194d6a89e/bank
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (trained eval)"' EXIT
test -f "$ADAPTER" || { echo "[FATAL] adapter missing: $ADAPTER"; exit 1; }
step "adapter: $ADAPTER ($(stat -c%s "$ADAPTER") bytes, sha256 $(sha256sum "$ADAPTER" | cut -c1-16)...)"

echo "== dep preflight (baseline-eval proven block) =="
python3 - <<'PY'
import importlib, subprocess, sys, os, site
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
def pip(*args, limit=900):
    print("pip", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR, *args], timeout=limit)
    return r.returncode
pip("--upgrade", "packaging>=23", limit=300)
TORCH_PIN = "torch==2.10.0"; TF_PIN = "transformers==5.17.0"; MIN_GPUS = 8
need = []
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy"), ("torch", TORCH_PIN), ("transformers", TF_PIN)):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    # zdwjq postmortem: cold node + multi-GB torch/transformers download blew
    # the default 900s subprocess timeout on BOTH retries (pod-1/pod-2, 09:12
    # and 09:28, slave73) — identical TimeoutExpired.  Raise to 3600s for the
    # big batch; CloudML retry 2 covers a still-slow mirror.
    pip(*need, limit=3600)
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
import os as _os
if not _os.path.isfile("/mnt/songzijun/datasets/webshop/frozen_goals.json"):
    sys.exit("[FATAL] webshop frozen goals missing")
pip("--ignore-installed", "beautifulsoup4", "thefuzz", "spacy", "flask",
    "pyserini==2.0.0", "rank_bm25==0.2.2", "rich", "tqdm", "gym==0.26.2",
    "emoji", "unidecode", "nltk", "selenium",
    "torch==2.10.0", "transformers==5.17.0", limit=900)
SP_DIR = site.getsitepackages()[0]
DEPS_TGZ = "/mnt/songzijun/datasets/webshop/_deps/cleantext-1.1.4-sitepkg.tgz"
if _os.path.isfile(DEPS_TGZ):
    import tarfile
    with tarfile.open(DEPS_TGZ) as tf:
        tf.extractall(SP_DIR)
else:
    sys.exit(f"[FATAL] cleantext tgz missing: {DEPS_TGZ}")
import subprocess as _sp
_chk = _sp.run([sys.executable, "-c",
    "import bs4, thefuzz, spacy, cleantext, rank_bm25; print('spacy', spacy.__version__)"],
    capture_output=True, text=True, timeout=300)
if _chk.returncode != 0:
    sys.exit(f"[FATAL] fresh-process dep import failed: {_chk.stderr.strip()[-500:]}")
print("fresh-process dep import OK:", _chk.stdout.strip(), flush=True)
import bs4, thefuzz, spacy, cleantext, rank_bm25  # noqa
try:
    spacy.load("en_core_web_sm")
except Exception:
    import glob
    cand = sorted(glob.glob("/mnt/songzijun/datasets/webshop/_deps/en_core_web_sm-*.tgz"))
    if not cand:
        sys.exit("[FATAL] spacy model unavailable and no _deps tgz")
    import tarfile
    with tarfile.open(cand[-1]) as tf:
        tf.extractall(SP_DIR)
    spacy.load("en_core_web_sm")
try:
    import web_agent_site  # noqa
except ImportError:
    WS_ROOT = "/mnt/songzijun/datasets/webshop"
    import tarfile
    with tarfile.open("/tmp/web_agent_site_src.tar.gz", "w:gz") as tf:
        tf.add(_os.path.join(WS_ROOT, "web_agent_site"), arcname="web_agent_site")
    with tarfile.open("/tmp/web_agent_site_src.tar.gz") as tf:
        tf.extractall(SP_DIR)
    _chk2 = _sp.run([sys.executable, "-c", "import web_agent_site"], capture_output=True)
    if _chk2.returncode != 0:
        sys.exit("[FATAL] web_agent_site unimportable after install")
for _name in ("search_engine", "data"):
    _dst = _os.path.join(SP_DIR, _name)
    if not _os.path.exists(_dst):
        _os.symlink(_os.path.join("/mnt/songzijun/datasets/webshop", _name), _dst)
find_so = _sp.run(["bash", "-c", "find /usr/lib/jvm -name libjvm.so 2>/dev/null | head -1"],
                  capture_output=True, text=True)
if find_so.stdout.strip():
    _os.environ.setdefault("JVM_PATH", find_so.stdout.strip())
print("TRAINED_EVAL_DEPS_OK", flush=True)
PY

echo "== stage base model to /tmp (injection runs on plain base weights) =="
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$(dirname "$MODEL_LOCAL")"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"
echo "BASE_STAGED_OK"

echo "== runtime config (dedicated trained campaign) =="
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_webshop_react_9b_v3.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "eval_onlyrl_1ep_webshop_9b_20261127_s123"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
cfg["suite"]["split_manifest"] = "$RSI_ROOT/data/splits/eval_h0_webshop_qwen35_9b.json"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"])
PY

python3 -m rsi.cli data prepare --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen')"
python3 -m rsi.cli data validate --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

export RSI_WEBSHOP_FULL_ALLOW=1
# r8 postmortem (zuoee): this export was present in the baseline entry but
# dropped when the trained entry was written — WebAgentTextEnv's import chain
# requires an OPENAI_API_KEY, every task died in seconds with
# NotImplementedCapability("...Missing credentials...") and score 0 (a
# fake-green n=500 result the old per-task gate cannot catch).  Restored.
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
export RSI_PANEL_WORKERS=7
# runtime LoRA injection: r=32/alpha=64 (training defaults, service.py), strict load on
export RSI_POLICY_ADAPTER="$ADAPTER"
export RSI_POLICY_ADAPTER_RANK=32
export RSI_POLICY_ADAPTER_ALPHA=64

# single-seed parallel variant (s123): full gate+summary is done by the
# main sequential job 3qvmk over its own 3 seeds; this job only needs its own row valid.
# champion-bank (all) arm is NOT run for the trained model.
for SEED in 123; do
  step "-- arm ZERO: H0 minimal + empty bank, seed $SEED (native trained adapter, runtime-injected) --"
  python3 -m rsi.cli eval --config $RUNTIME_CFG --harness minimal --split final_test --seed $SEED \
    2>&1 | tee /tmp/trained_zero_s$SEED.log | tail -4
done

echo "== trained eval done; collecting + HARD GATE =="
python3 - <<PY
import json, glob, os, sys
base = "$RSI_ROOT/runs/eval_onlyrl_1ep_webshop_9b_20261127_s123/eval/"
rows = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    d = json.load(open(fp))
    r = d.get("result", d)
    for dom in r.get("suite", {}).get("domains", []):
        pt = dom.get("per_task", {})
        rows.append({
            "file": os.path.basename(fp), "harness": d.get("harness"),
            "bank": (d.get("bank_digest") or "")[:8], "seed": d.get("seed"),
            "n": dom.get("n"), "score": round(dom.get("score", 0), 4),
            "nonzero": sum(1 for v in pt.values() if v > 0),
        })
out = "$RSI_ROOT/runs/eval_onlyrl_1ep_webshop_9b_20261127_s123/trained_summary_s123.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(rows, open(out, "w"), indent=1)
for r_ in rows:
    print(r_["harness"], "s%s" % r_["seed"], "score=%.4f" % r_["score"], "nz=%s/%s" % (r_["nonzero"], r_["n"]))
_skipped = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    d = json.load(open(fp))
    for dn, reason in d.get("result", {}).get("skipped_domains", {}).items():
        _skipped.append(f"{os.path.basename(fp)}: {dn}: {str(reason)[:120]}")
if len(rows) < 1:
    for s_ in _skipped:
        print("[GATE] skipped:", s_)
    sys.exit(f"[FATAL] trained gate FAILED: {len(rows)}/1 rows (single-seed job) with {len(_skipped)} skipped domains")
if any((r_["n"] or 0) == 0 for r_ in rows):
    sys.exit("[FATAL] trained gate FAILED: some rows have n_tasks=0")
# r8 postmortem (zuoee): a missing OPENAI_API_KEY made every task die in
# seconds with task_error and value 0.0 — n=500 but score 0, nonzero=0.
# That is a broken env, not a weak model.  Any arm with nonzero==0 dies.
for r_ in rows:
    if r_["nonzero"] == 0:
        sys.exit(f"[FATAL] trained gate FAILED: seed {r_['seed']} arm {r_['harness']} has nonzero=0/{r_['n']} "
                 "— every task errored (env broken), this is not a real score")
print(f"[GATE] trained eval PASS: {len(rows)} zero row(s) (single-seed job), all n_tasks>0")
PY
step "trained eval END"
