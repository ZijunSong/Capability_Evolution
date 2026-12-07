#!/usr/bin/env bash
# WebShop 27B round-B2 ADAPTER DEPLOYMENT ACCEPTANCE (2026-12-07 r1).
# Pre-registered rerun after B2 formal (ehjxl) went substantively green
# (21 steps, d_bank nonzero 21/21, rewards 0.51-0.92 healthy).
#
# Same question as B1 (§7): can the PRUNED deployment (B2 adapter + residual
# bank, no runtime overlay) deliver episode performance non-inferior to the
# runtime harness (parent + calibrated overlay bank)?
#   T_R : B2 export (d257b2fd..., worker d45e1e26...) + residual eba4106e
#   M_E : parent 944c658d + overlay 8f5b7a4d  (cross-adopt o5e2c s42/s123)
# Rule (pre-registered): pooled paired T_R - M_E >= -2.0pp -> PASS ->
# release B2 pruned deploy; plus read-only B2-vs-B1 head-to-head.
#
# Proven parent (verbatim blocks): entry_round_b1_baselines_webshop27B_8gpu_
# 20261207_r1.sh — dep chain (BASELINE27B_DEPS_OK), model pre-copy, cfg
# render + decision_dev==96 assert, adapter pre-check (extended: eval-worker
# digest formula gate d45e1e26), fresh-namespace archive, RSI_WEBSHOP_FULL_
# ALLOW + OPENAI_API_KEY exports (军规㉜).
#
# Env (queue imageCommand):
#   BASELINE_MODE  smoke (default) | formal
#   BASELINE_TAG   r1/r2/... job tag
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
cd "$RSI_ROOT"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# webshop adapter check_ready: flavor=all full-corpus load is CloudML-only
# (prose-eval r1 line 223 — dep chain export lines are part of the chain)
export RSI_WEBSHOP_FULL_ALLOW=1
# zuoee r8 postmortem: WebAgentTextEnv import chain reaches
# pyserini.encode._openai which constructs openai.OpenAI at MODULE IMPORT
# time — a non-empty sentinel key satisfies the constructor (never validated
# on this import path).  Missing = every task dies silently at env.reset.
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
MODE="${BASELINE_MODE:-smoke}"
TAG="${BASELINE_TAG:-r1}"
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
SRC_CFG="$RSI_ROOT/configs/rsi_webshop_react_27b_v3.yaml"
SPLIT_MANIFEST="$RSI_ROOT/data/splits/round_20261203_webshop_split.json"
TRAIN_EXPORT="$RSI_ROOT/runs/round_b2_webshop27b_20261207_r1/train/export"
DRIVER_LOCAL=/tmp/rsi_round_b2_adapteval_webshop27b.py
OUT_DIR="$RSI_ROOT/runs/round_b2_adapteval_webshop27b_${MODE}_${TAG}"
case "$MODE" in
  smoke)  CAMPAIGN="eval_round_b2_adapteval_27b_webshop_smoke";  MAXT=8; SEEDS="42";;
  formal) CAMPAIGN="eval_round_b2_adapteval_27b_webshop_formal"; MAXT=0; SEEDS="42 123";;
  *) echo "FATAL: BASELINE_MODE must be smoke|formal"; exit 1;;
esac
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (b2adapteval webshop27B mode=$MODE)"' EXIT

step "STAGE 0: pin driver copy (mid-run FS edits immune) + input preflight"
mkdir -p "$OUT_DIR"
cp "$RSI_ROOT/scripts/run_round_b2_adapteval_webshop27b_20261207.py" "$DRIVER_LOCAL"
sha256sum "$DRIVER_LOCAL" | tee "$OUT_DIR.sha256"
[ -f "$SRC_CFG" ] || { echo "FATAL: source config missing: $SRC_CFG"; exit 1; }
[ -f "$SPLIT_MANIFEST" ] || { echo "FATAL: frozen split manifest missing: $SPLIT_MANIFEST"; exit 1; }
[ -f "$RSI_ROOT/configs/h0_contract.json" ] || { echo "FATAL: h0 contract missing"; exit 1; }
for BANK_DIR in \
  "$RSI_ROOT/banks/webshop_round_20261203/round_b1_residual" \
  "$RSI_ROOT/banks/webshop_round_20261203/round_b1_overlay_27bcal_20261205"; do
  [ -f "$BANK_DIR/manifest.json" ] || { echo "FATAL: bank manifest missing: $BANK_DIR"; exit 1; }
done
step "STAGE 0 DONE"

# ---- dep preflight (adapteval proven block, verbatim) ----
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
print("BASELINE27B_DEPS_OK", flush=True)
PY
step "dep preflight DONE"

step "STAGE 2/5: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
step "STAGE 2/5 DONE"

step "STAGE 3/5: runtime cfg + B2 adapter identity pre-checks (fail-loud BEFORE eval)"
RUNTIME_CFG="/tmp/rsi_round_b2_adapteval_webshop27b_${MODE}_${TAG}.yaml"
python3 - "$RUNTIME_CFG" "$CAMPAIGN" "$SPLIT_MANIFEST" "$MODEL_LOCAL" "$RSI_ROOT/runs" << PYEOF
import yaml, json
cfg = yaml.safe_load(open("$SRC_CFG"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"   # base weights; adapter arrives via env for T_R
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
cfg["suite"]["split_manifest"] = "$SPLIT_MANIFEST"
cfg["suite"]["manifest_is_authoritative"] = True
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
man = json.load(open("$SPLIT_MANIFEST"))["manifests"]["webshop"]
dd = [a for a in man["assignments"] if a["role"] == "decision_dev"][0]
assert len(dd["task_ids"]) == 96, f"decision_dev={len(dd['task_ids'])} != 96"
print("b2adapteval cfg ready:", "$CAMPAIGN", "| decision_dev=96 ok")
PYEOF
python3 -m rsi.cli data prepare --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  prepare ok')"
python3 -m rsi.cli data validate --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
python3 - << 'PYCK'
import json, os, hashlib
exp = "/mnt/songzijun/Capability_Evolution/RSI/runs/round_b2_webshop27b_20261207_r1/train/export"
assert os.path.isfile(f"{exp}/adapter.pt"), "B2 adapter.pt missing"
art = json.load(open(f"{exp}/policy_artifact.json"))["artifact"]
pid, parent, adig = art["policy_id"], art["parent_policy_id"], art["adapter_digest"]
assert len(pid) == 64 and len(parent) == 64 and len(adig) == 64, "digest lengths"
assert parent.startswith("944c658d"), f"parent {parent[:8]} != M_0 base"
assert pid.startswith("d257b2fd384db80e"), f"policy_id {pid[:8]} != pinned B2 export"
BASE = "944c658da474facea07e4ec3b89811cc6d028afcbdb9aee16d0f8823a2f622a9"
worker = hashlib.sha256((BASE + "|" + adig).encode()).hexdigest()
assert worker.startswith("d45e1e26ac52faf6"), f"eval-worker digest {worker[:8]} != pinned d45e1e26ac52faf6"
print(f"  B2 adapter pre-check: export {pid[:8]} parent {parent[:8]} "
      f"worker {worker[:8]} ok (formula gate; digest-face gate inside service)")
PYCK
# Fresh-namespace guard: archive a stale namespace up front — nothing
# deleted, provenance preserved.
EVAL_NS="$RSI_ROOT/runs/${CAMPAIGN}"
if [ -d "$EVAL_NS/eval" ] && [ -n "$(ls -A "$EVAL_NS/eval" 2>/dev/null)" ]; then
  ARCH_TS=$(date +%Y%m%d_%H%M%S)
  mv "$EVAL_NS" "${EVAL_NS}_archived_${ARCH_TS}"
  step "archived stale eval namespace -> $(basename "${EVAL_NS}_archived_${ARCH_TS}")"
fi
step "STAGE 3/5 DONE"

step "STAGE 4/5: b2 adapteval cells panel=decision_dev max=$MAXT seeds=[$SEEDS] mode=$MODE"
set +e
ARGS=(--config "$RUNTIME_CFG" --mode "$MODE" --out "$OUT_DIR")
if [ "$MAXT" -gt 0 ]; then ARGS+=(--max-tasks "$MAXT"); fi
RSI_PANEL_WORKERS="${RSI_PANEL_WORKERS:-8}" \
python3 "$DRIVER_LOCAL" "${ARGS[@]}" \
  2>&1 | tee "$OUT_DIR.driver_console.log" | tail -40
RC=${PIPESTATUS[0]}
set -e
step "driver exit rc=$RC"
[ "$RC" = "0" ] || { step "FATAL: b2adapteval driver failed rc=$RC"; exit 1; }
step "STAGE 4/5 DONE"

step "STAGE 5/5: report presence gate"
test -f "$OUT_DIR/adapteval_report.json" || { step "FATAL: report missing"; exit 1; }
test -f "$OUT_DIR/episode_adapteval.jsonl" || { step "FATAL: episode rows missing"; exit 1; }
python3 - "$OUT_DIR" << 'PY'
import json, sys
out = sys.argv[1]
rep = json.load(open(f"{out}/adapteval_report.json"))
assert rep.get("ok") is True, rep.get("problems", "report not ok")
n_rows = sum(1 for _ in open(f"{out}/episode_adapteval.jsonl"))
print(f"report ok; episode rows={n_rows}")
for r in rep.get("rows", []):
    print(f"  {r['cell']} s{r['seed']}: score={r['score']:.4f} n={r['n']} wasted={r['wasted']}/{r['decisions']}")
p = rep.get("paired") or {}
if p:
    print(f"  RULE {p.get('verdict')}: T_R-M_E {p['mean_delta_pp']:+.2f}pp CI[{p['ci95_pp'][0]:+.2f},{p['ci95_pp'][1]:+.2f}] (n={p['n_pairs']})")
h = rep.get("b2_vs_b1_head_to_head") or {}
if h:
    print(f"  B2vB1: {h['mean_delta_pp']:+.2f}pp CI[{h['ci95_pp'][0]:+.2f},{h['ci95_pp'][1]:+.2f}] (n={h['n_pairs']})")
PY
step "round-B2 b2adapteval webshop27b $MODE DONE ($CAMPAIGN)"
echo "round b2 b2adapteval webshop27b END"
