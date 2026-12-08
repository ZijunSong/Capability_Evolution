#!/usr/bin/env bash
# WebShop 27B round-B1 baseline cells on the FINAL TEST panel (500 tasks),
# 2026-12-07 r1.  User ask: "训练前的student和teacher在final test上的测评
# 结果有吗？没有就补一下" — pre-training identities had never been measured
# on final_test (all prior artifacts are decision_dev 96).
#
# Two cells on the SAME frozen final_test panel (manifest
# round_20261203_webshop_split.json), same official scorer, paired by
# (task, seed), seeds {42, 123, 2024} (plan v2 line 38 frozen final seeds):
#   M_0    : parent 944c658d + residual bank (eba4106e)  [student BEFORE]
#   E_full : parent 944c658d + merged bank 5bccafbd
#            (residual + 27bcal overlay = full runtime harness E = R + q,
#             plan v2 §7.0 line 113 — the teacher-before form)
# NO adapter cells here (both adapter=None) — the T_R / M_E post-training
# cells belong to the pre-registered final gate after B2 acceptance.
# Baseline readout — NO pass/fail release rule; paired delta
# E_full - M_0 (bootstrap 10k, seed 20261206) + per-cell 3-run mean±std.
#
# Proven parent (verbatim blocks): entry_round_b1_baselines_webshop27B_8gpu_
# 20261207_r1.sh — dep chain (BASELINE27B_DEPS_OK), model pre-copy, cfg
# render + final_test==500 assert, fresh-namespace archive,
# RSI_WEBSHOP_FULL_ALLOW + OPENAI_API_KEY exports (军规㉜).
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
DRIVER_LOCAL=/tmp/rsi_round_b1_baselines_webshop27b_finaltest.py
OUT_DIR="$RSI_ROOT/runs/round_b1_baselines_finaltest_webshop27b_${MODE}_${TAG}"
case "$MODE" in
  smoke)  CAMPAIGN="eval_round_b1_ftbase_27b_webshop_smoke";  MAXT=8; SEEDS="42";;
  formal) CAMPAIGN="eval_round_b1_ftbase_27b_webshop_formal"; MAXT=0; SEEDS="42 123 2024";;
  *) echo "FATAL: BASELINE_MODE must be smoke|formal"; exit 1;;
esac
# Parallel-split support: FBASE_CELLS (comma subset of E_full,M_0; default
# all) restricts cells AND isolates the namespace — split jobs must never
# share a campaign (the fresh-namespace archive guard would eat the other
# job's artifacts) and adopt is per-campaign.
CELLS="${FBASE_CELLS:-all}"
NS_TAG=""
if [ "$CELLS" != "all" ] && [ -n "$CELLS" ]; then
  NS_TAG=$(echo "$CELLS" | tr 'A-Z' 'a-z' | tr ',' '-' | tr '_' '-' | tr -cd 'a-z0-9-')
  CAMPAIGN="${CAMPAIGN}_${NS_TAG}"
  OUT_DIR="${OUT_DIR}_${NS_TAG}"
fi
# Parallel-seed support: FBASE_SEEDS (comma subset of 42,123,2024; default
# all) further isolates the namespace — seed-split jobs must never share a
# campaign (fresh-namespace archive guard + per-campaign adopt).
SEEDS_F="${FBASE_SEEDS:-all}"
if [ "$SEEDS_F" != "all" ] && [ -n "$SEEDS_F" ]; then
  S_TAG="s$(echo "$SEEDS_F" | tr ',' '-' | tr -cd 'a-z0-9-')"
  CAMPAIGN="${CAMPAIGN}_${S_TAG}"
  OUT_DIR="${OUT_DIR}_${S_TAG}"
fi
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (ftbaselines webshop27B mode=$MODE)"' EXIT

step "STAGE 0: pin driver copy (mid-run FS edits immune) + input preflight"
mkdir -p "$OUT_DIR"
cp "$RSI_ROOT/scripts/run_round_b1_baselines_webshop27b_finaltest_20261207.py" "$DRIVER_LOCAL"
sha256sum "$DRIVER_LOCAL" | tee "$OUT_DIR.sha256"
[ -f "$SRC_CFG" ] || { echo "FATAL: source config missing: $SRC_CFG"; exit 1; }
[ -f "$SPLIT_MANIFEST" ] || { echo "FATAL: frozen split manifest missing: $SPLIT_MANIFEST"; exit 1; }
[ -f "$RSI_ROOT/configs/h0_contract.json" ] || { echo "FATAL: h0 contract missing"; exit 1; }
for BANK_DIR in \
  "$RSI_ROOT/banks/webshop_round_20261203/round_b1_residual" \
  "$RSI_ROOT/banks/webshop_round_20261203/round_b1_residual_plus_27bcal_20261207"; do
  [ -f "$BANK_DIR/manifest.json" ] || { echo "FATAL: bank manifest missing: $BANK_DIR"; exit 1; }
done
# T_R cell: B2 export identity preflight (fail-loud before panels queue).
# Pins: adapter content b430acb7..., export policy d257b2fd... (parent
# 944c658d...), eval-worker = sha256(base|adapter_content) = d45e1e26...
# (formula byte-verified; the service refuses on any mismatch anyway).
case ",$CELLS," in
  *,T_R,*)
    EXPORT_DIR="$RSI_ROOT/runs/round_b2_webshop27b_20261207_r1/train/export"
    [ -f "$EXPORT_DIR/adapter.pt" ] || { echo "FATAL: B2 export adapter.pt missing: $EXPORT_DIR"; exit 1; }
    python3 - "$EXPORT_DIR" <<'PY'
import hashlib, json, sys
d = json.load(open(sys.argv[1] + "/policy_artifact.json"))
a = d["artifact"]; acd = d["adapter_digest"]
assert acd.startswith("b430acb7b92f158c"), f"adapter digest {acd[:16]} != B2 pin"
assert str(a["policy_id"]).startswith("d257b2fd384db80e"), f"policy {str(a['policy_id'])[:16]} != B2 pin"
assert str(a["parent_policy_id"]).startswith("944c658da474face"), "parent != base pin"
worker = hashlib.sha256(("944c658da474facea07e4ec3b89811cc6d028afcbdb9aee16d0f8823a2f622a9|" + acd).encode()).hexdigest()
assert worker.startswith("d45e1e26ac52faf6"), f"worker {worker[:16]} != pin"
print("B2 export identity OK: worker", worker[:16])
PY
    ;;
esac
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

step "STAGE 3/5: runtime cfg prechecks (fail-loud BEFORE eval)"
RUNTIME_CFG="/tmp/rsi_round_b1_baselines_finaltest_webshop27b_${MODE}_${TAG}.yaml"
python3 - "$RUNTIME_CFG" "$CAMPAIGN" "$SPLIT_MANIFEST" "$MODEL_LOCAL" "$RSI_ROOT/runs" << PYEOF
import yaml, json
cfg = yaml.safe_load(open("$SRC_CFG"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"   # base weights; no adapter cells here
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
cfg["suite"]["split_manifest"] = "$SPLIT_MANIFEST"
cfg["suite"]["manifest_is_authoritative"] = True
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
man = json.load(open("$SPLIT_MANIFEST"))["manifests"]["webshop"]
ft = [a for a in man["assignments"] if a["role"] == "final_test"][0]
assert len(ft["task_ids"]) == 500, f"final_test={len(ft['task_ids'])} != 500"
dd = [a for a in man["assignments"] if a["role"] == "decision_dev"][0]
assert len(dd["task_ids"]) == 96, f"decision_dev={len(dd['task_ids'])} != 96"
print("ftbaselines cfg ready:", "$CAMPAIGN", "| final_test=500 ok | decision_dev=96 ok")
PYEOF
python3 -m rsi.cli data prepare --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  prepare ok')"
python3 -m rsi.cli data validate --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
# Fresh-namespace guard: archive a stale namespace up front — nothing
# deleted, provenance preserved.
EVAL_NS="$RSI_ROOT/runs/${CAMPAIGN}"
if [ -d "$EVAL_NS/eval" ] && [ -n "$(ls -A "$EVAL_NS/eval" 2>/dev/null)" ]; then
  ARCH_TS=$(date +%Y%m%d_%H%M%S)
  mv "$EVAL_NS" "${EVAL_NS}_archived_${ARCH_TS}"
  step "archived stale eval namespace -> $(basename "${EVAL_NS}_archived_${ARCH_TS}")"
fi
step "STAGE 3/5 DONE"

step "STAGE 4/5: baseline cells panel=final_test max=$MAXT seeds=[$SEEDS] mode=$MODE"
set +e
ARGS=(--config "$RUNTIME_CFG" --mode "$MODE" --out "$OUT_DIR")
if [ "$MAXT" -gt 0 ]; then ARGS+=(--max-tasks "$MAXT"); fi
RSI_PANEL_WORKERS="${RSI_PANEL_WORKERS:-8}" \
python3 "$DRIVER_LOCAL" "${ARGS[@]}" \
  2>&1 | tee "$OUT_DIR.driver_console.log" | tail -40
RC=${PIPESTATUS[0]}
set -e
step "driver exit rc=$RC"
[ "$RC" = "0" ] || { step "FATAL: ftbaselines driver failed rc=$RC"; exit 1; }
step "STAGE 4/5 DONE"

step "STAGE 5/5: report presence gate"
test -f "$OUT_DIR/baselines_report.json" || { step "FATAL: report missing"; exit 1; }
test -f "$OUT_DIR/episode_baselines.jsonl" || { step "FATAL: episode rows missing"; exit 1; }
python3 - "$OUT_DIR" << 'PY'
import json, sys
out = sys.argv[1]
rep = json.load(open(f"{out}/baselines_report.json"))
assert rep.get("ok") is True, rep.get("problems", "report not ok")
n_rows = sum(1 for _ in open(f"{out}/episode_baselines.jsonl"))
print(f"report ok; episode rows={n_rows}")
for r in rep.get("rows", []):
    print(f"  {r['cell']} s{r['seed']}: score={r['score']:.4f} n={r['n']} wasted={r['wasted']}/{r['decisions']}")
for cell, s in (rep.get("summary") or {}).items():
    print(f"  SUMMARY {cell}: mean={s['mean']:.4f} std={s['std_ddof1']:.4f} over {s['n_runs']} seeds")
for p in rep.get("paired", []):
    print(f"  PAIRED {p['pair']}: {p['mean_delta_pp']:+.2f}pp CI[{p['ci95_pp'][0]:+.2f},{p['ci95_pp'][1]:+.2f}] (n={p['n_pairs']}) — {p['meaning']}")
PY
step "round-B1 ftbaselines webshop27b $MODE DONE ($CAMPAIGN)"
echo "round b1 ftbaselines webshop27b END"
