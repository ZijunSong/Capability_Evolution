#!/usr/bin/env bash
# WebShop 9B ROUND-3C FULL-EPOCH (42-step) q-teacher ACCEPTANCE — entry
# (2026-12-08, doc webshop_round3c_1ep_qteacher_9B_20261208.md; gate
# pre-registered BEFORE any run; user directive "直接训一个1epoch的呀").
#
#   Four cells on decision_dev (96 tasks formal / 12 smoke), seeds
#   42/123/2024 (smoke: seed 42 only), ONE driver invocation loops all cells:
#     C1min   42-step adapter + minimal 1beba6d6 (fresh x3; THE GATE CELL)
#     C1champ 42-step adapter + champion 23e1b316 (fresh x3; prune-cost readout)
#     M0      base + champion (formal: s42/s123 frozen adopt B0 probe + s2024 fresh)
#     TR21    21-step C adapter + minimal (formal: s42/s123 frozen adopt uaya5
#             episode rows + s2024 fresh; half-epoch 对照)
#   Gate: C1min-M0 >= +2.0pp paired bootstrap (10k seed 20261205) on 42/123
#   AND both positive -> PASS_1ep_internalized_prunable.  Smoke = stack only.
#
# Modes: C1EP_ACCEPT_MODE=smoke | formal
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
C1EP_ACCEPT_MODE="${C1EP_ACCEPT_MODE:-smoke}"
BANK_DIR=$RSI_ROOT/banks/webshop_round_20261203
C1EP_EXPORT=$RSI_ROOT/runs/round3c1ep_webshop9b_20261208_r1_armC/train/export
TR21_EXPORT=$RSI_ROOT/runs/round3_webshop9b_20261207_r1_armC/train/export
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round b1 prune accept, mode=$C1EP_ACCEPT_MODE)"' EXIT

case "$C1EP_ACCEPT_MODE" in
  smoke)
    CID=eval_round3c1ep_accept_9b_smoke
    SPLIT_MANIFEST=$RSI_ROOT/data/splits/round_20261203_webshop_smoke.json
    SPLIT_DIGEST_PREFIX=fde1553d
    MAXT=12
    ;;
  formal)
    CID=eval_round3c1ep_accept_9b
    SPLIT_MANIFEST=$RSI_ROOT/data/splits/round_20261203_webshop_split.json
    SPLIT_DIGEST_PREFIX=93489aa6
    MAXT=0
    ;;
  *) echo "[FATAL] C1EP_ACCEPT_MODE must be smoke|formal, got '$C1EP_ACCEPT_MODE'"; exit 2;;
esac

echo "== dep preflight (r7-proven block, byte-identical to round-2/3 accept) =="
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
MIN_GPUS = 8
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
import subprocess as _sp
_chk = _sp.run([sys.executable, "-c",
    "import bs4, thefuzz, spacy, cleantext, rank_bm25; print('spacy', spacy.__version__)"],
    capture_output=True, text=True, timeout=300)
if _chk.returncode != 0:
    sys.exit(f"[FATAL] fresh-process dep import failed: {_chk.stderr.strip()[-500:]}")
print("fresh-process dep import OK:", _chk.stdout.strip())
import bs4, thefuzz, spacy, cleantext, rank_bm25  # noqa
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

echo "== export + adopt-source existence gates =="
[ -f "$C1EP_EXPORT/policy_artifact.json" ] || { step "FATAL: 42-step C1 export missing: $C1EP_EXPORT"; exit 1; }
[ -f "$TR21_EXPORT/policy_artifact.json" ] || { step "FATAL: 21-step C export missing: $TR21_EXPORT"; exit 1; }
if [ "$C1EP_ACCEPT_MODE" = "formal" ]; then
  PROBE_DIR=$RSI_ROOT/runs/webshop_b0_round_probe_20261205/eval
  N_PROBE=$(ls "$PROBE_DIR"/eval_decision_dev_bank_23e1b316_*.json 2>/dev/null | wc -l)
  [ "$N_PROBE" -ge 2 ] || { step "FATAL: B0 probe M_0 frozen artifacts missing in $PROBE_DIR"; exit 1; }
  UAYA5_ACC=$RSI_ROOT/runs/eval_round_b1_prune_9b/accept
  [ -f "$UAYA5_ACC/accept_report.json" ] || { step "FATAL: uaya5 five-cell report missing"; exit 1; }
  N_TRMIN=$(grep -c '"arm": "TRmin"' "$UAYA5_ACC/episode_prune_accept.jsonl" || true)
  [ "$N_TRMIN" -ge 192 ] || { step "FATAL: uaya5 TRmin episode rows $N_TRMIN < 192 (need s42+s123)"; exit 1; }
  step "adopt sources OK (probe 23e1b316 x2, uaya5 TRmin rows $N_TRMIN)"
fi

echo "== bank digest gates (champion / overlay / minimal) =="
python3 - "$BANK_DIR" <<'PY'
import sys
sys.path.insert(0, "/mnt/songzijun/Capability_Evolution/RSI/src")
from rsi.harness.loader import load_bank_ref
bank_dir = sys.argv[1]
for name, ref, pref in (("w1", f"{bank_dir}/round_b0_w1_only", "23e1b316"),
                        ("overlay", f"{bank_dir}/round_b1_overlay", "e5caf6bb"),
                        ("minimal", "minimal", "1beba6d6")):
    got = load_bank_ref(ref).bank_digest[:8]
    assert got == pref, f"bank {name}: {got} != {pref}"
    print(f"  {name} {got} OK")
PY

echo "== runtime cfg (round3c1ep accept, mode $C1EP_ACCEPT_MODE) =="
RUNTIME_CFG=/tmp/rsi_round3c1ep_accept_cfg.yaml
python3 - "$RSI_ROOT" "$C1EP_ACCEPT_MODE" "$SPLIT_MANIFEST" "$RUNTIME_CFG" <<'PY'
import sys, yaml
rsi_root, mode, split_manifest, out = sys.argv[1:5]
cfg = yaml.safe_load(open(f"{rsi_root}/configs/rsi_webshop_react_9b_v3.yaml"))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"
cfg["campaign_id"] = "eval_round3c1ep_accept_9b" + ("_smoke" if mode == "smoke" else "")
cfg["execution"]["runs_root"] = f"{rsi_root}/runs"
cfg["suite"]["split_manifest"] = split_manifest   # absolute: rrijb lesson
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"], "->", cfg["suite"]["split_manifest"])
PY

echo "== split digest gate =="
python3 - "$SPLIT_MANIFEST" "$SPLIT_DIGEST_PREFIX" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
d = m["manifests"]["webshop"]["digest"]
assert d.startswith(sys.argv[2]), f"split digest {d[:16]} != {sys.argv[2]}"
print(f"  split digest {d[:16]} OK")
PY

export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
export RSI_PANEL_WORKERS=7

OUT_DIR=$RSI_ROOT/runs/${CID}/accept
mkdir -p "$OUT_DIR"
step "four-cell panel START (mode=$C1EP_ACCEPT_MODE)"
python3 scripts/run_round3c1ep_accept_webshop9b_20261208.py \
  --config "$RUNTIME_CFG" \
  --mode "$C1EP_ACCEPT_MODE" \
  --max-tasks "$MAXT" \
  --out "$OUT_DIR"

echo "== report gate =="
# quoted heredoc + argv (kkakd postmortem 军规㊸: {VAR} without $ inside an
# unquoted heredoc is left literal by bash -> python NameError)
python3 - "$C1EP_ACCEPT_MODE" "$OUT_DIR" <<'PY'
import json, sys
mode, out_dir = sys.argv[1], sys.argv[2]
rep = json.load(open(f"{out_dir}/accept_report.json"))
assert rep.get("schema") == "webshop_round3c1ep_accept_report_v1", rep.get("schema")
if rep.get("problems"):
    sys.exit(f"[FATAL] report carries problems: {rep['problems']}")
print("== cell summary (n=3 mean±std where available) ==")
for cell, s in rep["cells"].items():
    ms = s.get("n3_mean_std") or {}
    print(f"  {cell}: success {s['success_rate']} purchase {s['purchase_rate']} "
          f"bought-wrong {s['bought_wrong_rate']} unpurch {s['unpurchased_rate']} "
          f"decisions {s['mean_n_decisions']} veto {s['total_veto_steps']} "
          f"tok/task {s.get('actor_output_tokens_per_task')} "
          f"n3 {ms.get('mean')}±{ms.get('std')} (n_seeds={ms.get('n_seeds')})")
for name, eff in (rep.get("comparisons") or {}).items():
    tag = "GATE" if "GATE" in name else "readout"
    print(f"  [{tag}] {name}: {eff['point_estimate_pp']}pp "
          f"CI[{eff['ci_low_pp']},{eff['ci_high_pp']}] per-seed {eff['per_seed_estimate_pp']}")
print("[VERDICT]", rep["verdict"])
if mode == "formal" and not rep["verdict"].startswith("PASS"):
    print("[GATE] formal verdict not PASS — honest RED recorded (does not fail the car)")
PY
step "round3c1ep acceptance END (mode=$C1EP_ACCEPT_MODE)"
