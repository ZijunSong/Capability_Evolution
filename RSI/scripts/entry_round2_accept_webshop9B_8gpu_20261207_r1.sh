#!/usr/bin/env bash
# WebShop 9B ROUND-2 CAPABILITY TRAINING — DEPLOYMENT ACCEPTANCE entry
# (2026-12-07, doc webshop_round2_capability_train_9B_20261206.md §三,
# pre-registered BEFORE any acceptance run).
#
#   R2 : trained round-2 adapter (RSI_POLICY_ADAPTER env) + champion bank
#        round_b0_w1_only (23e1b316) — weights upgraded, deployment unchanged
#   R  : FROZEN B0 formal artifacts REUSED (reuse validity re-gated: eval-chain
#        src byte-diff vs cd51c65 == zero verified 12-07; bank/policy/n/errors
#        per artifact)
#
# Gate (pre-registered): R2 - R >= +2.0pp task-level paired bootstrap (frozen
# P2 machinery, 10k seed 20261205) AND positive in BOTH seeds -> GREEN
# champion candidate.  Identity: R2 worker digest = sha256(parent|adapter)
# computed at runtime from THIS export's policy_artifact.json (formula
# validated offline against the 27B adapteval pinned value).
#
# Modes: ACCEPT_MODE=smoke  (12 decision_dev_smoke tasks x seeds 42/123,
#         R frozen ref = runs/webshop_b0_smoke_20261205/eval) |
#        ACCEPT_MODE=formal (96 decision_dev tasks x 42/123, R frozen ref =
#         runs/webshop_b0_round_probe_20261205/eval).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
RUNTIME_CFG=/tmp/rsi_round2_accept_cfg.yaml
ACCEPT_MODE="${ACCEPT_MODE:-smoke}"
TRAIN_EXPORT=$RSI_ROOT/runs/round2_webshop9b_20261206_r1/train/export
BANK_W1=$RSI_ROOT/banks/webshop_round_20261203/round_b0_w1_only
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round2 accept, mode=$ACCEPT_MODE)"' EXIT

case "$ACCEPT_MODE" in
  smoke)
    CAMPAIGN=eval_round2_accept_9b_smoke
    SPLIT_MANIFEST=$RSI_ROOT/data/splits/round_20261203_webshop_smoke.json
    SPLIT_DIGEST_PREFIX=fde1553d
    MAXT=12
    ;;
  formal)
    CAMPAIGN=eval_round2_accept_9b_formal
    SPLIT_MANIFEST=$RSI_ROOT/data/splits/round_20261203_webshop_split.json
    SPLIT_DIGEST_PREFIX=93489aa6
    MAXT=0
    ;;
  *) echo "[FATAL] ACCEPT_MODE must be smoke|formal, got '$ACCEPT_MODE'"; exit 2;;
esac

echo "== dep preflight (r7-proven block) =="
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

echo "== trained-export identity gate =="
python3 - <<PY
import json, sys
m = json.load(open("$TRAIN_EXPORT/policy_artifact.json"))
art = m.get("artifact") or {}
parent, adig = str(art.get("parent_policy_id") or ""), str(art.get("adapter_digest") or "")
assert parent.startswith("63eea503"), f"parent {parent[:16]} != 9B base 63eea503"
assert adig, "adapter_digest missing"
print(f"  export parent {parent[:16]} adapter {adig[:16]} OK")
PY

echo "== bank digest gate (champion bank, both arms) =="
python3 - <<PY
import sys
sys.path.insert(0, "/mnt/songzijun/Capability_Evolution/RSI/src")
from rsi.harness.loader import load_bank_ref
got = load_bank_ref("$BANK_W1").bank_digest[:8]
assert got == "23e1b316", f"bank {got} != champion 23e1b316"
print(f"  champion bank {got} OK")
PY

echo "== frozen-R ref gate (exactly 1 ok artifact per seed, base policy) =="
python3 - <<PY
import json, glob, os, sys
if "$ACCEPT_MODE" == "smoke":
    ref_dir = "$RSI_ROOT/runs/webshop_b0_smoke_20261205/eval"; split = "decision_dev_smoke"
else:
    ref_dir = "$RSI_ROOT/runs/webshop_b0_round_probe_20261205/eval"; split = "decision_dev"
refs = []
for seed in (42, 123):
    hits = [h for h in sorted(glob.glob(f"{ref_dir}/eval_{split}_bank_23e1b316_{seed}_*.json"))
            if json.load(open(h)).get("ok") is True]
    if len(hits) != 1:
        sys.exit(f"[FATAL] frozen R s{seed}: {len(hits)} valid artifacts in {ref_dir}")
    art = json.load(open(hits[0]))
    pol = (art.get("policy_digest") or "")[:8]
    assert pol == "63eea503", f"frozen R s{seed}: policy {pol} != base 63eea503"
    refs.append(os.path.basename(hits[0]))
    print(f"  frozen R s{seed}: {os.path.basename(hits[0])} policy {pol}")
print("[GATE] frozen-R refs PASS (2/2, base identity)")
PY

echo "== runtime cfg (campaign $CAMPAIGN, mode $ACCEPT_MODE) =="
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_webshop_react_9b_v3.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
cfg["suite"]["split_manifest"] = "$SPLIT_MANIFEST"   # absolute: rrijb lesson
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"], "->", cfg["suite"]["split_manifest"])
PY

echo "== split digest gate =="
python3 - <<PY
import json
m = json.load(open("$SPLIT_MANIFEST"))
d = m["manifests"]["webshop"]["digest"]
assert d.startswith("$SPLIT_DIGEST_PREFIX"), f"split digest {d[:16]} != $SPLIT_DIGEST_PREFIX"
print(f"  split digest {d[:16]} OK")
PY

export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
export RSI_PANEL_WORKERS=7

echo "== acceptance driver (R2 fresh + R frozen reuse) =="
OUT_DIR=$RSI_ROOT/runs/$CAMPAIGN/accept
mkdir -p "$OUT_DIR"
python3 scripts/run_round2_accept_webshop9b_20261207.py \
  --config "$RUNTIME_CFG" \
  --mode "$ACCEPT_MODE" \
  --max-tasks "$MAXT" \
  --out "$OUT_DIR"

echo "== report gate =="
python3 - <<PY
import json, sys
rep = json.load(open("$OUT_DIR/accept_report.json"))
assert rep.get("schema") == "webshop_round2_accept_report_v1", rep.get("schema")
if rep.get("problems"):
    sys.exit(f"[FATAL] accept report carries problems: {rep['problems']}")
eff = rep["comparison"]
print("R2 - R:", eff["point_estimate_pp"], "pp CI", [eff["ci_low_pp"], eff["ci_high_pp"]],
      "per-seed", eff["per_seed_estimate_pp"], "recovered", eff["recovered_episodes"],
      "degraded", eff["degraded_episodes"])
for arm, s in rep["arm_summary"].items():
    print(f"  {arm}: success {s['success_rate']} purchase {s['purchase_rate']} "
          f"bought-wrong {s['bought_wrong_rate']} unpurch(grind) {s['unpurchased_rate']} "
          f"max_act_end {s['terminated_max_actions']} decisions {s['mean_n_decisions']} "
          f"veto {s['total_veto_steps']} tok/task {s.get('actor_output_tokens_per_task')}")
print("[VERDICT]", rep["verdict"])
if "$ACCEPT_MODE" == "formal" and not rep["verdict"].startswith("GREEN"):
    print("[GATE] formal verdict not GREEN — keeping frozen champion (honest RED recorded)")
PY
step "round2 acceptance END (mode=$ACCEPT_MODE)"
