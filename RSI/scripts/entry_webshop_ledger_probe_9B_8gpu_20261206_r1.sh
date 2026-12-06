#!/usr/bin/env bash
# RSI WebShop view-layer ledger probe (doc webshop_viewlayer_ledger_probe_20261206.md,
# plan v2 §1 evidence type 3 / §能力预算): R_ledger arm (round_b0_ledger
# 7e6d4c38 = frozen R arm round_b0_w1_only 23e1b316 + CandidateLedger view-layer
# component) fresh eval on the SAME frozen decision_dev panel, paired against
# the FROZEN B0 formal R artifacts (policy digest asserted equal).
#
#   R_ledger - R -> ledger view-layer effect (pre-registered gate: >= +2.0pp
#                  point estimate AND both seeds positive -> GREEN)
#
# NO training gate attached — deployment estimate only (plan §1 evidence type 3).
#
# Modes: LEDGER_MODE=smoke (12 decision_dev_smoke tasks x seeds 42/123, paired
#        vs r3 smoke R artifacts runs/webshop_b0_smoke_20261205/eval) |
#        LEDGER_MODE=formal (96 decision_dev tasks x 42/123, paired vs
#        runs/webshop_b0_round_probe_20261205/eval).
# Gates: ledger bank digest, ref bank digest, split digest, data prepare
#        frozen, full task coverage, zero skipped domains, ref artifacts
#        exist, pair report fail-closed.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
RUNTIME_CFG=/tmp/rsi_ledger_cfg.yaml
LEDGER_MODE="${LEDGER_MODE:-smoke}"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (ledger probe, mode=$LEDGER_MODE)"' EXIT

case "$LEDGER_MODE" in
  smoke)
    CAMPAIGN=webshop_ledger_probe_smoke_20261206
    SPLIT_MANIFEST=$RSI_ROOT/data/splits/round_20261203_webshop_smoke.json
    SPLIT_DIGEST_PREFIX=fde1553d
    EVAL_SPLIT=decision_dev_smoke
    SEEDS="42 123"
    REF_EVAL_DIR=$RSI_ROOT/runs/webshop_b0_smoke_20261205/eval
    ;;
  formal)
    CAMPAIGN=webshop_ledger_probe_20261206
    SPLIT_MANIFEST=$RSI_ROOT/data/splits/round_20261203_webshop_split.json
    SPLIT_DIGEST_PREFIX=93489aa6
    EVAL_SPLIT=decision_dev
    SEEDS="42 123"
    REF_EVAL_DIR=$RSI_ROOT/runs/webshop_b0_round_probe_20261205/eval
    ;;
  *) echo "[FATAL] LEDGER_MODE must be smoke|formal, got '$LEDGER_MODE'"; exit 2;;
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

echo "== bank digest gate (ledger arm 7e6d4c38; ref R arm 23e1b316) =="
python3 - <<'PY'
import sys
sys.path.insert(0, "/mnt/songzijun/Capability_Evolution/RSI/src")
from rsi.harness.loader import load_bank_ref
B = "/mnt/songzijun/Capability_Evolution/RSI/banks/webshop_round_20261203"
expected = {
    f"{B}/round_b0_ledger": "7e6d4c38",
    f"{B}/round_b0_w1_only": "23e1b316",
}
for path, d8 in expected.items():
    got = load_bank_ref(path).bank_digest[:8]
    assert got == d8, f"bank {path}: digest {got} != expected {d8}"
    print(f"  {path}: {got} OK")
PY

echo "== ref artifact gate (frozen B0 R eval dir must hold 2 ok artifacts) =="
python3 - <<PY
import json, glob, os, sys
refs = []
for seed in (42, 123):
    pat = os.path.join("$REF_EVAL_DIR", f"eval_${EVAL_SPLIT}_bank_23e1b316_{seed}_*.json")
    hits = [h for h in sorted(glob.glob(pat))
            if json.load(open(h)).get("ok") is True]
    if len(hits) != 1:
        sys.exit(f"[FATAL] ref artifact for 23e1b316 s{seed}: {len(hits)} valid hits in $REF_EVAL_DIR (pattern {pat})")
    refs.append(os.path.basename(hits[0]))
    print(f"  ref 23e1b316 s{seed}: {os.path.basename(hits[0])}")
json.dump({"ref_eval_dir": "$REF_EVAL_DIR", "ref_artifacts": refs},
          open("/tmp/ledger_refs.json", "w"), indent=1)
print("[GATE] ref artifacts PASS (2/2)")
PY

echo "== runtime cfg (campaign $CAMPAIGN, mode $LEDGER_MODE) =="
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

python3 -m rsi.cli data prepare --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen')"
python3 -m rsi.cli data validate --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

echo "== expected tasks + arm map =="
LG_DIR=$RSI_ROOT/runs/$CAMPAIGN/ledger
BANKS_ROOT=$RSI_ROOT/banks/webshop_round_20261203
mkdir -p "$LG_DIR"
python3 - <<PY
import json
m = json.load(open("$SPLIT_MANIFEST"))
asg = {a["role"]: a["task_ids"] for a in m["manifests"]["webshop"]["assignments"]}
panel_ids = asg["$EVAL_SPLIT"]
json.dump({"task_ids": panel_ids}, open("$LG_DIR/expected_tasks.json", "w"), indent=1)
json.dump({"R_ledger": "$BANKS_ROOT/round_b0_ledger",
           "R": "$BANKS_ROOT/round_b0_w1_only"},
          open("$LG_DIR/arm_banks.json", "w"), indent=1)
json.dump({"R_ledger": "$RSI_ROOT/runs/$CAMPAIGN/eval",
           "R": "$REF_EVAL_DIR"},
          open("$LG_DIR/arm_eval_dirs.json", "w"), indent=1)
print(f"  expected tasks: {len(panel_ids)}; R_ledger eval dir fresh, R ref=$REF_EVAL_DIR")
PY

export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
export RSI_PANEL_WORKERS=7

N_EXPECTED=$(python3 -c "import json; print(len(json.load(open('$LG_DIR/expected_tasks.json'))['task_ids']))")

for SEED in $SEEDS; do
  step "-- arm R_ledger (ledger bank 7e6d4c38), seed $SEED --"
  python3 -m rsi.cli eval --config $RUNTIME_CFG --harness bank --bank "$BANKS_ROOT/round_b0_ledger" \
    --split $EVAL_SPLIT --seed $SEED 2>&1 | tee /tmp/ledger_s$SEED.log | tail -3
done

echo "== eval hard gate: full coverage, zero skipped =="
python3 - <<PY
import json, glob, os, sys
base = "$RSI_ROOT/runs/$CAMPAIGN/eval/"
fps = sorted(glob.glob(base + "eval_${EVAL_SPLIT}_bank_*.json"))
rows = []
problems = []
for fp in fps:
    d = json.load(open(fp))
    if d.get("ok") is not True:
        problems.append(f"{os.path.basename(fp)}: ok != true")
        continue
    r = d.get("result", {})
    n = len(r.get("per_task", {}))
    sk = r.get("skipped_domains", {})
    rows.append({"file": os.path.basename(fp), "bank": (d.get("bank_digest") or "")[:8],
                 "seed": d.get("seed"), "n": n, "skipped": sk})
    if n != $N_EXPECTED:
        problems.append(f"{os.path.basename(fp)}: n_tasks {n} != expected $N_EXPECTED")
    if sk:
        problems.append(f"{os.path.basename(fp)}: skipped_domains {sk}")
    if (d.get("bank_digest") or "")[:8] != "7e6d4c38":
        problems.append(f"{os.path.basename(fp)}: bank digest not ledger bank")
n_need = len("$SEEDS".split())
if len(rows) != n_need:
    problems.append(f"eval artifacts {len(rows)} != expected {n_need}")
if problems:
    for p in problems:
        print("[GATE]", p)
    sys.exit("[FATAL] R_ledger eval gate FAILED — broken run, not a success")
for r_ in rows:
    print(f"[GATE] {r_['file']}: n={r_['n']}")
print("[GATE] R_ledger eval PASS: %d artifacts, full coverage" % len(rows))
PY

echo "== ledger pair report (R_ledger vs frozen R) =="
python3 scripts/webshop_ledger_pair.py \
  --arm-dirs "$LG_DIR/arm_eval_dirs.json" \
  --banks "$LG_DIR/arm_banks.json" \
  --expected-tasks "$LG_DIR/expected_tasks.json" \
  --seeds "[${SEEDS// /,}]" \
  --split "$EVAL_SPLIT" \
  --out-dir "$LG_DIR"
python3 - <<PY
import json, sys
rep = json.load(open("$LG_DIR/ledger_pair_report.json"))
assert rep.get("schema") == "webshop_ledger_pair_report_v1", rep.get("schema")
if rep.get("problems"):
    sys.exit(f"[FATAL] pair report carries problems: {rep['problems']}")
eff = rep["comparisons"]["ledger_viewlayer_effect"]
print("R_ledger - R:", eff["point_estimate_pp"], "pp  CI",
      [eff["ci_low_pp"], eff["ci_high_pp"]], " per-seed", eff["per_seed_estimate_pp"],
      " recovered", eff["recovered_episodes"], "degraded", eff["degraded_episodes"])
for arm, s in rep["arm_summary"].items():
    print(f"  {arm}: success {s['success_rate']}, purchase {s['purchase_rate']}, "
          f"unpurch-finish {s['unpurchased_finish_end_rate']}, decisions {s['mean_n_decisions']}, "
          f"tok/task {s['actor_output_tokens_per_task']}")
gate = (eff["point_estimate_pp"] is not None and eff["point_estimate_pp"] >= 2.0
        and all(v is not None and v > 0 for v in eff["per_seed_estimate_pp"].values()))
print("[VERDICT]", "GREEN — ledger deployment candidate (internalization projection opens)" if gate
      else "RED/not-passed — shape per 军规⑲: no deployment retention")
print("identity: policy", rep["identity"]["policy_digest"][:16],
      "banks", rep["identity"]["bank_digests16"])
PY

step "ledger probe END (mode=$LEDGER_MODE)"
