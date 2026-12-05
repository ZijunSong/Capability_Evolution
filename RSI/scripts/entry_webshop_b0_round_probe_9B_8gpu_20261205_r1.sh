#!/usr/bin/env bash
# RSI WebShop B0 round probe (plan v2 §4.1): P2 three-arm paired episodes +
# P1 vetoed-finish forks, 9B base model, frozen decision_dev panel.
#
# Arms (single-variable off champion a691cf12):
#   R     = round_b0_w1_only        (W2 hints neutral, W1 vetoes verbatim)
#   R_old = round_b1_full           (champion verbatim)
#   R_new = round_b0_w2rev          (2 abandonment clauses removed)
# P1: collector run (w1_only bank) -> fork A (replay prefix + verbatim Finish
#     -> official scorer) / fork B (full replay recompute) via
#     scripts/webshop_b0_forks.py.
#
# Modes: B0_MODE=smoke (12 decision_dev_smoke tasks x seeds 42/123 x 3 arms +
#        fork dry-run) | B0_MODE=formal (96 decision_dev tasks x 42/123 x 3
#        arms + pre-registered 24-fork sample, >=8 tasks).
# Gates: bank digests, split digest, data prepare frozen, per-arm full task
#        coverage, zero skipped domains, fork/P2 reports exist (r3/r7/hipmg
#        hard-gate lineage: a skipped or partial run can never exit 0).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
RUNTIME_CFG=/tmp/rsi_b0_cfg.yaml
B0_MODE="${B0_MODE:-smoke}"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (b0 round probe, mode=$B0_MODE)"' EXIT

case "$B0_MODE" in
  smoke)
    CAMPAIGN=webshop_b0_smoke_20261205
    SPLIT_MANIFEST=$RSI_ROOT/data/splits/round_20261203_webshop_smoke.json
    SPLIT_DIGEST_PREFIX=fde1553d
    EVAL_SPLIT=decision_dev_smoke
    SEEDS="42 123"
    FORK_PANEL_N=12
    FORK_NSHARDS=6
    FORK_MIN_TASKS=1
    ;;
  formal)
    CAMPAIGN=webshop_b0_round_probe_20261205
    SPLIT_MANIFEST=$RSI_ROOT/data/splits/round_20261203_webshop_split.json
    SPLIT_DIGEST_PREFIX=93489aa6
    EVAL_SPLIT=decision_dev
    SEEDS="42 123"
    FORK_PANEL_N=24
    FORK_NSHARDS=8
    FORK_MIN_TASKS=8
    ;;
  *) echo "[FATAL] B0_MODE must be smoke|formal, got '$B0_MODE'"; exit 2;;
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

echo "== bank digest gate (single-variable products) =="
python3 - <<'PY'
import sys
sys.path.insert(0, "/mnt/songzijun/Capability_Evolution/RSI/src")
from rsi.harness.loader import load_bank_ref
B = "/mnt/songzijun/Capability_Evolution/RSI/banks/webshop_round_20261203"
expected = {
    "round_b1_full": "a691cf12",
    "round_b0_w1_only": "23e1b316",
    "round_b0_w2rev": "c87cc2ed",
    "round_b0_residual_w2rev": "25a5bc5b",
}
for name, d8 in expected.items():
    got = load_bank_ref(f"{B}/{name}").bank_digest[:8]
    assert got == d8, f"bank {name}: digest {got} != expected {d8}"
    print(f"  {name}: {got} OK")
PY

echo "== runtime cfg (campaign $CAMPAIGN, mode $B0_MODE) =="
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

echo "== expected tasks + fork panel =="
B0_DIR=$RSI_ROOT/runs/$CAMPAIGN/b0
BANKS_ROOT=$RSI_ROOT/banks/webshop_round_20261203
mkdir -p "$B0_DIR"
python3 - <<PY
import json
m = json.load(open("$SPLIT_MANIFEST"))
asg = {a["role"]: a["task_ids"] for a in m["manifests"]["webshop"]["assignments"]}
panel_ids = asg["$EVAL_SPLIT"]
json.dump({"task_ids": panel_ids}, open("$B0_DIR/expected_tasks.json", "w"), indent=1)
fork_ids = panel_ids[:$FORK_PANEL_N]
json.dump({"task_ids": fork_ids}, open("$B0_DIR/fork_panel.json", "w"), indent=1)
json.dump({"R": "$BANKS_ROOT/round_b0_w1_only",
           "R_old": "$BANKS_ROOT/round_b1_full",
           "R_new": "$BANKS_ROOT/round_b0_w2rev"},
          open("$B0_DIR/arm_banks.json", "w"), indent=1)
print(f"  expected tasks: {len(panel_ids)}; fork panel: {len(fork_ids)}")
PY

export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
export RSI_PANEL_WORKERS=7

N_EXPECTED=$(python3 -c "import json; print(len(json.load(open('$B0_DIR/expected_tasks.json'))['task_ids']))")

for SEED in $SEEDS; do
  step "-- arm R (w1_only 23e1b316), seed $SEED --"
  python3 -m rsi.cli eval --config $RUNTIME_CFG --harness bank --bank "$BANKS_ROOT/round_b0_w1_only" \
    --split $EVAL_SPLIT --seed $SEED 2>&1 | tee /tmp/b0_R_s$SEED.log | tail -3
  step "-- arm R_old (full a691cf12), seed $SEED --"
  python3 -m rsi.cli eval --config $RUNTIME_CFG --harness bank --bank "$BANKS_ROOT/round_b1_full" \
    --split $EVAL_SPLIT --seed $SEED 2>&1 | tee /tmp/b0_Rold_s$SEED.log | tail -3
  step "-- arm R_new (w2rev c87cc2ed), seed $SEED --"
  python3 -m rsi.cli eval --config $RUNTIME_CFG --harness bank --bank "$BANKS_ROOT/round_b0_w2rev" \
    --split $EVAL_SPLIT --seed $SEED 2>&1 | tee /tmp/b0_Rnew_s$SEED.log | tail -3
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
n_need = len("$SEEDS".split()) * 3
if len(rows) != n_need:
    problems.append(f"eval artifacts {len(rows)} != expected {n_need}")
if problems:
    for p in problems:
        print("[GATE]", p)
    sys.exit("[FATAL] B0 eval gate FAILED — broken run, not a success")
for r_ in rows:
    print(f"[GATE] {r_['file']}: n={r_['n']}")
print("[GATE] B0 eval PASS: %d artifacts, full coverage" % len(rows))
PY

echo "== P1 collector: w1_only episodes for vetoed-finish forks =="
NSHARDS=$FORK_NSHARDS
COLLECT_PIDS=""
for SHARD in $(seq 0 $((NSHARDS-1))); do
  DEV=$((SHARD % 8))
  python3 scripts/collect_round_probe_prefixes.py --config $RUNTIME_CFG \
    --bank "$BANKS_ROOT/round_b0_w1_only" --tasks-json "$B0_DIR/fork_panel.json" \
    --shard $SHARD --n-shards $NSHARDS --device cuda:$DEV --seed 42 \
    --max-episodes $FORK_PANEL_N \
    --out "$B0_DIR/fork_records_shard$SHARD.jsonl" \
    --summary-out "$B0_DIR/fork_summary_shard$SHARD.jsonl" \
    > /tmp/b0_collect_shard$SHARD.log 2>&1 &
  COLLECT_PIDS="$COLLECT_PIDS $!"
done
COLLECT_RC=0
for PID in $COLLECT_PIDS; do
  wait $PID || COLLECT_RC=1
done
if [ "$COLLECT_RC" -ne 0 ]; then
  echo "[FATAL] collector shard failed — see /tmp/b0_collect_shard*.log"; exit 1
fi
cat $(ls "$B0_DIR"/fork_records_shard*.jsonl | sort -V) > "$B0_DIR/fork_records.jsonl"
cat $(ls "$B0_DIR"/fork_summary_shard*.jsonl | sort -V) > "$B0_DIR/fork_summary.jsonl"
wc -l "$B0_DIR/fork_records.jsonl" "$B0_DIR/fork_summary.jsonl"

echo "== P1 forks: replay + official scorer =="
python3 scripts/webshop_b0_forks.py --config $RUNTIME_CFG \
  --records "$B0_DIR/fork_records.jsonl" --summary "$B0_DIR/fork_summary.jsonl" \
  --tokenizer "$MODEL_LOCAL" --max-forks 24 --min-tasks $FORK_MIN_TASKS \
  --out "$B0_DIR/fork_report.json"
python3 - <<PY
import json, sys
rep = json.load(open("$B0_DIR/fork_report.json"))
if rep["selection"]["selected"] == 0:
    sys.exit("[FATAL] zero verified vetoed-finish forks — collector/records broken")
print("fork_A:", rep["aggregate"]["fork_A"]["n_scored"], "scored,",
      rep["aggregate"]["fork_A"]["n_purchased"], "purchased,",
      rep["aggregate"]["fork_A"]["n_raw_reward_positive"], "positive-reward")
print("fork_B agreement:", rep["aggregate"]["fork_B"]["summary_agreement"], "/",
      rep["aggregate"]["fork_B"]["summary_checked"])
print("fork verdict:", rep["aggregate"]["fork_A"]["verdict_note"])
PY

echo "== P2 paired probe report =="
python3 scripts/webshop_b0_round_probe.py --eval-dir "$RSI_ROOT/runs/$CAMPAIGN/eval" \
  --split "$EVAL_SPLIT" \
  --banks "$B0_DIR/arm_banks.json" \
  --expected-tasks "$B0_DIR/expected_tasks.json" \
  --seeds "[${SEEDS// /,}]" \
  --out-dir "$B0_DIR"
python3 - <<PY
import json
rep = json.load(open("$B0_DIR/paired_probe_report.json"))
assert rep.get("ok", True) and rep.get("verdict"), rep
c = rep["comparisons"]["R_new-R"]
print("R_new-R:", c["point_estimate_pp"], "pp  CI", [c["ci_low_pp"], c["ci_high_pp"]],
      " per-seed", c["per_seed_estimate_pp"])
print("R_new-R_old:", rep["comparisons"]["R_new-R_old"]["point_estimate_pp"], "pp")
print("R_old-R:", rep["comparisons"]["R_old-R"]["point_estimate_pp"], "pp")
print("VERDICT:", rep["verdict"])
PY

step "B0 round probe END (mode=$B0_MODE)"
