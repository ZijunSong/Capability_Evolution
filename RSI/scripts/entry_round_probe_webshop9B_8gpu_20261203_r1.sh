#!/usr/bin/env bash
# ROUND B PROBE entry — 9B x WebShop (2026-12-03, "WebShop round B — probe +
# partial internalization, Qwen3.5-9B").  Single-node 8-GPU inference job:
# freeze the round panels -> collect decision-prefixes on the probe_dev panel
# -> run the plain/guided pre-decision probe (plan §4.1 quadruple
# good_plain/good_guided/bad_to_good/good_to_bad).
#
# Derivation: dependency chain + need-loop ordering + GPU gate + model
# precopy + OPENAI key placeholder are copied VERBATIM from the freshest
# proven 9B WebShop entry scripts/entry_round_evolve_webshop9B_8gpu_20261203_r1.sh
# (E1-webshop r12-proven block; MILITARY RULE kept: torch install need-loop
# BEFORE any torch import / GPU gate — do not reorder).  This is an
# inference-only job: NO torchrun, stages run as plain python3 on GPU 0
# (CUDA_VISIBLE_DEVICES untouched so all 8 GPUs stay visible; the collector
# uses one device internally).
#
# Contract notes (read out of scripts/run_round_pipeline.py cmd_probe, do not
# "fix" by inventing flags):
#   * cmd_probe has NO --component-file flag — it hardcodes
#     <bank>/components/finish_owner_gate.py and imports capability_applies
#     from it (the compiled round banks built by scripts/build_round_banks.py
#     place exactly that file there).
#   * sample/judge fns are injected via --sample-fn-module
#     webshop_probe_sample_fn:sample_fn / --judge-fn-module
#     webshop_probe_sample_fn --judge-fn judge_fn; the module is imported in
#     the `python3 scripts/run_round_pipeline.py` process, so scripts/ is on
#     sys.path — the module may live in scripts/ or src/.
#
# Modes (env):
#   ROUND_PROBE_MAX_EPISODES  collector --max-episodes (default 32)
#   ROUND_PROBE_SMOKE=1       smoke: 2 episodes, 2/2/1 trigger/control/tasks —
#                             end-to-end in minutes (烟测铁律: smoke green
#                             before the formal submit)
#
# Idempotency: PANEL skips when the frozen panel file exists non-empty;
# COLLECT skips when prefix_candidates.jsonl exists with >0 lines; PROBE
# always (re)writes probe_report.json.  FATAL on any stage non-zero rc.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B

# ------------------------------------------------------- probe env (stage 4)
export WEBSHOP_PROBE_CONFIG="$RSI_ROOT/configs/round_20261202/webshop_9b_roundB1.yaml"
export WEBSHOP_PROBE_OVERLAY_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_overlay"
export WEBSHOP_PROBE_RESIDUAL_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_residual"
export WEBSHOP_PROBE_PANEL="$RSI_ROOT/data/splits/frozen_panels/round_webshop_20261203_panels.json"
export WEBSHOP_PROBE_OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop9b/probe"
# smoke artifacts MUST be isolated from formal ones: COLLECT's idempotency
# skip keys on prefix_candidates.jsonl existing — a shared root would make
# the FORMAL run skip collection and probe with the 2-episode smoke pool.
if [ "${ROUND_PROBE_SMOKE:-0}" = "1" ]; then
  export WEBSHOP_PROBE_OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop9b/probe_smoke"
fi

MAX_EPISODES="${ROUND_PROBE_MAX_EPISODES:-32}"
N_TRIGGER=32; N_CONTROL=16; MIN_TASKS=8
if [ "${ROUND_PROBE_SMOKE:-0}" = "1" ]; then
  MAX_EPISODES=2; N_TRIGGER=2; N_CONTROL=2; MIN_TASKS=1
fi

export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round B probe webshop9b smoke=${ROUND_PROBE_SMOKE:-0})"' EXIT

# input preflight (fail fast, BEFORE any GPU work, with actionable messages)
[ -f "$WEBSHOP_PROBE_CONFIG" ] || { echo "FATAL: probe config missing: $WEBSHOP_PROBE_CONFIG (author configs/round_20261202/webshop_9b_roundB1.yaml first)"; exit 1; }
for _b in "$WEBSHOP_PROBE_OVERLAY_BANK" "$WEBSHOP_PROBE_RESIDUAL_BANK"; do
  [ -f "$_b/manifest.json" ] || { echo "FATAL: compiled round bank missing manifest.json: $_b (run scripts/build_round_banks.py first)"; exit 1; }
done
# cmd_probe hardcodes the gate component inside the OVERLAY bank
[ -f "$WEBSHOP_PROBE_OVERLAY_BANK/components/finish_owner_gate.py" ] || { echo "FATAL: overlay bank has no components/finish_owner_gate.py: $WEBSHOP_PROBE_OVERLAY_BANK (cmd_probe contract)"; exit 1; }
[ -f "$RSI_ROOT/scripts/run_round_pipeline.py" ] || { echo "FATAL: scripts/run_round_pipeline.py missing"; exit 1; }
[ -f "$RSI_ROOT/scripts/freeze_round_panels.py" ] || { echo "FATAL: scripts/freeze_round_panels.py missing"; exit 1; }
[ -f "$RSI_ROOT/scripts/collect_round_probe_prefixes.py" ] || { echo "FATAL: scripts/collect_round_probe_prefixes.py missing (contract: --config --bank --panel --panel-name --seed --max-episodes --out)"; exit 1; }
# the probe imports webshop_probe_sample_fn inside the run_round_pipeline.py
# process (sys.path[0]=scripts/ + PYTHONPATH src) — preflight the EXACT
# import context and the two entrypoints cmd_probe will getattr.
python3 - <<'PY' || { echo "FATAL: webshop_probe_sample_fn module not importable with sample_fn/judge_fn in the run_round_pipeline.py import context (scripts/ + src/)"; exit 1; }
import sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import webshop_probe_sample_fn  # noqa
assert hasattr(webshop_probe_sample_fn, "sample_fn"), "missing sample_fn"
assert hasattr(webshop_probe_sample_fn, "judge_fn"), "missing judge_fn"
print("webshop_probe_sample_fn import context OK (sample_fn + judge_fn present)")
PY

echo "== dep preflight (E1-webshop r12-proven block, copied verbatim from entry_round_evolve_webshop9B_8gpu_20261203_r1.sh) =="
python - <<'PY'
import importlib, importlib.util, os, site, subprocess, sys
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
MIN_GPUS = 8

def pip(*args, limit=900):
    print("pip", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR, *args], timeout=limit)
    return r.returncode

# torch/transformers install guard FIRST (fresh nodes ship without torch —
# xbfin r1 事故: an early `import torch` GPU gate crashed 3 attempts in ~40s
# each with ModuleNotFoundError before anything could install it; the E1/E0
# need-loop order is load-bearing).  GPU gate comes only AFTER the guard.
need = []
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy"), ("torch", "torch==2.10.0"),
                 ("transformers", "transformers==5.17.0")):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    pip(*need)
import torch as _t0
n0 = _t0.cuda.device_count() if _t0.cuda.is_available() else 0
print("torch", _t0.__version__, "devices", n0, flush=True)
if not (_t0.cuda.is_available() and n0 >= MIN_GPUS):
    sys.exit("[FATAL] CUDA unusable")

fm = "/mnt/songzijun/datasets/webshop/frozen_goals.json"
if not os.path.isfile(fm):
    sys.exit(f"[FATAL] webshop frozen goals missing: {fm}")
# Domain deps: WebShop engine chain (eval r12-proven block; fresh nodes start
# WITHOUT them — appworld r1 died on exactly this gap).  Panel workers hit
# these imports per-task, so a missing dep would skip the whole domain.
# torch/transformers re-pinned INSIDE the chain: 4uavu (slave83) proved pip's
# resolver can pull torch 2.15+cu132 as a transitive dep (pyserini/spacy tree)
# when --ignore-installed hides the installed 2.10 metadata — cu13x build on a
# 12.8 driver = cuda unavailable = instant policy failure.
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
# post-chain torch guard (4uavu lesson): fail loud before 8 GPUs burn
import torch as _t
print("torch after chain:", _t.__version__, "cuda_ok", _t.cuda.is_available(), flush=True)
if not (_t.__version__.startswith("2.10.") and _t.cuda.is_available()):
    sys.exit(f"[FATAL] torch drifted during dep chain: {_t.__version__} (need 2.10.x + cuda)")
print("webshop deps ok")
# spacy model: cluster egress can't reach the model CDN — unpack staged tgz.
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
# web_agent_site: editable installs die with the prepare container (vytfr) and
# same-process import after pip -e fails (PEP 660 .pth — e21lh). Unpack the
# pure-Python tree straight into site-packages (r12-proven equivalent).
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
# Official init_search_engine resolves indexes relative to BASE_DIR (= the
# installed package dir): <SP>/web_agent_site/../search_engine/indexes. After
# unpacking into site-packages that is <SP>/search_engine — hfenw r6 proved
# every task dies there with a bare FileNotFoundError (bare = Java-side
# LuceneSearcher on a missing dir). Symlink the real 3.4G index tree in.
# Every official data path is BASE_DIR-relative too: utils.py uses
# <BASE_DIR>/../data/* (items_shuffle 5.5G, items_ins_v2 186M, items_human_ins)
# and engine.py uses ../search_engine/indexes. n2bxo r7 proved symlink fix for
# search_engine alone is not enough — bare FileNotFoundError persisted (that
# one was <SP>/data/*). Symlink both package-external trees.
for _name in ("search_engine", "data"):
    _dst = os.path.join(SP_DIR, _name)
    if not os.path.exists(_dst):
        os.symlink(os.path.join("/mnt/songzijun/datasets/webshop", _name), _dst)
        print(f"{_name} symlinked into site-packages")
# JVM for pyserini Lucene search.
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

export RSI_WEBSHOP_FULL_ALLOW=1   # flavor=all execution gate (r12-proven; 224GB node)
# web_agent_site import chain instantiates OpenAI SDK at import time — no key
# kills env build with OpenAIError (ohukw smoke 8/8 all-died proof).  The
# probe/prefix collection is fully offline; placeholder key only lets the
# import pass.  (Same placeholder as the round A evolve entry.)
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"

mkdir -p "$WEBSHOP_PROBE_OUT_ROOT"
PROBE_LOG="$WEBSHOP_PROBE_OUT_ROOT/probe_entry.log"

main() {
  set -euo pipefail   # pipeline subshell inherits the outer set +e; re-arm here

  echo "== STAGE 0: data prepare / validate (freeze-panels loads the frozen split; split manifest is authoritative) =="
  python3 -m rsi.cli data prepare --config "$WEBSHOP_PROBE_CONFIG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', d['domains']['webshop'])"
  python3 -m rsi.cli data validate --config "$WEBSHOP_PROBE_CONFIG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

  echo "== STAGE PANEL: freeze round panels (idempotent) =="
  if [ -s "$WEBSHOP_PROBE_PANEL" ]; then
    echo "  SKIP: panel file already present: $WEBSHOP_PROBE_PANEL"
  else
    python3 scripts/freeze_round_panels.py --config "$WEBSHOP_PROBE_CONFIG" --domain webshop --out "$WEBSHOP_PROBE_PANEL"
  fi
  python3 -c "
import json, sys
p = json.load(open(sys.argv[1]))
assert 'probe_dev' in p.get('panels', {}), list(p.get('panels', {}))
print('  panels ok:', {k: v['size'] for k, v in p['panels'].items()})
" "$WEBSHOP_PROBE_PANEL"

  echo "== STAGE COLLECT: decision-prefix collection (probe_dev, seed 42, max-episodes=$MAX_EPISODES) =="
  CAND="$WEBSHOP_PROBE_OUT_ROOT/prefix_candidates.jsonl"
  _lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
  if [ "$(_lines "$CAND")" -gt 0 ]; then
    echo "  SKIP: prefix candidates already present ($(_lines "$CAND") lines)"
  else
    python3 scripts/collect_round_probe_prefixes.py \
      --config "$WEBSHOP_PROBE_CONFIG" \
      --bank "$WEBSHOP_PROBE_RESIDUAL_BANK" \
      --panel "$WEBSHOP_PROBE_PANEL" \
      --panel-name probe_dev \
      --seed 42 \
      --max-episodes "$MAX_EPISODES" \
      --out "$CAND"
  fi
  CAND_LINES="$(_lines "$CAND")"
  echo "  prefix candidates: $CAND_LINES lines"
  [ "$CAND_LINES" -gt 0 ] || { echo "FATAL: collector produced 0 prefix candidates: $CAND"; exit 1; }

  echo "== STAGE PROBE: plain/guided pre-decision probe (trigger=$N_TRIGGER control=$N_CONTROL min-tasks=$MIN_TASKS) =="
  # NOTE: no --component-file — cmd_probe has no such flag; it hardcodes
  # <bank>/components/finish_owner_gate.py inside --bank (checked above).
  python3 scripts/run_round_pipeline.py probe \
    --prefixes "$CAND" \
    --bank "$WEBSHOP_PROBE_OVERLAY_BANK" \
    --n-trigger "$N_TRIGGER" \
    --n-control "$N_CONTROL" \
    --min-tasks "$MIN_TASKS" \
    --sample-fn-module webshop_probe_sample_fn:sample_fn \
    --judge-fn-module webshop_probe_sample_fn \
    --judge-fn judge_fn \
    --out "$WEBSHOP_PROBE_OUT_ROOT/probe_report.json"

  echo "== summary: probe report counts =="
  python3 - "$WEBSHOP_PROBE_OUT_ROOT/probe_report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("schema:", r.get("schema"))
print("counts:", json.dumps(r.get("counts", {}), ensure_ascii=False))
print("n_trigger:", r.get("n_trigger"), "| n_control:", r.get("n_control"),
      "| tasks_covered:", len(r.get("tasks_covered", [])))
print("denominator_note:", r.get("denominator_note", ""))
print("selection_hint_ok (bad_to_good >= good_to_bad + 2):", r.get("selection_hint_ok"))
PY
  ls -la "$WEBSHOP_PROBE_OUT_ROOT"
  echo "PROBE COMPLETE: $WEBSHOP_PROBE_OUT_ROOT/probe_report.json"
}

# full-entry log tee (brief: tee full log to $WEBSHOP_PROBE_OUT_ROOT/probe_entry.log)
set +e
main 2>&1 | tee "$PROBE_LOG"
RC=${PIPESTATUS[0]}
set -e
step "probe pipeline rc=$RC (log: $PROBE_LOG)"
[ "$RC" = "0" ] || { echo "FATAL: probe entry failed rc=$RC"; exit 1; }
step "round B probe entry COMPLETE (webshop9b, smoke=${ROUND_PROBE_SMOKE:-0})"
exit 0
