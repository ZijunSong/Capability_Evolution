#!/usr/bin/env bash
# ROUND A evolution entry — 27B x WebShop (2026-12-03, user directive: launch
# the (9B,27B)x(ALFWorld,WebShop) matrix in parallel; this is the 27B WebShop
# arm).  Dep/data blocks are the E1-webshop r12-PROVEN chain (fresh nodes
# start WITHOUT the webshop engine deps — appworld r1 died on exactly this
# gap): frozen_goals check -> pip chain with INSIDE-chain torch/transformers
# re-pin (4uavu resolver-drift lesson) -> cleantext tgz -> post-chain torch
# guard -> spacy model tgz -> web_agent_site unpack (PEP 660 e21lh lesson) ->
# search_engine+data symlinks (hfenw r6 + n2bxo r7 lessons) -> JVM for
# pyserini.  Round-A machinery (from the green 27B ALFWorld entry): E1-way
# asserts, formal|smoke modes, idempotency evaluated>=1, post-run gate.
#
# E1-way protocol for WebShop (per-combo E1 facts): panels =
# data/splits/e1_webshop_9b.json (12 work_train + 12 harness_select official
# human goals — the mother config's webshop_v3_frozen.json reference is DEAD:
# the file does not exist; E1 entries overrode it exactly like this, r12 27B
# included), seed 17 (E1 webshop actual, s17 runs), analysis ON, 8 gens x 2
# cands, caps 16/24, parent banks/empty, evidence_contract=e1_salvage.
# Budget: parent 12 + analysis 12 + <=16x12 — hours-class, not overnight.
#
# Modes (env ROUND_EVOLVE_MODE): formal | smoke
#   smoke — SAME 12+12 panel (already tiny, ~36 episodes), 1 candidate,
#           full episode shape (no runtime shrink — E1 way).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
MODE="${ROUND_EVOLVE_MODE:-formal}"
case "$MODE" in
  formal)
    SRC_CFG=$RSI_ROOT/configs/evolve_round_a_webshop27b_formal_20261203.yaml
    EXPECT_CID="round_a_evolve_webshop27b_20261203_e1way_r1"
    MAX_EVALS=16;;   # E1 way: max_candidate_evaluations
  smoke)
    SRC_CFG=$RSI_ROOT/configs/evolve_round_a_webshop27b_smoke_20261203.yaml
    EXPECT_CID="round_a_evolve_smoke_webshop27b_20261203_e1way_r1"
    MAX_EVALS=1;;
  *) echo "FATAL: ROUND_EVOLVE_MODE must be formal|smoke, got '$MODE'"; exit 1;;
esac
RUNTIME_CFG=$RSI_ROOT/configs/runtime_round_a_evolve_webshop27b_${MODE}_20261203.yaml
RUN_DIR=$RSI_ROOT/runs/$EXPECT_CID
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round A evolve webshop27b mode=$MODE)"' EXIT

[ -f "$SRC_CFG" ] || { echo "FATAL: config missing: $SRC_CFG"; exit 1; }

echo "== dep preflight (E1-webshop r12-proven block) =="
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

echo "== runtime config (configs/ dir copy — relative paths resolve against RSI_ROOT) =="
python - "$SRC_CFG" "$RUNTIME_CFG" "$MODEL_LOCAL" "$EXPECT_CID" "$MAX_EVALS" <<'PY'
import sys, yaml
src, out, model_local, expect_cid, max_evals = sys.argv[1:6]
cfg = yaml.safe_load(open(src))
assert cfg["campaign_id"] == expect_cid, cfg["campaign_id"]
cfg["policy"]["model_path"] = model_local
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
evo = cfg["evolution"]
suite = cfg["suite"]
assert suite["manifest_is_authoritative"] is True
# E1 way (2026-12-03 user decision, per-combo facts): WebShop runs the E1
# 12+12 panel for BOTH modes (already tiny); analysis pass ON (work_train).
assert suite["selection_role"] == "harness_select", suite["selection_role"]
assert suite["evolution_role"] == "work_train", suite["evolution_role"]
# E1 webshop panel override: the mother's webshop_v3_frozen.json ref is dead
# (file does not exist) — every E1 webshop entry overrode it with this exact
# file (12 work_train + 12 harness_select official human goals), r12 included.
assert suite["split_manifest"] == "data/splits/e1_webshop_9b.json", suite["split_manifest"]
assert evo["policy_adapter"] == "runs/harnessopd_adv_webshop_27b_s17_t3am_1ep/train/export"
assert evo["parent_bank"] == "banks/empty"
# attempt-1 事故②: an M_F-voiced proposer degenerates (bare flat-file envelope)
# — the round A configs MUST propose in base voice (E1's proposer was base).
assert evo.get("proposer_policy") == "base", evo.get("proposer_policy")
# r5 timeline evidence (2026-12-03): E1 ran 11-05, the PR-04 evidence contract
# landed 11-07 — E1's bare envelopes were coercion-salvaged ungated.  The
# E1-way configs MUST run e1_salvage (funnel salvage + provenance stamp).
assert evo.get("evidence_contract") == "e1_salvage", evo.get("evidence_contract")
assert int(evo["max_generations"]) in (1, 8)  # 8 = E1 way (formal); 1 = smoke
assert int(evo["max_candidate_evaluations"]) == int(max_evals), evo["max_candidate_evaluations"]
assert cfg["seed"] == 17, cfg["seed"]  # E1 webshop actual (s17 runs)
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"], "| selection:", suite["selection_role"],
      "| evals:", evo["max_candidate_evaluations"], "| adapter:", evo["policy_adapter"])
PY

echo "== data prepare / validate =="
python -m rsi.cli data prepare --config $RUNTIME_CFG | python -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', d['domains']['webshop'])"
python -m rsi.cli data validate --config $RUNTIME_CFG | python -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

# ---- idempotency: a COMPLETED search of this campaign skips symmetrically ----
RESULT_JSON=$RUN_DIR/evolve/evolve_result.json
if [ -f "$RESULT_JSON" ]; then
  if python - "$RESULT_JSON" "$MAX_EVALS" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert "stopped_reason" in p, p
# evaluated >= 1: a "complete" search with ZERO evaluated candidates means the
# proposer never produced a valid patch (attempt-1 smoke 事故) — that is a
# broken proposer, not a finished search; idempotency must NOT swallow it.
assert int(p.get("evaluated_candidates") or 0) >= 1, p.get("evaluated_candidates")
assert int(p.get("evaluated_candidates") or 0) <= int(sys.argv[2]), p.get("evaluated_candidates")
PY
  then
    step "SKIP: completed evolve result already present ($RESULT_JSON)"
    python -c "
import json
p = json.load(open('$RESULT_JSON'))
print('stopped_reason:', p.get('stopped_reason'), '| evaluated:', p.get('evaluated_candidates'), '| champion:', (p.get('champion') or {}).get('candidate_id'))
"
    exit 0
  fi
  step "stale/partial result found — re-running evolution"
fi

echo "== round A evolution webshop27b ($MODE) =="
export RSI_WEBSHOP_FULL_ALLOW=1   # flavor=all execution gate (r12-proven; 224GB node)
# web_agent_site import chain instantiates OpenAI SDK at import time — no key
# kills env build with OpenAIError (ohukw smoke 8/8 all-died proof, TRIM same
# old pit). Eval is fully offline; placeholder key only lets import pass.
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
export RSI_PANEL_WORKERS=7
export RSI_PROPOSER_DEVICE=cuda:7
set +e
python -m rsi.cli evolve --config $RUNTIME_CFG 2>&1 | tee /tmp/round_a_evolve_webshop27b_${MODE}_stream.log | python -u -c "
import sys
for line in sys.stdin:
    if any(k in line for k in ('generation', 'champion', 'stopped', 'candidate', 'error', 'Error',
                               'panel_worker', 'webshop', 'prewarm', 'packet', 'propose', 'watchdog', 'STALL', 'serial-panel')):
        sys.stdout.write(line)
        sys.stdout.flush()
"
EVOLVE_RC=$?
set -e
echo "== evolve pipeline rc=$EVOLVE_RC =="

echo "== post-run checks =="
# A COMPLETE search with champion=null is a legitimate no-champion outcome
# (panel gate found no supported improvement) and must NOT fail the entry —
# only an INCOMPLETE result (crash, missing JSON) does.  Completeness decides.
python - "$RUN_DIR" "$MODE" "$MAX_EVALS" "$EVOLVE_RC" <<'PY'
import json, os, sys
run_dir, mode, max_evals, evolve_rc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
path = os.path.join(run_dir, "evolve", "evolve_result.json")
if not os.path.isfile(path):
    print(f"FATAL: evolve produced no result JSON (rc={evolve_rc}) — stream log: /tmp/round_a_evolve_webshop27b_{mode}_stream.log")
    sys.exit(1)
p = json.load(open(path))
print("stopped_reason:", p.get("stopped_reason"))
print("evaluated_candidates:", p.get("evaluated_candidates"), "(cap", max_evals, ")")
problems = []
if "stopped_reason" not in p:
    problems.append("missing stopped_reason")
if int(p.get("evaluated_candidates") or 0) > max_evals:
    problems.append(f"evaluated {p.get('evaluated_candidates')} exceeds cap {max_evals}")
gens = p.get("generations") or []
if len(gens) < 1:
    problems.append("no generations recorded")
if int(p.get("evaluated_candidates") or 0) < 1:
    problems.append(
        "zero candidates evaluated — proposer produced no valid patch "
        "(not a legitimate no-champion outcome)"
    )
for g in gens:
    sel = g.get("selection") or {}
    print("gen", g.get("generation"), "| champion:", g.get("champion_id"),
          "| selection:", sel.get("champion_id"), sel.get("reason"),
          "| candidates:", g.get("candidate_ids"))
champ = p.get("champion")
print("champion:", json.dumps(champ, ensure_ascii=False) if champ else None)
if champ is None:
    print("NO_CHAMPION: search completed without a valid candidate — round A evolution layer yields no T_A; decision for next step escalates to the experiment doc.")
ref = os.path.join(run_dir, "evolve", "champion.json")
print("champion_ref:", ref if os.path.isfile(ref) else "(none)")
print("archive_root:", p.get("archive_root"))
if problems:
    print("FATAL: incomplete evolve result:", "; ".join(problems))
    sys.exit(1)
print("POST-RUN CHECKS OK (complete search, champion=%s)" % ("yes" if champ else "null"))
PY
ls -la "$RUN_DIR/evolve/" || true
step "round A evolution entry COMPLETE (webshop27b mode=$MODE)"
exit 0
