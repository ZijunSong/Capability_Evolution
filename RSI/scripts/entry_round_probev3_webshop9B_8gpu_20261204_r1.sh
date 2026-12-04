#!/usr/bin/env bash
# ROUND B PROBE V3 entry — 9B x WebShop (2026-12-04, doc iteration 22
# pre-registration).  The v2 uniform trigger frame sampled 32 of 11362 trigger
# states at ~9% finish-prone prevalence (1023/11362) — expected catch ~3,
# actual 0 — so bad_to_good was STRUCTURALLY zero and the RED verdict was an
# instrument artifact (sampling power failure), not a capability verdict.
# v3 aims the trigger frame at the states where the plain side DEMONSTRABLY
# proposed finish (RECORDED sampled action decodes to Finish, intersected with
# capability_applies: 1023 census finishes -> 939 frame states, local CPU
# census 2026-12-04).  The four-tuple rule stays VERBATIM:
#     bad_to_good >= good_to_bad + 2
# Decision branches (pre-registered, doc iteration 22):
#   GREEN -> schedule B1 partial internalization training (user-approved line).
#   RED   -> W1 internalization honestly dead; record and stop, no goalposts.
#
# Reuses the v2 formal collection artifacts verbatim (NO new collection, NO
# new GPU rollout): prefix_candidates.jsonl (11710 candidates) +
# collect_analysis.json from t-20261204074731-xqprv.  sha256 of both reused
# inputs is recorded into the output dir as provenance before any GPU work.
#
# Derivation: dependency chain + model precopy + OPENAI placeholder VERBATIM
# from entry_round_probev2_webshop9B_8gpu_20261204_r1.sh.
#
# Modes (env):
#   ROUND_PROBEV3_SMOKE=1   smoke: probe 2/2/1 into probe_v3_smoke/ (frame
#                           filter still runs over the full pool) — smoke
#                           green before formal.
#   (formal default)        probe 32/16/8 over the 939-state frame.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
export WEBSHOP_PROBEV2_MODEL_LOCAL="$MODEL_LOCAL"

# --------------------------------------------------------- probe v3 env
export WEBSHOP_PROBE_CONFIG="$RSI_ROOT/configs/round_20261202/webshop_9b_roundB1.yaml"
export WEBSHOP_PROBE_OVERLAY_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_overlay"
export WEBSHOP_PROBE_RESIDUAL_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_residual"
export WEBSHOP_PROBE_HARDSET="$RSI_ROOT/data/splits/frozen_panels/webshop_probe_v2_hardset_hsel_20261204.json"
# v2 artifacts REUSED as the candidate pool (t-20261204074731-xqprv formal r2)
V2_ROOT="$RSI_ROOT/runs/round_20261203_webshop9b/probe_v2"
export WEBSHOP_PROBEV2_PREFIXES="$V2_ROOT/prefix_candidates.jsonl"
export WEBSHOP_PROBEV2_ANALYSIS="$V2_ROOT/collect_analysis.json"
export WEBSHOP_PROBEV3_OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop9b/probe_v3"

SEED=42
N_TRIGGER=32; N_CONTROL=16; MIN_TASKS=8
if [ "${ROUND_PROBEV3_SMOKE:-0}" = "1" ]; then
  export WEBSHOP_PROBEV3_OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop9b/probe_v3_smoke"
  N_TRIGGER=2; N_CONTROL=2; MIN_TASKS=1
fi

export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round B probev3 webshop9b smoke=${ROUND_PROBEV3_SMOKE:-0})"' EXIT

# input preflight (fail fast, BEFORE any GPU work)
[ -f "$WEBSHOP_PROBE_CONFIG" ] || { echo "FATAL: probe v3 config missing"; exit 1; }
for _b in "$WEBSHOP_PROBE_OVERLAY_BANK" "$WEBSHOP_PROBE_RESIDUAL_BANK"; do
  [ -f "$_b/manifest.json" ] || { echo "FATAL: compiled round bank missing manifest.json: $_b"; exit 1; }
done
[ -f "$WEBSHOP_PROBE_OVERLAY_BANK/components/finish_owner_gate.py" ] || { echo "FATAL: overlay bank has no components/finish_owner_gate.py (cmd_probe contract)"; exit 1; }
[ -f "$RSI_ROOT/scripts/run_round_pipeline.py" ] || { echo "FATAL: run_round_pipeline.py missing"; exit 1; }
[ -f "$WEBSHOP_PROBEV2_PREFIXES" ] || { echo "FATAL: v2 prefix_candidates.jsonl missing: $WEBSHOP_PROBEV2_PREFIXES"; exit 1; }
[ -f "$WEBSHOP_PROBEV2_ANALYSIS" ] || { echo "FATAL: v2 collect_analysis.json missing: $WEBSHOP_PROBEV2_ANALYSIS"; exit 1; }

# sample_fn module import context (same contract as v2 probe entry) + the v3
# frame filter must be importable with a real callable.
python3 - <<'PY' || { echo "FATAL: webshop_probe_sample_fn import/context check failed"; exit 1; }
import sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import webshop_probe_sample_fn  # noqa
assert hasattr(webshop_probe_sample_fn, "sample_fn")
assert hasattr(webshop_probe_sample_fn, "judge_fn")
f = webshop_probe_sample_fn.make_plain_finish_filter
assert callable(f)
print("webshop_probe_sample_fn import context OK (sample_fn/judge_fn/make_plain_finish_filter)")
PY

# reused-input provenance + v2 census count gate (fail closed before GPU work)
python3 - "$WEBSHOP_PROBEV2_PREFIXES" "$WEBSHOP_PROBEV2_ANALYSIS" "$WEBSHOP_PROBEV3_OUT_ROOT" <<'PY'
import hashlib, json, os, sys
prefixes, analysis, out_root = sys.argv[1], sys.argv[2], sys.argv[3]
h = hashlib.sha256()
with open(prefixes, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 22), b""):
        h.update(chunk)
sha = h.hexdigest()
a = json.load(open(analysis, encoding="utf-8"))
assert a.get("schema") == "probe_v2_collect_analysis_v2", a.get("schema")
assert a.get("candidates") == 11710, f"candidate pool drifted: {a.get('candidates')}"
assert a.get("finish_proposal_candidates") == 1023, f"finish census drifted: {a.get('finish_proposal_candidates')}"
assert a.get("artifact_truth_missing") == 0, a.get("artifact_truth_missing")
assert a.get("missing_tasks") == [], a.get("missing_tasks")
os.makedirs(out_root, exist_ok=True)
prov = {
    "schema": "probe_v3_reused_inputs",
    "prefix_candidates_sha256": sha,
    "prefix_candidates_bytes": os.path.getsize(prefixes),
    "collect_analysis": a,
    "source_run": "t-20261204074731-xqprv (probe v2 formal r2)",
}
with open(os.path.join(out_root, "reused_inputs_provenance.json"), "w", encoding="utf-8") as fh:
    json.dump(prov, fh, indent=2, ensure_ascii=False)
print(f"  reused v2 pool ok: sha256={sha[:16]} bytes={prov['prefix_candidates_bytes']} candidates={a['candidates']}")
PY

# hardset provenance gate (same chain as v2 — the hard set defines what the
# collection episode set was; kept for the audit trail even without re-collect)
python3 - "$WEBSHOP_PROBE_HARDSET" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p.get("schema") == "webshop_probe_v2_hardset_v2", p.get("schema")
assert str(p.get("scout_tasks_digest", "")).startswith("3ead8674"), p.get("scout_tasks_digest")
assert str(p.get("scout_bank_digest", "")).startswith("1beba6d6"), p.get("scout_bank_digest")
hard = p.get("hard_task_ids", [])
print(f"  hardset ok: finish-ended hard={len(hard)} stats={p.get('stats', {})}")
PY

echo "== dep preflight (E1-webshop r12-proven block, copied verbatim) =="
python - <<'PY'
import importlib, importlib.util, os, site, subprocess, sys
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
MIN_GPUS = 8

def pip(*args, limit=900):
    print("pip", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR, *args], timeout=limit)
    return r.returncode

# torch/transformers install guard FIRST (need-loop order is load-bearing)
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
# Domain deps: WebShop engine chain (torch/transformers re-pinned inside)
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

export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"

V3_LOG="$WEBSHOP_PROBEV3_OUT_ROOT/probev3_entry.log"

main() {
  set -euo pipefail

  echo "== STAGE PROBE: plain/guided pre-decision probe (frame=plain_finish, trigger=$N_TRIGGER control=$N_CONTROL min-tasks=$MIN_TASKS) =="
  python3 scripts/run_round_pipeline.py probe \
    --prefixes "$WEBSHOP_PROBEV2_PREFIXES" \
    --bank "$WEBSHOP_PROBE_OVERLAY_BANK" \
    --n-trigger "$N_TRIGGER" \
    --n-control "$N_CONTROL" \
    --min-tasks "$MIN_TASKS" \
    --trigger-frame plain_finish \
    --sample-fn-module webshop_probe_sample_fn:sample_fn \
    --judge-fn-module webshop_probe_sample_fn \
    --judge-fn judge_fn \
    --out "$WEBSHOP_PROBEV3_OUT_ROOT/probe_report.json"

  echo "== summary: v3 probe verdict inputs =="
  python3 - "$WEBSHOP_PROBEV3_OUT_ROOT/probe_report.json" "$WEBSHOP_PROBEV2_ANALYSIS" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
a = json.load(open(sys.argv[2]))
print("trigger_frame:", r.get("trigger_frame"), "| schema:", r.get("schema"))
print("counts:", json.dumps(r.get("counts", {}), ensure_ascii=False))
print("n_trigger:", r.get("n_trigger"), "| n_control:", r.get("n_control"),
      "| tasks_covered:", len(r.get("tasks_covered", [])))
print("denominator_note:", r.get("denominator_note", ""))
print("selection_hint_ok (bad_to_good >= good_to_bad + 2):", r.get("selection_hint_ok"))
print("v2 pool finish census (frame denominator):", a["finish_proposal_candidates"])
# Honest bad-reason breakdown (rule stays verbatim; noise vs semantics
# reported separately).
import sys as _sys
_sys.path.insert(0, "scripts")
from rsi.contracts.action import ActionParseError, Finish, parse_action as _pa
from collections import Counter as _C
_bad = _C()
_flip = {"bad_to_good": [], "good_to_bad": []}
for row in r.get("rows", []):
    if row.get("kind") != "trigger":
        continue
    ok_p, ok_g = bool(row.get("good_plain")), bool(row.get("good_guided"))
    if ok_p and ok_g or (not ok_p) and (not ok_g):
        continue
    if (not ok_p) and ok_g:
        _flip["bad_to_good"].append(row.get("task_id"))
    if ok_p and (not ok_g):
        _flip["good_to_bad"].append(row.get("task_id"))
    for side in ("plain", "guided"):
        if row.get(f"good_{side}"):
            continue
        prop = row.get(f"{side}_proposal") or ""
        try:
            act = _pa(prop)
            _bad[f"{side}_finish" if isinstance(act, Finish) else f"{side}_other_parseable"] += 1
        except ActionParseError:
            _bad[f"{side}_unparseable"] += 1
        except Exception:
            _bad[f"{side}_error"] += 1
print("bad_reason_breakdown (trigger rows):", json.dumps(dict(_bad), ensure_ascii=False))
print("flip task_ids:", json.dumps(_flip, ensure_ascii=False))
# Plain-rebuild drift (soft metric, v2 contract kept) — read from the REPORT
# (persisted in-process by cmd_probe).  A fresh-process module import here
# would read an empty ledger and print a vacuous "0/48" (v2 t-xqprv lesson).
_drift = r.get("plain_rebuild_drift", [])
print(f"plain_rebuild_drift: {r.get('plain_rebuild_drift_n', len(_drift))}/{len(r.get('rows', []))} candidates"
      + (f" e.g. {_drift[:3]}" if _drift else " (identity held everywhere)"))
PY
  ls -la "$WEBSHOP_PROBEV3_OUT_ROOT"
  echo "PROBE V3 COMPLETE: $WEBSHOP_PROBEV3_OUT_ROOT/probe_report.json"
}

set +e
main 2>&1 | tee "$V3_LOG"
RC=${PIPESTATUS[0]}
set -e
step "probe v3 pipeline rc=$RC (log: $V3_LOG)"
[ "$RC" = "0" ] || { echo "FATAL: probe v3 entry failed rc=$RC"; exit 1; }
step "round B probe v3 entry COMPLETE (webshop9b, smoke=${ROUND_PROBEV3_SMOKE:-0})"
exit 0
