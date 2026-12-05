#!/usr/bin/env bash
# ROUND B PROBE V3b entry — 27B x WebShop CALIBRATED-OVERLAY re-probe
# (2026-12-05, doc iteration 28 pre-registration).  Clones the 27B v3
# instrument VERBATIM (entry_round_probev3_webshop27B_8gpu_20261204_r1.sh:
# plain_finish trigger frame, judge frozen, rule VERBATIM
# bad_to_good >= good_to_bad + 2, plain = recorded student prompt ids,
# guided = raw + overlay).  Exactly TWO things change:
#
# 1. OVERLAY BANK = the 27B-calibrated variant
#    banks/webshop_round_20261203/round_b1_overlay_27bcal_20261205
#    (parent 9B overlay e5caf6bb / manifest 2075da56; ONLY the
#    _FINISH_CLEAR_PENDING_GUIDANCE text changed — interception sentence 1
#    byte-identical, enumeration dropped, format-lock sentence added;
#    hooks/gates byte-identical; digest 8f5b7a4d, pinned below).
#    Rationale (doc iteration 28): on formal xydgk ALL FOUR good->bad flips
#    were guided-side prose drift truncated at the 512 cap
#    (guided_unparseable 4/4) — the hint's enumeration acted as a narration
#    attractor on 27B; calibration targets the measured failure mode.
# 2. SAMPLE SIZE doubled for power on the same 189-candidate frame pool:
#    trigger 32->64, control 16->32, min-tasks 8->16 (pool has 189 trigger
#    candidates; doubling keeps ~1/3 frame coverage).  The RULE is untouched.
#
# Everything else — census pool source, gates, dep chain, judge, summary
# block — is the proven v3 entry copied verbatim.
#
# Modes (SINGLE mode word per military rule ⑧):
#   ROUND_PROBEV3_MODE=smoke   smoke: partial pool, 2/2/1, probe_v3b_cal_smoke/
#   ROUND_PROBEV3_MODE=formal  formal: census-complete + hardset v2 gates,
#                              64/32/16 over the full pool, probe_v3b_cal/
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
export WEBSHOP_PROBEV2_MODEL_LOCAL="$MODEL_LOCAL"

MODE="${ROUND_PROBEV3_MODE:-formal}"
case "$MODE" in
  smoke)  SMOKE=1; POOL_MODE=partial;;
  formal) SMOKE=0; POOL_MODE=full;;
  *) echo "FATAL: ROUND_PROBEV3_MODE must be smoke|formal"; exit 1;;
esac

# --------------------------------------------------------- probe v3b env
export WEBSHOP_PROBE_CONFIG="$RSI_ROOT/configs/round_20261202/webshop_27b_roundB1.yaml"
# CALIBRATED overlay bank (27B text calibration of the transplanted 9B
# overlay; parent kept untouched at round_b1_overlay for provenance).
export WEBSHOP_PROBE_OVERLAY_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_overlay_27bcal_20261205"
export WEBSHOP_PROBE_RESIDUAL_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_residual"
# 27B census products = the candidate pool source (t-20261204075220-soylr)
CENSUS_ROOT="$RSI_ROOT/runs/round_20261203_webshop27b/scout_27b_hsel"
CENSUS_HARDSET="$RSI_ROOT/data/splits/frozen_panels/webshop_probe_v2_hardset_hsel_27b_20261204.json"
export WEBSHOP_PROBEV3_OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop27b/probe_v3b_cal"
if [ "$SMOKE" = "1" ]; then
  export WEBSHOP_PROBEV3_OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop27b/probe_v3b_cal_smoke"
fi

SEED=42
N_TRIGGER=64; N_CONTROL=32; MIN_TASKS=16
if [ "$SMOKE" = "1" ]; then
  N_TRIGGER=2; N_CONTROL=2; MIN_TASKS=1
fi

export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round B probev3b webshop27b mode=$MODE)"' EXIT

# input preflight (fail fast, BEFORE any GPU work)
[ -f "$WEBSHOP_PROBE_CONFIG" ] || { echo "FATAL: probe v3b 27B config missing"; exit 1; }
for _b in "$WEBSHOP_PROBE_OVERLAY_BANK" "$WEBSHOP_PROBE_RESIDUAL_BANK"; do
  [ -f "$_b/manifest.json" ] || { echo "FATAL: transplanted round bank missing manifest.json: $_b"; exit 1; }
done
[ -f "$WEBSHOP_PROBE_OVERLAY_BANK/components/finish_owner_gate.py" ] || { echo "FATAL: overlay bank has no components/finish_owner_gate.py (cmd_probe contract)"; exit 1; }
[ -f "$RSI_ROOT/scripts/run_round_pipeline.py" ] || { echo "FATAL: run_round_pipeline.py missing"; exit 1; }
ls "$CENSUS_ROOT"/shard_*_prefixes.jsonl >/dev/null 2>&1 || { echo "FATAL: no census prefix products under $CENSUS_ROOT"; exit 1; }

# sample_fn module import context + calibrated-bank identity pin (military
# rule 18 style: never trust a path to hold what it claims — pin digests).
python3 - <<'PY' || { echo "FATAL: import/context or calibrated-bank pin check failed"; exit 1; }
import hashlib, json, os, sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import webshop_probe_sample_fn  # noqa
assert hasattr(webshop_probe_sample_fn, "sample_fn")
assert hasattr(webshop_probe_sample_fn, "judge_fn")
f = webshop_probe_sample_fn.make_plain_finish_filter
assert callable(f)

CAL_MANIFEST_SHA = "b15bddc8ecaa062834aede0542bd17a8e3f83dfe633594304762639ede149152"
CAL_BANK_DIGEST = "8f5b7a4d37d1180e7384045435dee7941fda8a3b9588046350b24ee714ba5574"
bank = os.environ["WEBSHOP_PROBE_OVERLAY_BANK"]
msha = hashlib.sha256(open(os.path.join(bank, "manifest.json"), "rb").read()).hexdigest()
assert msha == CAL_MANIFEST_SHA, f"calibrated overlay manifest sha drift: {msha}"
from rsi.harness.loader import load_bank_ref
bd = load_bank_ref(bank).bank_digest
assert bd == CAL_BANK_DIGEST, f"calibrated overlay bank digest drift: {bd}"
comp = open(os.path.join(bank, "components", "finish_owner_gate.py"), encoding="utf-8").read()
assert "Choose the next search or click now" in comp and "no prose" in comp
assert "refine keywords, open item pages" not in comp, "calibration must drop the enumeration"
print(f"calibrated overlay pin OK (manifest {msha[:8]} / bank {bd[:8]})")
print("webshop_probe_sample_fn import context OK (sample_fn/judge_fn/make_plain_finish_filter)")
PY

# ---------------------------------------------------------------- pool build
mkdir -p "$WEBSHOP_PROBEV3_OUT_ROOT"
POOL="$WEBSHOP_PROBEV3_OUT_ROOT/prefix_candidates.jsonl"
cat "$CENSUS_ROOT"/shard_*_prefixes.jsonl > "$POOL"

# calibrated-overlay provenance (parent -> calibrated lineage, digest-pinned)
python3 - "$WEBSHOP_PROBEV3_OUT_ROOT" "$WEBSHOP_PROBE_OVERLAY_BANK" "$WEBSHOP_PROBE_RESIDUAL_BANK" <<'PY'
import hashlib, json, os, sys
out_root, overlay, residual = sys.argv[1:4]
def sha(p):
    return hashlib.sha256(open(os.path.join(p, "manifest.json"), "rb").read()).hexdigest()
prov = {
    "schema": "probe_v3b_27b_calibrated_overlay",
    "overlay_bank": overlay, "overlay_manifest_sha256": sha(overlay),
    "residual_bank": residual, "residual_manifest_sha256": sha(residual),
    "parent_overlay_bank": "/mnt/songzijun/Capability_Evolution/RSI/banks/webshop_round_20261203/round_b1_overlay",
    "parent_overlay_manifest_sha256": "2075da56b8f063110c549171063f4403d4b4eca74ee5a462cd9efaac15fc7d41",
    "calibration": ("hint text ONLY: interception sentence 1 byte-identical to the 9B-validated "
                    "parent; enumeration dropped (narration attractor on 27B); format-lock "
                    "sentence added (targets guided_unparseable 4/4 prose-truncation on xydgk). "
                    "Hooks/gates/module contracts byte-identical to parent."),
    "rationale": ("Same instrument and rule as formal xydgk (doc iteration 27, RED 5<4+2); "
                  "this re-probe measures the calibrated hint at doubled n=64/32/16 on the "
                  "same 189-candidate plain_finish frame pool (doc iteration 28)."),
    "compiled_for": "Qwen3.5-27B round B probe v3b (2026-12-05)",
}
json.dump(prov, open(os.path.join(out_root, "transplant_provenance.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("  calibrated-overlay provenance recorded (parent e5caf6bb -> calibrated 8f5b7a4d)")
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

# ------------------------------------------------- pool census (post-deps)
# Identical to the v3 entry (proven block): sha-pinned pool snapshot,
# finish-proposal census, formal gates (census complete + 27B hardset v2).
python3 - "$POOL" "$CENSUS_ROOT" "$CENSUS_HARDSET" "$WEBSHOP_PROBEV3_OUT_ROOT" "$POOL_MODE" <<'PY'
import glob, hashlib, json, os, sys
pool, census_root, hardset, out_root, mode = sys.argv[1:6]
n_shard_rows = {}
for f in sorted(glob.glob(os.path.join(census_root, "shard_*_summary.jsonl"))):
    n_shard_rows[os.path.basename(f)] = sum(1 for l in open(f, encoding="utf-8") if l.strip())
total_rows = sum(n_shard_rows.values())
h = hashlib.sha256()
with open(pool, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 22), b""):
        h.update(chunk)
sha = h.hexdigest()
if mode == "full":
    assert total_rows == 2181, f"census incomplete for formal: {total_rows}/2181 summary rows"
    assert os.path.isfile(hardset), f"FATAL: 27B hardset missing: {hardset}"
    p = json.load(open(hardset))
    assert p.get("schema") == "webshop_probe_v2_hardset_v2", p.get("schema")
    print(f"  27B hardset ok: hard={len(p.get('hard_task_ids', []))} stats={p.get('stats', {})}")
from transformers import AutoTokenizer
from rsi.contracts.action import ActionParseError, Finish, parse_action
tok = AutoTokenizer.from_pretrained(os.environ["WEBSHOP_PROBEV2_MODEL_LOCAL"], trust_remote_code=True)
n = n_fin = n_unparseable = 0
per_ep = {}
with open(pool, encoding="utf-8") as fh:
    for l in fh:
        if not l.strip():
            continue
        rec = json.loads(l); n += 1
        ids = rec.get("sampled_action_token_ids") or []
        if not ids:
            continue
        try:
            a = parse_action(tok.decode(list(ids), skip_special_tokens=True))
        except ActionParseError:
            n_unparseable += 1
            continue
        if isinstance(a, Finish):
            n_fin += 1
            per_ep[rec["task_id"]] = 1
analysis = {
    "schema": "probe_v3b_27b_pool_census",
    "pool_mode": mode, "candidates": n, "finish_proposal_candidates": n_fin,
    "unparseable_proposals": n_unparseable,
    "episodes_in_pool": len(per_ep),
    "census_summary_rows": n_shard_rows, "census_total_rows": total_rows,
    "prefix_candidates_sha256": sha, "pool_bytes": os.path.getsize(pool),
    "source_run": "t-20261204075220-soylr (27B census, minimal bank, seed 42)",
}
json.dump(analysis, open(os.path.join(out_root, "pool_census.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(f"  pool census ({mode}): candidates={n} finish_proposals={n_fin} unparseable={n_unparseable} census_rows={total_rows}/2181")
if mode == "smoke":
    assert n > 0, "smoke pool empty"
    assert n_fin > 0, "smoke pool has no finish-proposal states — frame would be empty"
PY

export RSI_WEBSHOP_FULL_ALLOW=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"

V3B_LOG="$WEBSHOP_PROBEV3_OUT_ROOT/probev3b_entry.log"

main() {
  set -euo pipefail

  echo "== STAGE PROBE: plain/guided pre-decision probe, CALIBRATED overlay (frame=plain_finish, pool=$POOL_MODE, trigger=$N_TRIGGER control=$N_CONTROL min-tasks=$MIN_TASKS) =="
  python3 scripts/run_round_pipeline.py probe \
    --prefixes "$WEBSHOP_PROBEV3_OUT_ROOT/prefix_candidates.jsonl" \
    --bank "$WEBSHOP_PROBE_OVERLAY_BANK" \
    --n-trigger "$N_TRIGGER" \
    --n-control "$N_CONTROL" \
    --min-tasks "$MIN_TASKS" \
    --trigger-frame plain_finish \
    --sample-fn-module webshop_probe_sample_fn:sample_fn \
    --judge-fn-module webshop_probe_sample_fn \
    --judge-fn judge_fn \
    --out "$WEBSHOP_PROBEV3_OUT_ROOT/probe_report.json"

  echo "== summary: 27B v3b CALIBRATED probe verdict inputs =="
  python3 - "$WEBSHOP_PROBEV3_OUT_ROOT/probe_report.json" "$WEBSHOP_PROBEV3_OUT_ROOT/pool_census.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
a = json.load(open(sys.argv[2]))
print("trigger_frame:", r.get("trigger_frame"), "| schema:", r.get("schema"), "| pool_mode:", a.get("pool_mode"))
print("counts:", json.dumps(r.get("counts", {}), ensure_ascii=False))
print("n_trigger:", r.get("n_trigger"), "| n_control:", r.get("n_control"),
      "| tasks_covered:", len(r.get("tasks_covered", [])))
print("denominator_note:", r.get("denominator_note", ""))
print("selection_hint_ok (bad_to_good >= good_to_bad + 2):", r.get("selection_hint_ok"))
print("27B census pool finish census (frame denominator):", a["finish_proposal_candidates"], "/", a["candidates"])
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
_drift = r.get("plain_rebuild_drift", [])
print(f"plain_rebuild_drift (rebuild=raw+residual vs recorded=raw -> residual firing on sampled states): "
      f"{r.get('plain_rebuild_drift_n', len(_drift))}/{len(r.get('rows', []))}"
      + (f" e.g. {_drift[:3]}" if _drift else " (residual never fired on the sampled states)"))
PY
  ls -la "$WEBSHOP_PROBEV3_OUT_ROOT"
  echo "PROBE V3B COMPLETE (27B calibrated): $WEBSHOP_PROBEV3_OUT_ROOT/probe_report.json"
}

set +e
main 2>&1 | tee "$V3B_LOG"
RC=${PIPESTATUS[0]}
set -e
step "probe v3b pipeline rc=$RC (log: $V3B_LOG)"
[ "$RC" = "0" ] || { echo "FATAL: probe v3b entry failed rc=$RC"; exit 1; }
step "round B probe v3b entry COMPLETE (webshop27b calibrated, mode=$MODE)"
exit 0
