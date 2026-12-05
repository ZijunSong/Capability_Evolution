#!/usr/bin/env bash
# 27B prose-defect REGENERATION diagnostic entry (line C, 2026-12-05 r1;
# doc: docs/webshop27b_prose_defect_fix_20261205.md — pre-registered there).
#
# Question: census prose diagnostic showed 83.8% of unparseable 27B decisions
# hit the 512-token cap (92.8% of those pure prose, no brace).  Does raising
# max_new_tokens recover parseable actions, and how much budget does JSON need?
#
# Design: stratified deterministic selection (seed 42) from the PINNED census
# pool (sha 15bcf2b2) over RECORDED student prompt ids (exact runtime truth,
# no rebuild, no env interaction), then 8-way parallel regeneration on one
# card each at caps {512, 768, 1024} (smoke: {512, 768}) with the runtime
# sampling identity otherwise identical (temp/top_p/stop from the probe
# config; derived seeds sha256(task|idx|capN), disjoint from probe seed space).
# Judge = rsi parse_action (strict H0 parser, same as every round instrument).
#
#   strata: pure_prose 250 (cap-hit, no brace) / brace_started 50 (cap-hit,
#           brace seen) / early_stop 50 (<512-cap unparseable NEGATIVE control
#           — a cap raise cannot recover an early stop; its recovery rate is
#           the seed-noise baseline that validates the instrument)
#
# Result class: diagnostic.  Interpretation rule (doc): length fix is
# worthwhile iff P(parse|768) exceeds P(parse|512 redraw) by >= +10pp on the
# truncation strata with the early_stop floor well below that; else line C
# pivots to a format-side fix.
#
# Modes (SINGLE mode word per military rule ⑧):
#   WEBSHOP_REGEN_MODE=smoke   12 states, caps {512,768}, 1-2 gens/card — stack validation
#   WEBSHOP_REGEN_MODE=formal  350 states, caps {512,768,1024}, ~44 states/card
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B

MODE="${WEBSHOP_REGEN_MODE:-formal}"
case "$MODE" in
  smoke)  SMOKE=1; OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop27b/prose_regen_smoke";;
  formal) SMOKE=0; OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop27b/prose_regen";;
  *) echo "FATAL: WEBSHOP_REGEN_MODE must be smoke|formal"; exit 1;;
esac

CENSUS_ROOT="$RSI_ROOT/runs/round_20261203_webshop27b/scout_27b_hsel"
POOL_SHA="15bcf2b2c361a85469618b2ba58f68e6ddd54a8554b9938c8eed6e03a78f884c"
export WEBSHOP_REGEN_CONFIG="$RSI_ROOT/configs/round_20261202/webshop_27b_roundB1.yaml"

export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (prose regen webshop27b mode=$MODE)"' EXIT

# input preflight
[ -f "$WEBSHOP_REGEN_CONFIG" ] || { echo "FATAL: regen config missing"; exit 1; }
[ -f "$RSI_ROOT/scripts/webshop27b_prose_regen_diag_20261205.py" ] || { echo "FATAL: regen script missing"; exit 1; }
ls "$CENSUS_ROOT"/shard_*_prefixes.jsonl >/dev/null 2>&1 || { echo "FATAL: no census prefix products under $CENSUS_ROOT"; exit 1; }

mkdir -p "$OUT_ROOT"
POOL="$OUT_ROOT/prefix_candidates.jsonl"
cat "$CENSUS_ROOT"/shard_*_prefixes.jsonl > "$POOL"

echo "== dep preflight (E1-webshop r12-proven block, copied verbatim; must precede"
echo "   the selection stage which imports transformers — military rule 14) =="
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

echo "== STAGE SELECT (CPU, deterministic seed 42, sha-pinned pool) =="
SELECT_FLAGS=""
if [ "$SMOKE" = "1" ]; then SELECT_FLAGS="--smoke"; fi
python3 scripts/webshop27b_prose_regen_diag_20261205.py select \
  --pool "$POOL" \
  --model-local "$MODEL_LOCAL" \
  --out "$OUT_ROOT/selected_caphit.jsonl" \
  $SELECT_FLAGS

N_SELECTED=$(( $(wc -l < "$OUT_ROOT/selected_caphit.jsonl") - 1 ))
echo "selected states: $N_SELECTED (mode=$MODE)"
[ "$N_SELECTED" -gt 0 ] || { echo "FATAL: selection produced 0 states"; exit 1; }

echo "== STAGE REGEN: 8-way parallel (one card each) =="
# retry idempotency: a platform retry must not append into stale shard files
rm -f "$OUT_ROOT"/shard_*_regen.jsonl "$OUT_ROOT"/shard_*_regen.jsonl.summary.json
PIDS=()
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i WEBSHOP_REGEN_CONFIG="$WEBSHOP_REGEN_CONFIG" \
  python3 scripts/webshop27b_prose_regen_diag_20261205.py shard \
    --selected "$OUT_ROOT/selected_caphit.jsonl" \
    --out "$OUT_ROOT/shard_${i}_regen.jsonl" \
    --shard "$i" --nshards 8 \
    > "$OUT_ROOT/shard_${i}_console.log" 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> card $i (pid $!)"
done
FAIL=0
for i in 0 1 2 3 4 5 6 7; do
  wait "${PIDS[$i]}" || { echo "FATAL: shard $i failed (console: $OUT_ROOT/shard_${i}_console.log)"; FAIL=1; }
done
[ "$FAIL" = "0" ] || exit 1
for i in 0 1 2 3 4 5 6 7; do
  [ -f "$OUT_ROOT/shard_${i}_regen.jsonl.summary.json" ] || { echo "FATAL: shard $i summary missing"; exit 1; }
done

echo "== STAGE AGGREGATE =="
python3 - "$OUT_ROOT" "$MODEL_LOCAL" <<'PY'
import glob, json, os, sys
from collections import defaultdict
out_root, model_local = sys.argv[1:3]

rows = []
for f in sorted(glob.glob(os.path.join(out_root, "shard_*_regen.jsonl"))):
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))

# token cost fallback: re-encode text for rows without an ids count
need_tok = [r for r in rows if r.get("n_out_tokens", -1) < 0 and r.get("text_head")]
if need_tok:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_local, trust_remote_code=True)
    for r in need_tok:
        try:
            r["n_out_tokens"] = len(tok.encode(r["text_head"], add_special_tokens=False))
        except Exception:
            pass

agg = defaultdict(lambda: {"n": 0, "n_parse": 0, "toks_parse": [], "toks_all": []})
for r in rows:
    k = (r["stratum"], r["cap"])
    a = agg[k]
    a["n"] += 1
    a["n_parse"] += int(bool(r["parse_ok"]))
    n_out = r.get("n_out_tokens", -1)
    if n_out >= 0:
        a["toks_all"].append(n_out)
        if r["parse_ok"]:
            a["toks_parse"].append(n_out)

def rate(s, c):
    a = agg[(s, c)]
    return {"n": a["n"], "n_parse": a["n_parse"],
            "parse_rate": round(a["n_parse"] / max(a["n"], 1), 4),
            "mean_out_tokens_parse": round(sum(a["toks_parse"]) / len(a["toks_parse"]), 1) if a["toks_parse"] else None,
            "mean_out_tokens_all": round(sum(a["toks_all"]) / len(a["toks_all"]), 1) if a["toks_all"] else None}

table = {f"{s}|cap{c}": rate(s, c) for (s, c) in sorted(agg, key=lambda k: (k[0], k[1]))}

# paired per-state parse vectors across caps
per_state = defaultdict(dict)
for r in rows:
    per_state[(r["stratum"], r["task_id"], r["decision_index"])][r["cap"]] = bool(r["parse_ok"])
vectors = defaultdict(int)
for (s, _, _), v in per_state.items():
    key = (s,) + tuple(bool(v.get(c, False)) for c in (512, 768, 1024))
    vectors[key] += 1

truncation = ("pure_prose", "brace_started")
def pooled_rate(caps, strata):
    n = sum(agg[(s, c)]["n"] for s in strata for c in caps)
    p = sum(agg[(s, c)]["n_parse"] for s in strata for c in caps)
    return {"n": n, "n_parse": p, "parse_rate": round(p / max(n, 1), 4)}

comparison = {}
for label, caps in (("cap512", (512,)), ("cap768", (768,)), ("cap1024", (1024,))):
    comparison[label] = {
        "truncation_strata": pooled_rate(caps, truncation),
        "early_stop_control": pooled_rate(caps, ("early_stop",)),
    }
d768 = round(comparison["cap768"]["truncation_strata"]["parse_rate"]
             - comparison["cap512"]["truncation_strata"]["parse_rate"], 4)
d1024 = round(comparison["cap1024"]["truncation_strata"]["parse_rate"]
              - comparison["cap512"]["truncation_strata"]["parse_rate"], 4)
verdict = {
    "delta_768_vs_512_redraw": d768,
    "delta_1024_vs_512_redraw": d1024,
    "interpretation_rule": "length fix worthwhile iff delta >= +0.10 on truncation strata (doc pre-registration); early_stop floor sanity-checks the instrument",
    "length_fix_hint_768": bool(d768 >= 0.10),
    "length_fix_hint_1024": bool(d1024 >= 0.10),
}

result = {
    "schema": "prose_regen_aggregate_v1", "result_class": "diagnostic",
    "out_root": out_root, "n_rows": len(rows), "n_states": len(per_state),
    "per_stratum_cap": table,
    "per_state_parse_vectors (stratum, 512, 768, 1024 -> count)":
        {"|".join(map(str, k)): v for k, v in sorted(vectors.items())},
    "comparison": comparison, "verdict": verdict,
}
json.dump(result, open(os.path.join(out_root, "aggregate_prose_regen.json"), "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print(json.dumps(result, indent=1, ensure_ascii=False))
PY
RC=$?
[ "$RC" = "0" ] || { echo "FATAL: aggregate failed rc=$RC"; exit 1; }

ls -la "$OUT_ROOT"
step "prose regen diagnostic COMPLETE (webshop27b, mode=$MODE)"
echo "PROSE REGEN END"
