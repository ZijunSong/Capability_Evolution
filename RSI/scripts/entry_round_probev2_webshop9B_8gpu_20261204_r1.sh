#!/usr/bin/env bash
# ROUND B PROBE V2 entry — 9B x WebShop (2026-12-04, doc iterations 9/13
# pre-registration).  Collects residual-harness decision prefixes on the
# finish-prone HARD-TASK SET discovered by the harness_select minimal-bank
# census, then runs the plain/guided pre-decision probe with the SAME
# quadruple rule as v1 (bad_to_good >= good_to_bad + 2 — verbatim, no
# goalpost moves).
#
# v1 lesson embodied here: the v1 probe sampled NO finish-prone states
# (weight_dev probe_dev 32/32 purchased, 0 finish in 290 decisions) — the
# uniform panel never reached the capability's trigger states.  v2 samples
# WHERE the behavior lives (harness_select hard tasks), final_test untouched.
#
# Derivation: dependency chain + model precopy + OPENAI placeholder VERBATIM
# from entry_round_probe_webshop9B_8gpu_20261203_r1.sh; 8-collector sharded
# collection pattern VERBATIM from entry_round_scout_webshop9B_8gpu_20261204_r1.sh.
#
# Modes (env):
#   ROUND_PROBEV2_SMOKE=1   smoke: 1 episode per shard (8 hard tasks), probe
#                           2/2/1 into probe_v2_smoke/ — smoke green before formal.
#   (formal default)        ALL hard tasks, probe 32/16/8.
#
# Provenance chain asserted BEFORE any GPU work:
#   hardset.scout_tasks_digest startswith 3ead8674  (census list)
#   hardset.scout_bank_digest  startswith 1beba6d6  (banks/empty)
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
export WEBSHOP_PROBEV2_MODEL_LOCAL="$MODEL_LOCAL"

# --------------------------------------------------------- probe v2 env
export WEBSHOP_PROBE_CONFIG="$RSI_ROOT/configs/round_20261202/webshop_9b_roundB1.yaml"
export WEBSHOP_PROBE_OVERLAY_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_overlay"
export WEBSHOP_PROBE_RESIDUAL_BANK="$RSI_ROOT/banks/webshop_round_20261203/round_b1_residual"
export WEBSHOP_PROBE_HARDSET="$RSI_ROOT/data/splits/frozen_panels/webshop_probe_v2_hardset_hsel_20261204.json"
export WEBSHOP_PROBEV2_OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop9b/probe_v2"

SEED=42
SHARDS=8
MAX_EP=9999          # no cap: collect every hard task
N_TRIGGER=32; N_CONTROL=16; MIN_TASKS=8
if [ "${ROUND_PROBEV2_SMOKE:-0}" = "1" ]; then
  export WEBSHOP_PROBEV2_OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop9b/probe_v2_smoke"
  MAX_EP=1; N_TRIGGER=2; N_CONTROL=2; MIN_TASKS=1
fi

export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round B probev2 webshop9b smoke=${ROUND_PROBEV2_SMOKE:-0})"' EXIT

# input preflight (fail fast, BEFORE any GPU work)
[ -f "$WEBSHOP_PROBE_CONFIG" ] || { echo "FATAL: probe v2 config missing"; exit 1; }
for _b in "$WEBSHOP_PROBE_OVERLAY_BANK" "$WEBSHOP_PROBE_RESIDUAL_BANK"; do
  [ -f "$_b/manifest.json" ] || { echo "FATAL: compiled round bank missing manifest.json: $_b"; exit 1; }
done
[ -f "$WEBSHOP_PROBE_OVERLAY_BANK/components/finish_owner_gate.py" ] || { echo "FATAL: overlay bank has no components/finish_owner_gate.py (cmd_probe contract)"; exit 1; }
[ -f "$RSI_ROOT/scripts/collect_round_probe_prefixes.py" ] || { echo "FATAL: collector script missing"; exit 1; }
[ -f "$RSI_ROOT/scripts/run_round_pipeline.py" ] || { echo "FATAL: run_round_pipeline.py missing"; exit 1; }
# sample_fn module import context (same contract as v1 probe entry)
python3 - <<'PY' || { echo "FATAL: webshop_probe_sample_fn not importable with sample_fn/judge_fn"; exit 1; }
import sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import webshop_probe_sample_fn  # noqa
assert hasattr(webshop_probe_sample_fn, "sample_fn")
assert hasattr(webshop_probe_sample_fn, "judge_fn")
print("webshop_probe_sample_fn import context OK")
PY
# hardset provenance gate (pre-registered chain: census list + banks/empty;
# v2 schema = truth-regenerated hardset, doc iteration 16)
python3 - "$WEBSHOP_PROBE_HARDSET" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p.get("schema") == "webshop_probe_v2_hardset_v2", p.get("schema")
assert str(p.get("scout_tasks_digest", "")).startswith("3ead8674"), p.get("scout_tasks_digest")
assert str(p.get("scout_bank_digest", "")).startswith("1beba6d6"), p.get("scout_bank_digest")
hard = p.get("hard_task_ids", [])
assert hard == p.get("finish_ended_task_ids"), "hard_task_ids must equal the finish-ended set"
stats = p.get("stats", {})
print(f"  hardset ok: finish-ended hard={len(hard)} other_unpurchased={len(p.get('other_unpurchased_task_ids', []))} stats={stats}")
assert len(hard) > 0, "FATAL: hard set empty — pre-registered W1 veto branch (doc iteration 13 point 5); record in doc, do NOT rerun blindly"
assert len(hard) >= 8 or __import__("os").environ.get("ROUND_PROBEV2_SMOKE") == "1", \
    f"FATAL: hard set {len(hard)} < 8 — probe min-tasks=8 unreachable; pre-registered insufficient-pool branch"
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

mkdir -p "$WEBSHOP_PROBEV2_OUT_ROOT"
V2_LOG="$WEBSHOP_PROBEV2_OUT_ROOT/probev2_entry.log"

main() {
  set -euo pipefail

  echo "== STAGE 0: data prepare / validate =="
  python3 -m rsi.cli data prepare --config "$WEBSHOP_PROBE_CONFIG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', d['domains']['webshop'])"
  python3 -m rsi.cli data validate --config "$WEBSHOP_PROBE_CONFIG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

  echo "== STAGE COLLECT: residual-harness prefixes on the hard set (${SHARDS} shards x 1 GPU, seed $SEED) =="
  _rows() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
  pids=()
  for i in $(seq 0 $((SHARDS - 1))); do
    SUM="$WEBSHOP_PROBEV2_OUT_ROOT/shard_${i}_summary.jsonl"
    EXP=$(python3 -c "
import json
ids = json.load(open('$WEBSHOP_PROBE_HARDSET'))['hard_task_ids']
print(min(len(ids[$i::$SHARDS]), $MAX_EP))
")
    if [ "$(_rows "$SUM")" -eq "$EXP" ] && [ "$EXP" -gt 0 ]; then
      echo "  SKIP shard $i: summary complete ($EXP rows)"
      continue
    fi
    echo "  shard $i -> cuda:$i ($EXP episodes)"
    python3 scripts/collect_round_probe_prefixes.py \
      --config "$WEBSHOP_PROBE_CONFIG" \
      --bank "$WEBSHOP_PROBE_RESIDUAL_BANK" \
      --tasks-json "$WEBSHOP_PROBE_HARDSET" \
      --shard "$i" --n-shards "$SHARDS" \
      --device "cuda:$i" \
      --seed "$SEED" \
      --max-episodes "$MAX_EP" \
      --seed-namespace roundb-webshop-probev2 \
      --out "$WEBSHOP_PROBEV2_OUT_ROOT/shard_${i}_prefixes.jsonl" \
      --summary-out "$SUM" \
      > "$WEBSHOP_PROBEV2_OUT_ROOT/shard_${i}.log" 2>&1 &
    pids+=($!)
  done
  RC_TOTAL=0
  for p in "${pids[@]}"; do wait "$p" || RC_TOTAL=1; done
  [ "$RC_TOTAL" = "0" ] || { echo "FATAL: at least one collect shard failed (see shard_*.log)"; exit 1; }

  echo "== STAGE MERGE: merged candidates + finish-proposal census =="
  cat "$WEBSHOP_PROBEV2_OUT_ROOT"/shard_*_prefixes.jsonl > "$WEBSHOP_PROBEV2_OUT_ROOT/prefix_candidates.jsonl"
  python3 - "$WEBSHOP_PROBEV2_OUT_ROOT" <<'PY'
import glob, json, sys
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{out}/shard_*_summary.jsonl")):
    rows.extend(json.loads(l) for l in open(f, encoding="utf-8") if l.strip())
hard = json.load(open(__import__("os").environ["WEBSHOP_PROBE_HARDSET"]))["hard_task_ids"]
import os as _os
smoke = _os.environ.get("ROUND_PROBEV2_SMOKE", "0") == "1"
missing = [t for t in hard if t not in {r["task_id"] for r in rows}]
n_eps = len(rows)
n_purchased = sum(1 for r in rows if r["purchased"])
n_finish_end = sum(1 for r in rows if r["ended_by_finish"])
n_truth_missing = sum(1 for r in rows if r.get("artifact_truth_missing"))
# Finish-proposal census (doc iteration 16): executed_action_text is None in
# every persisted record — the only real proposal data is
# sampled_action_token_ids.  Decode each record with the local tokenizer and
# parse: a Finish instance = finish proposal.  Census counts BOTH sides
# (plain records here; the probe re-samples guided/plain itself).
from transformers import AutoTokenizer
from rsi.contracts.action import ActionParseError, Finish, parse_action
_tok = AutoTokenizer.from_pretrained(_os.environ.get("WEBSHOP_PROBEV2_MODEL_LOCAL", "/tmp/rsi_models/Qwen3.5-9B"), trust_remote_code=True)
n_cand = n_finish_prop = n_unparseable = 0
per_episode_finish = {}
with open(f"{out}/prefix_candidates.jsonl", encoding="utf-8") as fh:
    for l in fh:
        if not l.strip():
            continue
        rec = json.loads(l); n_cand += 1
        ids = rec.get("sampled_action_token_ids") or []
        if not ids:
            continue
        try:
            a = parse_action(_tok.decode(ids, skip_special_tokens=True))
        except ActionParseError:
            n_unparseable += 1
            continue
        if isinstance(a, Finish):
            n_finish_prop += 1
            per_episode_finish[rec["task_id"]] = per_episode_finish.get(rec["task_id"], 0) + 1
analysis = {
    "schema": "probe_v2_collect_analysis_v2",
    "episodes": n_eps, "purchased": n_purchased, "ended_by_finish": n_finish_end,
    "artifact_truth_missing": n_truth_missing,
    "candidates": n_cand, "finish_proposal_candidates": n_finish_prop,
    "unparseable_proposals": n_unparseable,
    "episodes_with_finish_proposal": len(per_episode_finish),
    "missing_tasks": missing,
}
json.dump(analysis, open(f"{out}/collect_analysis.json", "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(f"  collect: episodes={n_eps}/{len(hard)} purchased={n_purchased} ended_by_finish={n_finish_end} truth_missing={n_truth_missing}")
print(f"  candidates={n_cand} finish_proposal_candidates={n_finish_prop} unparseable={n_unparseable} episodes_with_finish={len(per_episode_finish)}")
if missing:
    if smoke:
        print(f"  smoke scope: {len(missing)} hard tasks not scheduled (expected)")
    else:
        raise SystemExit(f"FATAL: {len(missing)} hard tasks missing summaries: {missing[:5]}")
PY

  echo "== STAGE PROBE: plain/guided pre-decision probe (trigger=$N_TRIGGER control=$N_CONTROL min-tasks=$MIN_TASKS) =="
  python3 scripts/run_round_pipeline.py probe \
    --prefixes "$WEBSHOP_PROBEV2_OUT_ROOT/prefix_candidates.jsonl" \
    --bank "$WEBSHOP_PROBE_OVERLAY_BANK" \
    --n-trigger "$N_TRIGGER" \
    --n-control "$N_CONTROL" \
    --min-tasks "$MIN_TASKS" \
    --sample-fn-module webshop_probe_sample_fn:sample_fn \
    --judge-fn-module webshop_probe_sample_fn \
    --judge-fn judge_fn \
    --out "$WEBSHOP_PROBEV2_OUT_ROOT/probe_report.json"

  echo "== summary: v2 probe verdict inputs =="
  python3 - "$WEBSHOP_PROBEV2_OUT_ROOT/probe_report.json" "$WEBSHOP_PROBEV2_OUT_ROOT/collect_analysis.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
a = json.load(open(sys.argv[2]))
print("collect analysis:", json.dumps({k: v for k, v in a.items() if k != "missing_tasks"}, ensure_ascii=False))
print("counts:", json.dumps(r.get("counts", {}), ensure_ascii=False))
print("n_trigger:", r.get("n_trigger"), "| n_control:", r.get("n_control"),
      "| tasks_covered:", len(r.get("tasks_covered", [])))
print("denominator_note:", r.get("denominator_note", ""))
print("selection_hint_ok (bad_to_good >= good_to_bad + 2):", r.get("selection_hint_ok"))
print("finish_proposal_candidates (plain-side, hard tasks):", a["finish_proposal_candidates"])
# Honest bad-reason breakdown (rule stays verbatim; noise vs semantics
# reported separately — doc iteration 16: v1's four-count was truncation
# noise, the semantic signal must be readable apart from it).
import sys as _sys
_sys.path.insert(0, "scripts")
from rsi.contracts.action import ActionParseError, Finish, parse_action as _pa
from collections import Counter as _C
_bad = _C()
for row in r.get("rows", []):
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
print("bad_reason_breakdown:", json.dumps(dict(_bad), ensure_ascii=False))
# Plain-rebuild drift (probe v2 formal crash t-6o1nw fix): stateful residual
# hints are not reproducible from a fresh-state dump rebuild; the plain side
# now samples the RECORDED student prompt ids and the rebuild divergence is
# reported as a deployment-hint frequency metric.
import webshop_probe_sample_fn as _wsf
_drift = _wsf.plain_rebuild_drift()
print(f"plain_rebuild_drift: {len(_drift)}/{len(r.get('rows', []))} candidates"
      + (f" e.g. {_drift[:3]}" if _drift else " (identity held everywhere)"))
PY
  ls -la "$WEBSHOP_PROBEV2_OUT_ROOT"
  echo "PROBE V2 COMPLETE: $WEBSHOP_PROBEV2_OUT_ROOT/probe_report.json"
}

set +e
main 2>&1 | tee "$V2_LOG"
RC=${PIPESTATUS[0]}
set -e
step "probe v2 pipeline rc=$RC (log: $V2_LOG)"
[ "$RC" = "0" ] || { echo "FATAL: probe v2 entry failed rc=$RC"; exit 1; }
step "round B probe v2 entry COMPLETE (webshop9b, smoke=${ROUND_PROBEV2_SMOKE:-0})"
exit 0
