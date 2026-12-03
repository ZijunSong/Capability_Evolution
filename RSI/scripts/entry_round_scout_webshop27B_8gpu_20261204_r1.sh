#!/usr/bin/env bash
# ROUND B SCOUT entry — 27B x WebShop (27B B-line kickoff, user directive 2026-12-04) (2026-12-04, probe v2 pre-registration,
# doc iteration 9).  Minimal bank (banks/empty) episodes on 64 frozen
# weight_dev tasks (seed 42), 8-way sharded across the 8 GPUs, recording the
# per-episode ending shape; merges and freezes the finish-prone hard-task set
# that probe v2 will collect residual-harness decision prefixes on.
#
# Derivation: dependency chain + GPU gate + model precopy + OPENAI placeholder
# copied VERBATIM from scripts/entry_round_probe_webshop9B_8gpu_20261203_r1.sh
# (E1-webshop r12-proven block; MILITARY RULE kept: need-loop BEFORE any torch
# import / GPU gate — do not reorder).
#
# Why 8 single-GPU processes (CLAUDE.md 八卡并行规范): the collector is
# inference-only; one process per GPU keeps every card busy (shard i runs on
# cuda:i).  No torchrun.
#
# Modes (env):
#   ROUND_SCOUT_SMOKE=1   smoke: 1 episode per shard (8 tasks total) into
#                         scout_27b_smoke/ — smoke green before the formal submit.
#   (formal default)      64 tasks, 8 per shard.
#
# Idempotency (restart-safe, unlike per-file non-empty skips): a shard is
# skipped ONLY when its summary jsonl already holds the EXPECTED row count
# (summary rows are flushed per completed episode — a partial file from a
# crashed attempt would otherwise be wrongly skipped).  MERGE re-runs cheap.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B

# ------------------------------------------------------- scout env (stage 4)
# POOL-SPECIFIC frame resolved HERE, not via --env: the platform relays only
# the first few --env flags (census smoke t-20261204014238-jvskp autopsy —
# ROUND_SCOUT_TASKS silently dropped, EXPECT_N relayed → cross-frame assert
# fired).  Only ROUND_SCOUT_SMOKE / ROUND_SCOUT_POOL travel as env.
export WEBSHOP_SCOUT_CONFIG="${WEBSHOP_SCOUT_CONFIG:-$RSI_ROOT/configs/round_20261202/webshop_27b_roundB_census.yaml}"
export WEBSHOP_SCOUT_BANK="${WEBSHOP_SCOUT_BANK:-$RSI_ROOT/banks/empty}"
case "${ROUND_SCOUT_POOL:-wdev}" in
  wdev)
    WEBSHOP_SCOUT_TASKS="$RSI_ROOT/data/splits/frozen_panels/webshop_scout64_20261204.json"
    WEBSHOP_SCOUT_OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop27b/scout_27b"
    WEBSHOP_SCOUT_HARDSET="$RSI_ROOT/data/splits/frozen_panels/webshop_probe_v2_hardset_27b_20261204.json"
    ROUND_SCOUT_EXPECT_N=64
    ;;
  hsel)
    WEBSHOP_SCOUT_TASKS="$RSI_ROOT/data/splits/frozen_panels/webshop_scout_hsel_all_20261204.json"
    WEBSHOP_SCOUT_OUT_ROOT="$RSI_ROOT/runs/round_20261203_webshop27b/scout_27b_hsel"
    WEBSHOP_SCOUT_HARDSET="$RSI_ROOT/data/splits/frozen_panels/webshop_probe_v2_hardset_hsel_27b_20261204.json"
    ROUND_SCOUT_EXPECT_N=2181
    ;;
  *) echo "FATAL: ROUND_SCOUT_POOL must be wdev|hsel"; exit 1;;
esac
export WEBSHOP_SCOUT_TASKS WEBSHOP_SCOUT_OUT_ROOT WEBSHOP_SCOUT_HARDSET
if [ "${ROUND_SCOUT_SMOKE:-0}" = "1" ]; then
  export WEBSHOP_SCOUT_OUT_ROOT="${WEBSHOP_SCOUT_OUT_ROOT}_smoke"
  export WEBSHOP_SCOUT_HARDSET="$WEBSHOP_SCOUT_OUT_ROOT/probe_v2_hardset_smoke.json"
fi

SEED=42
SHARDS=8
MAX_EP=64
case "${ROUND_SCOUT_POOL:-wdev}" in
  wdev) ;;
  hsel) MAX_EP=999;;   # full census: shard slices ~273 tasks, no cap
esac
if [ "${ROUND_SCOUT_SMOKE:-0}" = "1" ]; then MAX_EP=1; fi

export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round B scout webshop27b smoke=${ROUND_SCOUT_SMOKE:-0})"' EXIT

# input preflight (fail fast, BEFORE any GPU work)
[ -f "$WEBSHOP_SCOUT_CONFIG" ] || { echo "FATAL: scout config missing: $WEBSHOP_SCOUT_CONFIG"; exit 1; }
[ -f "$WEBSHOP_SCOUT_TASKS" ] || { echo "FATAL: frozen scout task list missing: $WEBSHOP_SCOUT_TASKS (run scripts/freeze_webshop_scout_tasks.py first)"; exit 1; }
[ -f "$WEBSHOP_SCOUT_BANK/manifest.json" ] || { echo "FATAL: minimal bank missing manifest.json: $WEBSHOP_SCOUT_BANK"; exit 1; }
[ -f "$RSI_ROOT/scripts/collect_round_probe_prefixes.py" ] || { echo "FATAL: scripts/collect_round_probe_prefixes.py missing"; exit 1; }
# scout task list digest + provenance assert (frozen artifact, not regenerable here):
# recompute the digest from the payload and require internal consistency; the
# expected size comes from WEBSHOP_SCOUT_EXPECT_N (per-pool, set by submit).
python3 - "$WEBSHOP_SCOUT_TASKS" "$ROUND_SCOUT_EXPECT_N" <<'PY'
import hashlib, json, sys
path, expect_n = sys.argv[1], int(sys.argv[2])
p = json.load(open(path))
assert p.get("schema") == "webshop_scout_tasks_v1", p.get("schema")
assert p.get("excluded_panels") == ["probe_dev", "decision_dev", "search_dev"]
stored = p.pop("digest")
recomputed = hashlib.sha256(json.dumps(p, sort_keys=True, default=str).encode()).hexdigest()
assert stored == recomputed, f"scout task list digest mismatch: stored={stored[:16]} recomputed={recomputed[:16]}"
assert p.get("n_tasks") == expect_n, f"n_tasks {p.get('n_tasks')} != expected {expect_n}"
print(f"  scout tasks ok: digest={stored[:16]} role={p.get('scout_role')} n={p['n_tasks']} pool={p['pool_size']}")
PY

echo "== dep preflight (E1-webshop r12-proven block, copied verbatim from entry_round_probe_webshop9B_8gpu_20261203_r1.sh) =="
python - <<'PY'
import importlib, importlib.util, os, site, subprocess, sys
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
MIN_GPUS = 8

def pip(*args, limit=900):
    print("pip", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR, *args], timeout=limit)
    return r.returncode

# torch/transformers install guard FIRST (fresh nodes ship without torch —
# need-loop order is load-bearing; GPU gate comes only AFTER the guard).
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
# Domain deps: WebShop engine chain (eval r12-proven block; torch/transformers
# re-pinned INSIDE the chain — pip resolver must not drift torch to cu13x).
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
# spacy model: unpack staged tgz (cluster egress can't reach the model CDN)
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
# web_agent_site: unpack the pure-Python tree into site-packages (r12-proven)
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
# package-external data trees symlinked BASE_DIR-relative (hfenw r6 / n2bxo r7)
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
# web_agent_site import chain instantiates OpenAI SDK at import time —
# placeholder key only lets the import pass (scout is fully offline).
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"

mkdir -p "$WEBSHOP_SCOUT_OUT_ROOT"
SCOUT_LOG="$WEBSHOP_SCOUT_OUT_ROOT/scout_entry.log"

main() {
  set -euo pipefail   # pipeline subshell inherits the outer set +e; re-arm here

  echo "== STAGE 0: data prepare / validate (collector loads the frozen split; split manifest is authoritative) =="
  python3 -m rsi.cli data prepare --config "$WEBSHOP_SCOUT_CONFIG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', d['domains']['webshop'])"
  python3 -m rsi.cli data validate --config "$WEBSHOP_SCOUT_CONFIG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

  echo "== STAGE SCOUT: minimal-bank episodes, ${SHARDS} shards x 1 GPU (seed $SEED, max-episodes/shard slice) =="
  _rows() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
  pids=()
  for i in $(seq 0 $((SHARDS - 1))); do
    SUM="$WEBSHOP_SCOUT_OUT_ROOT/shard_${i}_summary.jsonl"
    # expected rows for this shard = min(len(slice), MAX_EP); slice = all[i::8]
    EXP=$(python3 -c "
import json
ids = json.load(open('$WEBSHOP_SCOUT_TASKS'))
ids = ids['task_ids'] if isinstance(ids, dict) else ids
print(min(len(ids[$i::$SHARDS]), $MAX_EP))
")
    if [ "$(_rows "$SUM")" -eq "$EXP" ] && [ "$EXP" -gt 0 ]; then
      echo "  SKIP shard $i: summary complete ($EXP rows)"
      continue
    fi
    echo "  shard $i -> cuda:$i ($EXP episodes)"
    python3 scripts/collect_round_probe_prefixes.py \
      --config "$WEBSHOP_SCOUT_CONFIG" \
      --bank "$WEBSHOP_SCOUT_BANK" \
      --tasks-json "$WEBSHOP_SCOUT_TASKS" \
      --shard "$i" --n-shards "$SHARDS" \
      --device "cuda:$i" \
      --seed "$SEED" \
      --max-episodes "$MAX_EP" \
      --seed-namespace roundb-webshop-scout \
      --out "$WEBSHOP_SCOUT_OUT_ROOT/shard_${i}_prefixes.jsonl" \
      --summary-out "$SUM" \
      > "$WEBSHOP_SCOUT_OUT_ROOT/shard_${i}.log" 2>&1 &
    pids+=($!)
  done
  RC_TOTAL=0
  for p in "${pids[@]}"; do wait "$p" || RC_TOTAL=1; done
  [ "$RC_TOTAL" = "0" ] || { echo "FATAL: at least one scout shard failed (see shard_*.log)"; exit 1; }
  grep -h "^\[collect\]" "$WEBSHOP_SCOUT_OUT_ROOT"/shard_*.log | sed 's/^/  /' || true

  echo "== STAGE MERGE: merged summary + finish-prone hard-set freeze =="
  python3 - "$WEBSHOP_SCOUT_OUT_ROOT" "$WEBSHOP_SCOUT_TASKS" "$WEBSHOP_SCOUT_HARDSET" "$SHARDS" "$MAX_EP" <<'PY'
import glob, json, sys
out_root, tasks_path, hardset_path, n_shards, max_ep = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))

rows = []
for f in sorted(glob.glob(f"{out_root}/shard_*_summary.jsonl")):
    rows.extend(json.loads(l) for l in open(f, encoding="utf-8") if l.strip())
tasks_payload = json.load(open(tasks_path))
all_ids = tasks_payload["task_ids"]
seen = {r["task_id"] for r in rows}
# expected scope = what THIS run actually scheduled: shard i runs
# all_ids[i::n_shards][:max_ep] (mirrors the collector's slice-then-cap) —
# in smoke that is 1 task per shard, NOT all 64.
expected = []
for i in range(n_shards):
    expected.extend(all_ids[i::n_shards][:max_ep])
missing = [t for t in expected if t not in seen]
assert not missing, f"FATAL: {len(missing)} scheduled scout tasks missing summaries: {missing[:5]}"
assert len(seen) == len(expected), f"unexpected extra summaries: {len(seen)} vs {len(expected)}"

n_eps = len(rows)
n_purchased = sum(1 for r in rows if r["purchased"])
n_finish = sum(1 for r in rows if r["ended_by_finish"])
n_other = n_eps - n_purchased - n_finish
n_truth_missing = sum(1 for r in rows if r.get("artifact_truth_missing"))
hard = sorted(r["task_id"] for r in rows if r["ended_by_finish"])
other_unpurchased = sorted(r["task_id"] for r in rows if not r["purchased"] and not r["ended_by_finish"])
avg_dec = round(sum(r["n_decisions"] for r in rows) / max(n_eps, 1), 2)

# provenance from the shard prefix records themselves
bank_digest = manifest_digest = None
_pref = sorted(glob.glob(f"{out_root}/shard_0_prefixes.jsonl"))
if _pref:
    first = open(_pref[0], encoding="utf-8").readline()
    if first.strip():
        rec = json.loads(first)
        bank_digest, manifest_digest = rec.get("bank_digest"), rec.get("manifest_digest")

payload = {
    # schema v2 (doc iteration 16): summary rows are truth-based (collector
    # reads bought from the official final_artifact.json; ended_by_finish =
    # executed Finish on the trace) — the v1 detector was doubly blind.
    "schema": "webshop_probe_v2_hardset_v2",
    "purpose": "probe v2 finish-prone hard-task set (pre-registered doc iteration 9; truth-based detection doc iteration 16)",
    "scout_tasks_digest": tasks_payload["digest"],
    "scout_bank_digest": bank_digest,
    "scout_manifest_digest": manifest_digest,
    "scout_seed": 42,
    "stats": {
        "episodes": n_eps,
        "purchased_truth": n_purchased,
        "finish_ended": n_finish,
        "other_unpurchased": n_other,
        "artifact_truth_missing": n_truth_missing,
        "avg_decisions": avg_dec,
    },
    # PRIMARY set for v2 collection: minimal bank ended the episode by a Finish
    # action without a purchase = finish-prone hard tasks (W1's behavior pool).
    "hard_task_ids": hard,
    "finish_ended_task_ids": hard,
    "other_unpurchased_task_ids": other_unpurchased,
}
assert n_truth_missing == 0, f"FATAL: {n_truth_missing} episodes could not read artifact truth"
json.dump(payload, open(hardset_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
json.dump(rows, open(f"{out_root}/scout_summary.jsonl", "w", encoding="utf-8"),
          ensure_ascii=False)
print(f"  scout: episodes={n_eps} purchased={n_purchased} ended_by_finish={n_finish} other_unpurchased={n_other} avg_decisions={avg_dec}")
print(f"  hard set (ended_by_finish, PRIMARY for v2): {len(hard)} tasks")
print(f"  other unpurchased (recorded, secondary): {len(other_unpurchased)} tasks")
print(f"  hardset frozen: {hardset_path}")
PY
  ls -la "$WEBSHOP_SCOUT_OUT_ROOT"
  echo "SCOUT COMPLETE: hardset=$WEBSHOP_SCOUT_HARDSET"
}

# full-entry log tee
set +e
main 2>&1 | tee "$SCOUT_LOG"
RC=${PIPESTATUS[0]}
set -e
step "scout pipeline rc=$RC (log: $SCOUT_LOG)"
[ "$RC" = "0" ] || { echo "FATAL: scout entry failed rc=$RC"; exit 1; }
step "round B scout entry COMPLETE (webshop27b, smoke=${ROUND_SCOUT_SMOKE:-0})"
exit 0
