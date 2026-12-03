# job2 variant of r1: seed subset {123,2024} for 2-node parallel eval.
# Coordination: shared arms_done.json (per-arm re-read); disjoint seeds => no
# duplicate arms. Timing margins assume job2 node by ~20:00; else stop job2.
#!/usr/bin/env bash
# RSI webshop BASELINE harness eval for Qwen3.5-27B (2026-11-27): zero (empty
# bank) + all (27B champion bank 0f84b107, e1-era formal r12/wlesk gen1
# champion 1e6cec65, single component goal_constraint_tracker) arms on the
# official final_test 500-goal panel, seeds 17/42/123/2024 — the 27B replica
# of the 9B ckwo9 protocol (zero 0.2282 / all 0.4784), completing the
# "harness self-evolution" milestone for the 27B pipeline (A/B of the four-
# grid) before any HarnessOPD training on 27B.
# Bank integrity is verified at entry start (digest recomputation, torch-free).
# Fixes inherited verbatim from the r9/xmccl-r2-proven chain: set -e fatal
# stages (hipmg), fresh-process import probe (rosyp), packaging>=23 before
# spacy (3vrhr), big-pip limit 3600s (zdwjq cold node), absolute split
# manifest (rrijb), isolated campaign dir eval_baseline_webshop_27b_20261127
# (11-22 overwrite), OPENAI_API_KEY export (zuoee r8), nonzero==0 hard gate
# (zuoee r9). NEW for 27B: RSI_PANEL_WORKERS=8 (eval has no proposer — use
# all 8 GPUs, e1-era 27B H0 eval precedent), per-arm resume via arms_done.json
# (CloudML retry / elastic restart never re-runs a collected arm), first-arm
# sanity gate (n=500 & nonzero>=25 & score>=0.05) so a broken env dies after
# ONE arm instead of eight.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
CHAMPION_BANK=$RSI_ROOT/runs/e1_webshop_27b_r12/candidates/1e6cec6576bf3d318f1f6695a79a3fbb4228959feaebc828bd5ddb1641ef08da/bank
CAMPAIGN=eval_baseline_webshop_27b_20261127
RUNTIME_CFG=/tmp/rsi_baseline_eval_27b_cfg.yaml
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (27b baseline eval)"' EXIT

echo "== bank preflight (torch-free, fail fast before any GPU spend) =="
test -f "$CHAMPION_BANK/manifest.json" || { echo "[FATAL] 27B champion bank manifest missing: $CHAMPION_BANK"; exit 1; }
python3 - <<PY
import sys
sys.path.insert(0, "$RSI_ROOT/src")
from rsi.harness.loader import load_bank_ref
bank = load_bank_ref("$CHAMPION_BANK")
expected = "0f84b1072fe3f02d2ffa6cb6fb617ac68c52f2d637683b63d079783d9f62128d"
print("bank digest:", bank.bank_digest)
assert bank.bank_digest == expected, f"bank digest MISMATCH: {bank.bank_digest} != {expected}"
comps = [c.manifest.id for c in bank.components]
assert comps == ["goal_constraint_tracker"], f"unexpected components: {comps}"
print("BANK_OK: 1 component", comps)
PY

echo "== dep preflight (r9/xmccl-r2 proven block) =="
python3 - <<'PY'
import importlib, subprocess, sys, os, site
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
def pip(*args, limit=900):
    print("pip", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR, *args], timeout=limit)
    return r.returncode
pip("--upgrade", "packaging>=23", limit=300)
TORCH_PIN = "torch==2.10.0"; TF_PIN = "transformers==5.17.0"; MIN_GPUS = 8
need = []
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy"), ("torch", TORCH_PIN), ("transformers", TF_PIN)):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    # zdwjq postmortem: cold node + multi-GB torch/transformers download blew
    # the default 900s subprocess timeout on BOTH retries — raise to 3600s.
    pip(*need, limit=3600)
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
import os as _os
if not _os.path.isfile("/mnt/songzijun/datasets/webshop/frozen_goals.json"):
    sys.exit("[FATAL] webshop frozen goals missing")
pip("--ignore-installed", "beautifulsoup4", "thefuzz", "spacy", "flask",
    "pyserini==2.0.0", "rank_bm25==0.2.2", "rich", "tqdm", "gym==0.26.2",
    "emoji", "unidecode", "nltk", "selenium",
    "torch==2.10.0", "transformers==5.17.0", limit=900)
SP_DIR = site.getsitepackages()[0]
DEPS_TGZ = "/mnt/songzijun/datasets/webshop/_deps/cleantext-1.1.4-sitepkg.tgz"
if _os.path.isfile(DEPS_TGZ):
    import tarfile
    with tarfile.open(DEPS_TGZ) as tf:
        tf.extractall(SP_DIR)
else:
    sys.exit(f"[FATAL] cleantext tgz missing: {DEPS_TGZ}")
import subprocess as _sp
_chk = _sp.run([sys.executable, "-c",
    "import bs4, thefuzz, spacy, cleantext, rank_bm25; print('spacy', spacy.__version__)"],
    capture_output=True, text=True, timeout=300)
if _chk.returncode != 0:
    sys.exit(f"[FATAL] fresh-process dep import failed: {_chk.stderr.strip()[-500:]}")
print("fresh-process dep import OK:", _chk.stdout.strip(), flush=True)
import bs4, thefuzz, spacy, cleantext, rank_bm25  # noqa
try:
    spacy.load("en_core_web_sm")
except Exception:
    import glob
    cand = sorted(glob.glob("/mnt/songzijun/datasets/webshop/_deps/en_core_web_sm-*.tgz"))
    if not cand:
        sys.exit("[FATAL] spacy model unavailable and no _deps tgz")
    import tarfile
    with tarfile.open(cand[-1]) as tf:
        tf.extractall(SP_DIR)
    spacy.load("en_core_web_sm")
try:
    import web_agent_site  # noqa
except ImportError:
    WS_ROOT = "/mnt/songzijun/datasets/webshop"
    import tarfile
    with tarfile.open("/tmp/web_agent_site_src.tar.gz", "w:gz") as tf:
        tf.add(_os.path.join(WS_ROOT, "web_agent_site"), arcname="web_agent_site")
    with tarfile.open("/tmp/web_agent_site_src.tar.gz") as tf:
        tf.extractall(SP_DIR)
    _chk2 = _sp.run([sys.executable, "-c", "import web_agent_site"], capture_output=True)
    if _chk2.returncode != 0:
        sys.exit("[FATAL] web_agent_site unimportable after install")
for _name in ("search_engine", "data"):
    _dst = _os.path.join(SP_DIR, _name)
    if not _os.path.exists(_dst):
        _os.symlink(_os.path.join("/mnt/songzijun/datasets/webshop", _name), _dst)
find_so = _sp.run(["bash", "-c", "find /usr/lib/jvm -name libjvm.so 2>/dev/null | head -1"],
                  capture_output=True, text=True)
if find_so.stdout.strip():
    _os.environ.setdefault("JVM_PATH", find_so.stdout.strip())
print("BASELINE27B_DEPS_OK", flush=True)
PY

echo "== model pre-copy (27B, 52GB) =="
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"
test -f "$MODEL_LOCAL/config.json" || { echo "[FATAL] 27B model staging failed"; exit 1; }

echo "== runtime config (dedicated 27B baseline campaign) =="
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_webshop_react_27b_v3.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
# rrijb postmortem: absolute JuiceFS path so the authoritative-reuse (frozen)
# branch hits on every pod — same frozen manifest as the 9B ckwo9 baseline
# (webshop splits are goal/asin-keyed, model-agnostic).
cfg["suite"]["split_manifest"] = "$RSI_ROOT/data/splits/eval_h0_webshop_qwen35_9b.json"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"])
PY

python3 -m rsi.cli data prepare --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen')"
python3 -m rsi.cli data validate --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

export RSI_WEBSHOP_FULL_ALLOW=1
# zuoee r8 postmortem: WebAgentTextEnv's import chain requires OPENAI_API_KEY;
# dropping this export fake-greens the whole panel with task_error zeros.
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
export RSI_PANEL_WORKERS=8

# per-arm resume bookkeeping: completed arms are recorded with their eval
# filename in arms_done.json; a retried/restarted entry skips them.
arm_done() {  # arm_done <name> -> rc0 if already collected
  python3 - "$1" <<'PY'
import json, os, sys
name = sys.argv[1]
path = os.environ.get("ARMS_DONE", "")
if not os.path.isfile(path):
    sys.exit(1)
try:
    done = json.load(open(path))
except Exception:
    sys.exit(1)
sys.exit(0 if name in done else 1)
PY
}
arm_mark() {  # arm_mark <name> <evalfile>
  ARMS_DONE="$RSI_ROOT/runs/$CAMPAIGN/arms_done.json" python3 - "$1" "$2" <<'PY'
import json, os, sys
name, evalfile = sys.argv[1], sys.argv[2]
path = os.environ["ARMS_DONE"]
os.makedirs(os.path.dirname(path), exist_ok=True)
done = {}
if os.path.isfile(path):
    try:
        done = json.load(open(path))
    except Exception:
        done = {}
done[name] = evalfile
tmp = path + ".tmp"
json.dump(done, open(tmp, "w"), indent=1, sort_keys=True)
os.replace(tmp, path)
print("  marked:", name, "->", evalfile)
PY
}
export ARMS_DONE="$RSI_ROOT/runs/$CAMPAIGN/arms_done.json"

run_arm() {  # run_arm <name> <harness-args...>
  local NAME="$1"; shift
  if arm_done "$NAME"; then
    step "-- arm $NAME already collected (resume skip) --"
    return 0
  fi
  step "-- arm $NAME: $* --"
  local T0=$(date +%s)
  python3 -m rsi.cli eval --config $RUNTIME_CFG "$@" --split final_test \
    2>&1 | tee "/tmp/27b_${NAME}.log" | tail -4
  local T1=$(date +%s)
  echo "  arm $NAME wall $((T1-T0))s"
  # locate this arm's eval JSON (newest file for its harness+seed)
  local EVALF
  EVALF=$(EVAL_DIR="$RSI_ROOT/runs/$CAMPAIGN/eval/" python3 - "$NAME" "$@" <<'PY'
import json, glob, os, sys
name = sys.argv[1]
args = sys.argv[2:]
harness = args[args.index("--harness") + 1]
seed = args[args.index("--seed") + 1]
base = os.environ.get("EVAL_DIR")
rows = []
for fp in glob.glob(base + "eval_final_test_*.json"):
    d = json.load(open(fp))
    if d.get("seed") != int(seed):
        continue
    if harness == "bank" and not str(d.get("bank_digest", "")).startswith("0f84b107"):
        continue
    if harness == "minimal" and d.get("harness") != "minimal":
        continue
    rows.append((os.path.getmtime(fp), fp, d.get("harness"), str(d.get("bank_digest") or "")[:8]))
rows.sort(reverse=True)
if not rows:
    sys.exit(f"[FATAL] no eval JSON found for arm {name}")
print(rows[0][1])
PY
)
  echo "  eval file: $EVALF"
  # NOTE: arm_mark runs AFTER the zero_s17 sanity gate — a gate-failed arm
  # must stay unmarked so a CloudML retry re-runs it instead of skipping.
  if [ "$NAME" = "zero_s123" ]; then  # job2 first arm (gate follows the job)
    # first-arm sanity gate: a broken env fake-greens with score 0 / nonzero 0
    # (zuoee r8). The 27B zero baseline is expected >= the 9B one (0.2266 /
    # 147 nonzero); thresholds far below that are env-break tripwires only.
    EVAL_DIR="$RSI_ROOT/runs/$CAMPAIGN/eval/" python3 - "$EVALF" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = d.get("result", d)
dom = r.get("suite", {}).get("domains", [])[0]
pt = dom.get("per_task", {})
n, score = dom.get("n"), dom.get("score", 0)
nz = sum(1 for v in pt.values() if v > 0)
print(f"[SANITY] n={n} score={score:.4f} nonzero={nz}")
assert n == 500, f"[FATAL] sanity: n={n} != 500 (panel/env broken)"
assert nz >= 25, f"[FATAL] sanity: nonzero={nz} < 25/500 — env broken (fake green), not a weak model"
assert score >= 0.05, f"[FATAL] sanity: score={score} < 0.05 — env broken (fake green), not a weak model"
sk = r.get("skipped_domains", {})
assert not sk, f"[FATAL] sanity: skipped_domains={sk}"
print("[SANITY] first arm PASS (n=500, nonzero>=25, score>=0.05)")
PY
  fi
  arm_mark "$NAME" "$EVALF"
}

# 8 arms, seed-major (zero+all per seed), same seed order as ckwo9.
for SEED in 123 2024; do  # job2 subset: job1 (r1) owns 17/42
  run_arm "zero_s$SEED" --harness minimal --seed "$SEED"
  run_arm "all_s$SEED"  --harness bank --bank "$CHAMPION_BANK" --seed "$SEED"
done

echo "== 27B baseline eval done; collecting + HARD GATE =="
EVAL_DIR="$RSI_ROOT/runs/$CAMPAIGN/eval/" SUMMARY_OUT="$RSI_ROOT/runs/$CAMPAIGN/baseline_summary_job2_partial.json" python3 - <<'PY'
import json, glob, os, sys
base = os.environ["EVAL_DIR"]
rows = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    d = json.load(open(fp))
    r = d.get("result", d)
    for dom in r.get("suite", {}).get("domains", []):
        pt = dom.get("per_task", {})
        rows.append({
            "file": os.path.basename(fp), "harness": d.get("harness"),
            "bank": (d.get("bank_digest") or "")[:8],
            "policy_digest": (d.get("policy_digest") or "")[:16],
            "seed": d.get("seed"),
            "n": dom.get("n"), "score": round(dom.get("score", 0), 4),
            "nonzero": sum(1 for v in pt.values() if v > 0),
        })
out = os.environ["SUMMARY_OUT"]
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(rows, open(out, "w"), indent=1)
for r_ in rows:
    print(r_["harness"], "s%s" % r_["seed"], "score=%.4f" % r_["score"], "nz=%s/%s" % (r_["nonzero"], r_["n"]), r_["policy_digest"])
print("summary:", out)
# hipmg gate: skipped domains must never present as green.
_skipped = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    d = json.load(open(fp))
    for dn, reason in d.get("result", {}).get("skipped_domains", {}).items():
        _skipped.append(f"{os.path.basename(fp)}: {dn}: {str(reason)[:120]}")
if len(rows) < 4:  # job2 subset: 4 arms
    for s_ in _skipped:
        print("[GATE] skipped:", s_)
    sys.exit(f"[FATAL] 27B baseline job2 gate FAILED: {len(rows)}/4 rows (need 4) with {len(_skipped)} skipped domains")
if any((r_["n"] or 0) == 0 for r_ in rows):
    sys.exit("[FATAL] 27B baseline gate FAILED: some rows have n_tasks=0")
# zuoee r9 gate: any all-zero arm = broken env, not a weak model.
for r_ in rows:
    if r_["nonzero"] == 0:
        sys.exit(f"[FATAL] 27B baseline gate FAILED: seed {r_['seed']} arm {r_['harness']} nonzero=0/{r_['n']}")
# identity gates: 4 zero arms (empty bank digest 1beba6d6) + 4 bank arms on
# 0f84b107 (27B champion). zero-arm JSONs carry the empty-bank digest, not "".
z = [r_ for r_ in rows if r_["harness"] == "minimal"]
b = [r_ for r_ in rows if r_["harness"] == "bank"]
if len(z) != 4 or len(b) != 4:
    sys.exit(f"[FATAL] identity gate: minimal={len(z)} bank={len(b)} (need 4/4)")
if any(not r_["bank"].startswith("1beba6d6") for r_ in z):
    sys.exit("[FATAL] identity gate: a minimal arm does not carry the empty-bank digest 1beba6d6")
if any(not r_["bank"].startswith("0f84b107") for r_ in b):
    sys.exit("[FATAL] identity gate: a bank arm does not carry bank 0f84b107")
pols = set(r_["policy_digest"] for r_ in rows)
if len(pols) != 1:
    sys.exit(f"[FATAL] identity gate: policy digests differ across arms: {pols}")
print("[GATE] 27B baseline eval PASS: 8 rows, all n_tasks>0, identity consistent")
# paired deltas (same-seed) for the record.
zs = {r_["seed"]: r_["score"] for r_ in z}
bs = {r_["seed"]: r_["score"] for r_ in b}
for s in sorted(zs):
    print(f"[DELTA] seed {s}: all {bs[s]:.4f} - zero {zs[s]:.4f} = {bs[s]-zs[s]:+.4f}")
PY
step "27B baseline eval END"
