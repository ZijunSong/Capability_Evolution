#!/usr/bin/env bash
# 2026-12-01 r2 ONLYRL derivative of entry_trained_zero_eval_webshop_27B_8gpu_20261129_r1.sh:
# evaluates the Only-RL ablation merged model (adapter ccf7a567..., runtime policy
# 6e3a20dd..., opt 142/142). Diffs vs r1: MERGED_JFS / MODEL_LOCAL / CAMPAIGN point to
# the onlyrl artifacts; identity gates ALSO exclude the t3am merged policy 870e4d4c
# (catches wrong-arm staging); RSI_MERGE_* env exported so any failover merge folds the
# onlyrl adapter (merge normally skipped: DONE already present upstream). All proven
# postmortem chains inherited verbatim from r1.
# Original r1 header: merge the
# HarnessOPD 1-epoch adapter (step_0143, rank=32 alpha=64, policy 5cddb453,
# adapter digest 49e327af) into the Qwen3.5-27B base weights, then run the
# ZERO arm (minimal harness + empty bank) x ONE seed per job — user directive
# 2026-11-29: three eval groups in parallel ASAP; pre-train zero/all are
# already formal (icxb8+job2 8/8, ΔH +0.59pp), so only the trained-zero side
# needs compute. Seeds 17/42/123 mirror the 9B trained-eval caliber
# (entry_trained_eval_webshop_9B_8gpu_20261126_r1: 3 zero arms, 0.6325 mean).
# Three CloudML jobs run the SAME core entry with SEED=17/42/123 (disjoint);
# arms_done.json (atomic-replace, proven across the icxb8/job2 pair) prevents
# duplicate arms on retry. Merge ownership: ONLY the s17 job merges (others
# poll JuiceFS DONE up to 150 min, then FAILOVER — run the merge themselves).
# r1 (11-29 yyksi ENOSPC postmortem): waiters no longer pre-stage the 52G base
# (skip when DONE exists); the merge script frees base staging before saving;
# the eval staging never coexists with base/merge output on pod /tmp. Merge
# gates are the 9B-proven triple (weight-fold exactness / determinism /
# merge-vs-runtime argmax>=0.90) via merge_t3am_webshop_adapter_27b.py.
# Proven postmortem chain inherited verbatim from the 27B baseline entry
# (r9/xmccl-r2/zdwjq/rrijb/zuoee r8/r9): set -e fatal stages, fresh-process
# import probe, packaging>=23 before spacy, big-pip 3600s, absolute split
# manifest, isolated campaign eval_trained_webshop_27b_20261129,
# OPENAI_API_KEY export, nonzero==0 hard gate, per-arm resume.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
BASE_SRC=/mnt/songzijun/models/Qwen3.5-27B
MERGED_JFS=/mnt/songzijun/models/Qwen3.5-27B-t3am-webshop-onlyrl-merged
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B-t3am-webshop-onlyrl-merged
MERGE_SCRIPT=$RSI_ROOT/scripts/merge_t3am_webshop_adapter_27b.py
# failover safety (normally dead code: DONE exists upstream): if THIS job ever
# runs the merge itself, it MUST fold the onlyrl adapter into the onlyrl output
# with the onlyrl identity — never the t3am defaults.
export RSI_MERGE_ADAPTER="$RSI_ROOT/runs/harnessopd_adv_webshop_27b_s17_t3am_1ep_onlyrl/train/export/adapter.pt"
export RSI_MERGE_OUT=/mnt/songzijun/models/Qwen3.5-27B-t3am-webshop-onlyrl-merged
export RSI_MERGE_ADAPTER_DIGEST=ccf7a5676575996772a9c76c83ae21801f136b837d40c2c9a0a2adf9e9969801
export RSI_MERGE_TRAIN_RUN="harnessopd_adv_webshop_27b_s17_t3am_1ep_onlyrl step_0142 (1 epoch, 142 opt steps)"
export RSI_MERGE_POLICY_ID=6e3a20dd64e920a0a0d3c94c2b9c4b8385ee66942e5da6933a2dfc1628cf3742
CAMPAIGN=eval_trained_onlyrl_webshop_27b_20261130
RUNTIME_CFG=/tmp/rsi_trained_eval_27b_cfg.yaml
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

SEED="${SEED:?SEED env must be set by the job wrapper (17/42/123)}"
case "$SEED" in 17|42|123) ;; *) echo "[FATAL] bad SEED=$SEED"; exit 1;; esac

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
# keepalive: qgyku/lhvik/yyksi-2 vanished during long silent phases — keep
# the job log emitting every 60s through staging / JFS loads / save / copy.
( while true; do echo "[keepalive] $(date '+%m-%d %H:%M:%S') entry alive"; sleep 60; done ) &
KEEPALIVE_PID=$!
trap '_rc=$?; kill "$KEEPALIVE_PID" 2>/dev/null; step "EXIT rc=$_rc line=$LINENO (27b trained zero eval s$SEED)"' EXIT

echo "== dep preflight (27B baseline-proven block, verbatim) =="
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
    # s123-ipaxs-2 postmortem (11-29 11:17): block-1 torch download timed out
    # at exactly 3600s on a slow-mirror node (~1.5MB/s, 53min needed).  2x
    # that budget — s17-yyksi-1 passed the same block with 7min to spare.
    pip(*need, limit=7200)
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
    "torch==2.10.0", "transformers==5.17.0", limit=3600)
    # s123-ipaxs postmortem (11-29 09:52): the big --ignore-installed block
    # kept the zdwjq-era 900s limit while three parallel jobs pulled from the
    # same mirror on a cold node — TimeoutExpired after exactly 900s. Same
    # medicine as zdwjq: raise to 3600s. Running s17/s42 jobs are unaffected
    # (they exec the /tmp copy made before this edit); s123's platform retry
    # re-copies the entry and picks this up.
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
print("TRAINED27B_DEPS_OK", flush=True)
PY

echo "== merge ownership (s17 owns merge; s42/s123 wait for DONE, failover after 150min) =="
NEED_MERGE=1
if [ -f "$MERGED_JFS/DONE" ]; then
  step "merged dir already exists on JuiceFS with DONE — reuse"
  NEED_MERGE=0
elif [ "$SEED" != "17" ]; then
  step "s$SEED waits for s17's merge on JuiceFS (poll 60s, max 150min; failover: merge itself if budget expires)"
  for i in $(seq 1 150); do
    if [ -f "$MERGED_JFS/DONE" ]; then break; fi
    sleep 60
  done
  if [ -f "$MERGED_JFS/DONE" ]; then
    step "merge DONE appeared — proceeding"
    NEED_MERGE=0
  else
    # s17-yyksi postmortem (11-29): the merge owner died at save_pretrained
    # with ENOSPC — base staging (52G) + merged output (52G) cannot co-reside
    # on pod /tmp.  Waiting jobs must not cascade-fail when the owner dies:
    # failover = stage the base locally and run the merge here.  The merge
    # script itself now frees the staging before saving (r1 redesign).  Two
    # concurrent merges write identical content (deterministic math) and
    # every consumer gates on MERGE_MANIFEST, so interleaved overwrite is
    # benign.
    step "DONE not present after 150min — FAILOVER: s$SEED runs the merge itself"
  fi
fi

if [ "$NEED_MERGE" = "1" ]; then
  # r2: NO local base staging — the merge script reads base straight from
  # JuiceFS (yyksi r1/r2 postmortems: pod /tmp cannot hold base+merged, and
  # transformers' safetensors mmaps keep rm-ed base blocks alive anyway).
  python3 "$MERGE_SCRIPT"
  python3 -c "assert open('$MERGED_JFS/DONE').read().strip()=='ok', 'DONE sentinel missing'; print('  merge DONE verified')"
fi

# disk hygiene (s17 r1 postmortem): the merged-model eval staging must never
# coexist with base staging or the merge output — 52G+52G blew up pod /tmp.
rm -rf /tmp/rsi_merge_base /tmp/rsi_merge_out

echo "== stage merged model to /tmp for eval =="
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$(dirname "$MODEL_LOCAL")"
  cp -r "$MERGED_JFS/." "$MODEL_LOCAL/"
fi
python3 - <<'PY'
import os
for f in ("config.json", "MERGE_MANIFEST.json"):
    p = f"/tmp/rsi_models/Qwen3.5-27B-t3am-webshop-onlyrl-merged/{f}"
    assert os.path.isfile(p) and os.path.getsize(p) > 0, f"missing {p}"
mm = __import__("json").load(open("/tmp/rsi_models/Qwen3.5-27B-t3am-webshop-onlyrl-merged/MERGE_MANIFEST.json"))
eq = mm.get("equivalence", {})
print("MERGE_MANIFEST ok:", mm.get("rank"), mm.get("alpha"), "equiv:", eq.get("protocol"))
assert eq.get("protocol") == "r3_weight_exact+e2e", "merge manifest missing r3 equivalence block"
assert eq.get("fold_exact_violations") == 0, "weight-level fold exactness failed"
assert eq.get("merge_error_vs_runtime_lora", 1) <= eq.get("gate", 0.5), "e2e merge error above gate"
assert eq.get("argmax_agreement", 0) >= 0.90, "argmax tripwire below 90%"
print("MODEL_STAGED_OK")
PY

echo "== runtime config (dedicated 27B trained campaign) =="
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/rsi_webshop_react_27b_v3.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "$CAMPAIGN"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
# rrijb postmortem: absolute JuiceFS path so the authoritative-reuse (frozen)
# branch hits on every pod — same frozen manifest as the 27B baseline
# (webshop splits are goal/asin-keyed, model-agnostic).
cfg["suite"]["split_manifest"] = "$RSI_ROOT/data/splits/eval_h0_webshop_qwen35_9b.json"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"])
PY

python3 -m rsi.cli data prepare --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen')"
python3 -m rsi.cli data validate --config $RUNTIME_CFG | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

export RSI_WEBSHOP_FULL_ALLOW=1
# zuoee r8 postmortem: WebAgentTextEnv's import chain requires OPENAI_API_KEY.
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
export RSI_PANEL_WORKERS=8
unset RSI_POLICY_ADAPTER   # weights are merged; no runtime injection

# per-arm resume bookkeeping (atomic-replace, proven across icxb8/job2 pair)
arm_done() {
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
arm_mark() {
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

NAME="trained_zero_s$SEED"
if arm_done "$NAME"; then
  step "-- arm $NAME already collected (resume skip) --"
else
  step "-- arm $NAME: H0 minimal + empty bank, seed $SEED (MERGED 27B model) --"
  T0=$(date +%s)
  python3 -m rsi.cli eval --config $RUNTIME_CFG --harness minimal --seed "$SEED" \
    --split final_test 2>&1 | tee "/tmp/27b_${NAME}.log" | tail -4
  T1=$(date +%s)
  echo "  arm $NAME wall $((T1-T0))s"
  EVALF=$(EVAL_DIR="$RSI_ROOT/runs/$CAMPAIGN/eval/" python3 - "$SEED" <<'PY'
import json, glob, os, sys
seed = sys.argv[1]
base = os.environ["EVAL_DIR"]
rows = []
for fp in glob.glob(base + "eval_final_test_*.json"):
    d = json.load(open(fp))
    if d.get("seed") != int(seed):
        continue
    if d.get("harness") != "minimal":
        continue
    rows.append((os.path.getmtime(fp), fp, str(d.get("policy_digest") or "")[:16]))
rows.sort(reverse=True)
if not rows:
    sys.exit(f"[FATAL] no eval JSON found for trained_zero_s{seed}")
print(rows[0][1])
PY
)
  echo "  eval file: $EVALF"
  # sanity + identity gate BEFORE mark (gate-failed arm stays unmarked so a
  # CloudML retry re-runs it). Trained 27B is expected well above the 0.3253
  # zero baseline; thresholds stay env-break tripwires (zuoee r8/r9), not
  # model-quality gates.
  EVAL_DIR="$RSI_ROOT/runs/$CAMPAIGN/eval/" python3 - "$EVALF" <<'PY'
import json, os, sys
d = json.load(open(sys.argv[1]))
r = d.get("result", d)
dom = r.get("suite", {}).get("domains", [])[0]
pt = dom.get("per_task", {})
n, score = dom.get("n"), dom.get("score", 0)
nz = sum(1 for v in pt.values() if v > 0)
pd = str(d.get("policy_digest") or "")
print(f"[SANITY] n={n} score={score:.4f} nonzero={nz} policy={pd[:16]}")
assert n == 500, f"[FATAL] sanity: n={n} != 500 (panel/env broken)"
assert nz >= 25, f"[FATAL] sanity: nonzero={nz} < 25/500 — env broken (fake green), not a weak model"
assert score >= 0.05, f"[FATAL] sanity: score={score} < 0.05 — env broken (fake green), not a weak model"
sk = r.get("skipped_domains", {})
assert not sk, f"[FATAL] sanity: skipped_domains={sk}"
assert not pd.startswith("944c658da474face"), (
    f"[FATAL] identity: policy_digest {pd[:16]} is the BASE 27B policy — merged model not used")
assert not pd.startswith("870e4d4c"), (
    f"[FATAL] identity: policy_digest {pd[:16]} is the T3AM merged policy — onlyrl merged model not used")
print("[SANITY] arm PASS (n=500, nonzero>=25, score>=0.05, policy != base, != t3am)")
PY
  arm_mark "$NAME" "$EVALF"
fi

echo "== trained-zero eval done; per-job partial summary + HARD GATE =="
EVAL_DIR="$RSI_ROOT/runs/$CAMPAIGN/eval/" SUMMARY_OUT="$RSI_ROOT/runs/$CAMPAIGN/trained_summary_s$SEED.json" python3 - <<'PY'
import json, glob, os, sys
base = os.environ["EVAL_DIR"]
seed = int(os.environ["SEED"])
rows = []
for fp in sorted(glob.glob(base + "eval_final_test_*.json")):
    d = json.load(open(fp))
    if d.get("seed") != seed or d.get("harness") != "minimal":
        continue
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
if len(rows) < 1:
    sys.exit(f"[FATAL] 27B trained gate FAILED: seed {seed} has {len(rows)} rows")
if any((r_["n"] or 0) == 0 for r_ in rows):
    sys.exit("[FATAL] 27B trained gate FAILED: some rows have n_tasks=0")
for r_ in rows:
    if r_["nonzero"] == 0:
        sys.exit(f"[FATAL] 27B trained gate FAILED: seed {r_['seed']} nonzero=0/{r_['n']} — env broken")
if any(not r_["bank"].startswith("1beba6d6") for r_ in rows):
    sys.exit("[FATAL] identity gate: minimal arm does not carry the empty-bank digest 1beba6d6")
if any(r_["policy_digest"].startswith("944c658da474face") for r_ in rows):
    sys.exit("[FATAL] identity gate: policy_digest is the BASE 27B policy — merged model not used")
if any(r_["policy_digest"].startswith("870e4d4c") for r_ in rows):
    sys.exit("[FATAL] identity gate: policy_digest is the T3AM merged policy — onlyrl merged model not used")
pols = set(r_["policy_digest"] for r_ in rows)
if len(pols) != 1:
    sys.exit(f"[FATAL] identity gate: policy digests differ: {pols}")
print(f"[GATE] 27B trained zero eval PASS: seed {seed} row, n>0, nonzero>0, identity trained-merged")
PY
step "trained zero eval END"
