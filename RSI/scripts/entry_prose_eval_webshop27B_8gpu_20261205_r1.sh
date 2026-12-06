#!/usr/bin/env bash
# RSI webshop PROSE-CAP paired eval entry — 27B (line C paired episode-level
# eval, 2026-12-05, doc docs/webshop27b_prose_defect_fix_20261205.md iter 4).
#
# Question: does raising runtime max_new_tokens 512 -> 768 turn the wasted-turn
# halving (regen diagnostic: +13.7pp same-state parse recovery) into an
# OFFICIAL-score gain at episode level, and is the worst-case +50% token cost
# covered by the net gain?
#
# Four arms: minimal harness x {512, 768} x seeds {17, 42} on the OFFICIAL
# final_test 500-goal panel (frozen split manifest eval_h0_webshop_qwen35_9b,
# rrijb).  Paired semantics: per-task seed = seed + task index, identical task
# order across arms; BOTH arms re-run under the SAME driver version (never
# pair against the 2026-11-27 baseline artifacts — driver drift confound).
# The two configs differ in EXACTLY one key (runtime.max_new_tokens), asserted
# by a flattened leaf diff at render time.
#
# Derivation: dep chain + model precopy + OPENAI export + panel workers +
# per-arm resume + first-arm sanity gate copied VERBATIM from
# scripts/entry_baseline_eval_webshop_27B_8gpu_20261127_r1.sh (formal-proven
# chain; zuoee r8/r9, rrijb, hipmg, tkacf lessons embedded).
#
# Secondary metrics are computed OFFLINE from the eval JSONs' per_task.steps
# (parse-failed decision = ERROR event whose observation carries "invalid
# action format" — runtime/loop.py:268 path; minimal harness has no veto /
# finish-block, so every ERROR event with that marker is a wasted generation).
# Zero eval-service changes.
#
# Modes (ONE mode word, rule 8):
#   WEBSHOP_PROSE_EVAL_MODE=smoke   8 tasks/arm (--max-per-domain 4), campaigns
#                                   suffixed _smoke, no score gate.
#   (formal default)                full 500-task panel, 4 arms, first-arm
#                                   sanity gate (n=500 & nonzero>=25 & score>=0.05).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
SRC_CFG=$RSI_ROOT/configs/rsi_webshop_react_27b_v3.yaml
SPLIT_MANIFEST=$RSI_ROOT/data/splits/eval_h0_webshop_qwen35_9b.json
MODE="${WEBSHOP_PROSE_EVAL_MODE:-formal}"   # smoke | formal
case "$MODE" in
  smoke)  SFX="_smoke"; MAXPD_FLAG="--max-per-domain"; MAXPD=8;;
  formal) SFX=""; MAXPD_FLAG=""; MAXPD="";;
  *) echo "FATAL: WEBSHOP_PROSE_EVAL_MODE must be smoke|formal"; exit 1;;
esac
CAMP512="eval_prose_cap512_webshop_27b_20261205${SFX}"
CAMP768="eval_prose_cap768_webshop_27b_20261205${SFX}"
OUTROOT=$RSI_ROOT/runs/eval_prose_cap_webshop_27b_20261205
CFG512=/tmp/rsi_prose_eval_27b_cfg_512.yaml
CFG768=/tmp/rsi_prose_eval_27b_cfg_768.yaml
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (prose-cap eval 27B mode=$MODE)"' EXIT

# input preflight (fail fast, BEFORE any GPU spend)
[ -f "$SRC_CFG" ] || { echo "FATAL: source config missing: $SRC_CFG"; exit 1; }
[ -f "$SPLIT_MANIFEST" ] || { echo "FATAL: frozen split manifest missing: $SPLIT_MANIFEST"; exit 1; }
[ -f "$RSI_ROOT/configs/h0_contract.json" ] || { echo "FATAL: h0 contract missing"; exit 1; }

# ---- dep preflight (r9/xmccl-r2 proven block, verbatim) ----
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
    # zdwjq postmortem: cold node + multi-GB download blew the 900s timeout.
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

# ---- config render: two variants differing in EXACTLY one key ----
# ORDER (rule 14, smoke r1 xwsi4 postmortem): this block imports pyyaml, so it
# must run AFTER the dep preflight installs pyyaml — and BEFORE the 52GB model
# pre-copy so a bad config still fails fast, before any expensive staging.
step "render 512/768 configs + flattened one-key diff assert"
RENDER_DIGests=/tmp/prose_eval_config_digests.json
python3 - <<PY
import yaml, json, hashlib
SRC="$SRC_CFG"; M="$MODEL_LOCAL"; S="$SPLIT_MANIFEST"
C512, C768 = "$CAMP512", "$CAMP768"
base = yaml.safe_load(open(SRC))
base["policy"]["model_path"] = M
base["execution"]["runs_root"] = "$RSI_ROOT/runs"
# rrijb: absolute JuiceFS path so the authoritative-reuse (frozen) branch hits
# on every pod — same frozen manifest as the 11-27 27B baseline (model-agnostic).
base["suite"]["split_manifest"] = S
assert base["runtime"]["max_new_tokens"] == 512, base["runtime"]["max_new_tokens"]
outs = {}
for cap, camp in ((512, C512), (768, C768)):
    c = json.loads(json.dumps(base))   # deep copy, order-preserving
    c["campaign_id"] = camp
    c["runtime"]["max_new_tokens"] = cap
    p = "/tmp/rsi_prose_eval_27b_cfg_%d.yaml" % cap
    yaml.safe_dump(c, open(p, "w"), sort_keys=False, allow_unicode=True)
    # imd18 r3 postmortem: run_eval stamps cfg.digest() = digest_of(canonical_json
    # of the PARSED config) — NOT the file-bytes sha256.  ADOPT/EVALF compare
    # against this digest, so it must be the service-mirrored value (r3 compared
    # file bytes -> 123b087d... vs service 48b39df8... -> every attempt FATAL).
    from rsi.contracts.common import digest_of as _svc_digest
    outs[cap] = {"campaign": camp, "path": p,
                 "config_digest": _svc_digest(yaml.safe_load(open(p)))}
# flattened one-key diff assert: the ONLY differing leaf is runtime.max_new_tokens
def flat(o, pre=""):
    d = {}
    for k, v in o.items():
        kk = pre + "/" + k
        if isinstance(v, dict): d.update(flat(v, kk))
        else: d[kk] = v
    return d
a = flat(yaml.safe_load(open(outs[512]["path"])))
b = flat(yaml.safe_load(open(outs[768]["path"])))
diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
# campaign_id differs BY DESIGN (per-cap campaign dirs isolate artifacts);
# the SAMPLING-IDENTITY diff must be exactly one key.
assert diff == {"/runtime/max_new_tokens", "/campaign_id"}, f"config diff unexpected: {diff}"
assert a["/campaign_id"].replace("cap512", "capX") == b["/campaign_id"].replace("cap768", "capX"), (
    f"campaign ids differ beyond the cap token: {a['/campaign_id']} vs {b['/campaign_id']}")
assert a["/runtime/max_new_tokens"] == 512 and b["/runtime/max_new_tokens"] == 768
assert a["/runtime/temperature"] == 1.0
# v3 baseline config has no explicit top_p — factory default is 1.0
# (factory.py:60); the resolved identity prints top_p=1.0 either way.
assert a.get("/runtime/top_p", 1.0) == 1.0
json.dump(outs, open("$RENDER_DIGests", "w"), indent=1, sort_keys=True)
print("RENDER_OK:", json.dumps(outs, indent=1))
PY

# ---- model pre-copy (27B, 52GB) ----
step "model pre-copy"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"
test -f "$MODEL_LOCAL/config.json" || { echo "[FATAL] 27B model staging failed"; exit 1; }

# ---- data prepare/validate for BOTH campaign configs (frozen reuse hits) ----
step "data prepare + validate (both configs)"
for CFGN in 512 768; do
  CFGP="/tmp/rsi_prose_eval_27b_cfg_${CFGN}.yaml"
  python3 -m rsi.cli data prepare --config "$CFGP" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen (cap $CFGN)')"
  python3 -m rsi.cli data validate --config "$CFGP" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok (cap $CFGN)')"
done

export RSI_WEBSHOP_FULL_ALLOW=1
# zuoee r8 postmortem: WebAgentTextEnv's import chain requires OPENAI_API_KEY;
# dropping this export fake-greens the whole panel with task_error zeros.
export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"
export RSI_PANEL_WORKERS=8

mkdir -p "$OUTROOT"
export ARMS_DONE="$OUTROOT/arms_done.json"

run_arm() {  # run_arm <name> <config-path> <campaign-dir> <expected-config-digest> [-- extra args]
  local NAME="$1"; local CFGP="$2"; local CAMP="$3"; local CFGDIG="$4"; shift 4
  if arm_done "$NAME"; then
    step "-- arm $NAME already collected (resume skip) --"
    return 0
  fi
  # artifact-level idempotency (lbdkd postmortem): the eval filename does NOT
  # carry config_digest, so ANY crash between run_eval's write and arm_mark
  # makes every CloudML retry re-run the whole panel and then die on
  # assert_fresh_eval_dir (5 retries burned on exactly that).  Instead:
  #  - an existing eval JSON with THIS arm's exact identity (seed + harness +
  #    config_digest) is ADOPTED as the arm's artifact (skip the panel);
  #  - same filename identity but a DIFFERENT config_digest = stale/foreign
  #    artifact (older driver / other render) — archived, never re-run over,
  #    never mixed into aggregation.
  local ADOPT RC=0
  ADOPT=$(EVAL_DIR="$RSI_ROOT/runs/$CAMP/eval/" CFGDIG="$CFGDIG" python3 - <<'PY'
import glob, json, os, shutil, sys, time
base, cfgdig = os.environ["EVAL_DIR"], os.environ["CFGDIG"]
adopt = None
for fp in glob.glob(base + "eval_final_test_*.json"):
    if "_stale_cfg_" in os.path.basename(fp):
        continue  # archived = out of play (never adopt, never re-archive)
    try:
        d = json.load(open(fp))
    except Exception:
        continue
    if d.get("harness") != "minimal" or d.get("seed") is None:
        continue
    if d.get("config_digest") == cfgdig:
        cand = (os.path.getmtime(fp), fp)
        if adopt is None or cand > adopt:
            adopt = cand
os.makedirs(base, exist_ok=True)
if adopt is not None:
    print(adopt[1]); sys.exit(0)
# no adoptable artifact — archive stale same-name files (any identity file the
# writer would collide with: final_test_minimal_<bank8>_<seed>_<policy16>) so
# run_eval's exclusive-create never trips on leftovers.
import re
stale = []
for fp in glob.glob(base + "eval_final_test_*.json"):
    if "_stale_cfg_" in os.path.basename(fp):
        continue  # already archived — r3 re-archived archives every retry,
                  # stacking suffixes until the name hit the 255-byte limit (Errno 36)
    try:
        d = json.load(open(fp))
    except Exception:
        stale.append(fp)
    else:
        if d.get("harness") == "minimal" and d.get("config_digest") != cfgdig:
            stale.append(fp)
for fp in stale:
    ts = time.strftime("%Y%m%d_%H%M%S")
    dst = fp.replace(".json", f"_stale_cfg_{cfgdig[:8]}_{ts}.json")
    shutil.move(fp, dst)
    print(f"[ARCHIVE] stale eval artifact moved: {os.path.basename(fp)} -> {os.path.basename(dst)}", file=sys.stderr)
sys.exit(2)
PY
) || RC=$?
  if [ "$RC" -eq 0 ]; then
    step "-- arm $NAME: ADOPTED existing artifact (skip panel) --"
    local EVALF="$ADOPT"
  else
    step "-- arm $NAME (config $CFGP): $* --"
    local T0=$(date +%s)
    python3 -m rsi.cli eval --config "$CFGP" "$@" --split final_test \
      2>&1 | tee "/tmp/prose_eval_${NAME}.log" | tail -4
    local T1=$(date +%s)
    echo "  arm $NAME wall $((T1-T0))s"
    local EVALF
    EVALF=$(EVAL_DIR="$RSI_ROOT/runs/$CAMP/eval/" python3 - "$NAME" "$CFGDIG" <<'PY'
import json, glob, os, sys
name, cfgdig = sys.argv[1], sys.argv[2]
base = os.environ["EVAL_DIR"]
hits = []
for fp in glob.glob(base + "eval_final_test_*.json"):
    if "_stale_cfg_" in os.path.basename(fp):
        continue  # archived artifacts never serve as arm results
    d = json.load(open(fp))
    if d.get("seed") is None or d.get("harness") != "minimal":
        continue
    if d.get("config_digest") != cfgdig:
        continue
    hits.append((os.path.getmtime(fp), fp))
hits.sort(reverse=True)
if not hits:
    sys.exit(f"[FATAL] no eval JSON found for arm {name} (config_digest {cfgdig[:8]})")
print(hits[0][1])
PY
)
    echo "  eval file: $EVALF"
  fi
  # sanity gate on the FIRST arm only: a broken env fake-greens with zeros
  # (zuoee r8). Gate must run BEFORE arm_mark so a failed arm stays unmarked
  # and a CloudML retry re-runs it.
  if [ "$NAME" = "min512_s17" ] || [ "$NAME" = "min512_smoke" ]; then
    EVAL_DIR="$RSI_ROOT/runs/$CAMP/eval/" MODE="$MODE" python3 - "$EVALF" <<'PY'
import json, os, sys
d = json.load(open(sys.argv[1]))
r = d.get("result", d)
dom = r.get("suite", {}).get("domains", [])[0]
def val(v):
    return v.get("value") if isinstance(v, dict) else v
# imd18 r3 postmortem: domains[0].per_task holds PLAIN FLOATS (official per-task
# score); the rich dicts (steps / n_decisions / terminated_reason) live at
# result.per_task.  Read the rich level first, else ndec sums to 0 and the
# structural tripwire false-fires on a perfectly healthy artifact.
pt = r.get("per_task") or dom.get("per_task", {})
n, score = dom.get("n"), dom.get("score", 0)
nz = sum(1 for v in pt.values() if val(v) and val(v) > 0)
sk = r.get("skipped_domains", {})
assert not sk, f"[FATAL] sanity: skipped_domains={sk}"
print(f"[SANITY] n={n} score={score:.4f} nonzero={nz}")
if os.environ["MODE"] == "formal":
    assert n == 500, f"[FATAL] sanity: n={n} != 500 (panel/env broken)"
    assert nz >= 25, f"[FATAL] sanity: nonzero={nz} < 25/500 — env broken (fake green)"
    assert score >= 0.05, f"[FATAL] sanity: score={score} < 0.05 — env broken (fake green)"
else:
    # lbdkd postmortem: nz>=1 on an n=4 draw false-fires (historical truth for
    # g00000-3 is 1/4 nonzero; 0/4 is inside sampling noise).  Smoke uses a
    # STRUCTURAL tripwire instead: episodes actually ran (decisions spent) and
    # the harness didn't fail infrastructurally.
    ndec = sum((e or {}).get("n_decisions", 0) for e in pt.values() if isinstance(e, dict))
    costs = r.get("costs", {})
    assert n == 8, f"[FATAL] smoke sanity: n={n} != 8 (--max-per-domain 8, single domain)"
    assert ndec >= 8, f"[FATAL] smoke sanity: total decisions={ndec} < 8 — episodes never ran (env broken)"
    assert costs.get("infra_failures", 0) == 0 and costs.get("model_failures", 0) == 0, (
        f"[FATAL] smoke sanity: infra/model failures {costs.get('infra_failures')}/{costs.get('model_failures')} — env broken")
mode = os.environ["MODE"]
print(f"[SANITY] first arm PASS ({mode})")
PY
  fi
  arm_mark "$NAME" "$EVALF"
}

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
  ARMS_DONE="$ARMS_DONE" python3 - "$1" "$2" <<'PY'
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

D512=$(python3 -c "import json;print(json.load(open('$RENDER_DIGests'))['512']['config_digest'])")
D768=$(python3 -c "import json;print(json.load(open('$RENDER_DIGests'))['768']['config_digest'])")

if [ "$MODE" = "smoke" ]; then
  run_arm "min512_smoke" "$CFG512" "$CAMP512" "$D512" --harness minimal --seed 17 $MAXPD_FLAG $MAXPD
  run_arm "min768_smoke" "$CFG768" "$CAMP768" "$D768" --harness minimal --seed 17 $MAXPD_FLAG $MAXPD
else
  for SEED in 17 42; do
    run_arm "min512_s$SEED" "$CFG512" "$CAMP512" "$D512" --harness minimal --seed "$SEED"
    run_arm "min768_s$SEED" "$CFG768" "$CAMP768" "$D768" --harness minimal --seed "$SEED"
  done
fi

# ---- aggregation + pre-registered verdict ----
step "aggregate + paired verdict"
AGG_OUT="$OUTROOT/aggregate_prose_eval.json" MODE="$MODE" \
CAMP512="$CAMP512" CAMP768="$CAMP768" \
python3 - <<'PY'
import json, glob, os, sys

MODE = os.environ["MODE"]
def load_arm(camp, dig):
    hits = []
    for fp in glob.glob(f"/mnt/songzijun/Capability_Evolution/RSI/runs/{camp}/eval/eval_final_test_*.json"):
        if "_stale_cfg_" in os.path.basename(fp):
            continue  # archived artifacts never enter aggregation
        d = json.load(open(fp))
        if d.get("harness") == "minimal" and d.get("config_digest") == dig:
            hits.append((os.path.getmtime(fp), fp, d))
    hits.sort(reverse=True)
    assert hits, f"no eval json for {camp} (config_digest {dig[:8]})"
    return hits[0][2], hits[0][1]

def dom_of(d):
    return d["result"]["suite"]["domains"][0]

def val(v):
    return v.get("value") if isinstance(v, dict) else v

def rich_pt(d):
    # domains[0].per_task = plain floats; the rich dicts (steps/n_decisions/
    # terminated_reason) live at result.per_task (imd18 r3 postmortem).
    return d["result"]["per_task"]

def wasted_rate(d):
    tot = wasted = 0
    for tid, e in rich_pt(d).items():
        steps = (e or {}).get("steps", []) if isinstance(e, dict) else []
        nd = e.get("n_decisions", 0) if isinstance(e, dict) else 0
        w = 0
        for s in steps:
            if s.get("kind") == "error" and not s.get("action"):
                obs = (s.get("obs_head") or "") + (s.get("obs_tail") or "")
                if "invalid action format" in obs:
                    w += 1
        tot += nd; wasted += w
    return (wasted / tot) if tot else None, wasted, tot

SEEDS = [17, 42] if MODE == "formal" else [17]
dig = json.load(open("/tmp/prose_eval_config_digests.json"))
rows = []
for cap, camp in ((512, os.environ["CAMP512"]), (768, os.environ["CAMP768"])):
    for seed in SEEDS:
        d, dpath = load_arm(camp, dig[str(cap)]["config_digest"])
        dom = dom_of(d)
        pt = rich_pt(d)
        wr, w, t = wasted_rate(d)
        rows.append({
            "cap": cap, "seed": seed,
            "file": os.path.basename(dpath),
            "n": dom.get("n"), "score": dom.get("score"),
            "nonzero": sum(1 for v in pt.values() if val(v) and val(v) > 0),
            "wasted_rate": wr, "wasted": w, "decisions_total": t,
            "n_decisions_mean": (sum(e.get("n_decisions", 0) for e in pt.values()
                                      if isinstance(e, dict)) / max(len(pt), 1)),
            "terminated": {},
            "config_digest": dig[str(cap)]["config_digest"][:16],
        })
        for e in pt.values():
            if isinstance(e, dict):
                tr = e.get("terminated_reason")
                rows[-1]["terminated"][tr] = rows[-1]["terminated"].get(tr, 0) + 1
        print(f"arm cap{cap} s{seed}: score={rows[-1]['score']:.4f} nz={rows[-1]['nonzero']}/{rows[-1]['n']} "
              f"wasted={wr if wr is None else round(wr,4)} ndec_mean={round(rows[-1]['n_decisions_mean'],2)} "
              f"term={rows[-1]['terminated']}")

verdict = {"mode": MODE, "rows": rows, "paired": []}
if MODE == "formal":
    deltas = []
    for seed in SEEDS:
        a = next(r for r in rows if r["cap"] == 512 and r["seed"] == seed)
        b = next(r for r in rows if r["cap"] == 768 and r["seed"] == seed)
        pa, _ = load_arm(os.environ["CAMP512"], dig["512"]["config_digest"])
        pb, _ = load_arm(os.environ["CAMP768"], dig["768"]["config_digest"])
        ta, tb = dom_of(pa)["per_task"], dom_of(pb)["per_task"]
        assert set(ta) == set(tb), f"per-task key mismatch seed {seed}"
        pd = {t: val(tb[t]) - val(ta[t]) for t in ta}
        pos = sum(1 for v in pd.values() if v > 0); neg = sum(1 for v in pd.values() if v < 0)
        delta = b["score"] - a["score"]
        deltas.append({"seed": seed, "delta": round(delta, 4),
                       "tasks_up": pos, "tasks_down": neg, "tasks_same": len(pd) - pos - neg,
                       "wasted_delta": None if (a["wasted_rate"] is None or b["wasted_rate"] is None)
                                       else round(b["wasted_rate"] - a["wasted_rate"], 4)})
        print(f"[PAIRED] seed {seed}: delta(768-512)={delta:+.4f} up/down/same={pos}/{neg}/{len(pd)-pos-neg} "
              f"wasted_delta={deltas[-1]['wasted_delta']}")
    mean = sum(x["delta"] for x in deltas) / len(deltas)
    same_dir = (all(x["delta"] > 0 for x in deltas) or all(x["delta"] < 0 for x in deltas))
    green = same_dir and mean >= 0.02
    verdict["mean_delta"] = round(mean, 4); verdict["direction_consistent"] = same_dir
    verdict["rule"] = "advance 768 as round-2 runtime identity <=> direction consistent on both seeds AND mean paired delta >= +2.0pp"
    verdict["verdict"] = "GREEN" if green else "RED"
    print(f"[VERDICT] mean={mean:+.4f} direction_consistent={same_dir} -> {verdict['verdict']} "
          f"(rule: dir-consistent AND mean>=+2.0pp)")
json.dump(verdict, open(os.environ["AGG_OUT"], "w"), indent=1, sort_keys=True)
print("aggregate:", os.environ["AGG_OUT"])
PY

step "prose-cap eval END (mode=$MODE)"
