#!/usr/bin/env bash
# ROUND A evolution entry (2026-12-03, plan HarnessOPD_RSI_Code_and_Experiment_Plan.md §3.1/§9.2).
# Derived from entry_e1_evolve_alfworld_27B_8gpu_20261105_r5.sh — SAME proven
# dep-preflight block, model pre-copy, configs/-dir runtime config (relative
# path resolution), data prepare/validate, provider load-cache prewarm
# (bwozi hang fix), RSI_PANEL_WORKERS=7 + proposer on cuda:7, evolve stream
# filter.
#
# A-line shape (2026-12-03 user decision: E1-identical protocol — coherent RSI
# round 2; supersedes the §3.1 budget-mapping deviation):
#   - policy adapter  = M_F export (the 42-step harnessopd 27B model) — the
#     ONE semantic delta vs E1; everything else mirrors configs/
#     rsi_alfworld_react_27b_v3.yaml exactly
#   - proposer_policy = base (faithfully recreates E1's proposer_policy:
#     "current" state = base weights; M_F voice degenerates, 3 smoke cars)
#   - parent bank     = banks/empty (seed_mode empty_each_round, as E1)
#   - analysis pass   = ON (evolution_role work_train → rich packet with real
#     failure windows — the condition under which the E1 proposer complied)
#   - selection panel = harness_select full (662; E1 actual: 8 candidate
#     evals, 4 generations to plateau, champion in gen 0)
#   - evidence contract = e1_salvage (timeline evidence 2026-12-03: E1 ran
#     11-05 BEFORE the PR-04 contract existed (0c6830f, 11-07); its bare
#     envelopes were coercion-salvaged with empty hypothesis — the contract
#     rejects what round 1 accepted, so coherent round 2 requires salvage
#     mode with provenance stamping)
#
# Modes (env ROUND_EVOLVE_MODE): formal | smoke
#   smoke — 4-task search_dev_smoke panel, 1 candidate, short episodes;
#           full path otherwise (M_F adapter, proposer, materialize, panel).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
MODE="${ROUND_EVOLVE_MODE:-formal}"
case "$MODE" in
  formal)
    SRC_CFG=$RSI_ROOT/configs/evolve_round_a_formal_20261203.yaml
    EXPECT_CID="round_a_evolve_27b_20261203_e1way_r1"
    MAX_EVALS=16;;   # E1 way: max_candidate_evaluations (E1 actual run used 8)
  smoke)
    SRC_CFG=$RSI_ROOT/configs/evolve_round_a_smoke_20261203.yaml
    EXPECT_CID="round_a_evolve_smoke_20261203_e1way_r1"
    MAX_EVALS=1;;
  *) echo "FATAL: ROUND_EVOLVE_MODE must be formal|smoke, got '$MODE'"; exit 1;;
esac
RUNTIME_CFG=$RSI_ROOT/configs/runtime_round_a_evolve_${MODE}_20261203.yaml
RUN_DIR=$RSI_ROOT/runs/$EXPECT_CID
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round A evolve mode=$MODE)"' EXIT

[ -f "$SRC_CFG" ] || { echo "FATAL: config missing: $SRC_CFG"; exit 1; }

echo "== dep preflight (E0-proven block) =="
python - <<'PY'
import importlib, importlib.util, subprocess, sys
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
TORCH_PIN = "torch==2.10.0"
TF_PIN = "transformers==5.17.0"
MIN_GPUS = 8

def pip(*args, limit=900):
    print("pip", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR, *args], timeout=limit)
    return r.returncode

need = []
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy"), ("torch", TORCH_PIN), ("transformers", TF_PIN)):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    pip(*need)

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
import os
fm = "/mnt/songzijun/datasets/alfworld/frozen_manifest.json"
if not os.path.isfile(fm):
    sys.exit(f"[FATAL] alfworld frozen manifest missing: {fm}")
for _rf in ("requirements.txt", "requirements-full.txt", "requirements-vis.txt"):
    if not os.path.isfile(f"/mnt/songzijun/datasets/alfworld_src/{_rf}"):
        sys.exit(f"[FATAL] alfworld_src missing {_rf} — working tree polluted")
pip("termcolor", "tqdm", "nltk", "networkx", limit=600)
pip("fast-downward-textworld", limit=600)
if importlib.util.find_spec("textworld") is None:
    pip("textworld", limit=600)
_r = pip("--no-deps", "-e", "/mnt/songzijun/datasets/alfworld_src", limit=900)
if _r != 0:
    sys.exit("[FATAL] pip install -e alfworld_src failed — no fallback")
_v = subprocess.run([sys.executable, "-c",
    "import textworld, alfworld, fast_downward; fast_downward.load_lib(); print('tw+aw+fd ok')"],
    capture_output=True, text=True, timeout=120)
print(_v.stdout.strip() or _v.stderr.strip()[-300:], flush=True)
if _v.returncode != 0:
    sys.exit(f"[FATAL] alfworld/textworld unusable ({_v.stderr.strip()[-200:]})")
os.environ.setdefault("ALFWORLD_DATA", "/mnt/songzijun/datasets/alfworld")
import torch as _t
print("torch after chain:", _t.__version__, "cuda_ok", _t.cuda.is_available(), flush=True)
if not (_t.__version__.startswith("2.10.") and _t.cuda.is_available()):
    sys.exit(f"[FATAL] torch drifted during dep chain: {_t.__version__} (need 2.10.x + cuda)")
print("SPLIT_OK + deps ready", flush=True)
PY

echo "== model pre-copy =="
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"

echo "== runtime config (configs/ dir copy — relative paths resolve against RSI_ROOT) =="
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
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
# E1 way (2026-12-03 user decision): analysis pass ON + full harness_select
# panel; smoke exercises the same paths on 4-task roles.
assert suite["selection_role"] in ("harness_select", "search_dev_smoke"), suite["selection_role"]
assert suite["evolution_role"] in ("work_train", "search_dev_smoke"), suite["evolution_role"]
assert suite["evolution_role"] != "", "E1 way requires the analysis pass ON (rich packet)"
assert evo["policy_adapter"] == "runs/harnessopd_adv_alfworld_1ep27b_harnessopd_r1/train/export"
assert evo["parent_bank"] == "banks/empty"
# attempt-1 事故②: an M_F-voiced proposer degenerates (bare flat-file envelope,
# §4.3 contract rejection 3/3) — the round A configs MUST propose in base voice.
assert evo.get("proposer_policy") == "base", evo.get("proposer_policy")
# r5 timeline evidence (2026-12-03): E1 ran 11-05, the PR-04 evidence contract
# landed 11-07 — E1's bare envelopes were coercion-salvaged ungated.  The
# E1-way configs MUST run e1_salvage (funnel salvage + provenance stamp) or a
# coherent round 2 is impossible: the contract rejects the exact output shape
# round 1 accepted (12/12 bare envelopes across 5 smoke cars).
assert evo.get("evidence_contract") == "e1_salvage", evo.get("evidence_contract")
assert int(evo["max_generations"]) in (1, 8)  # 8 = E1 way (formal); 1 = smoke
assert int(evo["max_candidate_evaluations"]) == int(max_evals), evo["max_candidate_evaluations"]
assert cfg["seed"] == 42, cfg["seed"]
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"], "| selection:", suite["selection_role"],
      "| evals:", evo["max_candidate_evaluations"], "| adapter:", evo["policy_adapter"])
PY

echo "== data prepare / validate =="
python -m rsi.cli data prepare --config $RUNTIME_CFG | python -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', d['domains']['alfworld'])"
python -m rsi.cli data validate --config $RUNTIME_CFG | python -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

# ---- provider load-cache prewarm (bwozi hang fix, r7-proven) ----
echo "== provider load-cache prewarm =="
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python - <<'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n = len(p.public_tasks("harness_select"))
print(f"prewarm done: {time.time()-t0:.0f}s n_harness_select={n}", flush=True)
assert n > 0
PY
ls -la /tmp/rsi_alfworld_load_cache.json
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json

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

echo "== round A evolution ($MODE) =="
export RSI_PANEL_WORKERS=7
export RSI_PROPOSER_DEVICE=cuda:7
# qk2il OOM postmortem (2026-12-05): the serial analysis + proposer share
# cuda:7; 64 alloc/free cycles fragment the card until the proposer prefill
# OOMs.  expandable_segments reduces the reserved-but-unallocated component
# (paired with per-task empty_cache in run_panel + pre-propose empty_cache).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 2026-12-05 qk2il observability lesson (INCIDENT WAS LAG, NOT FREEZE — first
# hypothesis wrong, do not kill on this signature again): stdout went silent
# 04:45→05:18 while the serial analysis kept completing episodes (GPU + later
# serial-panel lines proved compute healthy) — the platform log collector
# lagged ~30min then caught up.  The pipe chain is ALSO a real hazard class
# (a genuinely stopped consumer would back up tee→filter→print(flush) and
# block even the watchdog STALL-print→os._exit path), so the stream now goes
# DIRECTLY to a file on the shared FS: readable live from the dev machine,
# no downstream consumer to block, watchdog kill path unblockable.
set +e
STREAM_LOG=$RUN_DIR/evolve_stream_${MODE}.log
mkdir -p "$RUN_DIR"
python -m rsi.cli evolve --config $RUNTIME_CFG > "$STREAM_LOG" 2>&1
EVOLVE_RC=$?
set -e
echo "== evolve pipeline rc=$EVOLVE_RC (stream: $STREAM_LOG) =="

echo "== post-run checks =="
# A COMPLETE search with champion=null is a legitimate §3.1 outcome (no valid
# candidate survives the evidence contract) and must NOT fail the entry —
# only an INCOMPLETE result (crash, missing JSON) does.  Completeness decides.
python - "$RUN_DIR" "$MODE" "$MAX_EVALS" "$EVOLVE_RC" <<'PY'
import json, os, sys
run_dir, mode, max_evals, evolve_rc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
path = os.path.join(run_dir, "evolve", "evolve_result.json")
if not os.path.isfile(path):
    print(f"FATAL: evolve produced no result JSON (rc={evolve_rc}) — stream log: /tmp/round_a_evolve_{mode}_stream.log")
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
        "(not a legitimate §3.1 no-champion outcome)"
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
step "round A evolution entry COMPLETE (mode=$MODE)"
exit 0
