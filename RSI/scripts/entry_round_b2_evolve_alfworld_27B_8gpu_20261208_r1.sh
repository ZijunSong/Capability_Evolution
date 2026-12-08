#!/usr/bin/env bash
# ROUND B2 evolution entry (2026-12-08, plan §4.3 — harness self-evolution from
# the DEPLOYED pair).  Derived from entry_round_evolve_alfworld_27B_8gpu_
# 20261203_r1.sh — SAME proven dep-preflight block, model pre-copy, configs/
# dir runtime config, data prepare/validate, provider load-cache prewarm,
# RSI_PANEL_WORKERS=7 + proposer on cuda:7, evolve stream direct-to-file.
#
# B2 shape (docs/alfworld_round2_harness_evolution_27B_20261208.md 工作流 A):
#   - policy adapter  = M_1 export (round-B1 trained C adapter 905cf2b7 at
#     runs/round_b1_27b_20261202_r1_armc/train/export) — THE semantic delta
#   - parent bank     = H_1 residual banks/round_20261202/round_b1_residual
#     (60495c0c) via seed_mode=warm_archive — candidates grow ON the deployed
#     bank (vs round A / chqvl parent=empty)
#   - proposer_policy = base (M-voice degenerates; E1-way default)
#   - evidence contract = e1_salvage
#   - selection panel = search_dev (frozen 48, seed 42) — NOT harness_select
#   - budget = 1 generation x 4 candidates (§3.1/§4.3 budget mapping; A-line
#     iter-3 precedent: no rollout-reuse layer), caps max_candidate_evaluations=8
#   - §4.3.1 proposer_constraints injected verbatim into every proposer call
#     (finish_clear_pending non-re-assumption + repeated-failed-commands class)
#
# Modes (env ROUND_EVOLVE_MODE): formal | smoke
#   smoke — search_dev_smoke 4-task roles, 1 candidate, caps 1/1; full path
#           otherwise (M_1 adapter, residual parent, proposer, materialize).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
MODE="${ROUND_EVOLVE_MODE:-formal}"
case "$MODE" in
  formal)
    SRC_CFG=$RSI_ROOT/configs/evolve_round_b2_27b_formal_20261208.yaml
    EXPECT_CID="round_b2_evolve_27b_20261208_r1"
    SEL_ROLE="search_dev"
    EVO_ROLE="work_train"
    MAX_EVALS=8;;   # max_candidate_evaluations (formal: parent48 + 4x48 + analysis64 ≈ 304 eps)
  smoke)
    SRC_CFG=$RSI_ROOT/configs/evolve_round_b2_27b_smoke_20261208.yaml
    EXPECT_CID="round_b2_evolve_smoke_27b_20261208_r1"
    SEL_ROLE="search_dev_smoke"
    EVO_ROLE="search_dev_smoke"
    MAX_EVALS=1;;
  *) echo "FATAL: ROUND_EVOLVE_MODE must be formal|smoke, got '$MODE'"; exit 1;;
esac
RUNTIME_CFG=$RSI_ROOT/configs/runtime_round_b2_evolve_${MODE}_20261208.yaml
RUN_DIR=$RSI_ROOT/runs/$EXPECT_CID
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round B2 evolve mode=$MODE)"' EXIT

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
python - "$SRC_CFG" "$RUNTIME_CFG" "$MODEL_LOCAL" "$EXPECT_CID" "$MAX_EVALS" "$SEL_ROLE" "$EVO_ROLE" <<'PY'
import json, os, sys, yaml
sys.path.insert(0, "src")
src, out, model_local, expect_cid, max_evals, sel_role, evo_role = sys.argv[1:8]
max_evals = int(max_evals)
cfg = yaml.safe_load(open(src))
assert cfg["campaign_id"] == expect_cid, cfg["campaign_id"]
cfg["policy"]["model_path"] = model_local
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
evo = cfg["evolution"]
suite = cfg["suite"]
assert suite["manifest_is_authoritative"] is True
assert suite["selection_role"] == sel_role, (suite["selection_role"], sel_role)
assert suite["evolution_role"] == evo_role, (suite["evolution_role"], evo_role)
# --- B2 identity gates (deployed pair) ---
M1_EXPORT = "runs/round_b1_27b_20261202_r1_armc/train/export"
assert evo["policy_adapter"] == M1_EXPORT, evo["policy_adapter"]
pa = json.load(open(os.path.join(M1_EXPORT, "policy_artifact.json")))
assert str(pa.get("adapter_digest", "")).startswith("905cf2b7"), pa.get("adapter_digest")
assert os.path.isfile(os.path.join(M1_EXPORT, "adapter.pt")), "M_1 adapter.pt missing"
# parent = H_1 residual, loaded for REAL (digest computed from file contents)
assert evo["parent_bank"] == "banks/round_20261202/round_b1_residual", evo["parent_bank"]
from rsi.harness.loader import load_bank_ref
bank = load_bank_ref(evo["parent_bank"])
assert bank.bank_digest.startswith("60495c0c"), bank.bank_digest
# candidates grow ON the deployed bank (round-B2 key difference)
assert evo.get("seed_mode") == "warm_archive", evo.get("seed_mode")
assert evo.get("proposer_policy") == "base", evo.get("proposer_policy")
assert evo.get("evidence_contract") == "e1_salvage", evo.get("evidence_contract")
# budget mapping: ONE generation, 4 candidates (formal) / 1 (smoke)
assert int(evo["max_generations"]) == 1, evo["max_generations"]
assert int(evo["candidates_per_generation"]) in (1, 4), evo["candidates_per_generation"]
assert int(evo["max_candidate_evaluations"]) == max_evals, evo["max_candidate_evaluations"]
assert evo.get("editable_scope") == "bank_only", evo.get("editable_scope")
# §4.3.1 constraints reach the config (proposer plumbing pinned by unit tests)
constr = evo.get("proposer_constraints") or []
if isinstance(constr, str):
    constr = [constr]
assert len(constr) >= 2, constr
joined = " ".join(constr)
assert "finish_clear_pending" in joined, "constraint ① (non-re-assumption) missing"
assert "repeated failed commands" in joined, "constraint ② (priority class) missing"
assert cfg["seed"] == 42, cfg["seed"]
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"], "| selection:", suite["selection_role"],
      "| parent_digest:", bank.bank_digest, "| evals:", evo["max_candidate_evaluations"],
      "| constraints:", len(constr))
PY

echo "== data prepare / validate =="
python -m rsi.cli data prepare --config $RUNTIME_CFG | python -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', d['domains']['alfworld'])"
python -m rsi.cli data validate --config $RUNTIME_CFG | python -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

# ---- provider load-cache prewarm (bwozi hang fix, r7-proven) ----
echo "== provider load-cache prewarm =="
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python - "$SEL_ROLE" <<'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
role = sys.argv[1]
t0 = time.time()
p = AlfWorldTaskProvider()
n = len(p.public_tasks(role))
print(f"prewarm done: {time.time()-t0:.0f}s n_{role}={n}", flush=True)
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

echo "== round B2 evolution ($MODE) =="
export RSI_PANEL_WORKERS=7
export RSI_PROPOSER_DEVICE=cuda:7
# qk2il OOM postmortem: analysis + proposer share cuda:7 — expandable_segments
# + per-task empty_cache (proven block, kept unchanged).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# r5 lesson: stream goes DIRECTLY to a file on the shared FS (no pipe chain to
# block the watchdog kill path; readable live from the dev machine).
set +e
STREAM_LOG=$RUN_DIR/evolve_stream_${MODE}.log
mkdir -p "$RUN_DIR"
python -m rsi.cli evolve --config $RUNTIME_CFG > "$STREAM_LOG" 2>&1
EVOLVE_RC=$?
set -e
echo "== evolve pipeline rc=$EVOLVE_RC (stream: $STREAM_LOG) =="

echo "== post-run checks =="
# A COMPLETE search with champion=null is a legitimate §4.3.3 outcome ("no
# adopted edit" is recordable); only an INCOMPLETE result fails the entry.
python - "$RUN_DIR" "$MODE" "$MAX_EVALS" "$EVOLVE_RC" "$SEL_ROLE" <<'PY'
import json, os, sys
run_dir, mode, max_evals, evolve_rc, sel_role = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
path = os.path.join(run_dir, "evolve", "evolve_result.json")
if not os.path.isfile(path):
    print(f"FATAL: evolve produced no result JSON (rc={evolve_rc}) — stream: {run_dir}/evolve_stream_{mode}.log")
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
    problems.append("zero candidates evaluated — proposer produced no valid patch (broken proposer, not a §4.3.3 no-champion outcome)")
# B2 identity echoes (payload written by service.py):
if not p.get("parent_bank_digest", "").startswith("60495c0c"):
    problems.append(f"parent_bank_digest is not H_1 residual: {p.get('parent_bank_digest')}")
if not str(p.get("policy_adapter", {}).get("adapter_digest", "")).startswith("905cf2b7"):
    problems.append(f"policy_adapter is not M_1 C adapter: {p.get('policy_adapter')}")
_pc = p.get("proposer_constraints") or []
if not (isinstance(_pc, list) and len(_pc) >= 2):
    problems.append(f"proposer_constraints echo missing/garbled: {_pc!r}")
for g in gens:
    sel = g.get("selection") or {}
    print("gen", g.get("generation"), "| champion:", g.get("champion_id"),
          "| selection:", sel.get("champion_id"), sel.get("reason"),
          "| candidates:", g.get("candidate_ids"))
champ = p.get("champion")
print("champion:", json.dumps(champ, ensure_ascii=False) if champ else None)
ref = os.path.join(run_dir, "evolve", "champion.json")
print("champion_ref:", ref if os.path.isfile(ref) else "(none)")
print("archive_root:", p.get("archive_root"))
if problems:
    print("FATAL: incomplete/mismatched evolve result:", "; ".join(problems))
    sys.exit(1)
print("POST-RUN CHECKS OK (complete search, champion=%s)" % ("yes" if champ else "null"))
PY
ls -la "$RUN_DIR/evolve/" || true
step "round B2 evolution entry COMPLETE (mode=$MODE)"
exit 0
