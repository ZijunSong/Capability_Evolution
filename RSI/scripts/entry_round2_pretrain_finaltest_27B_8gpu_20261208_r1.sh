#!/usr/bin/env bash
# Round-B2 iter2 PRE-TRAINING final_test entry (2026-12-08, workflow B).
# Derived from entry_round_b1_finaltest_align_27B_8gpu_20261207_r1.sh — same
# proven dep-preflight / model pre-copy / runtime cfg / adapter identity
# pre-check / prewarm / fresh-namespace guard.
#
# Cells (driver run_round2_pretrain_finaltest.py):
#   S2_MIN : REUSED formal C_MIN artifacts (12-08 align line, same stack) with
#            identity re-gates — the iter2 student-before row.
#   T2_E2  : M_1 + E_2 bank — NEW evals on THE SAME panel (e1 manifest,
#            final_test 134 x seeds 42/123/2024).
# Seed-split trucks (align-line precedent): each truck runs ONE seed with an
# isolated namespace via R2FINAL_SEEDS + R2FINAL_CAMPAIGN.
#
# E_2 bank path comes via R2FINAL_E2_BANK.  In smoke mode the default is the
# residual bank as a WIRING STAND-IN (documented in the report mode=smoke) —
# the smoke validates driver plumbing only; formal requires the real E_2.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
MODE="${R2FINAL_MODE:-formal}"
RESUME="${R2FINAL_RESUME:-0}"
SPLIT_MANIFEST="data/splits/e1_alfworld_v2_confirm.json"
case "$MODE" in
  formal)
    DEF_CAMPAIGN="eval_round2_pretrain_finaltest_27b"
    DEF_SEEDS="42 123 2024"
    DEF_BANK="";;   # formal MUST pass R2FINAL_E2_BANK explicitly
  smoke)
    DEF_CAMPAIGN="eval_round2_pretrain_finaltest_27b_smoke"
    DEF_SEEDS="42"
    DEF_BANK="banks/round_20261202/round_b1_residual";;  # wiring stand-in
  *) echo "FATAL: R2FINAL_MODE must be formal|smoke"; exit 1;;
esac
CAMPAIGN="${R2FINAL_CAMPAIGN:-$DEF_CAMPAIGN}"
SEEDS="${R2FINAL_SEEDS:-$DEF_SEEDS}"
E2_BANK="${R2FINAL_E2_BANK:-$DEF_BANK}"
RUNS_ROOT=$RSI_ROOT/runs
RUN_DIR=$RUNS_ROOT/round2_pretrain_finaltest_27b_${MODE}_$(echo "$SEEDS" | tr ' ' '_')_r1
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round2 pretrain finaltest mode=$MODE seeds=$SEEDS)"' EXIT

[ -n "$E2_BANK" ] || { echo "FATAL: R2FINAL_E2_BANK not set (formal requires the real E_2 bank ref)"; exit 1; }
[ -e "$E2_BANK" ] || { echo "FATAL: E_2 bank ref missing: $E2_BANK"; exit 1; }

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

echo "== runtime config =="
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
RUNTIME_CFG=$RSI_ROOT/configs/runtime_round2_pretrain_finaltest_20261208.yaml
python3 - "$RUNTIME_CFG" "$CAMPAIGN" "$SPLIT_MANIFEST" "$MODEL_LOCAL" "$RUNS_ROOT" <<'PYEOF'
import sys, yaml
out, campaign, split, model_local, runs_root = sys.argv[1:6]
cfg = yaml.safe_load(open("configs/rsi_alfworld_react_27b_v3.yaml"))
cfg["policy"]["model_path"] = model_local
cfg["campaign_id"] = campaign
cfg["suite"]["split_manifest"] = split
cfg["execution"]["runs_root"] = runs_root
assert cfg["runtime"]["max_actions"] == 100 and cfg["runtime"]["profile"] == "react_zero_shot_v1"
assert split.endswith("e1_alfworld_v2_confirm.json"), "byte-comparable panel requires THE align manifest"
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False, allow_unicode=True)
print("r2 pretrain cfg ready:", campaign)
PYEOF

echo "== adapter identity pre-check (arm C export) =="
python3 - <<'PYCK'
import json, os
d = "/mnt/songzijun/Capability_Evolution/RSI/runs/round_b1_27b_20261202_r1_armc/train/export"
assert os.path.isfile(f"{d}/adapter.pt"), f"arm C: adapter.pt missing: {d}"
art = json.load(open(f"{d}/policy_artifact.json"))["artifact"]
assert len(art["policy_id"]) == 64 and art["parent_policy_id"].startswith("944c658d")
print(f"  arm C: policy …{art['policy_id'][:8]} parent …{art['parent_policy_id'][:8]} ok")
print("adapter identity pre-check PASS")
PYCK

echo "== E_2 bank pre-check =="
python3 - "$E2_BANK" <<'PYE2'
import sys
sys.path.insert(0, "src")
from rsi.harness.loader import load_bank_ref
b = load_bank_ref(sys.argv[1])
print(f"  E_2 digest {b.bank_digest[:16]} components={[c.manifest.id for c in b.components]}")
assert len(b.components) >= 1, "E_2 bank has NO components — nothing evolved; T2_E2 must not run (record no-adopt instead)"
PYE2

echo "== provider load-cache prewarm =="
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python - <<'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n = len(p.public_tasks("final_test"))
print(f"prewarm done: {time.time()-t0:.0f}s n_final_test={n}", flush=True)
assert n == 134, n
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json
export RSI_PANEL_WORKERS="${RSI_PANEL_WORKERS:-7}"

# fresh-namespace guard (skip in RESUME mode)
EVAL_NS="$RUNS_ROOT/$CAMPAIGN"
if [ "$RESUME" != "1" ] && [ -d "$EVAL_NS" ] && [ -n "$(ls -A "$EVAL_NS" 2>/dev/null)" ]; then
  ARCH_TS=$(date +%Y%m%d_%H%M%S)
  mv "$EVAL_NS" "${EVAL_NS}_archived_${ARCH_TS}"
  step "archived stale eval namespace -> $(basename "${EVAL_NS}_archived_${ARCH_TS}")"
fi

mkdir -p "$RUN_DIR"
SEED_ARGS=(); for s in $SEEDS; do SEED_ARGS+=(--seeds "$s"); done
MAX_ARGS=()
if [ "$MODE" = "smoke" ]; then MAX_ARGS+=(--max-tasks 4); fi
RES_ARGS=(); [ "$RESUME" = "1" ] && RES_ARGS+=(--resume)

set +e
python scripts/run_round2_pretrain_finaltest.py \
  --config "$RUNTIME_CFG" \
  --mode "$MODE" \
  --panel final_test \
  "${SEED_ARGS[@]}" \
  "${MAX_ARGS[@]}" \
  --e2-bank "$E2_BANK" \
  --out "$RUN_DIR" \
  "${RES_ARGS[@]}" \
  > "$RUN_DIR/driver_console.log" 2>&1
DRIVER_RC=$?
set -e
tail -5 "$RUN_DIR/driver_console.log" || true
echo "== driver rc=$DRIVER_RC =="

python3 - "$RUN_DIR" "$MODE" "$DRIVER_RC" <<'PYR'
import json, sys
run_dir, mode, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
rep = json.load(open(f"{run_dir}/round2_pretrain_finaltest_report.json"))
assert rep.get("ok") is True, rep.get("problems")
assert rep["mode"] == mode
for cell, st in rep["cell_stats"].items():
    for r in st["per_seed"]:
        n = r["n_tasks"]
        assert (n == 134) if mode == "formal" else (n > 0), (cell, r["seed"], n)
p = rep["paired"]["T2_E2_vs_S2_MIN"]["pooled"]
print(f"GATE OK ({mode}): T2_E2-S2_MIN pooled {p['mean_delta_pp']}pp "
      f"CI[{p['bootstrap']['lo_pp']},{p['bootstrap']['hi_pp']}]")
PYR
step "round2 pretrain finaltest entry COMPLETE (mode=$MODE seeds=$SEEDS)"
exit 0
