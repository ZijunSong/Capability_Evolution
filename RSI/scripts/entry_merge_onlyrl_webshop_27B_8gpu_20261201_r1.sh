#!/usr/bin/env bash
# RSI webshop 27B ONLY-RL ablation MERGE job (2026-12-01): fold the Only-RL
# 1-epoch adapter (opt 142, adapter digest ccf7a567..., runtime policy
# 6e3a20dd..., parent 944c658da474face) into the Qwen3.5-27B base weights.
# Same proven merge script as the t3am formal (merge_t3am_webshop_adapter_27b.py),
# now env-parameterized (RSI_MERGE_*) with a NEW runtime identity gate: the
# loaded adapter's state-dict digest must equal the expected one or the merge
# hard-fails BEFORE any compute. Output goes to a dedicated directory —
# the t3am merged model is never touched.
# Gates (9B/27B-proven): weight-fold exactness 0 violations / determinism
# noise < 1e-6 / merge_error <= gate / argmax agreement >= 0.90, then the
# DONE sentinel + MERGE_MANIFEST equivalence block verified post-hoc.
# 52G-pipeline iron rules inherited (yyksi/qgyku/lhvik postmortems): base
# read straight from JuiceFS (zero local base copy), keepalive heartbeats,
# merged output local-first with JFS fallback.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MERGE_SCRIPT=$RSI_ROOT/scripts/merge_t3am_webshop_adapter_27b.py
export RSI_MERGE_ADAPTER="$RSI_ROOT/runs/harnessopd_adv_webshop_27b_s17_t3am_1ep_onlyrl/train/export/adapter.pt"
export RSI_MERGE_OUT=/mnt/songzijun/models/Qwen3.5-27B-t3am-webshop-onlyrl-merged
export RSI_MERGE_ADAPTER_DIGEST=ccf7a5676575996772a9c76c83ae21801f136b837d40c2c9a0a2adf9e9969801
export RSI_MERGE_TRAIN_RUN="harnessopd_adv_webshop_27b_s17_t3am_1ep_onlyrl step_0142 (1 epoch, 142 opt steps)"
export RSI_MERGE_POLICY_ID=6e3a20dd64e920a0a0d3c94c2b9c4b8385ee66942e5da6933a2dfc1628cf3742
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
( while true; do echo "[keepalive] $(date '+%m-%d %H:%M:%S') onlyrl merge alive"; sleep 60; done ) &
KEEPALIVE_PID=$!
trap '_rc=$?; kill "$KEEPALIVE_PID" 2>/dev/null; step "EXIT rc=$_rc line=$LINENO (onlyrl merge)"' EXIT

echo "== sanity: adapter file + train_result identity (JuiceFS reads, no torch) =="
ADAPTER_DIR="$RSI_ROOT/runs/harnessopd_adv_webshop_27b_s17_t3am_1ep_onlyrl/train"
python3 - "$ADAPTER_DIR" "$RSI_MERGE_ADAPTER" "$RSI_MERGE_OUT" <<'PY'
import json, os, sys
adir, adapter, out = sys.argv[1], sys.argv[2], sys.argv[3]
assert os.path.isfile(adapter) and os.path.getsize(adapter) > 100_000_000, f"adapter missing/small: {adapter}"
tr = json.load(open(os.path.join(adir, "train_result.json")))
assert tr.get("ok") is True and tr.get("optimizer_steps_done") == 142, tr.get("optimizer_steps_done")
exp_digest = tr["export"]["adapter_digest"]
want = os.environ["RSI_MERGE_ADAPTER_DIGEST"]
assert exp_digest == want, f"train_result digest {exp_digest[:16]} != env {want[:16]}"
assert tr["export"]["artifact"]["policy_id"] == os.environ["RSI_MERGE_POLICY_ID"]
assert tr["policy_digest_in"].startswith("944c658da474face"), "parent must be base 27B"
if os.path.isfile(os.path.join(out, "DONE")):
    print("NOTE: output DONE already present (idempotent rerun)")
print("PRE_MERGE_IDENTITY_OK  digest=%s policy=%s" % (exp_digest[:16], os.environ["RSI_MERGE_POLICY_ID"][:16]))
PY

echo "== dep preflight (merge-only: torch/transformers/fla; no webshop env deps) =="
python3 - <<'PY'
import importlib, subprocess, sys
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
def pip(*args, limit=900):
    print("pip", " ".join(args), flush=True)
    return subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR, *args], timeout=limit).returncode
pip("--upgrade", "packaging>=23", limit=300)
need = []
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy"), ("torch", "torch==2.10.0"),
                 ("transformers", "transformers==5.17.0"), ("safetensors", "safetensors")):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    pip(*need, limit=7200)
import torch
print("torch", torch.__version__, "devices", torch.cuda.device_count(), flush=True)
if not torch.cuda.is_available():
    sys.exit("[FATAL] CUDA unusable")
from transformers.models import qwen3_5  # noqa: F401
pip("flash-linear-attention==0.6.0", limit=600)
pip("accelerate", limit=300)
from transformers.utils import is_flash_linear_attention_available
if not is_flash_linear_attention_available():
    sys.exit("[FATAL] fla unavailable")
print("MERGE_DEPS_OK", flush=True)
PY

echo "== merge (t3am-proven script, env-parameterized, identity-gated) =="
step "MERGE START adapter=$(basename "$(dirname "$(dirname "$RSI_MERGE_ADAPTER")")") out=$RSI_MERGE_OUT"
python3 "$MERGE_SCRIPT"
step "merge script returned rc=0"

echo "== post-hoc manifest gate =="
python3 - "$RSI_MERGE_OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
assert open(os.path.join(out, "DONE")).read().strip() == "ok", "DONE sentinel wrong"
mm = json.load(open(os.path.join(out, "MERGE_MANIFEST.json")))
eq = mm["equivalence"]
ad = mm["adapter_digest_expected"]
import os as _os
assert ad == _os.environ["RSI_MERGE_ADAPTER_DIGEST"], f"manifest digest {ad[:16]} wrong arm!"
assert eq["protocol"] == "r3_weight_exact+e2e"
assert eq["fold_exact_violations"] == 0
assert eq["determinism_noise"] <= 1e-6
assert eq["merge_error_vs_runtime_lora"] <= eq["gate"]
assert eq["argmax_agreement"] >= 0.90
assert mm["policy_id"] == _os.environ["RSI_MERGE_POLICY_ID"]
assert "onlyrl" in mm["train_run"], f"train_run label wrong: {mm['train_run']}"
print("MANIFEST_GATES_OK argmax=%.5f merge_err=%.4f det=%.1e digest=%s run=%s"
      % (eq["argmax_agreement"], eq["merge_error_vs_runtime_lora"], eq["determinism_noise"],
         ad[:16], mm["train_run"]))
PY
step "ONLYRL MERGE DONE: $RSI_MERGE_OUT"
