#!/usr/bin/env bash
# Round-B2 §8 prefix collection entry (2026-12-08, docs/alfworld_round2_
# harness_evolution_27B_20261208.md 工作流 C step 1).
#
# Runs M_1 (round-B1 trained C adapter 905cf2b7 via RSI_POLICY_ADAPTER) with
# the MINIMAL bank over the frozen probe_dev panel (32 tasks, seed 42) and
# dumps every decision point's pre-decision public view + frozen proposal /
# finish intent.  8 shards x 1 GPU in one 8-GPU job (all cards busy).
# Output: prefixes pool JSONL + the FROZEN stratified sample (~64) + summary
# rows.  Every recorded view is bit-verified in-collector against the
# decision's recorded public_view_digest (fail-closed).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
CAMPAIGN=round2_prefix_probe_dev_20261208_r1
RUN_DIR=$RSI_ROOT/runs/$CAMPAIGN
M1_EXPORT=$RSI_ROOT/runs/round_b1_27b_20261202_r1_armc/train/export
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO (round2 prefix collection)"' EXIT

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

echo "== runtime config (configs/ dir copy) =="
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
RUNTIME_CFG=$RSI_ROOT/configs/runtime_round2_prefix_probe_dev_20261208.yaml
python - "$MODEL_LOCAL" "$RUNTIME_CFG" <<'PY'
import sys, yaml
model_local, out = sys.argv[1:3]
cfg = yaml.safe_load(open("configs/rsi_alfworld_react_27b_v3.yaml"))
assert cfg["runtime"]["max_actions"] == 100, cfg["runtime"]["max_actions"]
assert cfg["runtime"]["profile"] == "react_zero_shot_v1", cfg["runtime"]["profile"]
assert cfg["runtime"]["context_policy"] == "deterministic_window_v1", cfg["runtime"]["context_policy"]
assert cfg["policy"]["model_path"].endswith("Qwen3.5-27B"), cfg["policy"]["model_path"]
cfg["policy"]["model_path"] = model_local
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False, allow_unicode=True)
print("cfg ready: prefix-probe runtime (react_zero_shot_v1, max_actions=100)")
PY

echo "== adapter identity pre-check (arm C export) =="
python3 - <<'PYCK'
import json, os
d = "/mnt/songzijun/Capability_Evolution/RSI/runs/round_b1_27b_20261202_r1_armc/train/export"
assert os.path.isfile(f"{d}/adapter.pt"), f"arm C: adapter.pt missing: {d}"
art = json.load(open(f"{d}/policy_artifact.json"))["artifact"]
assert len(art["policy_id"]) == 64, "arm C: policy_id length"
assert art["policy_id"].startswith("02956416"), f"arm C: policy_id {art['policy_id'][:8]}"
assert art["parent_policy_id"].startswith("944c658d"), "arm C: parent != M_0"
print(f"  arm C: policy …{art['policy_id'][:8]} parent …{art['parent_policy_id'][:8]} ok")
print("adapter identity pre-check PASS")
PYCK

echo "== provider load-cache prewarm =="
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python - <<'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n = len(p.public_tasks("probe_dev"))
print(f"prewarm done: {time.time()-t0:.0f}s n_probe_dev={n}", flush=True)
assert n == 32, f"probe_dev must be 32 tasks, got {n}"
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json

# ---- idempotency: a completed pool skips symmetrically ----
POOL=$RUN_DIR/prefixes/prefixes_pool.jsonl
if [ -f "$POOL" ] && [ -s "$POOL" ] && [ -f "$RUN_DIR/prefixes/prefix_sample_frozen.jsonl" ] && [ -s "$RUN_DIR/prefixes/prefix_sample_frozen.jsonl" ]; then
  step "SKIP: completed prefix pool + frozen sample already present ($POOL)"
  wc -l "$POOL" "$RUN_DIR/prefixes/prefix_sample_frozen.jsonl"
  exit 0
fi

mkdir -p "$RUN_DIR/prefixes" "$RUN_DIR/logs"

echo "== prefix collection: 8 shards x 1 GPU =="
export RSI_POLICY_ADAPTER="$M1_EXPORT"
unset RSI_POLICY_ADAPTER_RANK RSI_POLICY_ADAPTER_ALPHA 2>/dev/null || true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PIDS=()
for S in 0 1 2 3 4 5 6 7; do
  python scripts/collect_round2_prefixes_alfworld.py \
    --config "$RUNTIME_CFG" \
    --bank banks/empty \
    --panel data/splits/round_20261202_alfworld_split.json \
    --panel-name probe_dev \
    --shard "$S" --n-shards 8 \
    --device "cuda:$S" \
    --seed 42 --max-episodes 32 \
    --out "$RUN_DIR/prefixes/prefixes_shard$S.jsonl" \
    --summary-out "$RUN_DIR/prefixes/summary_shard$S.jsonl" \
    > "$RUN_DIR/logs/shard$S.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    echo "FATAL: shard $i failed — log tail:"
    tail -20 "$RUN_DIR/logs/shard$i.log" || true
    FAIL=1
  fi
done
[ "$FAIL" = "0" ] || { echo "FATAL: one or more shards failed"; exit 1; }

echo "== aggregate shards (stable sort) =="
python - "$RUN_DIR/prefixes" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
rows = []
for s in range(8):
    f = d / f"prefixes_shard{s}.jsonl"
    rows.extend(json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip())
rows.sort(key=lambda r: (r["task_id"], r["decision_index"]))
tasks = {r["task_id"] for r in rows}
with (d / "prefixes_pool.jsonl").open("w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
gates = {}
for r in rows:
    gates[r["task_id"]] = gates.get(r["task_id"], 0) + 1
print(json.dumps({"pool_records": len(rows), "episodes": len(tasks),
                  "records_per_episode_min": min(gates.values()),
                  "records_per_episode_max": max(gates.values())}, indent=2))
if len(tasks) != 32:
    print(f"FATAL: expected 32 episodes in pool, got {len(tasks)}")
    raise SystemExit(1)
if len(rows) < 128:
    print(f"FATAL: pool suspiciously small: {len(rows)} records")
    raise SystemExit(1)
PY

echo "== frozen stratified sample (~64) =="
python scripts/select_round2_prefix_sample.py \
  --pool "$POOL" \
  --out "$RUN_DIR/prefixes/prefix_sample_frozen.jsonl" \
  --cap-finish 24 --cap-repeat 20 --cap-mid 20

echo "== sha256 provenance =="
sha256sum "$POOL" "$RUN_DIR/prefixes/prefix_sample_frozen.jsonl" | tee "$RUN_DIR/prefixes/sha256.txt"
ls -la "$RUN_DIR/prefixes/"
step "round2 prefix collection COMPLETE"
exit 0
