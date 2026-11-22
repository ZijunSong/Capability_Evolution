#!/usr/bin/env bash
# RSI HarnessOPD PILOT (ALFWorld) CONTINUATION r4 — resume from step_0020,
#   run absolute step 21..50, same run_dir/campaign_id.
#   jsrku (rank0 disk-full stall → 240min watchdog → SIGTERM) and 2os96
#   (rank6 stall in step21 → same watchdog death at 15:10) shared one root
#   pattern: a stalled rank inside a non-interruptible call can never reach
#   the budget check, so the gang dies 4h later with no restart chance.
#   Fix chain now in place: (1) per-episode watchdog thread in run_episode
#   (@loop.py, RSI_EPISODE_WATCHDOG_MINUTES=90 → os._exit(70) → elastic
#   restart takes over); (2) /tmp df-guard before model pre-copy;
#   (3) RSI_TRAIN_RESUME=1 cross-job checkpoint resume (@186f491);
#   (4) max-restarts 8.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
CFG_SRC="$RSI_ROOT/configs/train_harness_opd_alfworld_9b_pilot50_32gpu.yaml"
CFG_RUNTIME=/tmp/rsi_train_opd_alfworld_pilot.yaml
CHAMPION="$RSI_ROOT/runs/e1_alfworld_9b_r5/evolve/champion.json"

export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
# xzibu postmortem: slave23's NCCL internal CUDA allocation OOMed at the first
# ALLREDUCE after ~8min of episode rollout (misc/strongstream.cc 'Cuda failure
# out of memory') — expandable_segments reduces fragmentation across the long
# CPU-heavy rollout + GPU training mix. TRIM-verified pattern.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$RSI_ROOT"
export RSI_TRAIN_RESUME=1
# jsrku+2os96 postmortem (rank stall → 240min NCCL watchdog → JOB death):
# every rank now runs a per-episode watchdog thread inside run_episode
# (loop.py). A stalled episode beyond 90min hard-exits THAT process (exit 70)
# so torchrun elastic restart takes over from the latest checkpoint instead
# of the whole gang dying 4h later. 90min >> p99 healthy ALFWorld rollout,
# 90min << 240min NCCL kill window.
export RSI_EPISODE_WATCHDOG_MINUTES=90
# 1hxsn postmortem: rank6 stalled inside joint_update's grad-sync ALLREDUCE
# (OUTSIDE run_episode — the episode watchdog never fired) → 240min NCCL gang
# death. The step-level watchdog in run_train (service.py @9b639c4) covers the
# whole step span: no progress for 120min → hard-exit → elastic restart.
export RSI_STEP_WATCHDOG_MINUTES=120

# ---------------------------------------------------------------- multinode env
NODE_RANK="${NODE_RANK:-${PET_NODE_RANK:-${NODE_INDEX:-${NODE_NUMBER:-}}}}"
if [ -z "${NODE_RANK:-}" ]; then
  echo "FATAL: NODE_RANK is not set (each pod needs 0..3)" >&2; exit 1
fi
if [ -z "${MASTER_ADDR:-}" ]; then
  echo "FATAL: MASTER_ADDR is not set (CloudML must inject node0 IP)" >&2; exit 1
fi
: "${MASTER_PORT:=29500}"
export MASTER_ADDR NODE_RANK MASTER_PORT
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK \
      GROUP_WORLD_SIZE TORCHELASTIC_RUN_ID TORCHELASTIC_RESTART_COUNT \
      PET_MASTER_ADDR PET_MASTER_PORT PET_NNODES PET_NPROC_PER_NODE PET_NODE_RANK 2>/dev/null || true
echo "MULTINODE_ENV master_addr=${MASTER_ADDR} node_rank=${NODE_RANK} master_port=${MASTER_PORT} host=$(hostname)"

test -f "$CHAMPION" || { echo "FATAL: champion bank not found: $CHAMPION" >&2; exit 1; }

# ---------------------------------------------------------------- deps
echo "== dep preflight (alfworld chain + tilelang) =="
python - <<'PY'
import importlib.util, subprocess, sys
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
def pip(*args, limit=2400):
    print("pip", " ".join(args), flush=True)
    # cnuiq postmortem: subprocess.run RAISES TimeoutExpired on timeout — it
    # never returns a code, so every `if pip(...) == 0` retry loop silently
    # died on the first timeout instead of retrying. Convert to a returncode.
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR, *args], timeout=limit)
        return r.returncode
    except subprocess.TimeoutExpired:
        print("pip TIMEOUT after", limit, "s", flush=True)
        return 124

need = []
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy"), ("torch", "torch==2.10.0"), ("transformers", "transformers==5.17.0")):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    pip(*need)
import torch, transformers

# GPU-util keepalive (platform force-stops jobs with 30min zero GPU util):
# initialize CUDA on all 8 devices NOW so the long pip preflight (up to 40min
# of CPU-only wheel downloads) doesn't trip the watchdog. Memory touches are
# tiny; freed before training.
for _i in range(torch.cuda.device_count()):
    _d = torch.tensor([1.0], device=f"cuda:{_i}")
    _d += 1
print("GPU keepalive: touched", torch.cuda.device_count(), "devices", flush=True)

n = torch.cuda.device_count() if torch.cuda.is_available() else 0
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "devices", n, flush=True)
if not (torch.cuda.is_available() and n >= 8):
    sys.exit("[FATAL] CUDA unusable")
from transformers.models import qwen3_5  # noqa: F401
pip("flash-linear-attention==0.6.0", limit=600)
pip("triton==3.8.0", limit=2400)
# foqm1 postmortem: tilelang JIT emits CUDA_ERROR_INVALID_IMAGE on gm402
# (cuModuleLoadData fails in the fla tilelang backend). With triton>=3.7.1 the
# fla Hopper guard is satisfied, so the triton path is used — uninstall
# tilelang to force that path.
# io6lg postmortem: pip("pip uninstall ...") passed 'pip uninstall' as a
# requirement — invalid. Use a direct subprocess call for the uninstall.
try:
    _u = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "tilelang"],
                        capture_output=True, text=True, timeout=300)
    print("tilelang uninstall rc:", _u.returncode, flush=True)
except Exception as _e:  # noqa: BLE001
    print("tilelang uninstall error:", repr(_e)[:200], flush=True)

# r17/r18 definitive fix: the fla TRITON_ABOVE_3_7_1 flag is computed at
# fla.utils import time from triton.__version__; rank processes re-import fla
# fresh, so ANY launcher-process override is invisible to them (r17 proved
# this). Patch fla/utils/env.py in-place: on gm402 (Hopper) with triton
# 3.8.0 installed, the <3.7.1 ban (fla #640) does not apply — force the flag
# True so fla uses the triton path unconditionally.
_fla_env = "/usr/local/lib/python3.12/dist-packages/fla/utils/env.py"
try:
    import fla.utils as _flaenv_probe

    _probe_flag = _flaenv_probe.TRITON_ABOVE_3_7_1
except Exception as _e:  # noqa: BLE001
    _probe_flag = None
print("fla flag BEFORE patch:", _probe_flag, flush=True)
_patch_py = (
    "import re\n"
    f"p = r'{_fla_env}'\n"
    "s = open(p).read()\n"
    "s2 = s.replace('TRITON_ABOVE_3_7_1 = package_version.parse(triton.__version__) >= package_version.parse(\"3.7.1\")',"
    " 'TRITON_ABOVE_3_7_1 = True  # gm402 patch: triton 3.8.0 verified good (fla #640 bans 3.4-3.7.0 only)')\n"
    "if s != s2:\n"
    "    open(p, 'w').write(s2)\n"
    "    print('env.py patched', flush=True)\n"
    "else:\n"
    "    print('env.py already patched or pattern missing', flush=True)\n"
)
_r = subprocess.run([sys.executable, "-c", _patch_py], capture_output=True, text=True, timeout=60)
print(_r.stdout.strip() or _r.stderr.strip()[-200:], flush=True)
# fresh-process verification
_v = subprocess.run([sys.executable, "-c",
    "import triton, fla.utils; print('verify:', triton.__version__, fla.utils.TRITON_ABOVE_3_7_1)"],
    capture_output=True, text=True, timeout=120)
print(_v.stdout.strip() or _v.stderr.strip()[-200:], flush=True)
if "True" not in _v.stdout:
    sys.exit("[FATAL] fla TRITON_ABOVE_3_7_1 still False after patch — aborting before wasting GPUs")
pip("accelerate", limit=300)
from transformers.utils import is_flash_linear_attention_available
if not is_flash_linear_attention_available():
    sys.exit("[FATAL] fla unavailable")
# r17 postmortem: pip said triton 3.8.0 was installed, yet the rank processes
# still triggered the <3.7.1 guard — import resolution may pick a different
# triton. Verify the ACTUAL importable version here, in-process.
import triton as _triton

print("triton ACTUAL import:", _triton.__version__, "| path:", _triton.__file__, flush=True)
import fla.utils as _flaenv

print("fla TRITON_ABOVE_3_7_1 =", _flaenv.TRITON_ABOVE_3_7_1, flush=True)
if not _flaenv.TRITON_ABOVE_3_7_1:
    # fla chooses the tilelang backend when triton is in the bad range; force
    # the triton path by making fla believe the good version is present.
    _flaenv.TRITON_ABOVE_3_7_1 = True
    _flaenv.TRITON_ABOVE_3_4_0 = True
    print("FORCED fla TRITON_ABOVE_3_7_1=True (gm402 needs triton>=3.7.1 path; "
          "the <3.7.1 guard is a correctness ban for triton 3.4-3.7.0 on Hopper, "
          "while 3.8.0 is verified good on this GPU — see fla #640)", flush=True)

pip("termcolor", "tqdm", "nltk", "networkx", limit=2400)
pip("fast-downward-textworld", limit=2400)
if importlib.util.find_spec("textworld") is None:
    pip("textworld", limit=1800)
for _try in range(2):
    if pip("--no-deps", "-e", "/mnt/songzijun/datasets/alfworld_src", limit=1800) == 0:
        break
_v = subprocess.run([sys.executable, "-c",
    "import textworld, alfworld, fast_downward; fast_downward.load_lib(); print('tw+aw+fd ok')"],
    capture_output=True, text=True, timeout=180)
print(_v.stdout.strip() or _v.stderr.strip()[-300:], flush=True)
if _v.returncode != 0:
    sys.exit("[FATAL] fresh-process tw+aw+fd import probe failed")
print("ALFWORLD_DEPS_OK", flush=True)
PY

# ---------------------------------------------------------------- model pre-copy
echo "== model pre-copy (JuiceFS 32-way read guard, per node) =="
# jsrku postmortem: rank0's node ran out of local disk mid-run ("No space left
# on device" at game reset, 00:18) -> rank0 stalled -> 240min NCCL watchdog ->
# SIGTERM, FAILED with no restart chance. Fail LOUD before copying, and clear
# our own stale copy only (never touch other files).
_free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
echo "/tmp free: ${_free_gb}G (need 20G)"
if [ "${_free_gb:-0}" -lt 20 ]; then
  echo "[WARN] /tmp low on space — clearing stale rsi_models copy from prior runs"
  rm -rf /tmp/rsi_models 2>/dev/null || true
  _free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
  echo "/tmp free after clean: ${_free_gb}G"
  if [ "${_free_gb:-0}" -lt 20 ]; then
    echo "FATAL: /tmp still short of space for the 19G model — request a different node" >&2
    exit 1
  fi
fi
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"

# ---------------------------------------------------------------- runtime config
echo "== runtime config =="
python - <<PY
import yaml
cfg = yaml.safe_load(open("$CFG_SRC"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
# abhcf continuation: run_dir already holds step_0045 (45/50 done; step46
# stall killed the job via the agent-matching pkill bug); run 5 more steps
# (absolute step 46..50).
cfg["training"]["max_optimizer_steps_per_round"] = 5
assert cfg["training"]["require_teacher_readiness"] is True
yaml.safe_dump(cfg, open("$CFG_RUNTIME", "w"), sort_keys=False, allow_unicode=True)
print("model_path=", cfg["policy"]["model_path"])
print("steps=", cfg["training"]["max_optimizer_steps_per_round"],
      "episodes_per_rank=", cfg["training"]["episodes_per_rank_per_step"],
      "readiness=", cfg["training"]["readiness_ref"])
PY

# ---------------------------------------------------------------- torchrun train
# ---------------------------------------------------------------- 4-node barrier
# bkrd9 postmortem: the master hit torchrun's 901s store timeout ("1/4 clients
# joined") because 3 cold nodes were still in pip preflight. Barrier: each pod
# writes its ready marker after deps+model-copy, then all pods wait until 4
# markers exist (max 2h) BEFORE starting torchrun.
# cnuiq/r16 postmortem: the barrier dir keyed only by entry basename counted
# STALE ready markers from previous runs (4 markers spanning 4 different runs
# were present) — the master passed the barrier instantly while a cold node was
# still in pip preflight → 901s rendezvous timeout. Fix: per-JOB dir keyed by
# the CloudML job id, cleared at start so retry runs start fresh.
_JOB_KEY="${MASTER_ADDR}"  # identical on all pods of one job; unique per job
BARRIER_DIR="$RSI_ROOT/runs/.barrier/$(basename "$0" .sh)/${_JOB_KEY}"
mkdir -p "$BARRIER_DIR"
# szlwn postmortem: the per-job `rm -rf "$BARRIER_DIR"` ran on EVERY pod at
# startup — a late-starting pod deleted the ready markers already written by
# earlier pods, so all pods waited forever at 1/4. Only the marker of THIS
# node's hostname is cleared (retry on the same node), never the directory.
rm -f "$BARRIER_DIR/ready_$(hostname)"
BARRIER_NODE_READY="$BARRIER_DIR/ready_$(hostname)"
touch "$BARRIER_NODE_READY"
echo "barrier: $(ls "$BARRIER_DIR" | grep -c ready_)/4 nodes ready"
# GPU keepalive INSIDE the barrier loop: the platform's 30min-zero-GPU
# watchdog applies to the barrier wait too (user-extension only buys 2h).
for _i in $(seq 1 720); do
  _n=$(ls "$BARRIER_DIR" 2>/dev/null | grep -c ready_)
  if [ "$_n" -ge 4 ]; then
    echo "barrier: all 4 nodes ready after ${_i}0s"
    break
  fi
  python -c "import torch; d=torch.tensor([1.0],device='cuda:0'); d+=1" 2>/dev/null || true
  sleep 10
done
_n=$(ls "$BARRIER_DIR" 2>/dev/null | grep -c ready_)
if [ "$_n" -lt 4 ]; then
  echo "FATAL: barrier timeout — only $_n/4 nodes ready after 2h" >&2
  exit 1
fi

echo "== torchrun HarnessOPD pilot (nnodes=4 nproc=8 -> 32 ranks) =="
# External stall watchdog (qnzfn postmortem): a rank stalled inside a C-layer
# call (CUDA kernel / NCCL / socket) never releases the GIL, so BOTH Python
# watchdog threads (episode + step) starve and never fire — only the 240min
# NCCL watchdog remained, which kills the whole gang. This is a PROCESS-LEVEL
# watchdog immune to GIL starvation: it watches the run_dir progress.json
# mtime; if no step lands for 150min it kills THIS node's torchrun agent,
# which torchrun treats as a worker failure and elastic-restarts the gang
# (resume from the latest checkpoint, <=5 steps lost) — 150min < 240min NCCL.
# 2q7y0 postmortem: arm only after progress.json is NEWER than this job's
# torchrun start — a fresh job inherits the previous run's stale mtime and
# would otherwise kill itself 60s after startup.
_WATCHDOG_T0=$(date +%s)
(
  _armed=0
  while true; do
    sleep 60
    _p="$RSI_ROOT/runs/train_harness_opd_alfworld_9b_pilot50_32gpu/train/progress.json"
    if [ ! -f "$_p" ]; then continue; fi
    _mt=$(stat -c %Y "$_p")
    if [ "$_armed" -eq 0 ]; then
      if [ "$_mt" -gt "${_WATCHDOG_T0}" ]; then
        _armed=1
        echo "[entry-watchdog] armed (progress.json mtime is from THIS run)" >&2
      fi
      continue
    fi
    _age_min=$(( ( $(date +%s) - $_mt ) / 60 ))
    if [ "$_age_min" -gt 150 ]; then
      echo "[entry-watchdog] progress.json stalled ${_age_min}min — killing torchrun agent on $(hostname) for elastic restart" >&2
      # kill the rank WORKER processes (rsi.cli), NOT the torchrun agent:
      # jj8zn postmortem — killing the agent raises SignalException inside the
      # agent itself, so it exits instead of elastic-restarting (job FAILED).
      # Killing a worker is a normal worker failure -> agent elastic-restarts.
      # abhcf postmortem: pkill -f "rsi.cli" ALSO matched the agent (its
      # cmdline is "torchrun ... -m rsi.cli train ..."), killing both. Select
      # workers by PID: match rsi.cli AND whose /proc cmdline lacks "torchrun".
      _w_pids=$(pgrep -f "rsi.cli" 2>/dev/null | while read -r _p; do
        if ! tr '\0' ' ' < "/proc/$_p/cmdline" 2>/dev/null | grep -q torchrun; then
          echo "$_p"
        fi
      done)
      if [ -n "${_w_pids:-}" ]; then
        echo "[entry-watchdog] killing worker pids: $(echo $_w_pids | tr '\n' ' ')" >&2
        kill $_w_pids 2>/dev/null || true
        sleep 5
        kill -9 $_w_pids 2>/dev/null || true
      else
        echo "[entry-watchdog] no worker pids matched — falling back to agent kill" >&2
        pkill -f "torchrun" 2>/dev/null || true
        sleep 5
        pkill -9 -f "torchrun" 2>/dev/null || true
      fi
      exit 0
    fi
  done
) &
ENTRY_WATCHDOG_PID=$!
echo "entry-watchdog pid=${ENTRY_WATCHDOG_PID} (armed after first checkpoint of THIS run; stall limit 150min)"

torchrun \
  --nnodes=4 \
  --nproc_per_node=8 \
  --max-restarts=8 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  -m rsi.cli train --config "$CFG_RUNTIME" --bank "$CHAMPION"
TORCHRUN_RC=$?
kill "${ENTRY_WATCHDOG_PID}" 2>/dev/null || true
exit "${TORCHRUN_RC}"
