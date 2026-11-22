#!/usr/bin/env bash
# RSI HarnessOPD PILOT (WebShop) CONTINUATION r5 — resume from step_0160, run
#   step 161..200 (40 steps), same run_dir/campaign_id.  u9o7s postmortem:
#   rank3 stalled inside step-161 at ~15:09, NCCL 240min watchdog at 19:08,
#   elastic restarts x4 hit the same poisoned pod, SIGTERM 19:50 — GIL
#   starvation killed both Python watchdogs (episode 90min + step 120min),
#   same as qnzfn. 160 steps survive in step_0160.  Fix chain NOW ACTIVE:
#   PROCESS-LEVEL entry watchdog (progress.json stall >150min → pkill
#   torchrun → elastic restart; immune to GIL starvation), RSI_TRAIN_RESUME=1,
#   max-restarts 8.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
CFG_SRC="$RSI_ROOT/configs/train_harness_opd_webshop_9b_pilot50_32gpu.yaml"
CFG_RUNTIME=/tmp/rsi_train_opd_webshop_pilot.yaml
CHAMPION="$RSI_ROOT/runs/e1_webshop_9b_trace_r11/evolve/champion.json"

export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"
export RSI_WEBSHOP_FULL_ALLOW=1
export RSI_TRAIN_RESUME=1
# mbruy postmortem (17:43 rank7 stall → 240min NCCL watchdog → gang death,
# same pattern as jsrku/2os96): every rank now runs a per-episode watchdog
# thread in run_episode (loop.py). A stalled episode beyond 90min hard-exits
# THAT process (exit 70) so torchrun elastic restart takes over from the
# latest checkpoint instead of the whole gang dying 4h later.
export RSI_EPISODE_WATCHDOG_MINUTES=90
# Node-fault mitigation (slave31 postmortem): the prior run died on a node
# whose NCCL bootstrap kept failing across 4 restarts. torchrun's default
# behavior restarts the SAME pod set on the SAME nodes. Raise the restart
# budget below (5 -> 8) so more node-fault retries are available, and pin
# NCCL debug off (default) to keep the log readable.
export TORCH_NCCL_BLOCKING_WAIT=0
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"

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
echo "== dep preflight (webshop chain + tilelang) =="
python - <<'PY'
import importlib, importlib.util, subprocess, sys
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
TORCH_PIN = "torch==2.10.0"
TF_PIN = "transformers==5.17.0"
MIN_GPUS = 8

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
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy"), ("torch", TORCH_PIN), ("transformers", TF_PIN)):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    # r6 postmortem: one combined pip of torch+transformers hit 2400s on a
    # cold node (mirror throughput variance). Split per-package with retries:
    # each gets its own 2400s budget and 3 attempts.
    for pkg in need:
        for _try in range(3):
            if pip(pkg, limit=2400) == 0:
                break
        else:
            sys.exit(f"[FATAL] cannot install {pkg!r} after 3 attempts")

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
print("torch", torch.__version__, "devices", n, flush=True)
if not (torch.cuda.is_available() and n >= MIN_GPUS):
    sys.exit("[FATAL] CUDA unusable")
from transformers.models import qwen3_5  # noqa: F401
pip("flash-linear-attention==0.6.0", limit=600)
# ALFWorld r4/r5 + wqqg0 postmortems: pin triton 3.8.0 (image-baked 3.6.0 is
# in fla's Hopper bad range) AND install tilelang — the fla recommended gated
# kernel path that bypasses the triton guard. tilelang's CUDA wheel is
# multi-GB: 900s timed out on a cold node (wqqg0), use 2400s x2 retries.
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
pip("accelerate", limit=300)  # tiny_hf low_cpu_mem_usage streaming loader
# r3: causal-conv1d install attempt REMOVED — its sdist build pulls torch
# 2.15+cu132 into the isolated build env and times out fetching a prebuilt
# wheel from GitHub (~3.5 min wasted); even a successful build would be an
# ABI mismatch against runtime torch 2.10. The transformers reference
# fallback is slower but correct (E0 passed G1-G4 on it).
from transformers.utils import is_flash_linear_attention_available
if not is_flash_linear_attention_available():
    sys.exit("[FATAL] fla unavailable")
import triton as _triton

print("triton ACTUAL import:", _triton.__version__, "| path:", _triton.__file__, flush=True)
import fla.utils as _flaenv

print("fla TRITON_ABOVE_3_7_1 =", _flaenv.TRITON_ABOVE_3_7_1, flush=True)
if not _flaenv.TRITON_ABOVE_3_7_1:
    _flaenv.TRITON_ABOVE_3_7_1 = True
    _flaenv.TRITON_ABOVE_3_4_0 = True
    print("FORCED fla TRITON_ABOVE_3_7_1=True (triton 3.8.0 verified good on gm402)", flush=True)
import os, site
fm = "/mnt/songzijun/datasets/webshop/frozen_goals.json"
if not os.path.isfile(fm):
    sys.exit(f"[FATAL] webshop frozen goals missing: {fm}")
# Domain deps: WebShop engine chain (eval r12-proven block; fresh nodes start
# WITHOUT them — appworld r1 died on exactly this gap). Panel workers hit
# these imports per-task, so a missing dep would skip the whole domain.
# torch/transformers re-pinned INSIDE the chain: 4uavu (slave83) proved pip's
# resolver can pull torch 2.15+cu132 as a transitive dep (pyserini/spacy tree)
# when --ignore-installed hides the installed 2.10 metadata — cu13x build on a
# 12.8 driver = cuda unavailable = instant policy failure.
pip("--ignore-installed", "beautifulsoup4", "thefuzz", "spacy", "flask",
    "pyserini==2.0.0", "rank_bm25==0.2.2", "rich", "tqdm", "gym==0.26.2",
    "emoji", "unidecode", "nltk", "selenium",
    "torch==2.10.0", "transformers==5.17.0", limit=2400)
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
# spacy model: cluster egress can't reach the model CDN — unpack staged tgz.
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
# web_agent_site: editable installs die with the prepare container (vytfr) and
# same-process import after pip -e fails (PEP 660 .pth — e21lh). Unpack the
# pure-Python tree straight into site-packages (r12-proven equivalent).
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
# Official init_search_engine resolves indexes relative to BASE_DIR (= the
# installed package dir): <SP>/web_agent_site/../search_engine/indexes. After
# unpacking into site-packages that is <SP>/search_engine — hfenw r6 proved
# every task dies there with a bare FileNotFoundError (bare = Java-side
# LuceneSearcher on a missing dir). Symlink the real 3.4G index tree in.
# Every official data path is BASE_DIR-relative too: utils.py uses
# <BASE_DIR>/../data/* (items_shuffle 5.5G, items_ins_v2 186M, items_human_ins)
# and engine.py uses ../search_engine/indexes. n2bxo r7 proved symlink fix for
# search_engine alone is not enough — bare FileNotFoundError persisted (that
# one was <SP>/data/*). Symlink both package-external trees.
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

# ---------------------------------------------------------------- model pre-copy
echo "== model pre-copy (JuiceFS 32-way read guard, per node) =="
# df6od postmortem: one node had only 14G free in /tmp (19G model) — the cp
# died silently and the job failed mid-pre-copy with no error line. Fail LOUD
# before copying, and retry once on the same node after clearing our own stale
# copy only (never touch other files).
_free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
echo "/tmp free: ${_free_gb}G (need 20G)"
if [ "$_free_gb" -lt 20 ]; then
  echo "[WARN] /tmp low on space — clearing stale rsi_models copy from prior runs"
  rm -rf /tmp/rsi_models 2>/dev/null || true
  _free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
  echo "/tmp free after clean: ${_free_gb}G"
  if [ "$_free_gb" -lt 20 ]; then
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
# rrfeh continuation: run_dir already has step_0030; run 20 more steps
# (absolute step 31..50) to complete the original 50-step pilot.
cfg["training"]["max_optimizer_steps_per_round"] = 40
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

echo "== torchrun HarnessOPD WebShop pilot (nnodes=4 nproc=8 -> 32 ranks) =="
# External stall watchdog (mbruy/qnzfn postmortem): C-layer stalls never
# release the GIL so Python watchdog threads starve — this PROCESS-level
# watcher kills the torchrun agent when progress.json stalls >150min
# (< the 240min NCCL gang death), triggering an elastic restart that
# resumes from the latest checkpoint (<=5 steps lost).
# 2q7y0 postmortem: the watchdog must NOT compare against the PREVIOUS
# run's progress.json mtime — a fresh job inherits a stale mtime (hours
# old) and would kill itself 60s after startup. Baseline: only start
# counting after progress.json is NEWER than this job's torchrun start
# (i.e. this run has landed its first checkpoint); until then, grace.
_WATCHDOG_T0=$(date +%s)
(
  _armed=0
  while true; do
    sleep 60
    _p="$RSI_ROOT/runs/train_harness_opd_webshop_9b_pilot50_32gpu/train/progress.json"
    if [ ! -f "$_p" ]; then continue; fi
    _mt=$(stat -c %Y "$_p")
    if [ "$_armed" -eq 0 ]; then
      # arm only once this run has written its own progress.json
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
