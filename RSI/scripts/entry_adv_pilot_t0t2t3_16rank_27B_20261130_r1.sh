#!/bin/bash
# 16-rank 2-node variant (2026-11-30) of the PROVEN 27B entry
# entry_adv_pilot_t0t2t3_8gpu_27B_20261127_r1.sh — for the Only-RL / Only-OPD
# ablations at the user-specified 16-GPU scale (2 nodes x 8 GPUs, the
# 4node32gpu-proven CloudML multinode pattern: MASTER_ADDR/NODE_RANK injected
# per pod, per-job ready-marker barrier with GPU keepalive, nnodes=2 torchrun).
# Training-recipe parity with the 8-GPU formal: configs set
# episodes_per_rank_per_step=1 so global episodes/step stays 16 (8x2 == 16x1)
# and target_optimizer_steps=142 is unchanged — only the per-rank shard halves.
# Diff vs the 8-GPU parent: (1) multinode env block, (2) per-node /tmp runtime
# config copy (two pods must not concurrently mutate the shared JuiceFS yaml),
# (3) 2-node barrier before torchrun, (4) torchrun nnodes=2 + node_rank +
# MASTER_ADDR. Everything else byte-identical.
# Parent header:
# entry_adv_pilot_t0t2t3_8gpu_20261122_r1.sh — minimal diff: model paths
# (Qwen3.5-27B ~52G) and this header only; all logic byte-identical.
# Original header: T0/T2/T3 10-step screening (guide §11.2) — one domain,
# one arm per job.
#   T0 = rl_only          (env advantage, OPD=0)          — base-chain control
#   T2 = opd-adv only     (env coefficient 0, alpha=0.05) — dense signal alone
#   T3 = opd-adv + env    (alpha=0.05 + batch-centered outcome) — main method
# Shared: lr=1e-5, wd=0, max_grad_norm=0.5, gap_clip=2, seed 17,
#         target_optimizer_steps=10, stop_after_zero_signal=3,
#         8 GPUs serial topology (4 episodes/rank ⇒ global batch 32).
# Arm/domain come from env: ADV_DOMAIN={webshop,alfworld} ADV_ARM={t0,t2,t3}
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
ADV_DOMAIN="${ADV_DOMAIN:?set ADV_DOMAIN=webshop|alfworld}"
ADV_ARM="${ADV_ARM:?set ADV_ARM=t0|t2|t3}"
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

# ---------- readable progress helpers (nohup .log debugging aid) ----------
step() { echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
info() { echo "    [$(date '+%H:%M:%S')] $*"; }
trap 'step "EXIT rc=$? line=$LINENO (adv-pilot $ADV_DOMAIN/$ADV_ARM)"' EXIT

# ------------------------------------------------------- multinode env
# 4node32gpu-proven pattern: CloudML injects MASTER_ADDR (node0 IP) and a node
# index env per pod; torchrun --node_rank must be 0..1 here.
NODE_RANK="${NODE_RANK:-${PET_NODE_RANK:-${NODE_INDEX:-${NODE_NUMBER:-}}}}"
if [ -z "${NODE_RANK:-}" ]; then
  echo "FATAL: NODE_RANK is not set (each pod needs 0..1)" >&2; exit 1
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

step "START adv-pilot domain=$ADV_DOMAIN arm=$ADV_ARM"
step "host=$(hostname) uid=$(id -u)"
# r2 fix (20261124, t-20261124142234-4tdfb): that container had NO bare
# `python` on PATH (dep chain died at line 1 with "python: command not
# found"). All invocations now use python3; fail loud here if even python3
# is absent so the next gap is diagnosable in one glance.
command -v python3 >/dev/null || { step "FATAL: python3 not on PATH"; exit 1; }
info "python3=$(command -v python3) | torchrun=$(command -v torchrun || echo MISSING)"
step "GPU topology:"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || echo "nvidia-smi FAILED"

export RSI_WEBSHOP_FULL_ALLOW=1
# r3->r4 fix (20261128, legh5/vn40i postmortems): fla's gated_delta_rule kernels
# must run on the TRITON backend, not tilelang (tilelang 0.1.11/0.1.15 both
# produce CUDA_ERROR_INVALID_IMAGE backward modules for the 27B's HV=48, two
# nodes). The dep chain now does deterministic shadow-removal (renames every
# triton*/tilelang* site dir to *.rsi_disabled) then installs triton==3.8.0
# fresh and HARD-FAILS if tilelang is still importable — tilelang unimportable
# BY DESIGN, fla's dispatcher falls through to its triton implementation
# (fall-through tolerance proven on E1-r2 pods). No PYTHONPATH trick: a python
# heredoc cannot export PYTHONPATH to the parent shell (vn40i NameError root
# cause). FLA_TILELANG=0 kept below as belt-and-suspenders.
# 27B OOM postmortem (5gpao attempts 1-4): allocator fragmentation tightened an
# already-marginal memory profile; expandable_segments reduces fragmentation.
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
# webshop's WebAgentTextEnv import chain touches openai, which refuses to
# even IMPORT without a non-empty key (trainverify proven placeholder).
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"

# ------------------------------------------------------- domain dep chain
# r2 lesson: the image python lacks the domain engines — reuse the PROVEN
# trainverify dep chains verbatim (webshop: torch 2.10/tf5.17/pyserini 2.0.0
# re-pin + cleantext/spacy tgz + web_agent_site unpack + symlinks + JVM;
# alfworld: fla/triton/tilelang pins + textworld/alfworld/fast-downward).
step "STAGE 1/6: domain dep chain ($ADV_DOMAIN)"
# 19:07 attempt-1 postmortem (webshop_t2am): bash reading this entry or the
# dep chain incrementally off JuiceFS can die mid-script with
# "error reading input file" (JuiceFS client stall). Copy to /tmp and exec
# there — the standard mitigation for this container family.
_RSI_SCRIPTS_LOCAL=/tmp/rsi_adv_pilot_scripts
mkdir -p "$_RSI_SCRIPTS_LOCAL"
# 19:55 postmortem: cp -f off JuiceFS returned 0 with a TRUNCATED copy (the
# 18:59 run died on bash syntax at the /tmp copy's line 68 while the JuiceFS
# source was intact). cp's exit code is not trustworthy on this FS — verify
# byte-for-byte with cmp and retry; bash -n each staged copy before use.
for _s in _deps_webshop_chain.sh _deps_alfworld_chain.sh; do
  _ok=0
  # 12:46 mfxne attempt-4 postmortem: cmp can FALSE-PASS when the JuiceFS read
  # stalls mid-file — source and copy truncate at the SAME point, cmp sees
  # identical bytes, and bash -n tolerates a heredoc that happens to close
  # just before the truncation. attempt-4 died exactly there (fla installed,
  # then bash echo'd the truncated remainder as errors). Sentinel check: the
  # staged copy must contain its chain's END-OF-CHAIN marker — a truncated
  # copy never does.
  case "$_s" in
    *_alfworld*) _sentinel="ALFWORLD_DEPS_OK" ;;
    *)           _sentinel="SPLIT_OK + deps ready" ;;
  esac
  for _try in 1 2 3 4 5; do
    cp -f "$RSI_ROOT/scripts/$_s" "$_RSI_SCRIPTS_LOCAL/$_s" 2>/dev/null
    if cmp -s "$RSI_ROOT/scripts/$_s" "$_RSI_SCRIPTS_LOCAL/$_s" \
       && bash -n "$_RSI_SCRIPTS_LOCAL/$_s" \
       && grep -qF "$_sentinel" "$_RSI_SCRIPTS_LOCAL/$_s"; then
      _ok=1; break
    fi
    info "staging $_s try $_try: copy mismatch/invalid/truncated — retrying"
    sleep 3
  done
  [ "$_ok" = "1" ] || { step "FATAL: staged $_s corrupted after 5 tries (JuiceFS read stall)"; exit 1; }
done
if [ "$ADV_DOMAIN" = "webshop" ]; then
  bash "$_RSI_SCRIPTS_LOCAL/_deps_webshop_chain.sh" || { step "FATAL: webshop dep chain failed"; exit 1; }
else
  bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
fi
step "STAGE 1/6 DONE: deps ready"
python3 -c "import torch; print('    torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| devices', torch.cuda.device_count())"
# iibhi postmortem: tilelang/TVM CUDA module from a STALE per-user JIT cache
# fails with CUDA_ERROR_INVALID_IMAGE on some nodes (pod /root is fresh but the
# cache may live on the shared home). Clear it before torchrun so kernels JIT
# against THIS node's arch.
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true

echo "== adv-pilot arm=$ADV_ARM domain=$ADV_DOMAIN (10 optimizer steps) =="
step "STAGE 2/6: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/" && info "model copied: $(du -sh "$MODEL_LOCAL" | cut -f1)"
else
  info "model already staged: $(du -sh "$MODEL_LOCAL" | cut -f1)"
fi
step "STAGE 2/6 DONE"

# 20261124: formal 50-step runs reuse this entry via CFG_NAME (default keeps
# the proven 10-step screening path byte-identical).
CFG="${CFG_NAME:-$RSI_ROOT/configs/adv_pilot_20261122/${ADV_DOMAIN}_${ADV_ARM}_10step.yaml}"
test -f "$CFG" || { echo "FATAL: config missing: $CFG" >&2; exit 1; }

# rewrite the model path + runs root into a PER-NODE /tmp runtime copy: with
# two pods, concurrent safe_dump to the shared JuiceFS yaml would race — the
# 32gpu entry used the same CFG_RUNTIME pattern (each node its own file).
CFG_RUNTIME=/tmp/rsi_cfg_16r_${ADV_ARM}_${NODE_RANK}.yaml
cp -f "$CFG" "$CFG_RUNTIME"
CFG="$CFG_RUNTIME"
python3 - "$CFG" << 'PYEOF'
import sys, yaml
p = sys.argv[1]
cfg = yaml.safe_load(open(p))
cfg["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-27B"
cfg["execution"]["runs_root"] = "/mnt/songzijun/Capability_Evolution/RSI/runs"
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
t = cfg["training"]
print("config ready:", p)
print("  method:", t.get("method"), "| opd_normalize:", t.get("opd_normalize"),
      "| alpha_adv:", t.get("alpha_adv"), "| gap_clip:", t.get("gap_clip"),
      "| reference_beta:", t.get("reference_beta"))
print("  target_steps:", t.get("target_optimizer_steps"),
      "| stop_zero:", t.get("stop_after_zero_signal_batches"),
      "| dump_dir:", t.get("decision_dump_dir", "(off)"))
PYEOF
step "STAGE 3/6 DONE"

# r4 backend state: exported HERE (after the dep chain's shadow-removal +
# fresh triton 3.8.0 install, and after CFG exists for the provenance path).
# The dep chain guarantees triton 3.8.0 wins the import and tilelang is
# unimportable; FLA_TILELANG=0 additionally routes fla away from any tilelang
# backend if one somehow reappears.
export FLA_TILELANG=0
# Version provenance probe (fresh subprocess = same resolution as the torchrun
# workers): records which triton/fla ACTUALLY win the import, into a persistent
# JuiceFS JSON — pod logs die with the pod, this file does not. tilelang is
# recorded via find_spec (no import) and MUST be unimportable.
# Tripwires (fail loud here instead of burning a queue cycle):
# (a) image triton 3.6.0 (< 3.7.1) is in fla's Hopper refusal range = doomed;
# (b) tilelang importable again = the INVALID_IMAGE state (legh5/4ddzx/5gpao).
step "STAGE 3.5/6: kernel backend provenance probe"
_VDIR="$RSI_ROOT/runs/$(python3 -c "import yaml; print(yaml.safe_load(open('$CFG'))['campaign_id'])")/train"
mkdir -p "$_VDIR"
python3 - "$_VDIR" <<'PYVER'
import json, os, subprocess, sys, time
vd = sys.argv[1]
code = ("import importlib.util, json, triton, fla; "
        "_tl = importlib.util.find_spec('tilelang'); "
        "print(json.dumps({'triton': [triton.__version__, triton.__file__], "
        "'fla': [getattr(fla, '__version__', '?'), fla.__file__], "
        "'tilelang_spec': (_tl.origin if _tl else None)}))")
r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
try:
    info = json.loads(r.stdout)
except Exception:
    info = {"probe_error": (r.stderr or r.stdout)[-400:]}
info["pythonpath_head"] = os.environ.get("PYTHONPATH", "").split(":")[0]
info["fla_tilelang_env"] = os.environ.get("FLA_TILELANG", "(unset)")
info["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
out = os.path.join(vd, f"env_versions_{time.strftime('%H%M%S')}.json")
json.dump(info, open(out, "w"), indent=2)
print("  kernel backend provenance:", json.dumps(info, ensure_ascii=False)[:400])
print("  written:", out, flush=True)
tv = info.get("triton", ["?"])[0]
def _lt(a, b):
    try:
        return tuple(int(x) for x in a.split(".")[:3]) < tuple(int(x) for x in b.split(".")[:3])
    except Exception:
        return True
if _lt(str(tv), "3.7.1"):
    print(f"  FATAL: triton {tv} (< 3.7.1) is in fla's Hopper refusal range — "
          "the shadow-removal + fresh-install did not take effect", flush=True)
    sys.exit(1)
_tls = info.get("tilelang_spec")
if _tls:
    print(f"  FATAL: tilelang still importable ({_tls}) — fla would pick its "
          "tilelang backend and die in cuModuleLoadData (legh5/4ddzx/5gpao)",
          flush=True)
    sys.exit(1)
print("  tilelang unimportable as designed — tripwires passed", flush=True)
PYVER
_PROBE_RC=$?
[ "$_PROBE_RC" = "0" ] || { step "FATAL: backend provenance probe failed (rc=$_PROBE_RC) — see env_versions JSON above"; exit 1; }
step "STAGE 3.5/6 DONE"

python3 - "$CFG" << 'PYEOF2'
import os, sys, yaml
# ADV_BANK (derived-adapter banks like the §5.4-1 guidance bank) bypasses the
# readiness gate: the artifact binds the ORIGINAL veto champion digest.
if os.environ.get("ADV_BANK"):
    p = sys.argv[1]
    cfg = yaml.safe_load(open(p))
    cfg["training"]["require_teacher_readiness"] = False
    yaml.safe_dump(cfg, open(p, "w"), sort_keys=False, allow_unicode=True)
    print("readiness gate BYPASSED (ADV_BANK derived-adapter mode)")
PYEOF2

step "STAGE 4/6: data prepare (frozen split manifest)"
python3 -m rsi.cli data prepare --config "$CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', list(d.get('domains', {}).keys()))"
python3 -m rsi.cli data validate --config "$CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
step "STAGE 4/6 DONE"

# bank: readiness-bound champion per domain; ADV_BANK overrides (e.g. the
# §5.4-1 guidance bank banks/alfworld_bank_adv_v1 — a derived adapter whose
# readiness artifact binds the ORIGINAL veto champion, so the formal gate is
# bypassed explicitly and recorded in the job description).
if [ -n "${ADV_BANK:-}" ]; then
  BANK="$ADV_BANK"
  export RSI_ADV_READINESS_BYPASS=1
elif [ "$ADV_DOMAIN" = "webshop" ]; then
  BANK="$RSI_ROOT/runs/e1_webshop_9b_trace_r11/evolve/champion.json"
else
  BANK="$RSI_ROOT/runs/e1_alfworld_9b_r5/evolve/champion.json"
fi
test -e "$BANK" || { echo "FATAL: champion bank not found: $BANK" >&2; exit 1; }
step "STAGE 5/6: bank = $BANK"
info "bank files: $(ls "$BANK" 2>/dev/null | tr '\n' ' ')"

# torchrun single node 8 ranks (unset CloudML-injected rank env, 9ixnl rule)
unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
# JAVA_HOME fallback (round-8, 21:10): the dep chain validates the JVM in its
# own python process, but exports don't cross back into this shell. Re-resolve
# here so the torchrun training processes inherit it — webshop rollout calls
# LuceneSearcher, which needs libjvm.so via pyjnius (JAVA_HOME-based lookup).
if [ -z "${JAVA_HOME:-}" ]; then
  for _cand in /usr/lib/jvm/java-21-openjdk-amd64 /usr/lib/jvm/java-17-openjdk-amd64 \
               /usr/lib/jvm/java-11-openjdk-amd64 \
               /opt/java-21-openjdk-amd64 /opt/java-17-openjdk-amd64; do
    [ -f "$_cand/lib/server/libjvm.so" ] && { export JAVA_HOME="$_cand"; break; }
  done
  if [ -z "${JAVA_HOME:-}" ]; then
    _JH="$(python3 - <<'PYJH'
try:
    import jdk4py, os
    print(os.path.join(os.path.dirname(jdk4py.__file__), "java-runtime"))
except Exception:
    pass
PYJH
)"
    [ -n "$_JH" ] && export JAVA_HOME="$_JH"
  fi
fi
info "JAVA_HOME=${JAVA_HOME:-UNSET} (LuceneSearcher needs it)"
step "STAGE 6/6: torchrun 2x8=16 ranks (training starts — watch metrics_global.jsonl)"

# live progress tailer: sample the global metrics file every 60s into this log
METRICS_DIR="$RSI_ROOT/runs/$(python3 -c "import yaml,sys; print(yaml.safe_load(open('$CFG'))['campaign_id'])")/train"
(
  while true; do
    sleep 60
    if [ -f "$METRICS_DIR/metrics_global.jsonl" ]; then
      tail -1 "$METRICS_DIR/metrics_global.jsonl" | python3 -c "
import json,sys
try:
    d = json.loads(sys.stdin.read())
    rl = d.get('rl_metrics', {})
    print('    [metrics] step=%s mean_r=%.3f opt_done=%s pos=%.1f neg=%.1f rows=%s skip=%s' % (
        d.get('step'), d.get('global_reward_mean', 0), d.get('optimizer_steps_done'),
        rl.get('adv_positive_sum', 0), rl.get('adv_negative_sum', 0),
        rl.get('n_token_adv_rows', 0), d.get('skip_reason')))
except Exception:
    pass
" 2>/dev/null
    fi
  done
) &
TAILER_PID=$!

# ------------------------------------------------------- 2-node barrier
# bkrd9 postmortem (32gpu): the master hit torchrun's 901s store timeout
# ("1/2 clients joined") because the peer node was still in pip preflight /
# 52G model copy. Barrier: each pod writes its ready marker AFTER deps+model
# copy, then all pods wait until 2 markers exist (max 2h) BEFORE torchrun.
# szlwn postmortem: clear only THIS node's marker (retry on same node), never
# the directory. GPU keepalive inside the loop: the platform's 30min-zero-GPU
# watchdog applies to the barrier wait too.
_JOB_KEY="${MASTER_ADDR}"  # identical on all pods of one job; unique per job
BARRIER_DIR="$RSI_ROOT/runs/.barrier/16r_${ADV_ARM}/${_JOB_KEY}"
mkdir -p "$BARRIER_DIR"
rm -f "$BARRIER_DIR/ready_$(hostname)"
touch "$BARRIER_DIR/ready_$(hostname)"
echo "barrier: $(ls "$BARRIER_DIR" 2>/dev/null | grep -c ready_)/2 nodes ready"
for _i in $(seq 1 720); do
  _n=$(ls "$BARRIER_DIR" 2>/dev/null | grep -c ready_)
  if [ "$_n" -ge 2 ]; then
    echo "barrier: all 2 nodes ready after ${_i}0s"
    break
  fi
  python3 -c "import torch; d=torch.tensor([1.0],device='cuda:0'); d+=1" 2>/dev/null || true
  sleep 10
done
_n=$(ls "$BARRIER_DIR" 2>/dev/null | grep -c ready_)
if [ "$_n" -lt 2 ]; then
  echo "FATAL: barrier timeout — only $_n/2 nodes ready after 2h" >&2
  exit 1
fi

unset RANK WORLD_SIZE LOCAL_RANK PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT 2>/dev/null || true
# 20261124: --max-restarts gives transient crashes (node jitter, JuiceFS stall)
# an automatic elastic restart; service.py resumes from the latest checkpoint
# in run_dir (TORCHELASTIC_RESTART_COUNT>0 gate) instead of silently
# restarting from step 0 and overwriting checkpoints.
# 23:15 postmortem (round-10): the 16/16 infra-episode root cause was
# invisible — `| tail -150` kept only the last 150 lines, and NCCL socket
# noise drowned the `[train] rank0 episode error: ...` diagnostics. Keep the
# FULL training log on disk and tail a bounded window into this .log.
torchrun \
  --nnodes=2 --nproc_per_node=8 \
  --max-restarts="${TORCHRUN_MAX_RESTARTS:-3}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
  -m rsi.cli train --config "$CFG" --bank "$BANK" 2>&1 | tee /tmp/rsi_train_full.log | tee "$RSI_ROOT/runs/$(python3 -c "import yaml,sys; print(yaml.safe_load(open('$CFG'))['campaign_id'])")/train/train_full_attempt_$(date +%H%M%S).log" | tail -150
TRAIN_RC=${PIPESTATUS[0]}
kill $TAILER_PID 2>/dev/null

step "TRAINING EXIT rc=$TRAIN_RC"
# final summary digest
RESULT="$METRICS_DIR/train_result.json"
if [ -f "$RESULT" ]; then
  step "FINAL SUMMARY"
  python3 - "$RESULT" << 'PYSUM'
import json, sys, statistics
d = json.load(open(sys.argv[1]))
tr = d.get("reward_trace", [])
print("  ok:", d.get("ok"), "| steps:", d.get("global_steps"),
      "| opt_done:", d.get("optimizer_steps_done"),
      "| rollout_batches:", d.get("rollout_batches_done"))
print("  reward_trace n=%d mean=%.4f min=%.4f max=%.4f" % (
    len(tr), statistics.fmean(tr) if tr else 0,
    min(tr) if tr else 0, max(tr) if tr else 0))
print("  checkpoint:", d.get("checkpoint"))
print("  export:", d.get("export", {}).get("artifact", {}).get("adapter_digest", "(none)"))
PYSUM
else
  step "WARNING: no train_result.json — training did not complete cleanly; check the torchrun output above"
fi
step "adv-pilot END ($ADV_DOMAIN/$ADV_ARM)"
