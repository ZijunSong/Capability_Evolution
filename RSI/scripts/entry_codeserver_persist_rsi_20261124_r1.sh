#!/bin/bash
# RSI persistent debugging instance (code-server-persistence.md §1 design):
# code-server FOREGROUND = pod main process (never exits -> pod persists);
# RSI warm-up background job; all logs to JuiceFS.
set -uo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PASSWORD="${CS_PASSWORD:-rsi-debug-2026}"
cd "$RSI_ROOT"

echo "== [persist] RSI code-server debug instance starting $(date) =="

# stage code-server from our JuiceFS tarball into local disk (fast, survives
# pod restarts without re-download)
if [ ! -x /root/cs-4.95.2/bin/code-server ]; then
  mkdir -p /root/cs-4.95.2
  tar -xzf /mnt/songzijun/downloads/code-server-4.95.2.tar.gz -C /root/cs-4.95.2 --strip-components=1
fi
CS_BIN=/root/cs-4.95.2/bin/code-server

# ---- background: model pre-copy + dep warm (idempotent) ----
(
  MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
  MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
  if [ ! -f "$MODEL_LOCAL/config.json" ]; then
    mkdir -p "$MODEL_LOCAL"
    cp -r "$MODEL_SRC/." "$MODEL_LOCAL/" && echo "[warm] model pre-copied $(date)" >> /mnt/songzijun/Capability_Evolution/RSI/runs/persist_warm.log
  fi
) > /mnt/songzijun/Capability_Evolution/RSI/runs/persist_warm.log 2>&1 &

mkdir -p /mnt/songzijun/Capability_Evolution/RSI/runs

# ---- background: JuiceFS-commanded debug agent (sub-minute iteration loop;
# we drop command.json on the shared volume, the agent executes it on the
# persistent 8 GPUs and logs back to the same volume — no requeueing) ----
nohup python3 "$RSI_ROOT/scripts/persist_agent.py" \
  >> "$RSI_ROOT/runs/persist_agent.log" 2>&1 &
echo "[persist] debug agent started"

# ---- foreground: code-server = pod main process ----
# foreground supervisor: code-server must NEVER be the single point of pod
# death (kivyu/r3 both silently exited after minutes).  Restart it forever —
# the pod lives as long as THIS loop runs.
# JuiceFS hardening: user-data on LOCAL disk; JuiceFS workspace file-watches
# storm node's fs watcher on big trees (19GB model dir lives under RSI_ROOT) —
# exclude heavy paths from watching.
export XDG_DATA_HOME=/root/cs-data
export XDG_CONFIG_HOME=/root/cs-config
mkdir -p "$XDG_DATA_HOME" "$XDG_CONFIG_HOME"
while true; do
  "$CS_BIN" \
    --bind-addr 0.0.0.0:8080 "$RSI_ROOT" \
    --auth password \
    --disable-telemetry \
    --disable-update-check \
    >> "$RSI_ROOT/runs/codeserver.log" 2>&1
  _rc=$?
  echo "[persist] code-server exited rc=$_rc — restarting in 5s $(date)" \
    >> "$RSI_ROOT/runs/codeserver.log"
  sleep 5
done
