#!/bin/bash
# Minimal persistence probe: does the pod's JuiceFS mount WRITE at all?
set -uo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
mkdir -p "$RSI_ROOT/runs/persist_probe"
echo "pod up $(date)" >> "$RSI_ROOT/runs/persist_probe/marker.log"
echo "uid=$(id -u) gid=$(id -g) host=$(hostname)" >> "$RSI_ROOT/runs/persist_probe/marker.log"
df -h /mnt/songzijun >> "$RSI_ROOT/runs/persist_probe/marker.log" 2>&1
export PASSWORD="${CS_PASSWORD:-rsi-debug-2026}"
if [ ! -x /root/cs-4.95.2/bin/code-server ]; then
  mkdir -p /root/cs-4.95.2
  tar -xzf /mnt/songzijun/downloads/code-server-4.95.2.tar.gz -C /root/cs-4.95.2 --strip-components=1
fi
echo "cs staged $(date)" >> "$RSI_ROOT/runs/persist_probe/marker.log"
while true; do
  echo "heartbeat $(date)" >> "$RSI_ROOT/runs/persist_probe/marker.log"
  sleep 30
done
