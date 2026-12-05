#!/usr/bin/env bash
# Submit the ALFWorld 27B round-B1 THREE-ARM train job (2026-12-05, plan v2
# §5.1/§5.2, gated on the 27B probe formal GREEN verdict — recorded in
# docs/alfworld_roundB1_probe_partial_internalization_20261205.md 迭代 4).
#
# 烟测铁律: submit ROUND_TRAIN_SMOKE=1 FIRST and let the entry go green
# end-to-end (3 arms x 3 batches, smoke-only cids) before any formal submit.
#
# Modes:
#   ROUND_TRAIN_SMOKE=1              -> smoke: ONE job loops arms A,B,C
#                                       (env ROUND_LAUNCH_CONFIGS="a:b:c")
#   ROUND_TRAIN_SMOKE=0 ROUND_ARM=B  -> formal: ONE arm per job, 21 batches
#                                       (env ROUND_LAUNCH_CONFIG=<arm yaml>)
#
# Topology = the proven 27B 16-GPU formal shape (ALFWorld 1ep threearm /
# webshop round train): 2 nodes x 8 GPUs, torchrun --nnodes=2, 16 ranks x
# eprps 1 = 16 episodes/step matching the frozen 42-batch schedule (B1
# consumes batches 0..20).  queue 2334 / priority 5; retry 5 (27B multinode
# precedent — RSI_TRAIN_RESUME=1 + train_valid idempotency make retries
# resume, and qk2il burned out at 2).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${SCRIPT_DIR}/entry_round_b1train_27B_16gpu_20261205_r1.sh"
SMOKE="${ROUND_TRAIN_SMOKE:-0}"
ARM="${ROUND_ARM:-}"
TAG="${ROUND_TRAIN_TAG:-}"
LAUNCH_DIR=/mnt/songzijun/Capability_Evolution/RSI/runs/round_20261202/launch

ENV_ARGS=()
case "$SMOKE" in
  1)
    JOB_NAME="rsi-roundb1train-smoke-alfworld27b-16gpu-20261205-r1${TAG}"
    LAUNCHES="${ROUND_LAUNCH_CONFIGS:-$LAUNCH_DIR/alfworld_27b_roundB1_smoke_arma.yaml:$LAUNCH_DIR/alfworld_27b_roundB1_smoke_armb.yaml:$LAUNCH_DIR/alfworld_27b_roundB1_smoke_armc.yaml}"
    N=$(printf '%s' "$LAUNCHES" | awk -F: '{print NF}')
    [ "$N" = "3" ] || { echo "FATAL: smoke ROUND_LAUNCH_CONFIGS needs 3 colon-separated paths, got $N: $LAUNCHES"; exit 1; }
    IFS=':' read -ra _P <<< "$LAUNCHES"
    for _p in "${_P[@]}"; do test -f "$_p" || { echo "FATAL: missing smoke launch config: $_p"; exit 1; }; done
    ENV_ARGS=(--env ROUND_MODE=smoke --env ROUND_LAUNCH_CONFIGS="${LAUNCHES}")
    ;;
  0)
    case "$ARM" in A|B|C) ;; *) echo "FATAL: formal needs ROUND_ARM=A|B|C"; exit 1;; esac
    JOB_NAME="rsi-roundb1train-alfworld27b-16gpu-20261205-r1-arm${ARM,,}${TAG}"
    LAUNCH="${ROUND_LAUNCH_CONFIG:-$LAUNCH_DIR/alfworld_27b_roundB1_arm${ARM,,}.yaml}"
    test -f "$LAUNCH" || { echo "FATAL: missing formal launch config: $LAUNCH"; exit 1; }
    ENV_ARGS=(--env ROUND_MODE=formal --env ROUND_ARM="${ARM}" --env ROUND_LAUNCH_CONFIG="${LAUNCH}")
    ;;
  *) echo "FATAL: ROUND_TRAIN_SMOKE must be 0|1"; exit 1;;
esac
test -f "${ENTRY}"
cml custom_train submit \
  --job_name "${JOB_NAME}" \
  --description "场景标签:MemQA-General-V5 | RSI round B1 ALFWorld 27B 三臂训练(plan v2 §5.1)。探针 formal GREEN(+2.08pp 4胜0负)后按预登记排产。A=纯outcome/B=min教师/C=q教师, 学生统一挂残余bank, auxiliary_mode=sampled_teacher_gap, 21步(烟测3步), 2节点x8卡torchrun, 冻结42批调度0..20段。烟测先行, 产物 runs/round_b1_27b_20261202_r1_arm{a,b,c}。pytest红/断言失败/非零rc即停, 不自动发评测。" \
  --access_type PRIVATE --tag MemQA-General-V5 \
  --image_url micr.cloud.mioffice.cn/songzijun/songzijun-cto:3050749-songzijun-cto \
  --framework pytorch --queue_id 2334 --priority 5 --preemptible=false \
  --juicefs_mount_configs '[{"volume":"songzijun","juiceFsCluster":"bj9-cloudml","subPath":"/","mountPath":"/mnt/songzijun","readOnly":false}]' \
  --resource_configs '[{"nodeRole":"worker","nodeNumber":2,"perNodeResourceSpec":{"resourcePriority":"GUARANTEED_PUBLIC","resourceName":"cloudml.ng1gm402-8-8.20-224","resourceNumber":8},"elastic":false,"preemptible":false}]' \
  "${ENV_ARGS[@]}" \
  --retry_config '{"enableRetry":true,"maxRetryTimes":5,"policySets":["JobFailed"]}' \
  --diag_options '[{"name":"HangDetection","enable":false}]' \
  --alert_config '{"enableAlert":true,"alertItems":[{"alertConditions":["FAILED"],"alertLevel":"P2","alertReceivers":{"persons":["songzijun"]}}]}' \
  --image_command "$(cat "${ENTRY}")"
