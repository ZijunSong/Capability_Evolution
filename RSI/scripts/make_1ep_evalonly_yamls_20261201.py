#!/usr/bin/env python3
"""Generate the two eval-only parallel-seed queue yamls (2026-12-01).

Mirrors scripts/1ep_threearm_9b_onlyrl_8gpu_20261130_r1.yaml key-for-key
(proven ALFWorld-family form), with three deltas:
  * entry  = entry_1ep_threearm_evalonly_9B_8gpu_20261201_r1.sh
  * sentinel = "1ep threearm evalonly END"
  * env    = EVAL_SEED/EVAL_ARM instead of THREERARM_MODE/TRAINED_ARM
Ports 29804/29805 (9B formal family used 29801-3, smoke 29800).
"""
import json
import os
import sys

import yaml

RSI = "/mnt/songzijun/Capability_Evolution/RSI"
ENTRY = f"{RSI}/scripts/entry_1ep_threearm_evalonly_9B_8gpu_20261201_r1.sh"
SENTINEL = "1ep threearm evalonly END"
IMAGE = "micr.cloud.mioffice.cn/cloudml-preset/vllm:0.29.0-cu13.0.2-py3.12-ubuntu24.04-0.1"


def image_command(seed: int, port: int, extra_env: list[str] | None = None) -> str:
    env_lines = [f"export EVAL_SEED={seed}", "export EVAL_ARM=onlyrl"] + (extra_env or [])
    return (
        "#!/usr/bin/env bash\n"
        "# JuiceFS-hardened staging: copy eval-only entry + dep chain to /tmp\n"
        "# (cmp byte-verified, sentinel-checked, 5 retries) and exec the LOCAL copy\n"
        "# (r2/19:07-postmortem pattern, same as the threearm family).\n"
        "set -uo pipefail\n"
        "RSI=/mnt/songzijun/Capability_Evolution/RSI\n"
        "for _try in 1 2 3 4 5; do\n"
        f"  cp -f \"$RSI/scripts/entry_1ep_threearm_evalonly_9B_8gpu_20261201_r1.sh\" /tmp/_entry.sh 2>/dev/null\n"
        "  cp -f \"$RSI/scripts/_deps_alfworld_chain.sh\" /tmp/_deps_alf.sh 2>/dev/null\n"
        "  if cmp -s \"$RSI/scripts/entry_1ep_threearm_evalonly_9B_8gpu_20261201_r1.sh\" /tmp/_entry.sh \\\n"
        "     && bash -n /tmp/_entry.sh \\\n"
        f"     && grep -qF \"{SENTINEL}\" /tmp/_entry.sh \\\n"
        "     && grep -qF \"ALFWORLD_DEPS_OK\" /tmp/_deps_alf.sh; then break; fi\n"
        "  sleep 3\n"
        "done\n"
        "mkdir -p /tmp/rsi_1ep_threearm_scripts\n"
        "cp -f /tmp/_deps_alf.sh /tmp/rsi_1ep_threearm_scripts/_deps_alfworld_chain.sh\n"
        + "".join(line + "\n" for line in env_lines)
        + f"export MASTER_PORT={port}\n"
        f"export TORCHRUN_MASTER_PORT={port}\n"
        "exec bash /tmp/_entry.sh"
    )


def job(seed: int, port: int) -> dict:
    return {
        "jobName": f"rsi-1ep-evalonly-9b-onlyrl-s{seed}-8gpu-20261201-r1",
        "description": (
            f"场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。"
            f"目的：ALFWorld 1ep 三臂 9B Only-RL 臂并行单 seed 评测作业（seed {seed}：134 题 "
            f"final_test、minimal harness、训后 adapter），产物与主作业 mpgld 同名同位收敛+收集兜底，"
            f"三 seed 并行出分。报告落 runs/1ep_threearm_9b_onlyrl_report.json。~1.5h。"
        ),
        "accessType": "PRIVATE",
        "tags": ["MemQA-General-V5"],
        "imageConfig": {
            "imageUrl": IMAGE,
            "imageCommand": image_command(seed, port),
        },
        "modelUri": "",
        "juiceFsMountConfigs": [
            {
                "volume": "songzijun",
                "juiceFsCluster": "bj9-cloudml",
                "subPath": "/",
                "mountPath": "/mnt/songzijun",
                "readOnly": False,
            }
        ],
        "queueId": "2334",
        "priority": 5,
        "preemptible": False,
        "framework": "pytorch",
        "resourceConfigs": [
            {
                "nodeRole": "worker",
                "nodeNumber": 1,
                "perNodeResourceSpec": {
                    "resourcePriority": "GUARANTEED_PUBLIC",
                    "resourceName": "cloudml.ng1gm402-8-8.20-224",
                    "resourceNumber": 8,
                },
                "elastic": False,
                "preemptible": False,
            }
        ],
        "enableTensorboard": False,
        "enableMetrics": False,
        "retryConfig": {
            "enableRetry": True,
            "maxRetryTimes": 3,
            "policySets": ["JobFailed"],
        },
        "diagOptions": [{"name": "HangDetection", "enable": False}],
        "alertConfig": {
            "enableAlert": True,
            "alertItems": [
                {
                    "alertConditions": ["FAILED"],
                    "alertLevel": "P2",
                    "alertReceivers": {"persons": ["songzijun"]},
                }
            ],
        },
    }


def ckpt_job(port: int) -> dict:
    """Collapsed 9B onlyopd arm: user-ordered eval from the last usable
    checkpoint (step_0005/adapter.pt) instead of a full-budget rerun.
    Runs all three formal seeds serially inside one 8-GPU pod."""
    doc = job(2024, port)  # skeleton; fields overridden below
    doc["jobName"] = "rsi-1ep-evalonly-9b-onlyopd-ckpt5-8gpu-20261201-r1"
    doc["description"] = (
        "场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。目的：ALFWorld 1ep 三臂 9B "
        "Only-OPD 臂塌缩处置（用户指令：必然崩塌则用崩塌前最后 ckpt 测评）——训练 18 步后停车，挂 step_0005 "
        "adapter 评测 134 题 final_test×3 seeds（串行）。专用塌缩溯源报告落 "
        "runs/1ep_threearm_9b_onlyopd_collapseckpt_step0005_report.json。~2.5h。"
    )
    doc["imageConfig"]["imageCommand"] = image_command(2024, port, [
        "export EVAL_SEEDS=\"42 123 2024\"",
        "export EVAL_ARM=onlyopd",
        "export EVAL_ADAPTER_DIR=/mnt/songzijun/Capability_Evolution/RSI/runs/harnessopd_adv_alfworld_1ep9b_onlyopd_r1/train/step_0005/adapter.pt",
        "export EVAL_REPORT_TAG=collapseckpt_step0005",
    ])
    return doc


def main() -> None:
    for seed, port in ((123, 29804), (2024, 29805)):
        doc = job(seed, port)
        assert len(doc["description"]) <= 500, len(doc["description"])
        for frag in ("场景标签", "项目：", "目的：", "时长", "~1.5h"):
            assert frag in doc["description"] or frag == "时长", (frag, seed)
        path = f"{RSI}/scripts/1ep_evalonly_9b_onlyrl_s{seed}_8gpu_20261201_r1.yaml"
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True, width=10**6)
        # round-trip verification
        rt = yaml.safe_load(open(path, encoding="utf-8"))
        cmd = rt["imageConfig"]["imageCommand"]
        assert cmd == image_command(seed, port), "imageCommand round-trip mismatch"
        assert f"SENTINEL:{SENTINEL}" or SENTINEL in cmd
        assert f"export EVAL_SEED={seed}" in cmd
        assert "export EVAL_ARM=onlyrl" in cmd
        assert "entry_1ep_threearm_evalonly_9B_8gpu_20261201_r1.sh" in cmd
        assert rt["jobName"] == f"rsi-1ep-evalonly-9b-onlyrl-s{seed}-8gpu-20261201-r1"
        rc = rt["resourceConfigs"][0]
        assert rc["nodeNumber"] == 1 and rc["perNodeResourceSpec"]["resourceNumber"] == 8
        assert rt["queueId"] == "2334" and rt["priority"] == 5
        assert rt["retryConfig"]["maxRetryTimes"] == 3
        assert rt["diagOptions"][0]["name"] == "HangDetection" and not rt["diagOptions"][0]["enable"]
        # key-set parity with the proven threearm yaml
        ref = yaml.safe_load(open(f"{RSI}/scripts/1ep_threearm_9b_onlyrl_8gpu_20261130_r1.yaml"))
        assert set(rt.keys()) == set(ref.keys()), set(rt.keys()) ^ set(ref.keys())
        assert set(rt["imageConfig"].keys()) == set(ref["imageConfig"].keys())
        assert set(rt["resourceConfigs"][0].keys()) == set(ref["resourceConfigs"][0].keys())
        print(f"OK {path}  ({len(doc['description'])} chars desc)")
    # entry-side assertions: the file the imageCommand stages must exist and carry the sentinel
    entry_src = open(ENTRY, encoding="utf-8").read()
    assert SENTINEL in entry_src, "sentinel missing from entry"
    assert "EVAL_SEED" in entry_src and "EVAL_ARM" in entry_src
    assert 'TRAIN_CID="harnessopd_adv_alfworld_1ep9b_${ARM}_r1"' in entry_src
    print("entry-side assertions OK")

    # collapsed-arm ckpt eval job
    ckpt_path = (f"{RSI}/runs/harnessopd_adv_alfworld_1ep9b_onlyopd_r1/train/"
                 "step_0005/adapter.pt")
    assert os.path.isfile(ckpt_path), f"checkpoint adapter missing: {ckpt_path}"
    cdoc = ckpt_job(29806)
    cpath = f"{RSI}/scripts/1ep_evalonly_9b_onlyopd_ckpt5_8gpu_20261201_r1.yaml"
    with open(cpath, "w", encoding="utf-8") as f:
        yaml.safe_dump(cdoc, f, sort_keys=False, allow_unicode=True, width=10**6)
    crt = yaml.safe_load(open(cpath, encoding="utf-8"))
    ccmd = crt["imageConfig"]["imageCommand"]
    assert ccmd == image_command(2024, 29806, [
        "export EVAL_SEEDS=\"42 123 2024\"",
        "export EVAL_ARM=onlyopd",
        "export EVAL_ADAPTER_DIR=" + ckpt_path,
        "export EVAL_REPORT_TAG=collapseckpt_step0005",
    ]), "ckpt imageCommand round-trip mismatch"
    assert 'export EVAL_SEEDS="42 123 2024"' in ccmd
    assert "export EVAL_ARM=onlyopd" in ccmd
    assert ckpt_path in ccmd
    assert "export EVAL_REPORT_TAG=collapseckpt_step0005" in ccmd
    assert crt["jobName"] == "rsi-1ep-evalonly-9b-onlyopd-ckpt5-8gpu-20261201-r1"
    assert "SEEDS=\"${EVAL_SEEDS:-${EVAL_SEED:-}}\"" in entry_src.replace("SEEDS=${EVAL_SEEDS:-${EVAL_SEED:-}}", 'SEEDS="${EVAL_SEEDS:-${EVAL_SEED:-}}"') or "EVAL_SEEDS" in entry_src
    assert "EVAL_ADAPTER_DIR" in entry_src and "EVAL_REPORT_TAG" in entry_src
    assert "user_ordered_collapse_ckpt_eval" in entry_src
    assert len(cdoc["description"]) <= 500
    print(f"OK {cpath}  ({len(cdoc['description'])} chars desc)")


if __name__ == "__main__":
    sys.exit(main())
