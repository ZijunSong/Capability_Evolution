#!/usr/bin/env python3
"""Generate the 8 CloudML queue yamls for the ALFWorld 1-epoch three-arm
experiment (2026-11-30).  Programmatic + round-trip validation (the e2-eval r1
incident: imageCommand written at TOP level while the queue reads
imageConfig.imageCommand — this generator builds the nested dict and verifies
the exact field path the queue consumes)."""
import sys
import yaml
from pathlib import Path

RSI = Path("/mnt/songzijun/Capability_Evolution/RSI")
IMAGE = "micr.cloud.mioffice.cn/cloudml-preset/vllm:0.29.0-cu13.0.2-py3.12-ubuntu24.04-0.1"

JOBS = [
    # (yaml_name, jobName, entry, model_tag, gpus, mode, arm, port, retry, desc)
    ("1ep_threearm_9b_smoke_8gpu_20261130_r1.yaml",
     "rsi-1ep-threearm-9b-smoke-8gpu-20261130-r1",
     "entry_1ep_threearm_9B_8gpu_20261130_r1.sh", "9B", 8, "smoke", None, 29800, 2,
     "场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。"
     "目的：ALFWorld 1 epoch 三臂×9B 烟测（预注册 docs/alfworld_1ep_threearm_twomodel_20261130.md）："
     "单作业循环 harnessopd/onlyopd/onlyrl 三臂×(2 batch 训练+134 题 final_test seed42 评测)，"
     "判管线+训练健康（d_bank 信号臂非零/onlyrl 结构零、optimizer_steps==2），不看成绩数值。"
     "全绿后发 3 个 8 卡 formal（42 batch=1 epoch）。~2h。"),
    ("1ep_threearm_9b_harnessopd_8gpu_20261130_r1.yaml",
     "rsi-1ep-threearm-9b-harnessopd-8gpu-20261130-r1",
     "entry_1ep_threearm_9B_8gpu_20261130_r1.sh", "9B", 8, "formal", "harnessopd", 29801, 3,
     "场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。"
     "目的：ALFWorld 1 epoch 三臂×9B formal（用户指令全预算考试）：HarnessOPD 双信号臂"
     "（aux_weight=0.01+outcome official+bank），42 batch=1 epoch 训练+134 题 final_test×seeds 42/123/2024"
     "评测（无 bank 挂载）。训练健康门：d_bank 非零、optimizer_steps==42。报告落 runs/1ep_threearm_9b_harnessopd_report.json。"
     "~9h。"),
    ("1ep_threearm_9b_onlyopd_8gpu_20261130_r1.yaml",
     "rsi-1ep-threearm-9b-onlyopd-8gpu-20261130-r1",
     "entry_1ep_threearm_9B_8gpu_20261130_r1.sh", "9B", 8, "formal", "onlyopd", 29802, 3,
     "场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。"
     "目的：ALFWorld 1 epoch 三臂×9B formal：Only-OPD 臂（aux_weight=0.01+outcome_advantage=zero"
     "+aux_skip_zero_outcome_batches=false——raw reward 方差判据会误跳老师项，必须显式关），"
     "42 batch=1 epoch+134 题×3 seeds。报告落 runs/1ep_threearm_9b_onlyopd_report.json。~9h。"),
    ("1ep_threearm_9b_onlyrl_8gpu_20261130_r1.yaml",
     "rsi-1ep-threearm-9b-onlyrl-8gpu-20261130-r1",
     "entry_1ep_threearm_9B_8gpu_20261130_r1.sh", "9B", 8, "formal", "onlyrl", 29803, 3,
     "场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。"
     "目的：ALFWorld 1 epoch 三臂×9B formal：Only-RL 臂（aux_weight=0+banks/empty，outcome official），"
     "42 batch=1 epoch+134 题×3 seeds；与旧矩阵 Only-RL 66.67（坏代码时代）同口径对照。"
     "d_bank 结构零断言。报告落 runs/1ep_threearm_9b_onlyrl_report.json。~9h。"),
    ("1ep_threearm_27b_smoke_16gpu_20261130_r1.yaml",
     "rsi-1ep-threearm-27b-smoke-16gpu-20261130-r1",
     "entry_1ep_threearm_27B_16gpu_20261130_r1.sh", "27B", 16, "smoke", None, 29850, 2,
     "场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。"
     "目的：ALFWorld 1 epoch 三臂×27B 烟测（16 卡=2 节点×8，多节点 rendezvous/屏障/OOM 首验）："
     "单作业循环三臂×(2 batch 训练+134 题 seed42 评测)；episodes_per_rank=1 保全局 16 episodes/步；"
     "lr 2e-6（r7 塌零修复）+转换版 bank。判管线+多节点+训练健康。~3h。"),
    ("1ep_threearm_27b_harnessopd_16gpu_20261130_r1.yaml",
     "rsi-1ep-threearm-27b-harnessopd-16gpu-20261130-r1",
     "entry_1ep_threearm_27B_16gpu_20261130_r1.sh", "27B", 16, "formal", "harnessopd", 29851, 3,
     "场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。"
     "目的：ALFWorld 1 epoch 三臂×27B formal（27B 训练内化首次发生）：HarnessOPD 双信号臂"
     "（λ=0.01+outcome official+转换版 guidance bank banks/alfworld_bank_adv_v1_27b），"
     "lr 2e-6、16 卡=2 节点、episodes_per_rank=1（16 eps/batch 与 9B 同批量）、42 batch=1 epoch"
     "+134 题×3 seeds。~12h。"),
    ("1ep_threearm_27b_onlyopd_16gpu_20261130_r1.yaml",
     "rsi-1ep-threearm-27b-onlyopd-16gpu-20261130-r1",
     "entry_1ep_threearm_27B_16gpu_20261130_r1.sh", "27B", 16, "formal", "onlyopd", 29852, 3,
     "场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。"
     "目的：ALFWorld 1 epoch 三臂×27B formal：Only-OPD 臂（λ=0.01+outcome_advantage=zero"
     "+aux_skip_zero_outcome_batches=false），lr 2e-6、转换版 bank、2 节点 16 卡、42 batch=1 epoch"
     "+134 题×3 seeds。~12h。"),
    ("1ep_threearm_27b_onlyrl_16gpu_20261130_r1.yaml",
     "rsi-1ep-threearm-27b-onlyrl-16gpu-20261130-r1",
     "entry_1ep_threearm_27B_16gpu_20261130_r1.sh", "27B", 16, "formal", "onlyrl", 29853, 3,
     "场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。"
     "目的：ALFWorld 1 epoch 三臂×27B formal：Only-RL 臂（aux_weight=0+banks/empty，outcome official），"
     "lr 2e-6、2 节点 16 卡、42 batch=1 epoch+134 题×3 seeds；d_bank 结构零断言。~12h。"),
]


def image_command(entry: str, sentinel: str, mode: str, arm, port: int, model_tag: str) -> str:
    staging = "/tmp/rsi_1ep_threearm_27b_scripts" if model_tag == "27B" else "/tmp/rsi_1ep_threearm_scripts"
    lines = [
        "#!/usr/bin/env bash",
        "# JuiceFS-hardened staging: copy entry + dep chain to /tmp (cmp byte-verified,",
        "# sentinel-checked, 5 retries) and exec the LOCAL copy (r2/19:07-postmortem pattern).",
        "set -uo pipefail",
        "RSI=/mnt/songzijun/Capability_Evolution/RSI",
        "for _try in 1 2 3 4 5; do",
        f'  cp -f "$RSI/scripts/{entry}" /tmp/_entry.sh 2>/dev/null',
        '  cp -f "$RSI/scripts/_deps_alfworld_chain.sh" /tmp/_deps_alf.sh 2>/dev/null',
        f'  if cmp -s "$RSI/scripts/{entry}" /tmp/_entry.sh \\',
        "     && bash -n /tmp/_entry.sh \\",
        f'     && grep -qF "{sentinel}" /tmp/_entry.sh \\',
        '     && grep -qF "ALFWORLD_DEPS_OK" /tmp/_deps_alf.sh; then break; fi',
        "  sleep 3",
        "done",
        f"mkdir -p {staging}",
        f"cp -f /tmp/_deps_alf.sh {staging}/_deps_alfworld_chain.sh",
        f"export THREERARM_MODE={mode}",
    ]
    if arm:
        lines.append(f"export TRAINED_ARM={arm}")
    lines.append(f"export MASTER_PORT={port}")
    lines.append(f"export TORCHRUN_MASTER_PORT={port}")
    lines.append("exec bash /tmp/_entry.sh")
    return "\n".join(lines)


def main() -> None:
    made = []
    for (yname, jobname, entry, model_tag, gpus, mode, arm, port, retry, desc) in JOBS:
        sentinel = "1ep threearm 9B END" if model_tag == "9B" else "1ep threearm 27B END"
        doc = {
            "jobName": jobname,
            "description": desc,
            "accessType": "PRIVATE",
            "tags": ["MemQA-General-V5"],
            "imageConfig": {
                "imageUrl": IMAGE,
                "imageCommand": image_command(entry, sentinel, mode, arm, port, model_tag),
            },
            "modelUri": "",
            "juiceFsMountConfigs": [{
                "volume": "songzijun",
                "juiceFsCluster": "bj9-cloudml",
                "subPath": "/",
                "mountPath": "/mnt/songzijun",
                "readOnly": False,
            }],
            "queueId": "2334",
            "priority": 5,
            "preemptible": False,
            # ALFWorld-line form (e2_m2/e2_shortrun/t3am — dozens of green runs on
            # BOTH model sizes): framework+TB+metrics+diagOptions(HangDetection off)
            # + elastic false.  Node-count delta vs webshop multinode form is only
            # nodeNumber, which the webshop 2-node job proves is accepted.
            "framework": "pytorch",
            "resourceConfigs": [{
                "nodeRole": "worker",
                "nodeNumber": 1 if gpus == 8 else 2,
                "perNodeResourceSpec": {
                    "resourcePriority": "GUARANTEED_PUBLIC",
                    "resourceName": "cloudml.ng1gm402-8-8.20-224",
                    "resourceNumber": 8,
                },
                "elastic": False,
                "preemptible": False,
            }],
            "enableTensorboard": False,
            "enableMetrics": False,
            "retryConfig": {
                "enableRetry": True,
                "maxRetryTimes": retry,
                "policySets": ["JobFailed"],
            },
            "diagOptions": [{"name": "HangDetection", "enable": False}],
            "alertConfig": {
                "enableAlert": True,
                "alertItems": [{
                    "alertConditions": ["FAILED"],
                    "alertLevel": "P2",
                    "alertReceivers": {"persons": ["songzijun"]},
                }],
            },
        }
        out = RSI / "scripts" / yname
        yaml.safe_dump(doc, open(out, "w"), sort_keys=False, allow_unicode=True, width=1000)
        made.append(out)

    # ---- round-trip validation on the field path the queue ACTUALLY consumes
    for (yname, jobname, entry, model_tag, gpus, mode, arm, port, retry, desc) in JOBS:
        p = RSI / "scripts" / yname
        d = yaml.safe_load(open(p))
        ic = d["imageConfig"]["imageCommand"]  # <- nested path or bust (r1 incident)
        assert "imageCommand" not in d, f"{yname}: top-level imageCommand leaked"
        assert entry in ic and f"THREERARM_MODE={mode}" in ic, yname
        assert ("1ep threearm 9B END" if model_tag == "9B" else "1ep threearm 27B END") in ic, yname
        if arm:
            assert f"TRAINED_ARM={arm}" in ic, yname
        else:
            assert "TRAINED_ARM" not in ic, yname
        assert f"MASTER_PORT={port}" in ic, yname
        rc = d["resourceConfigs"][0]
        assert rc["nodeNumber"] == (1 if gpus == 8 else 2), yname
        assert rc["perNodeResourceSpec"]["resourceName"] == "cloudml.ng1gm402-8-8.20-224", yname
        assert rc["perNodeResourceSpec"]["resourceNumber"] == 8, yname
        assert d["priority"] == 5 and d["queueId"] == "2334", yname
        assert d["retryConfig"]["maxRetryTimes"] == retry, yname
        assert len(d["description"]) <= 500, f"{yname}: desc {len(d['description'])} > 500"
        for kw in ("场景标签", "项目", "目的", "h"):  # 四要素粗检
            assert kw in d["description"], f"{yname}: desc missing {kw}"
        # entry file must exist and carry the sentinel + the mode/arm contract
        # (derive sentinel here from model_tag — do NOT reuse the generation
        # loop's `sentinel`, which leaks the last-generated value)
        ep = RSI / "scripts" / entry
        assert ep.exists(), entry
        et = ep.read_text()
        want_sentinel = "1ep threearm 9B END" if model_tag == "9B" else "1ep threearm 27B END"
        assert want_sentinel in et, f"{entry} lacks sentinel {want_sentinel!r}"
        print(f"  OK {yname} | job={jobname} | desc={len(d['description'])}ch | "
              f"node={rc['nodeNumber']} mode={mode} arm={arm} port={port}")
    print(f"\n{len(made)} queue yamls written + round-trip validated (nested imageConfig.imageCommand)")
    for p in made:
        print(" ", p.relative_to(RSI))


if __name__ == "__main__":
    sys.exit(main())
