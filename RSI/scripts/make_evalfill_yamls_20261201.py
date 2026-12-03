#!/usr/bin/env python3
"""Generate the 6 eval-fill queue yamls (2026-12-01).

Cells (user order: §标注的几行缺失值都帮我测评一下):
  9b bank      seed 42 (smoke+formal)  | seeds 123 2024 (phase 2)
  27b minimal  seed 42 (smoke+formal)  | seeds 123 2024 (phase 2)
  27b bank     seed 42 (smoke+formal)  | seeds 123 2024 (phase 2)

Form cloned byte-level from the proven evalonly family
(scripts/1ep_evalonly_9b_onlyopd_ckpt5_8gpu_20261201_r1.yaml): nested
imageConfig.imageCommand with /tmp staging (cmp+5 retries, r21p pattern),
preset vllm image, queue 2334, priority 5, 1 node x 8 GPU, retryConfig 3,
HangDetection off.
"""
import json
import subprocess
import sys

RSI = "/mnt/songzijun/Capability_Evolution/RSI"
ENTRY = "entry_evalfill_alfworld_8gpu_20261201_r1.sh"
IMAGE = ("micr.cloud.mioffice.cn/cloudml-preset/"
         "vllm:0.29.0-cu13.0.2-py3.12-ubuntu24.04-0.1")
TAG_DESC = ("场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。"
            "目的：补齐 /mnt/songzijun/实验结果.md §标缺失格（用户指令 2026-12-01）——134 题 "
            "final_test×正式 seeds、base 模型无 adapter。口径：与三臂正式行同基座 yaml 同 "
            "seeds，仅 harness 不同；teacher 格=champion bank（confirm 面板同源）。"
            "seed42 车兼作入口烟测（产物即正式 seed 文件；3 seed 齐才行报告）。")

JOBS = [
    # (model, harness, seeds, port, suffix_desc, jobname_suffix)
    ("9b",  "bank",    "42",        29807, "9B teacher 格烟测兼 formal seed42：base+full harness+champion c31e0e88（confirm +45.83pp 同源）。~1h。", "9b-bank-s42"),
    ("9b",  "bank",    "123 2024",  29808, "9B teacher 格余下 seeds：base+full harness+champion c31e0e88。报告落 runs/evalfill_alfworld_9b_bank_report.json。~1.5h。", "9b-bank-s123-s2024"),
    ("27b", "minimal", "42",        29809, "27B student 格烟测兼 formal seed42：base+minimal harness（27B 基线首考）。~3h。", "27b-minimal-s42"),
    ("27b", "minimal", "123 2024",  29810, "27B student 格余下 seeds：base+minimal harness。报告落 runs/evalfill_alfworld_27b_minimal_report.json。~5h。", "27b-minimal-s123-s2024"),
    ("27b", "bank",    "42",        29811, "27B teacher 格烟测兼 formal seed42：base+full harness+champion 7e1ee5ec（confirm +12.5pp 同源）。~3h。", "27b-bank-s42"),
    ("27b", "bank",    "123 2024",  29812, "27B teacher 格余下 seeds：base+full harness+champion 7e1ee5ec。报告落 runs/evalfill_alfworld_27b_bank_report.json。~5h。", "27b-bank-s123-s2024"),
]


def image_command(model: str, harness: str, seeds: str, port: int) -> str:
    # seeds go INSIDE double quotes at export time and the entry splits on
    # plain spaces — NO escaping (the "\\ " escape survives double quotes and
    # leaks a literal backslash into the seed: 'invalid int value: 123\\',
    # 8zg1o/p9hhv/shiie 9 attempts burned 2026-12-01 21:4x). Proven evalonly
    # yamls use the plain form; clone it verbatim.
    seeds_sh = seeds
    return f"""#!/usr/bin/env bash
# JuiceFS-hardened staging: copy eval-fill entry + dep chain to /tmp
# (cmp byte-verified, sentinel-checked, 5 retries) and exec the LOCAL copy
# (r2/19:07-postmortem pattern, same as the threearm/evalonly family).
set -uo pipefail
RSI=/mnt/songzijun/Capability_Evolution/RSI
for _try in 1 2 3 4 5; do
  cp -f "$RSI/scripts/{ENTRY}" /tmp/_entry.sh 2>/dev/null
  cp -f "$RSI/scripts/_deps_alfworld_chain.sh" /tmp/_deps_alf.sh 2>/dev/null
  if cmp -s "$RSI/scripts/{ENTRY}" /tmp/_entry.sh \\
     && bash -n /tmp/_entry.sh \\
     && grep -qF "evalfill END" /tmp/_entry.sh \\
     && grep -qF "ALFWORLD_DEPS_OK" /tmp/_deps_alf.sh; then break; fi
  sleep 3
done
mkdir -p /tmp/rsi_evalfill_scripts
cp -f /tmp/_deps_alf.sh /tmp/rsi_evalfill_scripts/_deps_alfworld_chain.sh
export EVAL_MODEL={model}
export EVAL_HARNESS={harness}
export EVAL_SEEDS="{seeds_sh}"
export MASTER_PORT={port}
export TORCHRUN_MASTER_PORT={port}
exec bash /tmp/_entry.sh"""


def build_yaml(model, harness, seeds, port, desc_extra, suffix):
    job_name = f"rsi-evalfill-alfworld-{suffix}-8gpu-20261201-r1"
    desc = TAG_DESC + desc_extra
    assert len(desc) <= 500, f"desc too long ({len(desc)}): {job_name}"
    return {
        "jobName": job_name,
        "description": desc,
        "accessType": "PRIVATE",
        "tags": ["MemQA-General-V5"],
        "imageConfig": {
            "imageUrl": IMAGE,
            "imageCommand": image_command(model, harness, seeds, port),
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
        "framework": "pytorch",
        "resourceConfigs": [{
            "nodeRole": "worker",
            "nodeNumber": 1,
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
        "retryConfig": {"enableRetry": True, "maxRetryTimes": 3,
                        "policySets": ["JobFailed"]},
        "diagOptions": [{"name": "HangDetection", "enable": False}],
        "alertConfig": {"enableAlert": True, "alertItems": [{
            "alertConditions": ["FAILED"], "alertLevel": "P2",
            "alertReceivers": {"persons": ["songzijun"]}}]},
    }


def main() -> int:
    # entry-side consistency: env names + sentinel + expectations
    entry = open(f"{RSI}/scripts/{ENTRY}").read()
    for tok in ("EVAL_MODEL", "EVAL_HARNESS", "EVAL_SEEDS", "evalfill END",
                "c31e0e88", "7e1ee5ec", "rsi_alfworld_react_9b_v3.yaml",
                "rsi_alfworld_react_27b_v3.yaml"):
        assert tok in entry, f"entry missing {tok!r}"
    # proven-yaml key alignment
    proven = open(f"{RSI}/scripts/1ep_evalonly_9b_onlyopd_ckpt5_8gpu_20261201_r1.yaml").read()
    try:
        import yaml
        pkeys = set(yaml.safe_load(proven).keys())
    except Exception:
        pkeys = None
    paths = []
    for model, harness, seeds, port, desc_extra, suffix in JOBS:
        d = build_yaml(model, harness, seeds, port, desc_extra, suffix)
        if pkeys is not None:
            assert set(d.keys()) == pkeys, (set(d.keys()) ^ pkeys)
        fp = f"{RSI}/scripts/evalfill_alfworld_{suffix}_8gpu_20261201_r1.yaml"
        with open(fp + ".json", "w") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        subprocess.run([sys.executable, "-c", "import sys, yaml, json; "
                        "yaml.safe_dump(json.load(open(sys.argv[1])), open(sys.argv[2], 'w'), "
                        "sort_keys=False, allow_unicode=True)",
                        fp + ".json", fp], check=True)
        subprocess.run(["rm", "-f", fp + ".json"], check=True)
        paths.append((fp, d["jobName"]))
        print("wrote", fp, "desc_len:", len(d["description"]))
    # round-trip verification
    for fp, job_name in paths:
        d = yaml.safe_load(open(fp))
        assert d["jobName"] == job_name, (fp, d["jobName"])
        ic = d["imageConfig"]["imageCommand"]
        assert ic.startswith("#!/usr/bin/env bash") and "exec bash /tmp/_entry.sh" in ic
        assert f"export EVAL_MODEL=" in ic and "export EVAL_HARNESS=" in ic and "export EVAL_SEEDS=" in ic
        yaml.safe_dump(d, open(fp + ".rt", "w"), sort_keys=False, allow_unicode=True)
        assert yaml.safe_load(open(fp + ".rt")) == d, fp
        subprocess.run(["rm", "-f", fp + ".rt"], check=True)
        print("round-trip ok:", fp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
