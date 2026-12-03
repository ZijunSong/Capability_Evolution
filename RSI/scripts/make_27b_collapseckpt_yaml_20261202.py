#!/usr/bin/env python3
"""Generate the 27B collapse-ckpt eval queue yaml (2026-12-02).

Clones the proven 27B 8-GPU eval yaml (pwjax =
scripts/evalfill_alfworld_27b-minimal-s123-s2024_8gpu_20261201_r1.yaml)
byte-key-level: nested imageConfig.imageCommand with /tmp staging
(cmp+5 retries + sentinel), preset vllm image, queue 2334, priority 5,
1 node x 8 GPU, retryConfig 3, HangDetection off.

The 27B Only-OPD necessity is confirmed (two independent collapses, same
cliff at batch 12) — this car evals the strictly pre-collapse step_0010
checkpoint per user order 2026-12-01 (必然崩塌就用崩塌前最后一个ckpt测评).
"""
import json
import subprocess
import sys

RSI = "/mnt/songzijun/Capability_Evolution/RSI"
ENTRY = "entry_1ep_threearm_evalonly_27B_8gpu_20261202_r1.sh"
PROVEN = ("scripts/evalfill_alfworld_27b-minimal-s123-s2024_"
          "8gpu_20261201_r1.yaml")
IMAGE = ("micr.cloud.mioffice.cn/cloudml-preset/"
         "vllm:0.29.0-cu13.0.2-py3.12-ubuntu24.04-0.1")
DESC = ("场景标签 MemQA-General-V5；项目：长上下文记忆/Capability Evolution（RSI）。"
        "目的：27B Only-OPD 臂必然塌缩已二证（batch12 悬崖两次独立复现），按用户指令"
        "2026-12-01 用塌缩前最后健康 ckpt（step_0010，batch 1-11 全健康）评测 134 题"
        "final_test×seeds 42/123/2024 minimal harness，与 trained 行同口径。"
        "报告 runs/1ep_threearm_27b_onlyopd_collapseckpt_step0010_report.json，"
        "绝不冒充全预算 formal（mode=user_ordered_collapse_ckpt_eval）。~8h 串行 3 seed。")


def image_command() -> str:
    # seeds are plain-space form inside double quotes (v8 rule: NO escaping)
    return f"""#!/usr/bin/env bash
# JuiceFS-hardened staging: copy the 27B collapse-ckpt eval entry + dep chain
# to /tmp (cmp byte-verified, sentinel-checked, 5 retries) and exec the LOCAL
# copy (r2/19:07-postmortem pattern, same as the threearm/evalfill family).
set -uo pipefail
RSI=/mnt/songzijun/Capability_Evolution/RSI
for _try in 1 2 3 4 5; do
  cp -f "$RSI/scripts/{ENTRY}" /tmp/_entry.sh 2>/dev/null
  cp -f "$RSI/scripts/_deps_alfworld_chain.sh" /tmp/_deps_alf.sh 2>/dev/null
  if cmp -s "$RSI/scripts/{ENTRY}" /tmp/_entry.sh \\
     && bash -n /tmp/_entry.sh \\
     && grep -qF "1ep threearm evalonly 27b END" /tmp/_entry.sh \\
     && grep -qF "ALFWORLD_DEPS_OK" /tmp/_deps_alf.sh; then break; fi
  sleep 3
done
mkdir -p /tmp/rsi_1ep_evalonly27b_scripts
cp -f /tmp/_deps_alf.sh /tmp/rsi_1ep_evalonly27b_scripts/_deps_alfworld_chain.sh
export EVAL_ARM=onlyopd
export EVAL_SEEDS="42 123 2024"
export EVAL_ADAPTER_DIR=/mnt/songzijun/Capability_Evolution/RSI/runs/harnessopd_adv_alfworld_1ep27b_onlyopd_r1/train/step_0010/adapter.pt
export EVAL_REPORT_TAG=collapseckpt_step0010
export MASTER_PORT=29813
export TORCHRUN_MASTER_PORT=29813
exec bash /tmp/_entry.sh"""


def main() -> int:
    # entry-side consistency: env names + sentinel + ckpt path assertions
    entry = open(f"{RSI}/scripts/{ENTRY}").read()
    for tok in ("EVAL_ARM", "EVAL_SEEDS", "EVAL_ADAPTER_DIR", "EVAL_REPORT_TAG",
                "1ep threearm evalonly 27b END", "rsi_alfworld_react_27b_v3.yaml",
                "step_0010", "collapseckpt_step0010", "user_ordered_collapse_ckpt_eval"):
        assert tok in entry, f"entry missing {tok!r}"
    import yaml
    prov = yaml.safe_load(open(f"{RSI}/{PROVEN}"))
    job_name = "rsi-evalonly-27b-onlyopd-ckpt10-8gpu-20261202-r1"
    assert len(DESC) <= 500, f"desc too long ({len(DESC)})"
    d = json.loads(json.dumps(prov))  # deep copy of the proven form
    d["jobName"] = job_name
    d["description"] = DESC
    d["imageConfig"]["imageCommand"] = image_command()
    # proven form already carries: accessType/tags/modelUri/juiceFsMountConfigs/
    # queueId/priority/preemptible/framework/resourceConfigs(1x8)/tensorboard/
    # metrics/retryConfig/diagOptions/alertConfig — assert they survived
    for k in ("queueId", "priority", "resourceConfigs", "retryConfig",
              "diagOptions", "alertConfig", "imageConfig"):
        assert k in d, f"proven key lost: {k}"
    assert d["resourceConfigs"][0]["nodeNumber"] == 1
    assert d["resourceConfigs"][0]["perNodeResourceSpec"]["resourceNumber"] == 8
    fp = f"{RSI}/scripts/evalonly_27b_onlyopd_ckpt10_8gpu_20261202_r1.yaml"
    with open(fp + ".json", "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    subprocess.run([sys.executable, "-c", "import sys, yaml, json; "
                    "yaml.safe_dump(json.load(open(sys.argv[1])), open(sys.argv[2], 'w'), "
                    "sort_keys=False, allow_unicode=True)",
                    fp + ".json", fp], check=True)
    subprocess.run(["rm", "-f", fp + ".json"], check=True)
    # round-trip + imageCommand real-content assertions
    r = yaml.safe_load(open(fp))
    assert r["jobName"] == job_name and r["description"] == DESC
    ic = r["imageConfig"]["imageCommand"]
    assert ic.startswith("#!/usr/bin/env bash") and "exec bash /tmp/_entry.sh" in ic
    for tok in ("EVAL_ARM=onlyopd", 'export EVAL_SEEDS="42 123 2024"',
                "step_0010/adapter.pt", "EVAL_REPORT_TAG=collapseckpt_step0010",
                "MASTER_PORT=29813"):
        assert tok in ic, f"imageCommand missing {tok!r}"
    assert "\\ " not in ic.split("EVAL_SEEDS=")[1].split("\n")[0], "backslash-space poison"
    yaml.safe_dump(r, open(fp + ".rt", "w"), sort_keys=False, allow_unicode=True)
    assert yaml.safe_load(open(fp + ".rt")) == r, fp
    subprocess.run(["rm", "-f", fp + ".rt"], check=True)
    print("wrote", fp, "desc_len:", len(DESC))
    print("imageCommand env real-form verified (no backslash-space, v8 rule)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
