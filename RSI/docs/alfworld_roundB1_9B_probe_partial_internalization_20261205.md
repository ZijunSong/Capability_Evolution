# ALFWorld 9B Round-B1 回合探针与部分内化实验记录（2026-12-05 开线）

对应计划：`/mnt/songzijun/HarnessOPD_RSI_Code_and_Experiment_Plan_v2.md` §4.2（ALFWorld B1）与 §9.4。
本文用白话记录这条线为什么做、怎么做、每一步遇到什么问题。产物目录：`runs/round_b1_probe_alfworld9b_20261205/`（正式）与 `runs/round_b1_probe_alfworld9b_smoke_20261205/`（烟测）。

## 一、背景：为什么现在做这个实验

1. **round-A（全量再迭代）在 9B 上没有产出**。12-05 凌晨 7xu1o formal 收口：PLATEAU 停机、合法无冠军——从 M_F 起点再进化一轮，三代候选都没能超过 ±1% 的门槛。按计划 §9.4「A 增益未获确认时启动 B1」，9B 的下一步就是 B1。
2. **B1 要回答的问题（白话版）**：第一代 runtime harness（champion bank）里有一条「没做完不许结束」的看门职责（CompletionGate 的 finish_clear_pending 范围）。这一轮我们想把这个职责**从运行时摘掉、塞进模型权重里**——也就是"部分内化"。但在花训练预算之前，必须先用一个便宜 probe 确认：这个职责在完整回合里**真的值 ≥2 个百分点**，而且它的价值可以用"提示文本"投影出来（这样才能被训练消费）。不值就不训。
3. **与 27B 的关系**：计划里 ALFWorld B1 的原始设计是 27B 的；本线是它的 9B 实例化——轮首模型换成 9B 的 M_0，职责边界和编译产物沿用计划指定的同一套（理由见下节"身份"）。

## 二、实验身份（每项都查过源码/manifest，不是凭记忆）

| 项 | 值 | 出处 |
|---|---|---|
| 轮首模型 M_0 | Qwen3.5-9B **纯基座**（无 adapter），评测时拷到 `/tmp/rsi_models/Qwen3.5-9B` | `configs/adv_pilot_20261122/alfworld_1ep9b_harnessopd.yaml` 的 `policy.initial_artifact: null` |
| 计划发布的 residual R | `banks/round_20261202/round_b1_residual`，loader digest `60495c0c5ee9…` | build_round_banks.py 编译产物 |
| 完整 runtime E（=R+q，§5.1 明确） | `banks/round_20261202/round_b1_full`，loader digest `a8107d83161f…` | 同上 |
| 编译来源（第一代 champion） | E1 27B runtime champion `83ae9fdf…`（files digest `48dac8fe…`） | 计划 §2.1.4 指定；入口脚本断言 digest 防漂移 |
| 面板 | `decision_dev` 96 题（从 weight_dev 冻结切出，组不拆散） | `runs/round_20261202/panels/round_20261202_panels.json`（digest 62f9b00c…）；split manifest `data/splits/round_20261202_alfworld_split.json`（fe6d3b76…） |
| 评测种子 | 42、123（计划 §2.1.2 的 decision 默认） | 同上 |
| 打分 | 官方 scorer（appworld_strict_success，任务级 0/1） | eval 模板 `configs/rsi_alfworld_react_9b_v3.yaml` |
| 评测预算 | max_actions 100、max_new_tokens 512、temperature 1.0、thinking off | 同上 |
| 辅助核验预算 | max_extra_llm_calls=2（9B runtime contract）→ E 臂的 gate 辅助核验每局最多 2 次 | `configs/h0_contract.json` |
| 不参加的 | 无 adapter（M_F 不上场）；教师/训练通道本轮不涉及 | 探针只评 M_0 |

**为什么用 27B champion 编译的 bank 而不是 9B 自己的 E1 champion（c31e0e88）**：
- 计划 §2.1.4/§6 明确指定 ALFWorld B 线的职责边界就是这套编译产物（owner 拆分的单测 `test_finish_owner_split.py` 也是对着它写的）；
- 9B 自己的 E1 champion 是另一个结构更简单的 gate（纯关键词、无辅助核验），拆出来的"能力定义"会和计划定义的 finish_clear_pending 不是同一个东西，跨尺度没法比；
- 组件是模型无关的文本/逻辑钩子，跨尺度移植在本项目有先例（WebShop 27B 轨道移植 9B 编译的 W1 bank）。
- **回退路径**：如果探针显示这个移植职责在 9B M_0 上是惰性的（E≈R≈min、拦截数为 0），按预登记判 RED 并把"改用 9B 原生 champion 拆分"列为候选项，不挪门槛。

## 三、预登记（跑 formal 前冻结，判读逐字按此执行）

- **臂**：min（H0 地板）/ R（residual，职责已摘除）/ E（full，champion delegate）。同一模型同一面板同种子，组件开关式对照。
- **主读数**：`E − R`（配对任务级差值，官方 success）。
- **排训门槛（GREEN）**：点估计 ≥ +2.0 pp **且** 两个 seed 方向一致（都 ≥0）。GREEN → 排 B1 三臂训练（每臂 21 有效优化步，A/B/C 布局按计划 §5.1/§6）。不达标 → RED，B1 训练不排期，如实记录。
- **区间与报告**：10,000 次任务级配对 bootstrap（同一任务的全部 seed 一起重采样），95% 双侧区间（计划 §7.2 口径）。
- **伴随读数**：R − min、E − min；每臂 gate 的 before_finish 调用数/拦截数；每局辅助核验调用数（extra_llm_calls）与 token；terminated_reason 失败分布。
- **engagement 前置**：E 臂必须有真实的 gate 拦截（changed_action>0 的 episode 数>0），否则视为移植惰性，走上面的回退路径。

## 四、实现（都落在仓库里，改动最小化）

1. `src/rsi/evaluation/service.py` + `src/rsi/evaluation/parallel.py`：eval 的 per-task 记录新增 4 个字段——`component_triggers`、`component_effects`（含 finish_owner_gate 的 invoked/changed_action=拦截数）、`budget`、`cost`（含 extra_llm_calls）。串行和并行两条 record 路径都补了。这是计划 §6 第 3 行明说允许的收集扩展。
2. `src/rsi/cli.py`：eval 增加 `--max-per-domain`（透传给 run_eval 已有参数），smoke 用它把 decision_dev 截到前 6 题。
3. `scripts/analyze_round_b1_probe_alfworld9b.py`：配对分析器。身份硬门（臂/种子齐全、policy digest 全臂一致、config digest 一致、bank digest 对上编译产物、任务集完全一致、面板题数对上）→ `episode_probe.jsonl` + `paired_probe_report.json`。任何身份不符 exit 1。
4. `scripts/entry_round_b1probe_alfworld9B_8gpu_20261205_r1.sh`：8 卡入口。依赖链逐字克隆已验证的 t3am 9B 评测链（torch 2.10 钉族、fla/tilelang/cuda-bindings、textworld/alfworld 装链、模型预拷贝、load cache 预热）；臂循环带**幂等跳过**（平台重试继承磁盘产物，已有同身份产物不重跑）；最后跑分析器 + 遥测字段在场硬门。
5. `scripts/submit_round_b1probe_alfworld9B_8gpu_20261205_r1.sh`：提交脚本（队列 2334、优先级 5、8 卡、retry 2、描述按规范六要素）。
6. **不改**编译 bank、不改 owner 拆分边界代码——本轮零触碰已确认 artifacts。

## 五、运行方式

```bash
# 烟测（先跑，必须实质全绿才许 formal）
ROUND_B1PROBE_MODE=smoke bash scripts/submit_round_b1probe_alfworld9B_8gpu_20261205_r1.sh
# 正式
ROUND_B1PROBE_MODE=formal bash scripts/submit_round_b1probe_alfworld9B_8gpu_20261205_r1.sh
```

烟测内容：decision_dev 前 6 题 × seed 42 × 三臂 = 18 局，外加身份断言、遥测字段在场检查、配对报告端到端。预估 50 分钟。正式：96 题 × 2 seed × 三臂 = 576 局，预估 5 小时。

## 六、迭代记录（问题与解决）

### 迭代 1（2026-12-05，设计+实现+本地自测，未发车）
- 设计定案：探针主对比 = E − R（§5.1 明确 E=R+q，R+q 即完整 runtime，不是"residual+提示"的另一种拼法）；零新 bank 代码。
- 本地自测：分析器用伪造的 6 份 eval JSON 走了 GREEN/RED/缺行三条路（576 行配对、bootstrap 区间、门槛判定、exit 1 行为全部符合预期）；单测子集 39 用例全绿（telemetry/owner_split/panel_watchdog/adapter_wiring）；两个脚本 bash -n 过；CLI 新旗标注册确认。
- 已知风险（发车前记录）：
  - 9B M_0 在 decision_dev 上从未有过 min/R/E 任何基线——探针同时就是这三条基线的首次测量；
  - 移植 bank 若在 9B 上惰性，按预登记走回退（9B 原生拆分编译）而不是挪门槛；
  - eval 文件是"独占创建"语义，重跑同身份会拒绝——入口已用幂等跳过消化平台重试。
- **发车前最后一查抓到一个真 bug**：拿真实历史 eval JSON（eval_1ep_threearm_27b_harnessopd）核对了 run_eval 的落盘命名，实际是 `eval_{split}_{harness}_{bank摘要8}_{seed}_{policy16}.json`，其中 harness 段只会是字面量 `minimal`/`bank`，不会出现臂标签 R/E。入口的幂等跳过 glob 原本用臂标签拼路径，R/E 两臂永远匹配不上——首次运行无害，但平台重试时会绕过跳过、撞上独占创建直接 FATAL。已改为按真实 harness 段 + bank 摘要8 匹配（R/E 两臂靠摘要8 区分：60495c0c / a8107d83）。同时核对确认分析器假设的全部字段名（harness/bank_digest/policy_digest/config_digest/per_task 的 success/terminated_reason/n_decisions）与真实产物逐字一致。
- **平台坑再现：description≤500 字**。首次烟测提交被平台拒收（"描述信息不能超过 500 字符"，实测首版 601 字）。这坑在 A4 线就踩过，这次写提交脚本时又超了。已压缩到 381 字重提，六要素（场景标签/项目/目的/预估/产出/停止）全保留。**军规强化：提交脚本的 description 写完必须当场 `python3 len()` 计数，≤450 才提交**（留余量）。

### 迭代 2（2026-12-05 午后，烟测 attempt-1 死亡尸检 → r2 重提）

**现象**：烟测 t-20261205120604-z01pj attempt-1 起跑约 25 分钟后 FATAL：`[FATAL] cuda.bindings/tilelang import probe failed`，底层是 `ModuleNotFoundError: No module named 'tvm_ffi'`（tilelang 0.1.16 的 bundled tvm 在 `__init__` 第 26 行 `from tvm_ffi import ...`）。平台自动重试 attempt-2 也确定性复死于同因（依赖预装失败发生在任何产物落盘之前，幂等跳无从谈起），整任务终态 failed 已删。烧掉约 50 分钟 × 8 卡。

**根因（三层叠加，逐层取证）**：
1. **镜像错配（根本层）**：入口的依赖链逐字克隆自 11-26/11-27 三条真跑绿的 9B ALFWorld eval entry，但那些 entry 提交在 **preset 镜像 `vllm:0.29.0-cu13.0.2-py3.12-ubuntu24.04-0.1`** 上；我的提交脚本却用了自定义镜像 `songzijun-cto:3050749`（抄的是近期 WebShop round 线提交的写法——WebShop 链不需要 tilelang，所以从没暴露）。克隆代码 ≠ 克隆环境。
2. **镜像漂移（未 pin = 每次重装都在漂移的实锤）**：`pip --no-deps tilelang` 取镜像最新版。11-27 当时小米镜像**没有** 0.1.16（装了会静默失败但 rc 被忽略，反而无害）；12-05 镜像已有 0.1.16，装上后其 bundled tvm 需要 `tvm_ffi`，`--no-deps` 跳过依赖 → import 必死。
3. **依赖闭包认知修正**：考古进一步发现 0.1.15 的 bundled tvm **也** import tvm_ffi（本地解包 METADATA+wheel 实证），且其 `libtilelang.so` 还要 `libz3.so.4.15`。11-27 能绿是因为 preset vllm 镜像自带这套底座（11-28 legh5 上 0.1.15 的 JIT 实跑过 = libz3 在该镜像存在）。

**修复（r2，双保险）**：① 提交镜像换回 9B ALFWorld eval 全家族实证的 preset `vllm:0.29.0-cu13.0.2-py3.12-ubuntu24.04-0.1`（拓扑其余项与实证 entry 对齐：队列 2334/优先级 5/同节点，retry 提到 5 对齐实证值）；② 入口 tilelang 钉 `==0.1.15` 并**去掉 --no-deps**（连带装 apache-tvm-ffi<0.1.13，已实证镜像上有 0.1.12 wheel；其 torch 依赖被已装的 2.10.0 满足不会动 torch），安装 rc 显式 FATAL 不再忽略。**军规沉淀：克隆 dep 链必须连同 image_url 一起克隆；换镜像 = 未验证环境，tilelang/fla 这类深底座组件必须重过烟测**。

### 迭代 3（2026-12-05 下午，r2 实质跑绿但被自家遥测门错杀 → r3 复用产物）

**现象**：r2（t-…-m4zex）在 preset 镜像上全程跑绿——依赖预装过了（r1 死点已修）、三臂 18 局全完、三个 eval JSON 落盘、分析器身份门全过并产出报告（min 50.0 / R 50.0 / E 66.667，E−R=+16.7pp 诊断值；E 臂 gate invoked 579 次/拦截 55 次跨 3 episode = 移植能力在 9B 上不惰性）——**但任务终态 failed**，attempt 1 之后的 4 次平台重试全部 rc=1。

**根因**：尾部自写的「遥测在场门」设计 bug——它要求**所有** eval 文件都有 `finish_owner_gate` 键，但 min 臂跑的是空 bank（无组件），`component_effects` 合法地没有该键。四个新遥测字段（component_triggers/component_effects/budget/cost）在三种文件里全部在场，唯独这条错杀。平台重试 4 次每次重跑整链再死同一门（幂等跳过对臂生效了，但门永远拦在最后），共多烧 ~70 分钟。

**修复（r3）**：门改为只对文件名含 `_bank_` 的文件要求 `finish_owner_gate`（min 臂按空 bank 语义豁免）。已实证 r2 落盘的双 bank 文件里该键在场（579/55 遥测即出自它们）。r3 重提后三臂走幂等跳过、分析器重跑同一批产物、修后的门放行，预期一个 pod 快速收尾。**军规沉淀：自设的"在场门"必须按语义分组豁免——门断言的对象集合要和被验对象的真实形态对齐（空 bank 没有 component 遥测是正确状态，不是缺失）**。

### 迭代 4（2026-12-05 傍晚，烟测收口 → formal 探针发车 → B1 训练栈备齐）

**烟测 r3 收口（t-20261205144907-mvljx，15:07 succeed）**：实质逐项核过（succeed≠有效）——三臂全走幂等跳过复用 r2 产物（日志 `arm X seed 42: eval artifact already present — idempotent skip`×3）、修后遥测门 PASS（`telemetry gate PASS: 3 files, fields present`）、报告刷新 ok:true、EXIT rc=0。烟测阶段终局：依赖链（preset 镜像+tilelang 0.1.15 带依赖钉）、bank 加载、身份门、配对报告端到端、幂等重试语义全部实证。

**formal 探针发车（t-20261205150922-zwfke，15:09）**：96 题 × seeds 42/123 × 三臂 = 576 局，预估 ~5h，campaign `round_b1_probe_alfworld9b_20261205`。判读逐字按预登记：E−R ≥ +2.0pp 且双 seed 同向 → GREEN 排 B1 训练；否则 RED 不排训、不挪门。提交脚本 `ROUND_B1PROBE_MODE=formal`，监视器挂 240s×110 帽。

**B1 三臂训练栈备齐（GREEN 分支，formal 判读通过后即刻可发烟测）**：
- `configs/round_20261202/alfworld_9b_roundB1.yaml`：27B 模板逐字段 delta——model 9B、lr 5e-6（1ep9b 先例）、eprps 2（8 rank×2=16 局/步对齐冻结调度）、checkpoint_every 5、split_manifest 换 round 分割清单（fe6d3b76，与探针身份一致）、panel_workers 1（harness_plan 拒池模式）、harness_plan.train_arm 占位、dump 目录用 ROUND_DUMP_ROOT 占位。runtime 块与 1ep9b 逐字节一致（48 actions/512 tokens/extra 2）。
- `scripts/entry_round_b1train_alfworld9B_8gpu_20261205_r1.sh`：三臂 A/B/C 串行 × 21 有效步。逐臂机械：源副本替换 train_arm/aux_weight（A→0.0，B/C→0.01）/campaign/dump 根 → prepare-launch（残差 bank=student、overlay bank=teacher 视图）→ /tmp 运行副本 20 条身份断言 → torchrun 1×8 → 训后健康门（opt==batches、role=B1、snapshot=empty、round_manifest.train_arm 对臂、B/C 臂 `aux_uses_min_teacher` 全表同臂值 1.0/0.0——hf_reference 的臂身份烙印）。**三臂共享一份冻结调度**（export 一次；调度只依赖 seed/domains/split，跨臂同步骤同 episode 序=可比性）。dep 链克隆 `_deps_alfworld_chain.sh`（训练链：fla 走 triton 后端、tilelang 必须**保持死亡**——与探针的 eval 链相反，军规㉓ 连镜像一起克隆=t3am 实证组合 songzijun-cto）。backend 探针三重绊线（triton==3.8.0 赢 import、tilelang 不可 import=INVALID_IMAGE 态）。pytest 门 14 文件（27B 轮次集 + test_sampled_teacher_gap）。
- `scripts/submit_round_b1train_alfworld9B_8gpu_20261205_r1.sh`：**预登记门内建**——formal 模式先验 formal 探针报告 `n_tasks==96 && seeds==[42,123] && decision.gate_pass==true`，否则拒绝提交（烟测报告过不了 n_tasks 门，杜绝拿烟测值开训）；描述 389 字（≤450 军规）；镜像/队列/retry 5 拓扑同探针。
- 本地预验证全绿：bash -n、config 加载、三臂替换+prepare-launch 干跑+20 断言重放全 PASS、42×16 调度真导出（672 槽/438 唯一任务/b1=[0,20]/b2=[21,41]）、pytest 子集 31 绿。
- 训练预算语义核对：skip 批（zero_net_signal）不产更新但计批数（源码 1330 行证），opt==batches 严格断言与 plan §6 一致——skip 是应响亮失败的异常而非可容忍的静默。预算表 ALFWorld B1=21/21/63。

### 迭代 5（2026-12-05 傍晚，formal 探针判读 GREEN → B1 训练排期）

**formal 探针收口（t-20261205150922-zwfke，15:09 上车 → 16:36 succeed，87 分钟，远快于 5h 保守估计）**。产物：`runs/round_b1_probe_alfworld9b_20261205/`（6 份 eval = 3 臂 × 2 seed × 96 题 + episode_probe.jsonl 576 局 + paired_probe_report.json，identity: n_tasks=96、seeds [42,123]、policy_digest 全臂一致 63eea503707c6dc0）。

**预登记判读（逐字执行，不挪门）——GREEN**：
- 主读数 **E−R = +15.104pp**（门 ≥+2.0pp），CI95 [10.417, 19.792]（10k 任务级配对 bootstrap，n_paired=192）
- 双 seed 同向：s42 +10.417pp / s123 +19.792pp
- 翻转结构：bad_to_good 29 / good_to_bad **0** —— 纯赢形态（gate 修好 29 个 R 的提前收尾局，没有弄坏任何一个好局；对照 WebShop W1 三线 RED 全是 good_to_bad 拖死）
- 臂值：min 25.521% = R 25.521% < E 40.625%；R−min 恰为 0.0（回合级价值全部来自 finish_clear_pending 职责，即内化对象本身）
- engagement 前置：E 臂 gate invoked 22,514 / 拦截 577 跨 134 episode（/192）= 移植能力重度参与不惰性；R 臂 invoked 8,712 拦截 0（owner 拆分边界干净）；min 0
- 病灶形态：min/R 各 136 局死于提前 finish；E 臂只剩 3 局 finish（+109 env_done 真做完 +2 max_actions）
- 观察项（非门）：extra_llm_calls 全线为 0——9B champion 的 finish_clear_pending veto 路径不收 aux 核验调用费（烟测同形），核验机制口径照实记录

**结论：按预登记排 B1 三臂部分内化训练**（A=纯 outcome / B=min 教师差 / C=q 教师差，每臂 21 有效步，迭代 4 备齐的栈即刻发烟测）。回退路径（9B 原生拆分编译）不触发。

### 迭代 6（2026-12-05 晚，训练烟测 r1 验尸 → 修复重提 r2）

**现象**：烟测 t-20261205164018-fttds（16:40 上车）5 次平台重试全部死于同一处——ARM A 逐臂替换 heredoc 第 11 行 AssertionError，18:56 终态 failed。烧掉 ~2.3h × 8 卡（每次重试 ~27 分钟：dep 链 ~13 min + 阶段推进 + 18:56 同点死亡）。STAGE 1-6 全绿（训练链在 t3am 组合镜像上实证：tripwires 过、triton 3.8.0 赢 import、tilelang 死、调度/身份/bank 钉全过、prepare frozen、prewarm work_train=664）——死点在第一次进臂循环。

**根因（转录 bug，本地验证形似而实非）**：入口的逐臂替换块把 `assert "ROUND_DUMP_ROOT" not in dump` 放在了 dump 目录覆写**之前**——此刻模板值还在，断言必炸。而本地干跑用的是"先覆写、后断言"的正确顺序：**本地预验证跑了形似的代码块而不是入口的逐字代码**，验证通过给了假信心。修复：覆写提前到断言前 + 断言全部加消息（无消息断言在 pod 日志上只剩裸 AssertionError，定位多花了一轮拉日志）。修复后用**正则从入口文件提取的逐字 heredoc** 重放三臂全 PASS。

**军规沉淀：**
1. **入口内的 python 块，本地验证必须执行从入口文件提取的逐字代码**（regex 抽 heredoc 直接 subprocess 跑），不许凭记忆重打一份"形似"块——转录顺序差异就是 bug 本身。
2. **pod 内的 assert 必须带消息**——裸 AssertionError 在平台日志上只有一行，每次定位都要多拉一轮日志。
3. 军规㉔ 再命中：确定性 assert 死亡会烧尽全部平台重试（本次 retry=5 烧 5 次 ~2.3h）——retry=5 对瞬时基础设施死亡是对的，但对确定性 bug 是放大器；真正的防线是"烟测前逐字重放"而非重试设置。

### 迭代 7（2026-12-05 晚，训练烟测 r2 验尸终局 → 双修复重提 r3）

**现象**：烟测 t-20261205190359-k5gjf 5 次平台重试全灭（~2h × 8 卡）。此前只知道重试 pods 死在 prepare-launch 的「launch 副本已存在」守卫，而 19:24:26 落盘的 launch 副本来历不明。终局验尸：第一遍 pod 是 `…-k5gjf-master-0`（无重试后缀——重试 pods 才带 -1-…-5-），它的日志显示 **prepare-launch 本身成功了**（19:24:27 打出完整 identity JSON、launch 副本落盘），**0.5 秒后**死于下一个 python 块——20 条身份断言的 `<stdin>` line 7，裸 AssertionError（无消息）。

**根因（预算从未接进 launch 副本）**：smoke 模式入口 BATCHES=2，但模板 yaml 的 `target_optimizer_steps/max_rollout_batches` 硬编码 21；prepare-launch 的「smoke 批数替换」写在 `--smoke` 旗标之下，而入口从未传 `--smoke`/`--batches`（死代码）——launch 副本带着 21 的预算出来，断言 `21 == 2` 必炸。line 7 正是这条预算断言。**为什么本地预验证没抓住**：逐字重放只跑了 formal 路径（BATCHES=21，21==21 恰好过）——smoke 分支从未被重放过，「验证了主路径」不等于「验证了每个模式分支」。重试全灭则是次生现象：launch 副本已落盘，重试 pods 全部死在存在守卫，永远到不了真正的死点。

**修复（三件）**：
1. `run_round_pipeline.py prepare-launch`：预算替换改为显式 `--batches`（顶层，不再埋在 --arm/--smoke 下）；写出改幂等——重新生成解析后配置并**字节比对**，与现存副本逐字节相同则复用（平台重试安全重入），漂移则 FATAL（身份不可静默覆写的本意保留）。
2. 入口 prepare-launch 传 `--batches "$BATCHES"`（smoke 2 / formal 21 同一来源）。
3. 20 断言块全部裸断言补消息（军规②）——本次若断言带消息，`config budget 21/21 != entry BATCHES=2` 一眼定案，不用拉第一遍 pod 的日志考古。

**本地逐字重放（军规①，全部 PASS）**：从入口正则提取 SUB/ASSERT 两个 heredoc 原文直接 subprocess 执行——smoke(2) × 三臂、formal(21) × 三臂 全过（launch 副本预算逐份核过 = 模式值）；幂等三态（首写 → 同参重入字节复用 → 篡改后漂移 FATAL rc=2）全过。r2 遗留的错误身份 launch 副本（预算 21）改名归档为 `launch_r2archived_budget21`（身份错误的产物不能留着被幂等复用）。

**军规沉淀：**
4. **本地预验证必须覆盖每一个模式分支**（smoke/formal 各自的 BATCHES、各开关组合），只重放"会跑的那条路径"= smoke 分支裸奔；r1 教训（转录顺序）+ r2 教训（分支未覆盖）是同一根病的两种症状。
5. **平台重试幂等必须做在"写产物的地方"（存在 = 重新生成 + 字节比对）**，而不是入口层 skip-if-exists——后者会把身份错误的旧产物当身份默默复用（WebShop 式 skip 的盲区），字节比对既保幂等又保身份漂移必 FATAL。

### 迭代 8（2026-12-06 凌晨，r3 验尸：训练本体第一步 backward OOM → qk2il 修法重提 r4）

**先说好消息**：r2 的两处修复全部实证生效——identity asserts PASS（batches=2，预算接进 launch 副本了）、prepare-launch 字节比对幂等让 5 次平台重试全部安全重入（不再死在存在守卫）。烟雾弹排掉，真正的训练本体第一次暴露。

**现象**：r3（t-20261205212530-jbbr9，21:25 上车）最后一遍 pod 在 arm A 训练本体第一步死：rollout 正常收完（16 局），`joint_update → backward_token_adv → total_loss.backward()` 里 **`RuntimeError: Triton Error [CUDA]: out of memory`**——死点在 fla gated_delta_rule backward 的 `chunk_bwd_kernel_dqkwg` triton kernel，且是 **autotune 阶段**（fla 的 disk-cache autotuner 对首个 shape bucket 连续 benchmark 多个 workspace 配置）。rank3 先死（00:16:06），torchrun 弹性重启（max-restarts=3）后新 workers 在 broadcast 阶段 NCCL 级联死（"remote process exited prematurely"），3 次重启烧尽 → 00:20:59 entry FATAL。

**根因（显存尖峰叠加）**：首个 row 的 backward 里，fla autotune 突发分配大量 workspace（每个被 benchmark 的配置各一套），叠加「9B 模型 + 该 row 前向激活图」驻留 → 越过 79GB。27B 轮次线 qk2il 三死同族（已闭环 e35be24：empty_cache 于大分配前 + 入口 expandable_segments:True），但 training 模块从未得到同款处理——`src/rsi/training/` 全模块**零 empty_cache**。B1 相比 t3am 9B formal 的显存压力更高（harness_plan 挂 residual bank 的上下文更长），尖峰裕度更窄。

**修复（qk2il 修法原样搬到训练线）**：
1. `hf_reference.py backward_token_adv`：步首（释放 rollout/collector 残留）+ 每 row backward 前（上一 row 已释放的图还占着 reserved-unallocated，放掉给本 row 的 autotune 突发腾顶）各一处 `torch.cuda.empty_cache()`。CPU 环境下是无害 no-op（is_initialized 守卫）。
2. 入口 export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（torchrun 之前）。
3. 本地验证：py_compile + bash -n + 教师家族 42 绿 + 训练集成 test_training_updates 6 绿（该测试端到端覆盖 backward_token_adv/joint_update）。

**伴随观察（非阻塞，formal 前要核）**：collector 在 arm A（aux_weight=0.0，纯 outcome 臂）也在跑 teacher scoring 路径且全部 `prefix_build_failed:public_context_changed`（rows 保留、aux 清零——arm A 无损失）。但这预示 B/C 臂的 teacher 行可能大面积 build 失败 → aux 信号稀薄。smoke 绿后、formal 前必须核对三臂 train_result 的 aux funnel 指标（n_aux_rows_trigger / aux 使用率），若 B/C 的 aux 行近乎全零则按 plan §5.2 语义如实报告，先查 prefix 重建为何 public context 不一致。

**军规沉淀：**
6. **OOM 修法是全训练家族的公共债**：qk2il 的 empty_cache+expandable_segments 修在 evolve 线的 search/proposer，training 模块同病同根却没修——新线复用老模块时，老线的性能/显存债要一并盘一遍（本次 smoke 的真正价值就是把训练本体第一次真正跑起来）。
7. **torchrun 弹性重启会掩盖第一现场**：rank3 在 backward OOM 死后，重启的 workers 死于 NCCL 级联（broadcast "remote process exited"），pod 日志上第一眼看到的是 NCCL 错——必须回流式日志找**最先死的 rank 的 traceback**（stream log 跨 attempt 追加，各 attempt 的死亡混在一起，按阶段+时间戳排序还原）。

### 迭代 9（2026-12-06 上午，r4 训练实质全绿——三臂训练本体打通 → 只剩 summary 一行 bug）

**r4（t-20261206084310-mzzuv，08:43 上车）第一遍 pod 把三臂训练完整跑通**（OOM 修复实证生效，与 r3 同形状 8.5 分钟即死的位置现在全程无 OOM）：

| 臂 | 身份断言 | 训练 rc | 耗时 | health | 奖励序列 |
|---|---|---|---|---|---|
| A（纯 outcome） | PASS aux=0.0 | **rc=0** 09:11 | ~8.5 min | PASS | 0.375 → 0.1875 |
| B（min 教师差） | PASS aux=0.01 | **rc=0** 09:18 | ~7 min | PASS | 0.375 → 0.25 |
| C（q 教师差） | PASS aux=0.01 | **rc=0** 09:24 | ~5.5 min | PASS | 0.375 → 0.25 |

**三臂健康读数（r3 观察项收口）**：
- 每臂 opt==batches==2、零 skip（skip_reason=None、zero_signal_streak=0——每步都有真实梯度）
- **aux funnel B/C 健康且全活**：arm B step0 非零触发对 124/166 决策、trigger 行 12→28/步、optimizer_updates_with_aux=1/1 步；arm C 同形——**迭代 8 的 prefix_build_failed 担忧被推翻**（那是 arm A rollout 期 teacher 打分路径的噪音，arm A 的 aux 本来就清零，无损失）
- **臂身份探针精确**：`aux_uses_min_teacher` B 全表 1.0 / C 全表 0.0 / A 无 aux 更新（arm A aux_upd=0 两步=纯 outcome 臂语义正确）
- round_manifest 三臂 role=B1、train_arm 各对、teacher_plain_bank_digest=''、harness_plan_enabled=True

**第 5 个 bug（确定性，收官拦路）**：STAGE 8 三臂汇总块 `sorted(x for x in lines if x.get("optimizer_steps_done"))` 排序的是 **dict 列表本身**（值恒真值）→ `TypeError: '<' not supported between dict and dict`。pod 0 三臂 rc=0 后死在这里；平台重试 pod 1 完整展示设计语义（launch 字节复用 ×3 → .train_done 跳过 ×3 → **真产物上复验 train-health PASS ×3** → 同一 TypeError）。修复=改 `max(int(...) ...)`，**逐字 heredoc 对 /mnt 真实产物重放 PASS**（三臂 ok=True opt=2/2 + complete 行，rc=0，commit 65d2d65）。

**formal 外推**：烟测每臂 2 步 ~7 分钟 → formal 21 步 ≈ 70 分钟/臂，三臂 ≈ 3.5h（远好于 8-14h 保守估计）。r4 剩余重试会在 STAGE 8 同点确定性烧完（每次 ~15-20 min，产物无损）；r5 重提后三臂幂等跳过 + 复验 + 修后 summary → 干净 succeed 收口。

**军规沉淀：**
8. **汇总/报告类 python 块照样要逐字重放**——它读的是刚产出的真实文件（最便宜的"真实数据重放"条件），排序/聚合一行 bug 就能让全绿训练以 failed 终态收场；写这类块时对"每行取什么"要显式（取字段值排序，不是排对象）。

### 迭代 10（2026-12-06 午间，烟测阶段正式收口 → formal 三臂训练发车）

**r4 烧完收场**：5 遍重试全部死在 STAGE 8 同一行（确定性 bug，每遍 ~20 分钟），11:08 终态 failed——与预判一致，三臂训练产物无损（失败只在汇总打印）。

**r5 干净收口（t-20261206110853-stcmh，11:08 上车 → 11:34 succeed，单 pod ~25 分钟）**，succeed≠有效 军规逐条核过：
- 三臂 launch 副本字节比对幂等复用 ×3 → `.train_done` 幂等跳过 ×3（复用 r4 训好的产物）
- 三臂 train-health **在真产物上复验 PASS ×3**（batches=2、opt=2、teacher=frozen_round_start、snapshot=empty）
- 修后 STAGE 8 汇总跑通：arm A ok=True opt=2/2 last_reward=0.1875 / arm B 0.25 / arm C 0.25（与 r4 产物逐值一致）+ "B1 three-arm training complete" + **EXIT rc=0**

**烟测阶段终局判定：实质全绿。** 三臂训练本体（A 纯 outcome / B min 教师差 / C q 教师差，各 2 有效步）在 t3am 组合镜像上端到端实证：身份断言、预算接线、OOM 防护、臂身份烙印（uses_min B=1.0/C=0.0）、aux funnel、健康门、幂等重试语义、三臂汇总——全部按设计工作。烟测历程 5 个 bug 全部修复并逐字重放验证（r1 转录顺序 → r2 预算断言 → r3 autotune OOM → r4 summary sorted-dict，幂等基础设施在 r2 起持续生效）。

**formal 发车（t-20261206120315-fmdlx，12:03）**：提交脚本内建预登记门 PASS（formal 探针报告 n_tasks=96、seeds [42,123]、gate_pass GREEN、verdict GREEN）。三臂 × 21 有效优化步，冻结 42 批调度共享（b1 段 [0,20]），lr 5e-6，烟测外推 ~70 分钟/臂 ≈ 3.5h（保守帽 6h 监视器）。产物目录 `runs/round_b1_alfworld9b_20261205_r1_arm{A,B,C}/`（与烟测目录隔离）。formal 收口判据：三臂 train-health（opt==batches==21、skip 响亮异常语义、B/C aux funnel、uses_min 臂探针、manifest role=B1）→ 之后 decision_dev 验收 2×2（plan §7，单独阶段门）。

### 迭代 11（2026-12-06 傍晚，formal 三臂训练 ✅ 收车（健康判读全绿））

**t-20261206120315-fmdlx（12:03 上车 → 17:18 succeed，全程 ~5.25h，单 pod 零重试）**。三臂串行 rc=0：A 12:26→14:18（~1.9h）、B 14:18→15:39（~1.4h）、C 15:39→17:18（~1.65h）。

**收车健康判读（逐项过，正式 artifact）**：

| 臂 | opt==batches | skip | uses_min 探针 | aux trigger 行/步 | 奖励 first5 → last5 | 全程均值 |
|---|---|---|---|---|---|---|
| A 纯 outcome | 21/21 ✅ | 0 | —（无 aux） | — | 0.375,0.313,0.25,0.5,0.313 → 0.688,0.625,0.563,0.5,0.75 | 0.527 |
| B min 教师差 | 21/21 ✅ | 0 | **全表 {1.0}** ✅ | 10-61 | 0.375,0.25,0.313,0.688,0.313 → 0.563,0.375,0.563,0.313,0.563 | 0.390 |
| C q 教师差 | 21/21 ✅ | 0 | **全表 {0.0}** ✅ | 11-55 | 0.375,0.25,0.25,0.563,0.375 → 0.688,0.75,0.5,0.438,0.688 | 0.533 |

- 三臂 role=B1、train_arm 各对、teacher_plain_bank_digest=''、snapshot=empty（round_manifest 逐臂核过）
- 零 skip（skip_reason 全 None）= 每步都有真实梯度，plan §6 的"skip 必须响亮失败"语义未被触发
- 奖励形态：A/C 前段 ~0.3 → 后段 ~0.5-0.75 上升；B 平缓（min 侧信号较温和）——官方 scorer 无塌缩无跳变
- checkpoint step_0021 每臂在位（checkpoint_every 5：0005/0010/0015/0020/0021）
- 产物：`runs/round_b1_alfworld9b_20261205_r1_arm{A,B,C}/`（train_result + round_manifest + metrics_global.jsonl + dump/decisions + dump/rows 全家）

**下一步（plan §7，单独阶段门）**：decision_dev 验收 2×2——old_min/old_full 两格复用 formal 探针已测值（25.521/40.625），新测 6 格 = 三臂 adapter × {min, full} × seeds {42,123}；头牌判读 = new_min 能否收回探针量得的 +15.1pp 运行时职责价值（promotion policy allow_partial_internalization 分支定门槛）。adapter 评测有先例节拍（~2.4× 基线），6 格 × 2 seed ≈ 4-5h。需新建验收评测入口（复用探针评测链+bank 摘要幂等语义），先烟测后 formal。
