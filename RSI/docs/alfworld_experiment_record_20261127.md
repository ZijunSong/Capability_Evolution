# ALFWorld 实验全记录（Qwen3.5-9B 线 + 27B 线，2026-11-24 ~ 11-27）

> 本文是 2026-11-27 的整理版，合并了此前散落的 5 份 ALFWorld 文档（旧 pilot 报告、10-step 烟测、50-step 正式训练、1-epoch 双信号消融、27B 自进化 Harness 线），旧文档已删除，内容以本文为准。

## 用大白话说，这条线在干什么

我们想让模型不用每次都靠"外挂提示库"也能把任务做好。做法分两层：

- **teacher（老师）**：同一个模型，权重冻结，外加一个自进化出来的提示库（bank）。bank 里是一些挂在模型内外的"小管家"组件，比如防止任务没做完就抢着说完成。
- **student（学生）**：同一个模型，挂一个可训练的小补丁（LoRA），不带 bank。
- 训练时给学生的信号有两种：①老师对学生每一步动作的"打分差距"（老师觉得这步好不好），②这一局最后赢了没赢（环境成败）。两种信号一起用就叫 **T3am**。
- 训练完把学生单独拿出来考试（不带 bank）。如果分数大涨，说明老师的能力被**内化**进了模型权重里——这就是整条线要证明的事。

评测口径固定：官方 scorer、冻结的 134 题 final_test 面板、多 seed 取均值±波动。结果只区分 smoke（冒烟）/ partial（不完整）/ failed / formal artifact（正式产物）。

## 时间线与结论总览

| 阶段 | 时间 | 结果 |
|---|---|---|
| 旧 pilot（4 节点 32 卡） | 11-18~11-22 | 45/50 步时用户主动终止，未出结论 |
| 10 步烟测 | 11-24 | 前三趟信号塌缩（failed），修复后 r4 通过（smoke PASS） |
| 正式 1 epoch 训练 + 三组评测 | 11-24~11-26 | **20.71±2.23 → 53.49±0.86（+32.78pp），formal** |
| 双信号消融（Only-RL / Only-OPD） | 11-26~11-27 | **Only-RL 66.67±1.14 > 双信号 53.49 > Only-OPD 28.85±3.11（均 formal），强次可加** |
| 27B 自进化 Harness 线 | 11-27 启动 | 烟测 PASS（12:45）；**正式 8 卡已提交**（t-20261127125014-o2cox，13:00 前后），见下方专门章节 |

## 阶段一：旧 pilot（11-18 ~ 11-22，已翻篇）

当时用 4 节点 32 卡、lr 1e-4 的老配置跑训练，8 个 job 七次死于基础设施（节点死亡、盘满、进程卡死、看门狗误杀自己等），靠"断点续训 + 多代看门狗"推进到 45/50 步，用户主动终止。这批失败把基础设施的坑全踩平了（弹性重启、续训协议、进程级看门狗），后续实验直接受益。当时的训练奖励基本为零，没出任何正式结论。

## 阶段二：10 步烟测与"优势信号断线"修复（11-24）

**目的**：先用 10 个训练步验证新方法（T3am 双信号）的信号是健康的，再谈长训练。

**前三趟全塌**（产物均已归档，非正式）：第一趟，长动作把老师打分项放大到 ±10，压过成败信号，改成按动作取平均（缓解但没根治）；第二趟，环境成败信号根本没被填进训练数据；第三趟，容器环境问题死在启动阶段。

**真正的根因（代码级）**：构造训练数据时，"环境成败"这一栏写死为 0，注释说后面某处会填——但那个"后面"根本不存在。于是每个样本的优势都变成"0 减平均分"，全是负数，训练等于把每一步都往下压，奖励从 0.375 一路塌到 0。三个自相矛盾的信号（明明有成功局 / 正优势恒为 0 / 优势全负）摆在一起才定位到。

**修复**：把真实奖励填进去（`collector.py` 一行），成功局优势为正、失败局为负，正负平衡；加了回归测试防止复发。

**修复后 r4 烟测通过**（smoke，11-24 20:11）：10/10 步跑完，正负优势并存（如 step8 正 2181 / 负 -6394），奖励波动不塌零。产物：`runs/harnessopd_adv_alfworld_v1_s17_t3_10step/train/step_0010`。

**教训**：有成功局但正优势恒为 0 = 信号通道断了，先查通道再调参数。

## 阶段三：正式 1 epoch 训练 + 三组评测（11-24 ~ 11-26）——formal

**配置**：teacher = 冻结 9B + guidance bank（digest 8d1f0e01）；student = LoRA r32/α64。lr **5e-6**（见下），seed 17，8 卡，全局每步 16 局，max_actions 48。计划 50 步，实际按用户指示改为 **1 epoch = 42 步**。

**过程很曲折，问题分两类**：

1. **依赖环境类**（r1~r9，十几次重提）：容器里装依赖反复死于 cuda-bindings 版本 ABI 错位、tvm 组件双版本冲突、缺裸 `python` 命令、补丁自身笔误（NameError）等。沉淀出的铁律：所有"装完东西再 import 验证"必须在全新子进程里做；拷贝脚本要带内容哨兵（截断的副本必缺结尾标记）；tilelang 探测通过就跳过整套 tvm 安装。
2. **训练塌缩类**（r10，step 11 止损）：lr 1e-5 下连续全负更新，16 局全部打满 48 步上限、奖励塌零，看门狗 12 分钟干净止损。对比 webshop 同型塌缩，alfworld 任务更难、局更长，单向负更新强度约 3 倍 → **降 lr 到 5e-6** 后不再复发。

**修复后 r12b 一次跑完 42 步**（11-26，formal 训练产物：`runs/harnessopd_adv_alfworld_v1_s17_t3am_50step_r2/train/step_0042`，adapter digest `b4b51dcb`；断点续训语义已在开发机实证：重启后步号连续不归零。注：配置名里的"50step"只是目标值，正式 artifact 是 42 步，checkpoint.json 的 `global_step: 42` 可查）。

**🏆 三组正式评测（formal artifact，11-26）**：

| 组 | 含义 | 均值 ± 波动 |
|---|---|---|
| 训练前 ZERO | 裸模型 + 空 bank | 20.71 ± 2.23（4 seed） |
| 训练前 ALL | 裸模型 + 挂 bank | 24.81 ± 1.87 |
| 训练后 ZERO | 训练后模型单独考（不带 bank） | **53.49 ± 0.86**（3 seed） |

训练带来 **+32.78pp**，远超 bank 本身只值 +4.10pp——1 epoch 就把老师的能力内化进了权重，且三个 seed 高度一致（波动从 2pp 收到 0.86pp）。产物：`runs/eval_baseline_alfworld_9b_20261126/baseline_summary.json`、`runs/eval_trained_alfworld_9b_20261126/trained_eval_summary.json`。

## 阶段四：双信号消融（11-26 ~ 11-27）——已收官（formal）

**目的**：+32.78pp 是两种信号合在一起的功劳，拆开各训一个 1 epoch，看各自贡献多少。**Only-RL** 只用环境成败（老师打分项系数归零，打分照常跑照常落盘，只是不进梯度）；**Only-OPD** 只用老师打分差距（成败项置零）。两臂与主实验配置逐字节相同只差开关；同 seed 同数据序（首条决策 dump 记录完全同源）。

**训练期读数**：Only-RL 训练期成功率 0.4375 且上行；Only-OPD 0.2827 且出现过"每局越走越长"的膨胀螺旋（多数局打满 48 步上限后自愈）——老师打分信号喜欢"谨慎对齐"，没有成败锚定时策略倾向拖长而不完成任务。

**🏆 消融正式评测（formal artifact，11-27）**——四点定位矩阵（同 panel 指纹 1beba6d6、同 134 题、同 harness、同 seeds 42/123/2024，三臂 step 数严格同为 42）：

| 训练信号组合 | eval 得分（3-seed 均值±波动） | 相对 baseline | 平均每任务输出 token |
|---|---|---|---|
| （训练前 ZERO，无 adapter） | 20.71 ± 2.23 | — | 427 ± 31 |
| Only-OPD（只用打分） | 28.85 ± 3.11 | +8.14pp | 1039 ± 19（+143%） |
| T3 双信号（主实验） | 53.49 ± 0.86 | +32.78pp | 885 ± 29（+107%） |
| Only-RL（只用成败） | **66.67 ± 1.14** | **+45.96pp** | 718 ± 11（+68%） |

> token 口径：每 seed 的 actor_output_tokens / n_tasks，跨 seed 均值±样本标准差
> （与 WebShop 表同一算法）。ALFWorld 三个训练臂都比 baseline 话多（+68%~+143%），
> 与 WebShop 主实验"训练后更果断、token 减半"方向相反——再次体现"更聪明"的
> 表现形态域依赖。Only-RL 分最高且比双信号话少，Only-OPD 最话多且分最低。

**重要发现（与预期相反）**：两个通道单独增益之和为 +54.10pp，但双信号实测只有 +32.78pp → **交互项 −21.32pp，强次可加**。Only-RL 反超双信号 +13.18pp（远超 seed 噪声）。成败信号才是 eval 端的主要增益来源，老师打分通道单独仅 +8pp（和 bank harness 自身 +4.10pp 同量级），混进来反而抵消约 21pp——"加打分变强"的主实验叙事在该配比（alpha_adv=0.05）下被消融推翻。

一个如实记录的开放问题：按梯度尺度，双信号里打分项只有成败项的约十万分之一，理论上两臂梯度应几乎相同，但 eval 差 13.18pp——说明这个"小但稠密、方向一致"的扰动在 42 步训练动力学里产生了实际行为偏置（旁证：双信号训练期成功率低于 Only-RL、每局步数膨胀幅度更大）。要定论需补审计实验（全新重跑双信号对照 resume 救场产物，或对两 adapter 做逐步 KL diff）。

产物：`runs/eval_trained_alfworld_9b_20261127_onlyrl/trained_eval_summary.json`、`runs/eval_trained_alfworld_9b_20261127_onlyopd/trained_eval_summary.json`；消融训练产物 `runs/harnessopd_adv_alfworld_v1_s17_t3am_1ep_onlyrl/` 与 `..._onlyopd/`。

**读数防坑**：`metrics_global.jsonl` 每步 8 行（每卡一行），优势相关列是单卡本地量（rank0 恰好全败时就是 0，不是信号丢了），全局值必须 8 行求和；成功率列是全局量。

## 27B 线：Qwen3.5-27B 自进化 Harness 链（11-27 启动，进行中）

### 用大白话说，这个实验在干什么

9B 线已经完整走通了「自进化 → 训练 → 内化」全链路：ALFWorld 上 1 epoch 训练把复杂 harness（自进化 bank）的能力内化进简单 harness 的策略权重，训练前 20.71±2.23 → 训练后 53.49±0.86（+32.78pp）。现在把同样的 pipeline 搬到 **Qwen3.5-27B** 上。本实验先做**自进化 Harness 部分**——即不碰训练，先把 27B 的 harness 资产链准备好：

1. **27B 自进化 champion 已有**（E1 r5，2026-11-05）：`runs/e1_alfworld_27b_r5/evolve/champion.json` = 候选 `83ae9fdf…`（单组件 CompletionGate，gen0 当选 macro 0.833，之后 PLATEAU）。
2. **本实验补齐**（9B 线走过、27B 线缺的环节）：**fresh confirm**（27B 上 H0 minimal vs champion bank 的配对面板对比，量化 harness 运行时增益，9B 同款实验 = +45.8pp strict）；**teacher 信号审计 ×2**（veto-only champion bank 和"转换后"bank 各一次，见下——9B 的教训是 veto-only bank 的 teacher gap 信号是死的，delta_abs_mean 0.0013 < 空 bank 对照 0.0017，直接当 teacher 蒸馏什么都学不到）；**§5.4-1 转换**（把 champion 的可推导 gate 规则转成 pre-decision 文本引导，新 bank `banks/alfworld_bank_adv_v1_27b`，让 teacher 的 next-token 分布真的移动——9B 转换后 audit delta_abs_mean 0.151 远大于对照 0.0017，T3am 训练的 +32.78pp 就建立在这个 bank 上）。

一句话：**产出 27B 版可用 adv bank + 三份 formal 审计/对比证据**，为下一步 27B T3am 训练（OPD-as-advantage + outcome 双信号）铺路。

### 背景：为什么必须做转换（9B 的血泪教训，压缩版）

HarnessOPD 的 OPD-as-advantage 里，teacher 与 student 是同一个模型的不同 harness：teacher = 冻结权重 + 自进化 bank 提示（复杂 harness），student = 裸 ReAct（简单 harness），训练信号 = teacher 对每一步的打分差距。

问题：champion bank 若主要靠 **veto**（在模型已经说出动作后拦截/阻止 finish）来涨分，它根本不改变模型"说动作之前"的 next-token 分布——直接读 logits 蒸馏时 teacher 打分和裸模型一模一样，gap 全是数值噪声（9B audit r6 实锤）。解法（guide §5.4-1）：把 veto 里"看动作之前就能从公开状态推导的规则"转成 before_model 注入的文本指导——它对所有候选 token 共享，真正移动 teacher 分布。

27B champion（CompletionGate）与 9B champion 同款形态：主体是 before_finish veto（success keywords 启发式 + aux LLM 验证 + 3 次 attempts 上限），仅在被 veto 过之后才给 caution 文本（reactive）。**按 9B 经验预判 veto-only gap 为死**，审计实证后转换。

### 27B 转换 bank 的具体设计（§5.4-1，忠实于 27B champion 规则）

`banks/alfworld_bank_adv_v1_27b/components/predecision_guidance.py`，规则全部来自 27B champion 83ae9fdf 自身（不掺 9B champion 的规则——这是 27B 自进化产物的忠实转换）：

| 规则 | 来源（champion 代码位置） | pre-decision 转换形态 |
|---|---|---|
| 1. 无成功确认 ⇒ finish 过早 | `before_finish` 的 success keywords 启发式（"done/success/completed/finished/task done/goal achieved/you have/picked up/placed"，最近 5 个事件） | `before_model` 注入：当前历史没有任务完成确认，现在结束为时过早，先真实交互验证目标 |
| 2. 被拒后的 caution 引导 | `before_model` 的 finish_attempts>=1 分支 | `before_model` 注入同款 caution（bank 自维护 attempts 状态，veto 发生在 before_model 之后，时序成立） |
| 3. finish 门控本身 | `before_finish` 完整逻辑（启发式 + aux call + attempts cap） | **原样保留**（运行时行为 = champion；teacher prefix 在 before_model 已生成，不依赖被评分动作，audit 语义不受影响） |

manifest 记录 `guidance_adapter_version: predecision_guidance_v1_27b`、`source_champion: 83ae9fdf…`（全 digest）、转换依据，provenance 可追溯。

### 执行计划与当前状态

**阶段 A：本地准备（无 GPU）**——已完成：本文档；转换 bank 代码 + manifest；本地校验（bank loader 加载、组件协议完整性、tiny 模型 episode 冒烟）；27B entry 脚本（confirm + 双 audit 合一链，SMOKE 模式开关）。

**阶段 B：烟测（队列小任务，2×gpu）**——已提交 `t-20261127101906-whydx`（rsi-selfevolve-alf-27b-harness-smoke-2gpu-20261127-r1，2×M402，queue 2334，priority 5，yaml `scripts/selfevolve_alf_27b_harness_smoke_2gpu_20261127_r1.yaml`，镜像 vllm:0.29.0 同 T3am 系列，JuiceFS 薄壳 + 哨兵 staging）。本地已验证：bank loader 加载（digest 4e0ebdf9）、hook 行为 5 用例、toy episode 100 decisions 无崩、entry bash -n + 4 个 heredoc AST 全过、yaml 一致性断言（描述 347 字符 < 500 限）。烟测内容：27B 模型加载 + dep chain + confirm 4 groups + 双 audit 各 8 tasks；验收：0 episode error、changed_view_rate>0、coverage=1.0、链路 rc=0。**当前状态：已收官（smoke PASS，12:45:11 全链哨兵 + job succeed，共 3 个 attempt，见下）**。

#### 烟测实录（11-27 上午）

**STAGE 1 fresh confirm ✅（10:53 完成，4 组配对面板）**：delta_h_macro / strict = **+0.25 / +0.25**，wins/losses/ties = 1 / **0** / 3，honest_label = **GAIN_CONFIRMED_ALIGNMENT_PENDING**。27B champion bank（83ae9fdf）对 27B 本体为正增益、零回退；ties 偏多与 9B 解读一致（基础模型动作质量饱和了 4 组小面板的区分度）。

**STAGE 2 veto audit ✅（11:10 落盘，8 tasks）**：coverage **1.0**、changed_view **1.0**、fork_failures/reject **0/0**、delta_abs_mean **0.2364**、空 bank 对照 0.0037（64 倍差）、gap 正/负/零 = 0.32/0.49/0.19（两侧并存）。

**与 9B 预判的偏差（重要发现）**：预判 27B veto-only bank 也是死信号（9B veto bank delta 0.0013 ≈ 对照 0.0017），实测**活信号**（0.236 >> 0.0037）。读 27B champion 代码确认原因：9B champion（622625de）是纯 post-hoc veto，而 **27B champion（CompletionGate）自带 before_model reactive 文本注入**（finish_attempts>=1 时注入 caution）——被 veto 之后的 decisions 上它移动了 next-token 分布。但该信号只覆盖「被 veto 之后」的决策，且 finish 类 gap 均值 +0.22（teacher prefix 下 finish 反而更受偏好，方向性可疑）。转换版（guid，规则前置到全部决策）的对照审计正好量化这个差异；转换依然必要——前置 guidance 覆盖所有决策而非仅 veto 后，且可审计。

**STAGE 3 guid audit ✅（12:45 落盘，8 tasks，attempt 2 独立进程）**：coverage **1.0**（1315/1315 token 有效）、changed_view **1.0**、fork_failures/rejects **0/0**、delta_abs_mean **0.2467**、空 bank 对照 0.0037（67 倍差）、gap 正/负/零 = 0.343/0.477/0.180、clip_fraction 0.027。

**conversion verdict ✅（12:45 落盘）**：veto delta 0.2364 / guid delta 0.2467 / 对照 0.0037；启发式标签 veto_dead=false、guid_alive=true、lift ratio 1.043（note 已注明这是启发式标签非 gate）。

**与 9B 的关键差异（如实记录）**：9B 线上转换带来 dead→alive 的质变（veto 0.0013 → 转换后 0.151，lift ~116×）；27B 线上 veto 原版本身就是活信号（27B champion 自带 reactive 注入），所以转换版的 audit 聚合 delta 与 veto 接近（lift 仅 1.04）。**但两者语义不同**：veto 的注入只发生在"被 veto 之后"（finish_attempts>=1，模型至少抢答过一次 finish 才触发），而转换版的 rule 1（无成功确认 ⇒ finish 过早）从回合开始就对所有缺成功确认的决策生效——teacher 分布在整局上系统性偏离 student，这正是 T3am 训练需要的 dense 信号形态。烟测 8 tasks（61 decisions）只做定性验证，正式 64 tasks 审计给出更精确估计。

**skip 复用验证（r2 设计点）**：attempt 2 于 12:20:54 打印 "STAGE 1 SKIPPED: complete 4-group confirm report already present"、12:20:55 打印 "[skip-env] audit veto already done"——前两个 attempt 的产物被正确复用，只新跑了 guid audit（12:20:55→12:45:03，约 24 分钟）。产物确定性顺带验证：attempt 0 与 attempt 1 各自跑的 veto audit（同 seed 17）结果完全一致（n_scored 61、delta 0.2364）。

**烟测结论：PASS**（12:45:11 哨兵 "SELF-EVOLVE HARNESS CHAIN COMPLETE"，job succeed；产物 `runs/teacher_audit_27b_20261127/` 双 audit JSON + conversion_verdict.json，`runs/alfworld_confirm_27b_r1/` confirm 报告 + verdict）。

**阶段 C：正式（训练队列 pri 5，8×gpu）**——**已提交：t-20261127125014-o2cox（12:50，rsi-selfevolve-alf-27b-harness-8gpu-20261127-r1，yaml `scripts/selfevolve_alf_27b_harness_8gpu_20261127_r1.yaml`）**。内容：confirm 24 groups（workers=8 并行 panel，E1 evolve 27B 8-worker panel 有生产前科）+ audit veto bank 64 tasks + audit converted bank 64 tasks；兜底 CloudML JobFailed retry 5，dep chain 为生产验证版字节级复用；产物走 `_formal` 后缀隔离目录（campaign `alfworld_confirm_27b_r1_formal`、audit `runs/teacher_audit_27b_20261127_formal`）；预算 ≤80 卡时（confirm 并行预计 2-4h，双 audit 各 ~1-2h，entry 描述预估 9h）。

**formal 进展（滚动更新）**：
- **STAGE 1 fresh confirm ✅（formal，13:31 完成，24 组 × 8 workers，耗时 ~24 分钟）**：delta_h_macro / strict = **+0.125 / +0.125**，wins/losses/ties = **4 / 1 / 19**，honest_label = **GAIN_CONFIRMED_ALIGNMENT_PENDING**。与烟测（4 组 +0.25、1/0/3）方向一致：正增益、负对仅 1/24；ties 饱和现象与 9B/烟测一致（基础模型动作质量饱和小面板区分度）。产物：`runs/alfworld_confirm_27b_r1_formal/confirm_h/confirm_h_r0.json`（24 组聚合单文件，`panel_per_domain` 字段确认参数生效）+ `confirm_verdict.json`。数据同源 manifest digest 145942fc（3827 tasks，与烟测一致）。
- STAGE 2 veto audit 64 tasks ✅ **（formal，16:12 落盘，13:32 起静默打分 2h40m）**：n_scored 500、coverage 1.0、changed_view 1.0、fork_failures/rejects **0/0**、delta_abs_mean **0.273**（空 bank 对照 0.00367，74 倍）、gap 正/负/零 = 0.303/0.522/0.175。与烟测（8 tasks：0.2364、0.319/0.490/0.190）同量级同结构——veto bank 活信号在 formal 规模确认。
- STAGE 3 guid audit 64 tasks ✅ **（formal，17:44 落盘，16:12 起 1h32m）**：n_scored 504、coverage 1.0、changed_view 1.0、fork_failures/rejects **0/0**、delta_abs_mean **0.0228**（对照 0.0033，约 7 倍但低于 0.05 的活信号启发式线）、gap 正/负/零 = 0.403/0.276/**0.320**、clip_fraction 从烟测 0.027 塌到 **0.0003**。**conversion verdict（17:44）：veto_alive=true（0.273）、guid_alive=false（0.0228）、lift ratio 0.083**。

**⚠️ 烟测→formal 的 guid 背离（重要实证修正）**：烟测（8 tasks）guid delta 0.2467 ≈ veto 0.2364，formal（64 tasks）guid delta 塌到 0.0228（差 10 倍）。原因画像：guidance 文本确实进了 teacher 前缀（changed_view 1.0、prefix_matches 0），但 504 个 decisions 上幅度极小、32% 决策 gap 恰为零——规则 1 的注入条件是"最近 5 个事件无成功确认"，而 ALFWorld 中途频繁出现 picked up/placed 等关键词事件，formal 规模下大量中段决策不触发注入；烟测的 8 个任务恰好采样到"规则刚注入 + 抢答 finish"的极端决策（clip_fraction 高就是证据）。**结论：§5.4-1 转换版 bank 在 27B 上是弱 teacher 信号（formal 实证），转换的必要性在 27B 不成立**——9B"veto 死 → 必须转换"的教训在 27B 反转：27B champion 的 veto bank 本身就是强而稠密的 teacher（0.273，82% decisions 非零 gap，机制 = 基础模型早早抢答 finish → veto → 之后全程 caution 注入，信号携带的行为内容恰是"压低抢答 finish"，与 champion 的行为价值同源）。烟测 8-task 采样偏差的教训也记入跨实验教训第 9 条。

**27B 线自进化 Harness 链：formal 收官（17:52 job succeed，全链 4h59m）**。产物：`runs/alfworld_confirm_27b_r1_formal/`（confirm 24 组 + verdict）、`runs/teacher_audit_27b_20261127_formal/`（双 audit 64 tasks + conversion_verdict.json）。与烟测口径区分：以上均为 formal artifact；烟测 8-task 的 guid 读数（0.2467）不作为正式结论（采样偏差），veto 读数（0.2364 vs formal 0.273）同量级互证。

**验收标准（formal 口径，全部预注册）**：①confirm 24/24 groups 完成无 error，报告 delta_h_macro 及 CI，gate 语义沿用 9B（delta>0 = GAIN_CONFIRMED_ALIGNMENT_PENDING；CI 过零 = UNRESOLVED_INTERVAL 诚实上报，不得重采样凑通过）；②audit veto bank（预期死信号）：与 9B r6 同签名可复现（delta_abs_mean ≈ 空 bank 对照量级）——这是转换必要性的 27B 实证；③audit converted bank（预期活信号）：delta_abs_mean 显著高于空 bank 对照（9B 标准：0.151 vs 0.0017）、coverage≈1.0、正负 gap 两侧并存、fork_failures=0；④三份产物 JSON + manifest/provenance 落盘 `runs/`，全部同步本文档。

### 27B 线产物路径（预期）

转换 bank：`banks/alfworld_bank_adv_v1_27b/`；confirm 报告：`runs/alfworld_confirm_27b_r1/confirm_h/`（正式任务 = `..._r1_formal`，与烟测隔离）；双 audit：`runs/teacher_audit_27b_20261127/teacher_signal_audit_alfworld{_veto,_guid}.json`（正式任务 = `..._formal`）+ `conversion_verdict.json`。

## 27B HarnessOPD 训练准备（11-27 下午，待用户确认后开跑）

### 用大白话说，这一步准备什么

自进化 Harness 链（上面 27B 章节）产出的是"老师资产"：27B 冠军 bank + 转换版 adv bank（digest 4e0ebdf9，审计确认信号是活的）。训练就是把老师的能力内化进学生权重：teacher = 冻结 27B + 转换 bank，student = 同模型 + LoRA 补丁，信号 = 老师打分差距（OPD）+ 环境成败（outcome）。全部配方逐字节继承 9B 正式版（lr 5e-6、seed 17、42 步 = 1 epoch、全局每步 16 局、LoRA r32/α64），只换模型和 bank。

**已建的五件套（全部本地验证通过）**：

| 文件 | 说明 |
|---|---|
| `scripts/entry_adv_pilot_t0t2t3_8gpu_27B_20261127_r1.sh` | 9B 生产验证 entry 的最小 diff 变体（仅模型路径 27B + 头注释），bash -n + 4 个 python heredoc AST 全过 |
| `configs/adv_pilot_20261122/alfworld_27b_t3am_10step_smoke.yaml` | 烟测 config：10 步、lr 5e-6、alpha_adv 0.05、outcome official，load_config 验证过 |
| `configs/adv_pilot_20261122/alfworld_27b_t3am_1ep.yaml` | 正式 config：42 步（1 epoch，同 9B 正式口径） |
| `scripts/alfworld_27b_t3am_10step_smoke_8gpu_20261127_r1.yaml` | 烟测 job（8 卡 pri 5，端口 29779，描述 289 字符） |
| `scripts/alfworld_27b_t3am_8gpu_20261127_r1.yaml` | 正式 job（8 卡 pri 5，端口 29780，描述 283 字符） |

bank 身份交叉验证：两个 yaml 的 `ADV_BANK=banks/alfworld_bank_adv_v1_27b` 与烟测 guid audit 落盘的 bank_digest（4e0ebdf9e9bb52ee）指向同一目录。

**开跑顺序**（按 CLAUDE.md 烟测先行铁律）：①自进化 Harness 链 o2cox 全绿（formal 三份产物落盘）→ ②提交 27B 10 步训练烟测（8 卡，验证 27B 训练显存配方：teacher 冻结 + LoRA student 同卡共存的 OOM 风险只有烟测能暴露；9B 时此步暴露过优势信号断线问题）→ ③烟测全绿（10 步跑完、优势正负并存、无 OOM、奖励不塌零）→ ④**停下等用户安排**，再提交正式 42 步训练。

### 训练臂设计的决策点（给用户，formal 证据修订版）

formal 审计收官后有两个决策项：

**决策 A：teacher 用哪个 bank**（formal 证据已改写答案）
1. **27B champion veto bank（7e1ee5ec，推荐）**：formal audit delta 0.273、82% decisions 非零、零 fork 失败——强而稠密，且信号内容与 champion 行为价值同源（压低抢答 finish）。**两个训练 yaml 的 ADV_BANK 已按此更新**（指向 `runs/e1_alfworld_27b_r5/evolve/champion.json`）。
2. **转换版 bank（4e0ebdf9）**：formal delta 0.0228（弱），烟测读数 0.2467 系 8-task 采样偏差。若选此臂，把 yaml 的 ADV_BANK 改回 `banks/alfworld_bank_adv_v1_27b` 一行即可。

**决策 B：信号组合**（9B 消融遗留问题，27B 证据不足以预判）
1. **T3am 双信号**（当前五件套默认）：复刻 9B pipeline 正统做法；27B 的 gap 通道是 champion 原版信号（比 9B 转换版 0.151 更强），9B 的"交互项 −21pp"未必复现。
2. **Only-RL**：9B 上最优（+45.96pp），但不消费 bank 资产。改法 = config 的 `alpha_adv: 0.05` 改成 `0.0`。

默认备好的组合 = 决策 A1 + B1（champion bank + T3am）。无论选哪组，都先跑 10 步烟测（8 卡）验证 27B 训练显存配方与训练期信号健康度，烟测全绿再等正式指令。

**用户决策（11-27 21:16）**：A = 27B champion veto bank（推荐项）；B = T3am 双信号（推荐项）。与备好默认完全一致，yaml 无需改动。

**10 步烟测已提交：t-20261127211726-5gpao（21:17 提交，rsi-alfworld-27b-t3am-10step-smoke-8gpu-20261127-r1）**。验收（预注册）：①10/10 步跑完且 train_result.json ok；②优势正负并存（9B 烟测 r4 的教训：全负 = 信号通道断）；③无 OOM（27B teacher 冻结 + LoRA student 同卡共存是本烟测的核心显存验证点）；④奖励不塌零；⑤训练期决策 dump 的 teacher gap 分布非退化（gap 非全零——champion bank 的信号在训练管线里应复现 audit 的活信号）。烟测全绿后停，正式 42 步训练（`scripts/alfworld_27b_t3am_8gpu_20261127_r1.yaml`）等用户指令。

**5gpao 六次 attempt 全灭（21:17-00:38，终态 failed）→ r2 重提 t-20261128005348-legh5（00:53，tilelang==0.1.15 pin）→ legh5 attempt 1 同款死亡（01:20，0.1.15 指纹实锤 = pin 生效但无效，版本漂移理论证伪，真根因 = HV=48 形状下 tilelang 后端 codegen 跨版本坏）→ r3 重提 t-20261128013309-vn40i（01:33，fla gated kernel 弃 tilelang 后端改走默认 triton 实现）→ vn40i 六灭（02:02，尸检 = 我在 dep chain python heredoc 里误写了一行 shell 命令，运行时 NameError；此 bug 同时杀死了并行会话 4ddzx 的六次 attempt）→ r4 重提 t-20261128021228-vcqij（02:12，采纳并行会话 e2line 的 shadow-removal 方案 + entry 探针对齐）**。完整尸检与修复逻辑见迭代史 r3/r4/r5/r6 行。验收标准不变（上述 5 条预注册项）。

### 迭代版本问题史（27B 线）

| 版本 | 问题 | 解决 |
|---|---|---|
| r1（attempt 0，whydx） | **guid audit OOM 死亡**：两个 audit 在同一 python 进程顺序跑，veto audit 结束后第一个 27B 模型的 52GB 显存被 PyTorch caching allocator 缓存不还（11:10:59，79.18GB 卡仅剩 102MB），guid audit 第二次 build_policy 直接 OOM → JobFailed → CloudML retry | **r2 三重修复**：①每个 audit bank 独立 python 进程（进程退出是唯一可靠的显存释放）；②audit/confirm skip gate（同配置产物已存在则跳过——同 config 的 attempt 不重跑已完成 stage，且正式任务 n_tasks=64 不会被烟测 8-task 产物误跳过）；③campaign_id / OUT_ROOT 环境变量参数化，正式任务用 `_formal` 后缀目录，杜绝烟测/正式产物混写（防 provenance 混淆）。attempt 1 起跑时已拷贝旧版 entry（会再死于同点 OOM 后触发 attempt 2 拿修复版），修复已在 attempt 1 存活期推送到 JuiceFS |
| r2（attempt 1-2，whydx） | attempt 1（旧版 entry）完全按预测复现 r1 死点：veto audit 12:05:58 完成 → guid cfg 12:05:59 写出 → build_policy OOM 死亡；confirm 被无谓重跑了一遍（浪费 ~25 分钟，旧版无 skip gate） | attempt 2（修复版）**全部验证通过**：confirm/veto skip 复用生效（省 ~45 分钟）、guid 独立进程零 OOM、conversion verdict 落盘、12:45:11 全链哨兵 + job succeed → **烟测 PASS**。沉淀模板：多 bank audit 必须"每 bank 一进程 + 产物 skip gate + 配置 env 参数化" |
| r3（t3am 训练烟测 5gpao，attempt 0-4，21:17-00:03） | **27B 训练 OOM 四连死**：每次 torchrun 后 ~5-17 分钟死于第一个 backward_token_adv。attempt 0/1/2/3 死因不可查（pod 日志随死丢失）；attempt 4 靠 r3a 修复（entry tee 训练全日志到 JuiceFS）留下完整尸检：`backward_token_adv → log_softmax(out.logits[0].float())` 处 OOM，申请 1.21G 时卡上已占 77.16G——27B bf16 权重 52G + 无 gradient checkpointing 的 ~4k-token 反向激活图 ~25G 贴爆 79.19G 卡。9B（18G 权重）从未触及此墙，代码在 9B 上验证过所以从未暴露 | **r3b 双修复**：①service.py `_apply_lora_if_configured` 加 gradient checkpointing（总参数量 ≥10B 自动启用，use_reentrant=False，env `RSI_TRAIN_GRAD_CKPT=force/off` 可覆盖；no_grad 的 teacher 打分/采样路径不受影响），9B 路径字节级不变；②entry 加 `PYTORCH_ALLOC_CONF=expandable_segments:True`（碎片整理保险带，OOM 信息里的官方建议）。attempt 5（00:03 起）import 晚于补丁推送，吃到修复 |
| r4（5gpao attempt 5 死亡 + r2 重提 legh5，00:03-01:20） | **OOM 墙已过，撞上第二堵墙：fla backward kernel 拒载**。attempt 5 日志（r3a tee 留尸）：`[lora] gradient checkpointing ON (total params 27.0B)` 打印在案（r3b 生效实锤），rollout/loss 前向全部通过，00:28:55 tilelang JIT 编译 gated_delta_rule 的 backward kernel（chunk_bwd_dqkwg，全程唯一一次 TileLang JIT——forward 不走它），00:29:05 编译"完成"，**cuModuleLoadData 即刻 CUDA_ERROR_INVALID_IMAGE，8 rank 全灭**。当时误判根因为"tilelang 0.1.16（11-27 发版）codegen 回归"，据此 pin `tilelang==0.1.15` 并 r2 重提 legh5 | **r2 = t-20261128005348-legh5（00:53 提交）——**attempt 1（01:09 torchrun，slave132 节点）**同款死亡**，但这次尸检拿到决定性反证：legh5 日志的 TileLang 行号 begins@137/completes@145 = **0.1.15 指纹**（pin 确实生效、pip 版赢得 import），而 5gpao 日志 begins@129/completes@137 = **0.1.11 指纹**（镜像预烤版；其未 pin 的 pip 装 0.1.16 静默失败——小米镜像根本没有 0.1.16，rc 被忽略）。**版本漂移理论被证伪**：0.1.11 和 0.1.15 双版本同死 + 跨节点复现（slave112/slave132）→ 真根因 = **形状**：fla tilelang kernel 以 HV（linear_num_value_heads）为编译期常量，9B=32 可用、27B=48 从未编出可加载模块。**教训：pin 解决不了这个问题；且"pip 装上"≠"import 到"——必须用日志行号等指纹验证实际激活的版本** |
| r5（r3 修复 + vn40i 重提，01:20-01:33） | tilelang 后端对 HV=48 的 backward kernel codegen 跨版本坏（0.1.11、0.1.15 双实锤）→ 弃 tilelang 后端 | **r3 修复 = fla gated kernel 改走默认 triton 实现**：①dep chain `pip --target /tmp/rsi_good_triton triton==3.8.0`（SearchAgent r10 已验证的 fla 0.6.0 组合；镜像烤的 triton 3.6.0 在 fla 的 Hopper 拒用区间 [3.4,3.7.1)，普通 pip 装不过（r5 旧 postmortem 实锤），PYTHONPATH 前置 --target 目录必然赢得 import）；②entry 导出 `FLA_TILELANG=0`（fla 后端注册表跳过 tilelang，回落默认 triton 实现——0.6.0 guard 在 3.8.0 下不触发）；③entry 新增 STAGE 3.5 版本探针：fresh subprocess 记录 tilelang/triton/fla 实际激活的版本+路径，写 `runs/<campaign>/train/env_versions_*.json` 到 JuiceFS（pod 日志随死丢失，此文件不丢）+ tripwire（triton<3.7.1 直接 FATAL，不再烧队列）。单逻辑变量 = "后端从 tilelang 换 triton"。**r3 = t-20261128013309-vn40i**（01:33 提交，yaml `scripts/alfworld_27b_t3am_10step_smoke_8gpu_20261128_r3.yaml`，staging 哨兵含新标记校验） |
| r6（vn40i 六灭尸检 + r4 重提 vcqij，01:33-02:12） | **vn40i 六次 attempt 全灭（~19 分钟，每次死于 STAGE 1 dep chain 中段）**：history_logs 尸检 = 我在 dep chain 的 python heredoc 里加了一行 `rm -rf /tmp/rsi_good_triton`（shell 语法）。Python 把 `rm - rf /tmp/...` 解析成合法表达式，所以 bash -n 和 AST 检查双双通过，但运行时 `NameError: name 'rm' is not defined`（heredoc 112 行）杀掉整个链，每次 attempt 白烧 ~2.5 分钟 pip 安装后死在 STAGE 1。**连带伤害：并行会话（e2line，E2 screen 线）的 4ddzx 六次 attempt 死于同一个共享链文件的同款 bug**——对方 02:02:02 修链时在注释里给两个 job 都记了账 | **r4 = t-20261128021228-vcqij（02:12 提交，yaml `scripts/alfworld_27b_t3am_10step_smoke_8gpu_20261128_r4.yaml`）**，四处修复：①**采纳并行会话 e2line 的 shadow-removal 方案**（对方 02:02:02 重写共享链——比我的 --target+PYTHONPATH 方案更对：python heredoc 根本无法向父 shell 导出 PYTHONPATH，我的 --target 安装从头就是死代码）：所有 site 目录的 triton*/tilelang*（含 dist-info）改名 `.rsi_disabled` → 新装 triton==3.8.0 → fresh 子进程探测 tilelang 若仍可 import 即硬 FATAL；tilelang 按设计不可 import，fla dispatcher 回落 triton 后端（这个回落容忍在 E1-r2 pod 上已被 cuda-bindings ABI 事故间接验证过）。②**entry STAGE 3.5 探针对齐**：改为只 import triton+fla；tilelang 用 find_spec 记录（None=预期态），新增 tripwire（tilelang 若可 import 即 FATAL）；删掉悬空的 `PYTHONPATH=/tmp/rsi_good_triton` 前置（目录已无人创建）；FLA_TILELANG=0 保留当保险带。③**webshop 链同款两行坏代码删除**（9B 线 tilelang 0.1.15 路径保持原样不动——9B HV=32 在 tilelang 上是已验证可用的）。④**r4 yaml staging 哨兵更新**（rsi_disabled/shadow-removed/kernel backend provenance 等新标记）且 5 次哨兵失败从"静默放行"改为硬失败退出（r3 yaml 的哨兵 grep 对象已被链重写掏空，却只会重试 15 秒后带病上岗）。验收 5 条预注册项不变 |
| r7（vcqij 一次跑完 + 两个新发现，02:33-03:59） | **vcqij attempt 1 死于预期中的 `triton=3.6.0` assert**（02:12 staging 的旧链）；**并行会话 02:30:52 修复共享链**（真根因：`pip accelerate` 在 shadow-removal 之后执行，其解析器把 torch 拉进解析图，**主动把 triton 降级回 3.6.0、cuda-bindings 降回 12.9.4**——02:25:00 的冲突行是真重装不是警告）；vcqij pod-5（02:33:36 起跑，最后一次重试）staging 拿到 accelerate 修复后**一次跑完 86 分钟，state=succeed**。我在 02:40 叠加了保险层（fla 探针带 triton.__file__ 诊断 + sys.path 全扫兜底重试），本次未触发但常驻链中。**基础设施四堵墙全部实锤过墙**：无 OOM（grad ckpt ON 全程）、无 INVALID_IMAGE（env_versions JSON：triton 3.8.0@dist-packages、tilelang_spec=null、FLA_TILELANG=0）、dep chain 绿、watchdog/导出/产物管线全部工作。**但训练本身两个新发现（signal 家族首现）**：①**teacher gap 通道结构性死掉**——d_bank 在全部 4168 个决策行上严格为 0（teacher_status 全 ok、aux_weight=0），且 **9B formal 的 9278 行同样全零**：champion veto bank（单组件 CompletionGate）只拦截不改 pre-decision 视图，guided 与 plain 视图逐字节相同 → d_bank≡0。这是教训 #7（veto-only bank 的 teacher gap 是死信号）的实锤复现，**也推翻了 11-27 给用户的"champion veto bank 当 teacher"推荐**——审计口径（决策级 veto 率 0.273）与训练口径（token 级 logprob gap）不是同一个信号；9B 消融"T3 53.49 < Only-RL 66.67"现在也可疑（两臂实际都是 outcome-only，差异可能是运行方差）。②**27B outcome-only 塌零**——steps 0-3 的 64 episodes 31 胜（奖励 0.625/0.4375×3，grad_norm 1.58/6.32/1.37/0.82），**steps 4-6 的 48 episodes 精确全零**（std=0，action tokens 7917→28100 = episode 跑满不 finish），三连零触发 watchdog 止损于 step 6/10，train_result.json ok=True 干净退出+adapter 导出。9B 同配方 42 步从未塌零（最低 0.188） | **停在这里等用户决策**（bank 来源）+ 工程默认 lr 5e-6→2e-6 修塌零后重跑烟测。**候选修复 A（推荐）**：ADV_BANK 换 §5.4-1 转换 guidance bank `banks/alfworld_bank_adv_v1_27b`（formal audit 实证活信号：changed_view_rate=1.0、gap 正 40.3%/负 27.6%/零 32.0%、empty-bank 对照 0.0033、零 fork 失败——L_H 项真正有东西可学）；**候选修复 B**：保持 veto bank、臂改名 Only-RL（承认 gap 通道结构性死，与 9B 最优臂一致） |

## 跨实验教训

1. **信号通道先于超参**：塌缩先查"信号有没有真正进梯度"，再调 lr/权重。
2. **依赖验证一律全新子进程**：进程内二次 import 会被缓存骗（numpy 不允许二次加载、torch 模块缓存、tvm 注册表都是实证）。
3. **拷贝校验要内容哨兵**：字节相等挡不住"源和副本在相同位置截断"。
4. **看门狗是最后防线**：连续全零奖励/全零信号自动止损（12 分钟 vs 白烧 3 小时），"每局步数爬向上限"是塌缩前兆指标。
5. **lr 要和任务难度匹配**：alfworld 局长、单向负更新强，lr 减半档才稳。
6. **训练期奖励 ≠ eval 表现**：内化假设必须靠独立多 seed 评测验证（消融还证明训练期均值排序与 eval 排序同向，但幅度会骗人）。
7. **veto-only bank 的 teacher gap 是死信号**：只拦截、不改"说动作之前"next-token 分布的 harness，直接蒸馏什么都学不到——必须转成 pre-decision 文本引导（9B audit r6 实锤，27B 线因此先审计后转换）。
8. **双信号未必优于单信号**：两通道单独增益之和可以远大于混合后的实际增益（本线交互项 −21.32pp），混合前先做消融定位。
9. **小烟测的采样偏差会骗人**：27B 转换 bank 的 8-task 烟测 audit 读出活信号（0.2467），64-task formal 塌到 0.0228（弱）——小样本恰好采到规则刚注入的极端决策（clip_fraction 虚高是证据）。teacher 信号的验收必须以 formal 规模审计为准，小烟测只验证链路健康度（coverage/changed_view/fork_failures）。
10. **换模型规模 = 换显存配方**：9B 时代验证过的训练配方在 27B 上，权重 18G→52G 直接吃掉 34G 余量，无 checkpointing 的反向激活成为第一杀手（27B 训练烟测四连死）。上 27B 前必须按"权重 + LoRA 态 + 反向激活 + logits float 副本"重算显存账，并训练日志 tee 到持久盘（/tmp 日志随 pod 死亡，尸检都做不了——r3a 修复后才拿到死因）。
11. **长寿命 dep chain 里"未 pin"= 每次重装都在漂移，但 pin 之前先搞清真正起作用的变量**：tilelang 未 pin 一路带病运行（torch 拖拽、cuda-bindings ABI 都是它的前身事故）。本次更大的教训是**"pip 装上"≠"import 到"**：pin 了 0.1.15、pip 也确实装上并赢得了 import（日志行号指纹 137/145 实锤），问题依旧——因为真正的变量不是版本而是**形状**（HV=48 的 backward kernel codegen 在 0.1.11/0.1.15 双版本上都坏）。判定"实际激活版本"要用 pod 日志里库自身的行号指纹（tilelang jit/kernel.py 的 log 行号各版本不同），entry 现已内置版本探针把激活版本落盘 JuiceFS（env_versions JSON）。依赖 pin 要 pin 全链（fla pin 连带固定了 fla-core，唯独 tilelang 本体漏了）；而换成有先例的后端（triton 3.8.0，SearchAgent r10）比在坏后端上换版本更可靠。
12. **JuiceFS 上 tee 出的训练全日志是尸检生命线**（r3a 教训的强化）：5gpao attempt 1-4 的死因永远不可查（/tmp 日志随 pod 死亡），而 attempt 5、legh5 attempt 1 的两次关键尸检（OOM 墙、版本指纹）全靠 tee 到 JuiceFS 的日志完成。凡是可能失败的训练 job，第一条日志管线就是 tee 持久盘。
13. **静态检查全过 ≠ 运行时能跑，新代码必须最小真跑验证**（vn40i 六灭教训）：往 python heredoc 里塞一行 shell 命令（`rm -rf ...`），Python 把它解析成合法表达式（`rm - rf /tmp/...`），bash -n 和 AST 检查双双放行，运行时才 NameError。这次修复里同类的"一行式 python -c 探针代码串"也不再只靠 AST——直接在开发机上原样执行一遍验证输出结构（find_spec None 路径、tripwire 三分支比较都实测）。另外：staging 哨兵校验失败必须硬失败退出，"重试几次后静默放行"等于哨兵白设（r3 yaml 的哨兵对象被链重写掏空后，pod 只会多等 15 秒然后带着过期脚本继续跑）。
14. **审计口径 ≠ 训练口径，同一 bank 在两个口径下是不同的信号**（r7 教训，教训 #7 的实锤强化）：champion veto bank 在审计里 veto 0.273"强而稠密"，在训练管线里 d_bank 13,446 行（27B 4168 + 9B 9278）严格为零——因为审计测的是"决策级拦截翻转率"，训练 L_H 项要的是"同 token 下 guided/plain 的 logprob 差"，纯拦截组件不修改 pre-decision 上下文，后者恒为零。给用户做技术推荐时必须先确认信号在消费端口径下非零（一行 d_bank 抽查就能避免这次错误推荐）；且 `require_same_sampled_tokens` 过滤会进一步放大"视图相同→gap 为零"的效应。另外：**训练后必须立刻查 d_bank 是否非零**——如果 vcqij 之前有正式训练跑起来，它会烧完 42 步却在训一个不存在的信号。

## 主要产物索引

- 9B 训练（formal，42 步）：`runs/harnessopd_adv_alfworld_v1_s17_t3am_50step_r2/`
- 9B 消融训练：`runs/harnessopd_adv_alfworld_v1_s17_t3am_1ep_onlyrl/` 与 `..._onlyopd/`
- 9B 评测：`runs/eval_baseline_alfworld_9b_20261126/`、`runs/eval_trained_alfworld_9b_20261126/`、`runs/eval_trained_alfworld_9b_20261127_onlyrl/`、`runs/eval_trained_alfworld_9b_20261127_onlyopd/`
- 27B 线 bank：`banks/alfworld_bank_adv_v1_27b/`（confirm/audit 产物待阶段 C）
