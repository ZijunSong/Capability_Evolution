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
| 27B 自进化 Harness 线 | 11-27 启动 | 进行中（烟测 running），见下方专门章节 |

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

| 训练信号组合 | eval 得分（3-seed 均值±波动） | 相对 baseline |
|---|---|---|
| （训练前 ZERO，无 adapter） | 20.71 ± 2.23 | — |
| Only-OPD（只用打分） | 28.85 ± 3.11 | +8.14pp |
| T3 双信号（主实验） | 53.49 ± 0.86 | +32.78pp |
| Only-RL（只用成败） | **66.67 ± 1.14** | **+45.96pp** |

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

**阶段 B：烟测（队列小任务，2×gpu）**——已提交 `t-20261127101906-whydx`（rsi-selfevolve-alf-27b-harness-smoke-2gpu-20261127-r1，2×M402，queue 2334，priority 5，yaml `scripts/selfevolve_alf_27b_harness_smoke_2gpu_20261127_r1.yaml`，镜像 vllm:0.29.0 同 T3am 系列，JuiceFS 薄壳 + 哨兵 staging）。本地已验证：bank loader 加载（digest 4e0ebdf9）、hook 行为 5 用例、toy episode 100 decisions 无崩、entry bash -n + 4 个 heredoc AST 全过、yaml 一致性断言（描述 347 字符 < 500 限）。烟测内容：27B 模型加载 + dep chain + confirm 4 groups + 双 audit 各 8 tasks；验收：0 episode error、changed_view_rate>0、coverage=1.0、链路 rc=0。**当前状态：running（11-27 上午提交）**。

**阶段 C：正式（训练队列 pri 5，8×gpu）**——待烟测通过后提交：confirm 24 groups（workers=8 并行 panel，E1 evolve 27B 8-worker panel 有生产前科）+ audit veto bank 64 tasks + audit converted bank 64 tasks；兜底 CloudML JobFailed retry 5，dep chain 为生产验证版字节级复用；预算 ≤80 卡时（confirm 并行预计 2-4h，双 audit 各 ~1-2h）。

**验收标准（formal 口径，全部预注册）**：①confirm 24/24 groups 完成无 error，报告 delta_h_macro 及 CI，gate 语义沿用 9B（delta>0 = GAIN_CONFIRMED_ALIGNMENT_PENDING；CI 过零 = UNRESOLVED_INTERVAL 诚实上报，不得重采样凑通过）；②audit veto bank（预期死信号）：与 9B r6 同签名可复现（delta_abs_mean ≈ 空 bank 对照量级）——这是转换必要性的 27B 实证；③audit converted bank（预期活信号）：delta_abs_mean 显著高于空 bank 对照（9B 标准：0.151 vs 0.0017）、coverage≈1.0、正负 gap 两侧并存、fork_failures=0；④三份产物 JSON + manifest/provenance 落盘 `runs/`，全部同步本文档。

### 27B 线产物路径（预期）

转换 bank：`banks/alfworld_bank_adv_v1_27b/`；confirm 报告：`runs/alfworld_confirm_27b_r1/confirm_h/`；双 audit：`runs/teacher_audit_27b_20261127/teacher_signal_audit_alfworld{_veto,_guid}.json` + `audit_summary.json`；启动日志：容器内 `alfworld_27b_selfevolve_harness.log`。

## 跨实验教训

1. **信号通道先于超参**：塌缩先查"信号有没有真正进梯度"，再调 lr/权重。
2. **依赖验证一律全新子进程**：进程内二次 import 会被缓存骗（numpy 不允许二次加载、torch 模块缓存、tvm 注册表都是实证）。
3. **拷贝校验要内容哨兵**：字节相等挡不住"源和副本在相同位置截断"。
4. **看门狗是最后防线**：连续全零奖励/全零信号自动止损（12 分钟 vs 白烧 3 小时），"每局步数爬向上限"是塌缩前兆指标。
5. **lr 要和任务难度匹配**：alfworld 局长、单向负更新强，lr 减半档才稳。
6. **训练期奖励 ≠ eval 表现**：内化假设必须靠独立多 seed 评测验证（消融还证明训练期均值排序与 eval 排序同向，但幅度会骗人）。
7. **veto-only bank 的 teacher gap 是死信号**：只拦截、不改"说动作之前"next-token 分布的 harness，直接蒸馏什么都学不到——必须转成 pre-decision 文本引导（9B audit r6 实锤，27B 线因此先审计后转换）。
8. **双信号未必优于单信号**：两通道单独增益之和可以远大于混合后的实际增益（本线交互项 −21.32pp），混合前先做消融定位。

## 主要产物索引

- 9B 训练（formal，42 步）：`runs/harnessopd_adv_alfworld_v1_s17_t3am_50step_r2/`
- 9B 消融训练：`runs/harnessopd_adv_alfworld_v1_s17_t3am_1ep_onlyrl/` 与 `..._onlyopd/`
- 9B 评测：`runs/eval_baseline_alfworld_9b_20261126/`、`runs/eval_trained_alfworld_9b_20261126/`、`runs/eval_trained_alfworld_9b_20261127_onlyrl/`、`runs/eval_trained_alfworld_9b_20261127_onlyopd/`
- 27B 线 bank：`banks/alfworld_bank_adv_v1_27b/`（confirm/audit 产物待阶段 C）
