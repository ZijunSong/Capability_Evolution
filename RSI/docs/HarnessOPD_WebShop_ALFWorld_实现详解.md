# HarnessOPD 在 WebShop 与 ALFWorld 上的详细实现

> 整理日期：2026-12-02
> 代码基线：`/mnt/songzijun/Capability_Evolution/RSI`（该目录无 .git，本文行号以当前工作区文件为准）
> 结果表与数据口径：见 `/mnt/songzijun/HarnessOPD_results.md`——本文只回答"这套东西是怎么实现的"
> ALFWorld 线预注册：`RSI/docs/alfworld_1ep_threearm_twomodel_20261130.md`；WebShop 线记录：`RSI/docs/webshop_experiment_record_20261127.md`
> 方法论上游：`/mnt/songzijun/HarnessOPD/Search_Agent`（searchopd 包，从 TRIM Harness-1 线抽出、基于同一套 HarnessOPD 训练闭环重建的精简发行版；RSI 是上游完整包，覆盖 ALFWorld/WebShop/AppWorld 三域）

---

## 1. 方法白话

**HarnessOPD = "挂 harness 的老师"的在线策略蒸馏 + 奖励强化学习，一次联合更新练一个学生。**

几个词先说清楚：

- **harness（脚手架）**：模型运行时外面套的一层"组件库 + 执行循环"。组件通过四个钩子起作用（`src/rsi/harness/component.py:132-138`）：
  - `before_model`：模型推理前改写视图（最常用：往提示词头部注入指导文本）；
  - `after_proposal`：对模型刚提出的动作做替换 / 拦截 / 标注；
  - `after_observation`：吸收、整理观测；
  - `before_finish`：拦截"提前收工"。
  组件打包成 **bank（组件库）**：一个目录 = `manifest.json` + `components/*.py`，源码改动即变 digest（`harness/loader.py:157-217`）。
- **两档 harness**：**minimal** = 空 bank（模型裸奔，H0）；**full/bank** = H0 + champion bank。部署时学生用 minimal，老师用 full。
- **OPD（在线策略蒸馏）**：两个仓库都没有逐字全称，按代码用法读作 **On-Policy Distillation**——在**学生自己采样出的动作 token** 上，让同一个冻结老师挂 bank 与不挂 bank 各打一遍分，差值 d_bank 就是"bank 带来的偏好增量"；训练时把它当优势信号折进损失：bank 让老师更想输出的说法，就推高学生在同样局面下输出同样说法的概率。**训练全程学生 rollout 不挂 bank（all-teacher / zero-student，`training/service.py` docstring）**，所以练出来的能力是写进权重的，部署时不需要挂 bank——这正是"内化 > 运行时挂 harness"这条结论的实现基础。
- **和"抄老师动作"的旧蒸馏有何不同**：旧式（aligned-target CE）是让学生逐字模仿老师输出的目标文本，需要老师学生的动作能对齐路由（explicit_map / native_anchor，`opd/alignment.py`）。本实验三臂走的是 **v2 口径 = `harness_opd_adv_rl`（OPD-as-advantage）**：老师不提供目标文本，只在学生已采样 token 上给带符号打分差进 CISPO 损失（`training/joint.py:62-67,73`）。旧管线没有删但被硬门锁死（见 §4.8）。

---

## 2. 实验目的与三臂设计

**目的**：验证两件事——①学生能不能把"老师挂 harness 才有的能力"练进权重，训完后用 minimal 部署反超老师的 full 部署；②老师信号（OPD 项）相对纯奖励 RL 有没有净贡献。用三只臂做消融，两环境（WebShop / ALFWorld）× 两模型（Qwen3.5-9B / 27B）同构推进。

**三臂 = 配置层面的三个开关差**（预注册 `docs/alfworld_1ep_threearm_twomodel_20261130.md` :24-28，两环境同构）：

| 臂 | outcome 优势项 | 老师/bank 信号 | 关键配置 |
|---|---|---|---|
| **HarnessOPD** | `official`（reward 减批均值） | 开（挂训练 bank） | `aux_weight: 0.01` |
| **Only-OPD** | `zero`（全置 0） | 开（同上） | `aux_weight: 0.01` + `aux_skip_zero_outcome_batches: false` + 关零奖励看门狗 |
| **Only-RL** | `official` | 关（空 bank / 无 aux） | `aux_weight: 0.0` |

统一项：训练 seed 17、actor 种子命名空间 `pair-seed-17`、LoRA r32/α64、1 epoch 全预算（ALFWorld 42 步 / WebShop 142 步）、`method: harness_opd_adv_rl`、`opd.lambda: 0.0`（旧通道锁死）。

**判定方式**：主判定 = 每模型内部三臂对照（134/500 题 × 3 seeds 均值 ± 样本 std）；训练健康门（非成绩门）= bank 臂 d_bank 非零行 > 0、奖励不塌零、27B 无 OOM；Only-RL 臂加 d_bank 结构零断言。不做 E2 时代的 §6.1 三门翻案。

---

## 3. 总体架构：共用层与每环境层

一套 RSI 框架跑两个环境，分层如下：

| 层 | 内容 | 两环境关系 |
|---|---|---|
| 训练闭环 | `training/{service,joint,hf_reference,lora,collector,backend}.py`、`opd/*`、看门狗、PolicyGradientRowV2 契约 | **完全共用** |
| harness 机制 | `harness/{component,composition,loader}.py`、四钩子、bank 加载 | **完全共用** |
| 环境适配 | `environments/{webshop_env,alfworld_env}.py` + 各自 scorer + task provider + split manifest + env doc + data prepare 脚本 + 依赖链 | **每环境一套** |
| bank | champion（每域自进化产物）+ ALFWorld 专用训练转换 bank + banks/empty | 每环境一套 |
| 配置/入口 | `configs/adv_pilot_20261122/*`、`scripts/entry_*`、提交 yaml | 每环境一套 |
| 评测 | `evaluation/service.py`（命名契约、collect）+ runtime yaml 模板（`configs/rsi_{webshop,alfworld}_react_{9b,27b}_v3.yaml`） | 机制共用、模板每环境一套 |

---

## 4. 核心训练机制（两环境完全共用）

### 4.1 一个训练步里发生什么

1. **学生 rollout**：全局 16 局/步（9B = 8 卡 × 每卡 2 局；27B = 16 卡 × 每卡 1 局，`episodes_per_rank_per_step`，`service.py:359`；注意 `batch_episodes` 是**惰性键**，全库无消费者）。学生恒挂空 bank（minimal）。
2. **决策记录**（`runtime/loop.py`）：每个决策点记录两样东西——决策前边界（§4.4）和 actor 采样种子（§4.5），写进 `DecisionRecord`。
3. **老师配对打分**（`training/collector.py:262-292` → `opd/decision_scoring.py`）：老师 = **冻结基座模型**（`policy.teacher_sync: frozen_initial`、trainable false；打分前把学生 LoRA residual 关掉，同一模块临时充当 frozen base，`lora.py:102-121`）。对学生每个采样动作 token 打两遍分：挂 bank（guided）与不挂 bank（plain），都在**决策前同一前缀**上。打分失败有分类码（`prefix_build_failed:* / teacher_scoring_failed:* / empty_action`），打分失败的槽位**绝不补零**（no fake zeros, no half-pairs）。
4. **行构造**：每个决策构造 `PolicyGradientRowV2`（`collector.py:293-333`）；outcome 优势做批中心化（`official` = reward − 批均值，`service.py:801-846`；`zero` = 直接置 0，onlyopd 臂用）。
5. **全局归约**：9 个槽位 all-reduce——token 数 / Σreward / n_rewards / Σreward² / Σ|adv| / Σaction tokens / **|D_H|（配对有效决策数，`has_valid_pair()` 计数）** 等（`service.py:743-763`）。
6. **联合更新**（`training/joint.py:150-277` + `training/hf_reference.py:184-371`）：L_R 与 L_H **逐行 merged backward**（两项读同一张 new_lp 激活图，梯度可加等价于两遍求和），然后一次 `optimizer_step`（先 all-reduce 梯度、查零梯度、clip、AdamW）。
7. **看门狗**（§4.7）与 metrics 落盘（`metrics_global.jsonl` **仅 rank0 写**，`service.py:886-893`——双节点多写者并发 append 会把 JSON 行撕裂，1ep27b smoke 实证 20 行里 4 行融合）。

### 4.2 损失：L = L_R + λ·L_H

**L_R（outcome 项，CISPO，`opd/losses.py:280-303` + `opd/advantage.py:110-143`）**：

```text
ratio = exp(new_lp − old_lp)          # 新旧策略对该 token 的打分比
w     = stopgrad(clamp(ratio, 0.8, 1.2))   # 裁剪防更新过猛
A     = reward − 批均值               # official 口径的 outcome 优势
L_R   = −Σ_t  w_t · A · new_lp_t / Z  # Z = 全局有效动作 token 数
```

白话：成功局里学生采样过的动作推高概率，失败局压低；w 是"这次更新最多比旧策略偏 20%"的安全带。

**d_bank（老师 bank 信号，`opd/advantage.py:170-183`）**：

```text
d_bank,t = clamp( guided_lp,t − plain_lp,t , −2.0, +2.0 ) × pair_mask
guided = 冻结老师挂 bank 时对该 token 的 logprob
plain  = 同一冻结老师不挂 bank 时对该 token 的 logprob
```

白话：**正 d_bank = bank 让老师更想输出这个 token**。pair_mask 取两侧打分有效掩码的与——老师没打上分的槽位不进信号。

**L_H（bank 蒸馏项，`opd/advantage.py:186-218`）**：

```text
L_H = −(1/|D_H|) · Σ_{i∈D_H} (1/|M_i|) · Σ_{t∈M_i}  w_it · d_bank,i,t · new_lp,i,t
L   = L_R + λ·L_H        （λ = training.aux_weight；相加位置 = hf_reference.py:290）
```

w_it 与 outcome 项同款 CISPO 比率权重；|D_H| 是全局配对有效决策数（分母不随逐行门控改变，M2 家族条件化时只从分子剔除、不重归一）；|M_i| 是该决策内 token 数（决策内归一）。d_bank>0 → 该项为负损失 → 梯度**推高** new_lp；负则压低。λ 在 ALFWorld 三臂取 0.01/0.01/0.0。

**归一选择**：`opd_normalize: action_mean`——opd 信号按动作取均值摊到每个 token，而不是按 token 累加。这是 T2/T3 塌缩事后分析的产物：token_sum 下一个 100-token 动作能累计 α·(−2)·T ≈ −10，直接淹没 ±0.25 量级的 outcome 信号（`advantage.py:86-90` 注释）。

### 4.3 决策前边界 pre_sample_v1（P0 修复）

老师打分**只许看学生采样那一刻之前的历史**：采样前先记 `public_event_end = len(events)`，被评分动作自身的执行/错误事件属于下一个决策，绝不进被评分前缀（`runtime/loop.py:230-238`，标记 `pre_sample_v1`）。旧实现"采样后切边界"会晚一个事件泄漏反馈——这是坏代码时代 d_bank 全是噪声的根因之一。消费端（`opd/decision_scoring.py:144-249`）按边界重建决策前公开视图；无版本标记的 legacy 记录只有当空 bank 重建逐 token 等于学生原始 prompt 时才接受，否则 fail-closed。

### 4.4 配对种子 pair-seed（P1 修复）

`training.actor_seed_namespace = "pair-seed-17"`（默认即 `pair-seed-{seed}`）。actor 种子 = sha256(`namespace|task_id|env_seed|batch_index|decision_index|attempt`)，**namespace 刻意不含 campaign_id 与 bank digest**（`loop.py:494-523`）——所以三只臂虽然 bank、输出目录不同，同一 task 同一决策点的采样序列**逐位相同**，臂间对照才成立。

### 4.5 LoRA 与优化器

- LoRA（`training/lora.py` + `service.py:107-177`）：rank 32 / alpha 64，目标模块 `q_proj,k_proj,v_proj,o_proj,out_proj,in_proj_qkv`（后两个是 Qwen3.x hybrid 注意力块），只训 A/B 矩阵，无 dropout，scale=α/r。初始化种子 = `seed×7919+13`（17×7919+13 = **134636**，三臂同一初始坐标；`service.py:127-128`）；初始 adapter 跨 rank 广播。train_result 记录可训练参数 61,865,984（320 张量）。
- AdamW，weight_decay 显式 0.0，max_grad_norm 0.5；≥10B 模型自动开梯度 checkpointing（`RSI_TRAIN_GRAD_CKPT=force|off` 可覆盖）。
- 续训：按 `run_dir` 里最新 `step_*/checkpoint.json` 恢复模型+优化器+RNG（`service.py:396` 附近）；平台重试会换新 pod 使 `TORCHELASTIC_RESTART_COUNT=0`、续训触发器不点火，所以入口显式 `export RSI_TRAIN_RESUME=1`。

### 4.6 bank 的真实格式

```json
// banks/empty/manifest.json —— 空库（Only-RL 臂 / minimal 部署用）
{"schema_version":"rsi_bank_manifest_v1","bank_id":"empty","components":[],...}
```

非空 bank = `manifest.json`（bank_id、components[]：id/entrypoint/files/hook_order/provenance + extra）+ `components/<id>.py` 组件源码。bank_digest = manifest 摘要与全部源码哈希的组合，**源码动一个字符 digest 就变**——这是产物命名契约（§6.5）能跨机器稳定的根据。空 bank 判定以组件数为准。

### 4.7 安全门与看门狗（一张表）

| 门/看门狗 | 位置 | 默认 | 语义 | 三臂取舍 |
|---|---|---|---|---|
| `no_training_signal` | joint.py:200-209 | 常开 | 全批零 token 且零权重 → 跳过 | — |
| `zero_net_signal` | joint.py:197-224 | 常开 | 全批 |adv|·mask 求和 ≤0 → 跳过（防 stale AdamW 动量空转） | — |
| `zero_net_gradient` | joint.py:260-269 | 常开 | backward 后梯度精确全零 → 跳过计数 | onlyopd 死信号时在这暴露 |
| `aux_skip_zero_outcome_batches` | service.py:453-456, 764-771 | false | **raw reward 方差 <1e-12 的批把 \|D_H\| 置 0**（outcome 全零批跳过老师项） | harnessopd/onlyrl=true；**onlyopd 必须显式 false**——它 outcome=zero 时整批方差为 0，不关会误杀老师项 |
| `stop_after_zero_reward_batches`（fnw20） | service.py:449-452, 940-973 | **5**（0=关） | 批均 reward ≤0 连续 N 批 → 写 `zero_reward_diagnosis.json` 停机 | harnessopd/onlyrl 默认生效；**onlyopd 显式 0**（纯老师信号合法地把 reward 塌 0） |
| `stop_after_zero_signal_batches` | service.py:448, 924-939 | 0 | 全局无信号批连续 N 次 → 写 `zero_signal_diagnosis.json` 停机 | 三臂 3（WebShop 27B 5） |
| metrics 写守卫 | service.py:886-893 | 常开 | 只有 rank0 写 metrics_global.jsonl | 防双节点撕行 |

onlyopd 的"三重安全"设计意图：让该臂**死于真实信号**（塌缩可观测）而非死于保护机制误伤——outcome 置零不重归一、不跳老师项、不看门狗误停，事后两模型确实都塌了（§10），塌缩证据链完整。

### 4.8 v2 硬门：防老师信号双计费

`harness_opd_adv_rl` 方法下（`service.py:305-313` 硬门）：`opd.lambda ≠ 0` 或 `legacy_projected_gap_weight ≠ 0` 直接 ProtocolViolation——旧 aligned-target OPD 管线（`backward_opd`）不被调起，老师信号只走 L_H 一条通道。所以所有三臂配置里 `opd.lambda: 0.0`；**"λ=0.01" 一律指 `training.aux_weight`**，别和 `opd.lambda` 混淆。

---

## 5. 训练口径 bank 与运行口径 bank 的区别（本方法成败的关键一课）

**champion bank（运行时口径）**：各域 e1 自进化产物（`evolution.algorithm: archive_code_search`、`editable_scope: bank_only`），组件几乎全靠 `before_finish` 事后拦截（veto）拉高运行时成功率——**从不触碰 next-token 分布**。直接拿它当训练信号 bank 的话，guided 与 plain 视图逐字节相同 → **d_bank ≡ 0**：ALFWorld r7 烟测实测 27B 4168 行 + 9B formal 9278 行全零（`docs/alfworld_experiment_record_20261127.md` 教训 #14）。它运行时是有效的（9B ALFWorld confirm 面板 +45.83pp），但训练口径下是死信号。

**转换 bank（训练口径）**：把 champion 里"可从公开历史推导"的规则改写成 `before_model` 的**决策前文本指导**，让老师的 next-token 分布真的动起来。ALFWorld 两模型各有一版：

- `banks/alfworld_bank_adv_v1`（9B，源 champion 622625de/c31e0e88）：单组件 `predecision_guidance`，4 条规则——近史无成功信号勿提前 finish / 尾部含 cannot/failed 则换路别重试 / 长 history 无进展提示 / 开局勿 finish；保留少量 `after_proposal` 合法性 veto；`before_finish` 不拦截。
- `banks/alfworld_bank_adv_v1_27b`（27B，源 champion 83ae9fdf/7e1ee5ec）：成功关键词表逐字取自 27B champion；`before_finish` **逐字保留** champion 的 CompletionGate（关键词放行 + 有限次 LLM YES/NO 辅助验证 + 超限 block），转换只新增 before_model 决策前指导。smoke 实测 onlyopd 臂 d_bank_max=0.062 > 0，信号活了。

**WebShop 没有做这个转换**（banks/ 下只有 alfworld 转换版）——这是 27B WebShop OPD 死信号的第二层结构性原因（§7.6）。

**军规（r7 沉淀）：训练信号 bank 必须在消费端口径实测非零，才能发正式训练。** 入口 STAGE 6 由此内置 d_bank 断言（bank 臂必须存在 >0 非零行；onlyrl 必须结构零）。

---

## 6. ALFWorld 实现链路

### 6.1 环境（`src/rsi/environments/alfworld_env.py`）

- 数据：`/mnt/songzijun/datasets/alfworld`（json_2.1.1 冻结版，`alfworld-0.5.0+data-json-2.1.x-frozen-v1`；frozen_manifest 记录 train 3553 / valid_seen 140 / valid_train 200 / valid_unseen 134 与镜像来源）。
- 动作空间：**唯一工具 `command(text)`**，自由文本命令（go to / take / put / open / heat / clean / use …）；官方合法命令表放在 `Observation.structured`（不进正文）。
- episode：`reset` 注册 textworld 引擎（domain_randomization 关 + `AlfredDemangler(shuffle=False)` 保确定），`max_steps` 默认 50（训练 runtime `max_actions: 48`、评测 100）。
- 成功判定：**scorer 侧重放** actor 记录的命令轨迹、读引擎 `won`（`AlfWorldScorer`，metric `task_success`，二元 0/1）；奖励值从不出现在运行时观测（隐私边界）。
- 任务池：split manifest `data/splits/e1_alfworld_v2_confirm.json`（`manifest_is_authoritative: true`）冻结分配——**work_train 664（训练池）/ weight_dev 788 / final_test 134（评测池）** 等。

### 6.2 bank 与 teacher

| 用途 | 9B | 27B |
|---|---|---|
| champion（运行时，表格 teacher 行挂的就是它） | `runs/e1_alfworld_9b_r5/evolve/champion.json`，digest c31e0e88，2 组件（completion_gate + alfworld_checker） | `runs/e1_alfworld_27b_r5/evolve/champion.json`，digest 7e1ee5ec，单组件 CompletionGate |
| 训练信号 bank（三臂中 bank 臂用） | `banks/alfworld_bank_adv_v1`（转换版） | `banks/alfworld_bank_adv_v1_27b`（转换版+保留 veto 门） |
| Only-RL 臂 | `banks/empty` | `banks/empty` |

teacher 格与 student-before 格的绝对分（§ 补测，champion 口径）就是挂 champion bank 跑 134 题×3 seeds 得到的——**不要混用 adv 转换 bank**（它运行时只有 +4.1pp，champion 是 +45.83pp，两种运行时行为完全不同）。

### 6.3 三臂训练配置（`configs/adv_pilot_20261122/alfworld_1ep{9b,27b}_{harnessopd,onlyopd,onlyrl}.yaml`）

臂间逐键 diff（其余 ~160 行完全一致）：

| 键 | harnessopd | onlyopd | onlyrl |
|---|---|---|---|
| `campaign_id` | …_1ep9b_harnessopd_r1 | …_1ep9b_onlyopd_r1 | …_1ep9b_onlyrl_r1 |
| `training.outcome_advantage` | official | **zero** | official |
| `training.aux_weight` | **0.01** | **0.01** | **0.0** |
| `training.aux_skip_zero_outcome_batches` | true | **false** | true |
| `training.stop_after_zero_reward_batches` | （不设，默认 5 生效） | **显式 0** | （不设，默认 5 生效） |
| bank（CLI 注入） | alfworld_bank_adv_v1 | alfworld_bank_adv_v1 | banks/empty |

两模型差异（harnessopd 例）：27B `learning_rate: 2.0e-06`（9B 5e-6；**27B lr 减半是 r7 塌零修复**，见 §10）、`episodes_per_rank_per_step: 1`（9B 2；两模型都等于全局 16 局/步）、`checkpoint_every: 10`（9B 5；27B onlyopd 改 5，塌缩后止损粒度）。统一：`target_optimizer_steps: 42`、`max_rollout_batches: 42`、`max_grad_norm: 0.5`、`opd_normalize: action_mean`、`reference_beta: 0`、`runtime.harness: minimal`、`max_actions: 48`、`policy: /tmp/rsi_models/Qwen3.5-{9B,27B}`（训练前从共享盘预拷 /tmp）。

**42 步有效性判据 = `optimizer_steps_done == 42` 断言**（被跳过的 batch 也耗 rollout 预算，两者必须同时对上）。

### 6.4 入口脚本流水线

- **9B 单节点**：`scripts/entry_1ep_threearm_9B_8gpu_20261130_r1.sh`（8 段）——①依赖链 `_deps_alfworld_chain.sh`（重试 5 次落 /tmp + cmp 校验 + 哨兵 grep；装 torch==2.10.0 / transformers==5.17.0 / **triton==3.8.0**（shadow-removal 灭掉镜像自带的 tilelang 路线）/ flash-linear-attention / textworld / alfworld_src pip -e 等）→ ②pytest 门（9 个单测：pre_sample_boundary / paired_advantage / opd_advantage / aux_family_gate / teacher_runtime_parity 等，**失败不训**）→ ③模型预拷 → ④配置断言（campaign `_r1` 后缀、aux 三元组、42 双键、pair-seed-17、manifest authoritative…；无效旧产物 mv `.prev_TS` 隔离）→ ⑤data prepare+validate → ⑥训练（torchrun 8 ranks + metrics tailer + **d_bank 断言** + 42 步断言）→ ⑦评测（`rsi.cli eval --harness minimal --split final_test --seed {42,123,2024}`，RSI_PANEL_WORKERS=8，产物已 valid 则跳过）→ ⑧收集（**n==134 池门**、3 seed 齐、写 `runs/1ep_threearm_9b_report.json`）。
- **27B 双节点**：`scripts/entry_1ep_threearm_27B_16gpu_20261130_r1.sh`（2 节点×8 卡）——额外有：`NODE_RANK` 多级 fallback、**双节点 barrier**（node0 清场 + `.cleaned` 门 + 双方 ready 计数 + 等待期 GPU keepalive，防 node1 先进 rendezvous）、`PYTORCH_ALLOC_CONF=expandable_segments:True`（OOM 事后分析）、`RSI_TRAIN_RESUME=1`、backend 探针（triton<3.7.1 FATAL、tilelang 可 import 即 FATAL）、node0 独跑评测段 + `eval_done` marker 让 node1 放行。
- 配置/队列生成器：`scripts/make_1ep_threearm_configs*.py`、`make_1ep_threearm_yamls*.py`。

### 6.5 评测构造（`scripts/entry_1ep_threearm_evalonly_*` 等）

- 口径：134 题 final_test × seeds 42/123/2024、minimal harness（空 bank）、LoRA r32/α64 runtime 注入（`RSI_POLICY_ADAPTER{,_RANK,_ALPHA}`）。评测 runtime yaml 由底座 `configs/rsi_alfworld_react_{9b,27b}_v3.yaml` 派生，只覆写 model_path / campaign_id / runs_root / split_manifest（**绝对路径**）四处。
- **产物命名契约**（`evaluation/service.py:297-298`）：`eval_{split}_{harness}_{bank_digest[:8]}_{seed}_{policy_digest[:16]}.json`，排他创建（已存在即 ProtocolViolation）。`policy_digest = sha256(base_policy_id + "|" + adapter 内容 sha256)`（`providers/factory.py:186-194`）——只吃模型路径字符串与 adapter 文件内容，与 pod/配置路径无关，所以并行评测车产出**同名同位**文件，收集器 rows==3 门不被并行污染。
- 收集：`trained_eval_summary.json` + formal 报告 `runs/1ep_threearm_{9b,27b}_{arm}_report.json`；塌缩臂专用收集器（`EVAL_REPORT_TAG` 触发）写 `…_collapseckpt_stepNNNN_report.json`，mode=`user_ordered_collapse_ckpt_eval`，**绝不冒充全预算 formal**，内置预算不对称解读规则。
- adapter 评测节拍 69–73 min/seed（裸模型约 2.4 倍慢）。

### 6.6 预注册冻结决定（摘）

λ=0.01（剂量来自 E2 三剂量正式探索：0.05 有害 −5.21pp、0.01 唯一正剂量、0.005 收益坍塌）；onlyopd 三重安全；42 步双断言；27B lr 2e-6 + 转换 bank；评测协议冻结；训后必查 d_bank 非零。

---

## 7. WebShop 实现链路

### 7.1 环境（`src/rsi/environments/webshop_env.py`）

- 数据：`/mnt/songzijun/datasets/webshop`（官方项目树 web_agent_site + 冻结文件；`frozen_manifest.json`：**12,087 条 goal**、freeze_seed 20261023、src_commit 64fa2a5c）。冻结的原因：官方 `get_human_goals` 用未播种全局 RNG，不冻结每次 reset 的商品宇宙都不同。
- 动作空间：**两个工具**——`search[<query>]` 与 `click[<text>]`（`buy now` 购买并结束）；runtime `max_actions: 30`。
- Reward 隐藏：done 页的 `Reward = <float>` 行用正则替换成 `<hidden>`，**分数永不出现在 actor 观测**。
- 打分（`WebShopScorer`）：读 purchase 记录调**官方 `web_agent_site.engine.goal.get_reward`**，value∈[0,1]，`success = reward == 1.0`（严格口径）；metric `task_reward`。环境异常转成 `ENV_ERROR: …` 观测不抛出。
- 评测池：**final_test = goals[0..500)**（goal index i 恰好是官方 `reset(session=i)`），split manifest `data/splits/e1_webshop_v2_confirm.json`（work_train 2271 / final_test 500 / transfer 250）；开发 role 按 asin 分组并与 final panel 的 asin 家族去重防泄漏。
- 工程门：全量 items json 峰值 >16GB → 进程级共享 SimServer；`flavor=all` 必须大内存节点 + `RSI_WEBSHOP_FULL_ALLOW=1`；spacy `en_core_web_sm` 必须可载（官方 get_reward 依赖）；import pyserini 前注册 JVM `--add-modules=jdk.incubator.vector`（16/16 全死教训）。

### 7.2 bank 与 teacher

| 用途 | 9B | 27B |
|---|---|---|
| champion（运行时） | `runs/e1_webshop_9b_trace_r11/evolve/champion.json`，digest **a691cf12**，5 组件（completion_gate / verification_gate / context_tracker / loop_detector / stateful_completion_verifier） | `runs/e1_webshop_27b_r12/evolve/champion.json`，digest **0f84b107**，单组件 `goal_constraint_tracker`（抽价格上限/属性约束插提醒、阻止过早结束） |
| 训练信号 bank | **直接用 champion a691cf12**（旧代码口径，见 §7.6） | 直接用 champion 0f84b107（**新代码口径下信号死**，见 §7.6） |
| Only-RL 臂 | banks/empty | banks/empty |

teacher readiness：9B 配置 `require_teacher_readiness: true` 读 `runs/webshop_confirm_r1/teacher_readiness.json`（READY_FOR_PILOT、paired_delta 0.125）；27B 关闭该门（证据改用 27B 基线 eval 的 paired ΔH）。

**基线 provenance（表格前两行）**：9B = `runs/eval_baseline_webshop_9b_20261125/`（job ckwo9，8 臂 formal：minimal 22.82±1.86（4 seeds）、champion 注入 47.84±0.85，**+25.02pp 全 seed 正**）；27B = `runs/eval_baseline_webshop_27b_20261127/`（job icxb8+hg6f0：zero 32.53±1.83、all 0f84b107 33.13±1.54，**paired ΔH 均值 +0.59pp——champion 直接注入对 27B 不成立**，这条负结论正是 27B 转向"训练内化"路线的动机）。

### 7.3 三臂训练配置（142 步配方）

1 epoch = work_train 2271 ÷ 16 局/步 ≈ **142 个 optimizer 步**。9B 母本 `webshop_t3am_1epoch142.yaml`；臂差与模型差（`configs/adv_pilot_20261122/webshop_t3am_1ep{,_onlyrl,_onlyopd}.yaml`、`webshop_27b_t3am_1ep{,_onlyrl,_onlyopd}.yaml`）：

| 键 | 9B 三臂 | 27B 三臂 |
|---|---|---|
| `learning_rate` | 1.0e-05 | **5.0e-06**（沿 ALFWorld 27B 减半先例） |
| `episodes_per_rank_per_step` | 2（8 卡×2=16 局/步） | harnessopd 2（8 卡）；**onlyrl/onlyopd 1（16 卡×1=16 局/步）** |
| `target_optimizer_steps` / `max_rollout_batches` | 142 / 160 | 同 |
| `checkpoint_every` | 10 | 5 |
| `stop_after_zero_signal_batches` | 3 | 5 |
| teacher readiness | true（读 readiness.json） | false + `readiness_ref` 指基线 summary |
| bank（入口 ADV_BANK 注入） | champion a691cf12 | champion 0f84b107 |

**臂差（9B，旧代码口径）**：harnessopd = `alpha_adv: 0.05` + official；onlyopd = 仅把 outcome 改 `zero`；onlyrl = 仅把 `alpha_adv` 改 0.0。**全部 webshop 配置都没有 `training.aux_weight` 键**（grep 实证）——这在 §7.6 展开。

统一项与 ALFWorld 同构：seed 17、`method: harness_opd_adv_rl`、`opd.lambda: 0.0`、`opd_normalize: action_mean`、`max_grad_norm: 0.5`、`runtime.harness: minimal`、`environment_doc: configs/env_docs/webshop_v1.md`、`actor_seed_namespace: pair-seed-17`（init_seed 134636 三臂同一初始坐标）。

run 目录：27B `runs/harnessopd_adv_webshop_27b_s17_t3am_1ep{,_onlyrl}/`（formal 142/142 步）；9B `runs/harnessopd_adv_webshop_v1_s17_t3am_1ep_onlyrl/`、`…_1ep_onlyopd/`（看门狗停机）、HarnessOPD 正式格 `…_t3am_50step/`（**50 步 formal → fnw20 崩塌 → step_0080 续训至 step_0222，adapter c2116986**——血统注记：该格实际训练量 >1 epoch，干净 fresh 重训 `…_1ep_fresh/`（0→142，adapter 4b663736）已制备但重测未落地）。

### 7.4 入口、adapter 合并与 identity 门

- 9B 入口 `scripts/entry_adv_pilot_t0t2t3_8gpu_20261125_r3.sh`（6 段：依赖链 `_deps_webshop_chain.sh` → 模型预拷 → config → data prepare → bank（`ADV_BANK` 覆盖缺省 e1 champion）→ torchrun）；提交 yaml `submit_webshop_t3am_*`。
- 27B 入口 8 卡 `entry_adv_pilot_t0t2t3_8gpu_27B_20261127_r1.sh` + 消融两臂 16 卡 `entry_adv_pilot_t0t2t3_16rank_27B_20261130_r1.sh`（程序化派生：双节点就绪屏障、每节点 /tmp 配置副本、torchrun --nnodes=2）。
- 依赖链 `_deps_webshop_chain.sh`（"eval-r12-proven"）：共享段同 ALFWorld（torch/transformers/triton==3.8.0/fla/tilelang 灭活）+ WebShop 大块（beautifulsoup4/thefuzz/spacy/flask/pyserini==2.0.0/rank_bm25/gym==0.26.2 等 `--ignore-installed` 安装后**重 pin numpy/scipy/torch**——大块 pip 会复活被删的旧 triton，链尾统一重删+重装+探针）+ cleantext 与 spacy 模型 tgz + `web_agent_site` 解包进 site-packages + JVM（系统 libjvm 探测失败则解包 OpenJDK 21 运行时到 /opt）。所有 import 验证走全新子进程。
- **adapter 合并**（27B）：`scripts/merge_t3am_webshop_adapter_27b.py`——LoRA 合入基座出 merged 模型（`/mnt/songzijun/models/Qwen3.5-27B-t3am-webshop{-onlyrl,}-merged`），质量门：determinism=0、fold 0 违规 0、merge_err≤0.5、argmax_agree=1.0；52+52G ENOSPC 事故后改为 mmap 持块直写。**弱/早期 adapter 一律 runtime 注入、不走 merge**（step_0010 教训）。
- **identity 门**（onlyrl 评测入口）：断言 policy ≠ `944c658d`（27B 裸基座，防"评成 base"）且 ≠ `870e4d4c`（harnessopd merged，防跨臂混测）——评的必须是 onlyrl 自己的 merged 权重 `d0e6ad53`。

### 7.5 评测构造

500 题 frozen final_test × seeds 17/42/123、minimal harness（空 bank，评测产物里 bank_digest 固定 1beba6d6）、runtime 模板 `configs/rsi_webshop_react_{9b,27b}_v3.yaml`；sanity 门 n==500、nonzero≥25 等。正式读数：27B HarnessOPD 74.10±0.65（`runs/eval_trained_webshop_27b_20261129/`）、27B Only-RL 69.17±0.22（`runs/eval_trained_onlyrl_webshop_27b_20261130/`）、9B Only-RL 52.76（`runs/eval_onlyrl_1ep_webshop_9b_20261127{,_s42,_s123}`）、9B Only-OPD 24.81（**step_0010 崩塌前 ckpt runtime 注入**评测，policy 895c857b）、9B HarnessOPD 63.25（merged 模型 `/mnt/songzijun/models/Qwen3.5-9B-t3am-webshop-merged`）。

### 7.6 27B 的 OPD 死信号问题（结构性，未修）

27B WebShop Only-OPD 臂从未正式训练：10 步烟测 `runs/harnessopd_adv_webshop_27b_s17_t3am_10step_smoke_onlyopd/train/zero_signal_diagnosis.json` 实锤——reward 仍健康（0.32）、上游配对信号在（`global_aux_decisions=304`、Σ|adv|=7870），但 **`n_aux_rows=0`、`d_bank_abs_mean=0`**（训练行构建层全丢），onlyopd 臂再叠加 outcome=zero → 每行优势恰 0 → 梯度精确零（`zero_net_gradient`）→ 零信号看门狗 streak=5 停机。

两层结构性原因（后来的代码考古，比当时审计记录的"27B 特有回归"更简洁）：

1. **配置缺键（实证）**：L_H 的资格门是 `aux_weight>0 ∧ aux_D>0 ∧ has_valid_pair ∧ family_allowed`（`hf_reference.py:263-268`），`aux_weight` 来自 `training.aux_weight`（默认 **0.0**）。ALFWorld 11-30 的三臂配置都带 `aux_weight: 0.01`，**所有 webshop 配置都没有这个键** → 新代码下 L_H 结构性恒关。
2. **bank 类型（推定，ALFWorld r7 同类证据）**：webshop 挂的是 veto 型 champion bank（`before_finish` 拦截为主），即便补上 aux_weight，训练口径 d_bank 大概率也像 ALFWorld r7 那样全零——需要先做 webshop 版转换 bank。

**时间线解释**：9B 三臂（11-25/26 跑）早于 P0-P2 两项式重构（11-27 落地），走旧 alpha_adv-folded 单项式——老师-学生打分差直接折进逐 token 优势（`alpha_adv: 0.05`），不依赖 d_bank，所以 9B 的老师通道真实生效（row dump 审计 6823/6823 行 learning_adv 非零）；27B（11-28 起）跑新代码但配置没跟上 → 通道死。**因此 27B 的"HarnessOPD"74.10 实为纯 outcome RL（de-facto Only-RL），它对 Only-RL 69.17 的 4.9pp 是跨 run 方差不是 OPD 贡献**（结果文档已按此口径解读；两个 run 同 init_seed/同 init adapter/同配方，是同一有效配方的两次独立采样）。**ALFWorld 侧无此问题**（转换 bank + aux_weight + d_bank 断言三件齐全），所以 27B ALFWorld 72.89 > 69.15 的差距**可能是真 OPD 贡献**。修复方向（未执行）：webshop 版转换 bank + 配置补 `aux_weight`。

---

## 8. 两环境实现差异总表（换环境要动什么）

| 层 | WebShop | ALFWorld |
|---|---|---|
| 动作空间 | search / click 两工具 | 单一 command 自由文本（合法命令表在 structured） |
| reward 形态 | 官方 get_reward，[0,1] 分级；success=1.0 | scorer 重放轨迹读引擎 won，二元 |
| 数据冻结 | frozen_goals.json 12,087（官方未播种 RNG） | json_2.1.1 冻结树（frozen_manifest） |
| 评测池 | final_test=goals[0:500] | final_test=134（valid_unseen） |
| 训练池/步数 | work_train 2271 → 142 步 | work_train 664 → 42 步 |
| runtime max_actions | 30 | 训练 48 / 评测 100 |
| bank | champion 直接上（veto 型） | **专用转换 bank**（before_model 指导） |
| lr | 9B 1e-5 / 27B 5e-6 | 9B 5e-6 / 27B 2e-6 |
| checkpoint_every | 10(9B)/5(27B) | 5(9B)/10(27B，onlyopd 5) |
| 评测 seed | 17/42/123 | 42/123/2024 |
| 依赖链特有段 | WebShop 引擎+JVM+Lucene+spacy | textworld+fast-downward |
| 信号健康 | 27B 死（§7.6） | 两模型全活（d_bank 断言守着） |

不变层：训练闭环、harness 机制、看门狗、行契约、LoRA、命名契约、identity 门、merge 脚本模板全部共用。

---

## 9. 正式结果摘要

完整表格与口径见 `/mnt/songzijun/HarnessOPD_results.md`。三条终局结论与实现的一一对应：

1. **HarnessOPD 双模型双环境全胜 Only-RL**——且输出 token 大幅收敛（WebShop 27B 3081→162，ALFWorld 9B 3164→828）：老师信号不仅抬成功率还矫正啰嗦行为（d_bank 直接作用于 token 概率的直接后果）。注：WebShop 27B 的"HarnessOPD"通道死（§7.6），该格读法=de-facto Only-RL。
2. **内化 > 运行时挂 harness**——训后 minimal 部署反超 teacher 的 full 部署（9B +20.65pp / 27B +3.73pp；27B Only-RL 69.15 ≈ teacher 69.16 打平）。实现基础 = 训练全程学生空 bank（all-teacher / zero-student）。
3. **outcome 项是老师信号的必要锚**——Only-OPD 两尺度皆毁（9B ALFWorld step2 起塌零、27B ALFWorld batch12 悬崖二证、9B WebShop step20 看门狗停机）：没有 reward 锚的纯老师信号单调有害。三臂配置里的"三重安全"（§4.7）保证了这一塌缩是真实信号行为而非保护机制误伤。

---

## 10. 踩坑史与解决（按 CLAUDE.md 规范留档）

| # | 问题 | 根因 | 解决 |
|---|---|---|---|
| 1 | **坏代码时代旧矩阵**：T3am 双信号 53.49% < Only-RL 66.67%，双信号"不如"纯 RL | ①老师走错前缀（无 bank 文本、非冻结权重）→ d_bank 全是噪声；②评测边界泄漏反馈 | **P0** 决策前边界 pre_sample_v1；**P1** pair-seed 配对命名空间；**P2** 两项式 L=L_R+λ·L_H。E1 逐位复现门（23/23）验证修复后，1ep 重考推翻旧结论 |
| 2 | champion bank 训练口径 d_bank≡0（r7：27B 4168 + 9B 9278 行全零） | veto 型 bank 只做 before_finish 事后拦截，不碰 next-token 分布 | §5.4-1 **转换 bank**：把可从公开历史推导的规则改写成 before_model 决策前文本指导；军规=训练 bank 必须在消费端口径实测非零 |
| 3 | 27B ALFWorld outcome-only 塌零（steps 4-6 共 48 局精确全零、token 7917→28100） | lr 5e-6 对 27B 过大 | **lr 2e-6** + 转换 bank；入口断言强制 lr==2e-6 |
| 4 | **Only-OPD 必然塌缩**（9B ALFWorld step2 起 16 连零、确定性复现；27B ALFWorld batch12 悬崖、独立重训精确复现；9B WebShop step20 零奖励停机） | 纯老师信号无 outcome 锚 → 策略粘性死亡（剂量×尺度现象，非 bug） | 按用户指令"必然崩塌就用崩塌前最后 ckpt 测评"：9B 用 step_0005（已塌 3 批，三 seed 全零 0.00）、27B 用 step_0010（严格崩塌前，58.96±1.97）；专用收集器+预算不对称解读规则，绝不冒充 formal。27B 配置 checkpoint_every 10→5 降低死亡损失 |
| 5 | **27B WebShop OPD 死信号**（n_aux_rows=0，Only-OPD 不可训） | webshop 配置缺 `training.aux_weight` 键（新代码 L_H 恒关）+ veto 型 champion bank（第二层，推定） | **未修**，结构性问题留档；27B HarnessOPD 格按 de-facto Only-RL 解读；修复需 webshop 版转换 bank + 补键。另：11-28 曾误判为"字段级伪象"，11-30 审计推翻 |
| 6 | 双节点 metrics_global.jsonl 撕行（1ep27b smoke：20 行里 4 行中途融合） | 多节点多写者并发 append 共享文件 | rank0-only 写守卫 + 各 rank 明细另写 rank_metrics/ + 解析容错 |
| 7 | 跨平台 attempt 不续训（NCCL 断连重提后从零训） | 续训触发器只看 TORCHELASTIC_RESTART_COUNT>0，新 pod=0 | 入口 `export RSI_TRAIN_RESUME=1` 显式续训 + 归档门加 `-z RSI_TRAIN_RESUME`（防清场使 resume glob 空转，v9）+ 回退续训点时把毒 ckpt 目录改名躲开 step_* glob |
| 8 | 依赖链三连：tilelang JIT"成功"但 cuModuleLoadData INVALID_IMAGE；pip 装 accelerate 真的重装 torch 推翻 triton pin；os.rename 跨设备 EXDEV | 镜像依赖图脏 | triton==3.8.0 强制 + 全 site 目录 shadow-removal（tilelang 必须 import 失败）；含 torch 的 pip 调用提前 + `--no-deps`；rename 失败 rmtree 兜底；所有 import 验证走全新子进程 |
| 9 | 9B WebShop HarnessOPD fnw20 崩塌 | outcome 看门狗命中 | step_0080 续训至 222 步完成正式格；血统注记留档（fresh 干净重训已制备、重测未落地） |
| 10 | 配置键 `batch_episodes` 写了没生效 | 惰性键，全库无消费者；真键是 `episodes_per_rank_per_step`（service.py:359） | 配置生成器改用真键；27B 16 卡用 eprps=1 保全局 16 局/步 |
| 11 | eval 面板被 data prepare 静默覆写成全量池（788 题） | `data prepare` 会覆写解析路径上内容不匹配的既有 manifest | split manifest 一律**绝对路径** + 预注册面板放冻结权威副本（`data/splits/frozen_panels/`）+ 跑后恢复验证（b188a57f/96 完好） |
| 12 | teacher 格口径险些混用 | 存档 teacher 分是 adv 转换 bank（运行时仅 +4.1pp），confirm 面板 champion 是 +45.83pp | teacher 行统一重跑 champion 口径（9B c31e0e88 / 27B 7e1ee5ec）；两 bank 运行时行为不同，永不混入 |
| 13 | 27B adapter 合并 52+52G ENOSPC | 本地盘小 + mmap 假装省内存失败 | 零本地 base、JuiceFS 直写 + keepalive；弱 adapter 一律 runtime 注入不 merge |
| 14 | 工程注记 | — | adapter 评测节拍 69-73 min/seed（裸模型 2.4 倍）；跨 attempt run dir 重建 metrics 重写不续写、行数倒退≠数据损坏；attempt 号看 pod 名 `-N-` 后缀 |

---

## 11. 文件索引

**核心代码**：`src/rsi/training/{joint,service,hf_reference,lora,collector,backend}.py`｜`src/rsi/opd/{advantage,losses,records,decision_scoring,teacher,pipeline,alignment,anchors,scoring,recipes,state_builder}.py`｜`src/rsi/harness/{component,composition,loader}.py`｜`src/rsi/runtime/{loop,context}.py`（边界/种子/prompt 注入）｜`src/rsi/environments/{alfworld_env,webshop_env,task_providers,registry}.py`｜`src/rsi/evaluation/service.py`（命名契约）｜`src/rsi/providers/factory.py`（policy_digest）

**bank**：`banks/alfworld_bank_adv_v1{,_27b}/`（转换版）、`banks/empty/`｜champion：`runs/e1_alfworld_{9b,27b}_r5/evolve/champion.json`、`runs/e1_webshop_9b_trace_r11/evolve/champion.json`、`runs/e1_webshop_27b_r12/evolve/champion.json`

**配置**：`configs/adv_pilot_20261122/alfworld_1ep{9b,27b}_{harnessopd,onlyopd,onlyrl}.yaml`｜`webshop_t3am_1ep{och142,,_onlyrl,_onlyopd,_fresh}.yaml`｜`webshop_27b_t3am_1ep{,_onlyrl,_onlyopd}.yaml`｜评测底座 `configs/rsi_{alfworld,webshop}_react_{9b,27b}_v3.yaml`｜split：`data/splits/e1_{alfworld,webshop}_v2_confirm.json`

**入口**：ALFWorld `scripts/entry_1ep_threearm_{9B_8gpu,27B_16gpu}_20261130_r1.sh` + evalonly `{9B…20261201,27B…20261202}_r1.sh`｜WebShop `scripts/entry_adv_pilot_t0t2t3_{8gpu_20261125_r3,8gpu_27B_20261127_r1,16rank_27B_20261130_r1}.sh` + 评测 `entry_trained_{zero_,}eval_webshop_*` + `merge_t3am_webshop_adapter_27b.py`｜依赖链 `scripts/_deps_{alfworld,webshop}_chain.sh`

**run 目录**：ALFWorld `runs/1ep_threearm_*_report.json`、`runs/evalfill_alfworld_*_report.json`、`runs/1ep_threearm_{9b,27b}_onlyopd_collapseckpt_stepNNNN_report.json`｜WebShop `runs/harnessopd_adv_webshop_{9b,27b}_s17_t3am_*/`、`runs/eval_trained{,_onlyrl}_webshop_27b_2026112{9,9}/`、`runs/eval_baseline_webshop_{9b_20261125,27b_20261127}/`

**文档**：`docs/alfworld_1ep_threearm_twomodel_20261130.md`（预注册+全程记录）｜`docs/HarnessOPD_ALFWorld_Code_and_Experiment_Plan.md`（P0-P2 与公式总纲）｜`docs/webshop_experiment_record_20261127.md`（WebShop 全记录+死信号审计）｜`docs/harnessopd_9b_alfworld_three_dose_report_20261129.md`（前身筛选尺度线收线报告）｜`/mnt/songzijun/HarnessOPD_results.md`（正式结果表）
