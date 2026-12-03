# HarnessOPD 的下一轮自进化与部分内化

**代码改进与实验方案 · 2026-12-02**

## 1. 主线决策

本轮只跑 **ALFWorld × Qwen3.5-27B**。先从已训好的全量 HarnessOPD 模型出发，完成一次「min → 重新进化 → 全量 HarnessOPD → min」。这次有可复核的增益，就交付这一轮产物并收线。增益未获复核时，回到原始基座，复用第一代 ALFWorld champion，用决策前行为探针选出一项可内化能力，做两轮「进化 → 部分内化 → 精简部署」，最终交付第二轮的模型和剩余 Harness。

| 运行项 | 起点 | 进化与训练 | 部署产物 | 优化预算 |
|---|---|---|---|---:|
| A 全量再迭代 | 现有全量模型 `M_F` + min | 新模型在 min 上重新进化一次。用新 bank 的可投影能力做 HarnessOPD | `M_A` + min | 新增 42 步 |
| B1 部分内化 | 原始基座 `M_0` + min | 复用原第一代 champion，选一个可拆的运行时职责内化 | `M_1` + `H_1` | 21 步 |
| B2 部分内化 | B1 验收后的模型与 Harness | 从这对产物进化一次，内化另一项能力 | `M_2` + `H_2` | 21 步 |

B1 与 B2 合计 42 步，按原始全量模型的训练步数和全局 batch 大小做预算对照。A 从 `M_F` 继续训练，累计 84 步。A 衡量额外一轮的增益，B 的主对照是原先 42 步的 `M_F` + min。A 正式完训时，也在结果表记录其产物和累计预算。

```mermaid
flowchart TD
    A["已训模型加 min"] --> E["重新进化并全量内化一轮"]
    E --> G{"增益通过复核"}
    G -->|通过| F["交付新模型加 min"]
    G -->|未通过| P["复用初代冠军并筛选能力"]
    P --> R["第一轮部分内化"]
    R --> S["从验收后的运行对再进化"]
    S --> T["第二轮部分内化并交付"]
```

### 为什么选 ALFWorld 27B

| 原有运行口径 | ALFWorld 成功率 | 平均每任务输出 token | 用途 |
|---|---:|---:|---|
| `M_0` + min | 61.94 ± 1.49% | 828 ± 50 | B 的共同起点 |
| `M_0` + 第一代 runtime champion | 69.16 ± 0.86% | 1280 ± 31 | 复用 B1 的起始进化产物 |
| Only-RL + min | 69.15 ± 1.88% | 5406 ± 80 | 已有结果背景 |
| `M_F` + min | **72.89 ± 1.55%** | **1943 ± 181** | A 的起点和两条路线的主要对照 |

ALFWorld 27B 的训练 bank、`training.aux_weight: 0.01` 和有效蒸馏信号已有实测，可以直接复用配方。原表的 ± 是同一 checkpoint 在评测种子间的样本标准差。WebShop 27B 的 74.10% 对应实际 outcome RL，当前实现审计发现其蒸馏通道未生效。WebShop 9B 的 63.25% 来自旧版目标且训练血统超过一轮。现有两组 WebShop 结果留作背景。本轮训练预算全部用于 ALFWorld 27B。

从 `runs/1ep_threearm_27b_report.json` 的 HarnessOPD 臂追溯 `M_F` 的实评 adapter 和基座。`H_C` 是 `runs/e1_alfworld_27b_r5/evolve/champion.json` 所指的 runtime bank，附件记录 digest 前缀为 `7e1ee5ec`。`banks/alfworld_bank_adv_v1_27b` 是已有训练投影，可借用其中的公开历史指导规则。启动前解析实际产物并校验完整 digest。本文中的新增字段、类和目录均为拟实现接口。路径和既有行为依据随附实现说明，服务器源码未在当前工作区校验。

## 2. 冻结数据、预算与产物定位

1. 使用 `data/splits/e1_alfworld_v2_confirm.json` 和当前冻结 ALFWorld 数据。保持 `work_train` 664 个任务的训练来源，以及 `final_test` 134 个 valid_unseen 任务。派生面板写入独立绝对路径，设置 `manifest_is_authoritative: true`。data prepare 后复查任务 ID 和 manifest digest。
2. 从非 final 的开发任务中预先冻结 `search_dev` 48 个、`probe_dev` 32 个、`decision_dev` 96 个。优先从已定义的 `weight_dev` 取样，按任务类型分层并用固定哈希排序，同一底层游戏实例的变体放在同一角色。核查与 `work_train` 及 `final_test` 的游戏实例身份。记录与既有进化/调参记录的重叠，能排除的先排除。公开的旧结果继续可以引用，新增 final 轨迹不进入候选编辑、训练或探针。
3. 用现有 sampler 导出一份 42 个全局 batch 的 `episode_schedule.jsonl`，每条含全局 batch/slot、任务 ID、环境种子。沿用原来的尾批处理和重复采样规则，记录去重后的覆盖数。全局 16 局/步，42 步对应 672 个 rollout 槽位。A 使用完整清单。B1 使用槽位所在 batch `0…20`，B2 使用 `21…41`，第二轮从全局 batch 21 开始计算种子和游标。原 run 的实际清单可恢复时直接复用。只恢复得到母本配置时，记录预算可比和具体采样差异。
4. 固定 27B 双节点 16 卡布局，每 rank 每步 1 局，训练 seed 17，`actor_seed_namespace: pair-seed-17`。保留 `pre_sample_v1`。对照使用同 task/env seed 和相同采样配置，轨迹分叉后各自继续。统一原训练 48 动作、评测 100 动作的 runtime 配置，并保留引擎自己的步数设置与官方 scorer。
5. 每个运行锁定 base 指纹、输入 adapter SHA256、部署 bank digest、teacher bank digest、实际源码树摘要、split digest、调度清单摘要、resolved config 与候选 lineage。新轮用独立目录。平台重试恢复同一轮的 checkpoint、优化器、RNG 和采样游标。

| 读取面板 | 频次与用途 |
|---|---|
| `search_dev`，seed 42 | A 和 B2 各一次固定预算进化。评价候选和它的父 Harness |
| `probe_dev`，seed 42 | B 附在预检和验收上，取决策前缀。可复用可信的非 final run 轨迹 |
| `decision_dev` | A 用 seeds 42/123 做分流筛选。B 每轮用 seed 42 验证剪除后的部署 |
| `final_test`，seeds 42/123/2024 | 确认通过 A 开发门槛的产物，或评测 B 的最终产物。复用校验通过的 `M_F` 逐题参考 |

## 3. A · 从全量 checkpoint 验证下一轮

### 3.1 在新模型上进化

- 加载实评的 `M_F` adapter，以 `banks/empty` 为父 bank，复用 `archive_code_search` 和 `editable_scope: bank_only`。给编辑器新模型在 `search_dev` 上的失败片段、相关的公开历史和已有组件谱系。历史规则可以重用。选中的编辑需在新模型上实际触发。
- 筛选上限为 **4 个候选**。父 bank 和候选先跑同一固定 16 题。按官方成功数、目标失败是否修复、额外调用数量排序，保留第一名，用余下 32 题补齐到 48 题。父 bank 在同一 48 题上对照。最多使用 144 个搜索 episode，复用已经存在的相同身份 rollout。
- 选中的 runtime bank 记为 `E_A`。把其中生效组件的可公开推导行为投影到 `before_model`，合成一个训练 bank `T_A`。如有 `before_finish`/`after_proposal` veto，从决策前的证据生成提示，禁止用被评分动作执行之后的反馈。有些决策依赖实际后处理或一次额外模型判定，登记为投影未覆盖。保留 `E_A` 的直接运行结果用于区分「运行时增益」和「蒸馏后增益」。
- 48 题上的差值是候选选择指标。即便直接挂 bank 的结果不显著，只要选中编辑有可解释的作用、投影形成真实非零蒸馏信号，就排一次训练。若首选 bank 无法投影，预算内做一次指导文本修复或换同批次可投影的候选。全部无法形成可用信号时结束 A，将原因记在搜索或投影层。

### 3.2 从同一个父模型启动学生和教师

学生初始 adapter = `M_F`，学生 rollout 使用 min。教师为 **冻结的 `M_F`**，对学生采样动作做 `T_A` 引导与空 bank 两次打分。附件中的 `frozen_initial` 会关闭学生 LoRA 并回到原始基座。A 与 B2 都需要下节的轮首冻结 adapter 路径。用这一套 teacher 在更新前后校验同一输入的 logprob 一致性。

训练使用原 27B ALFWorld 的 outcome CISPO 与 `L_H`，传入 `training.aux_weight: 0.01`。正式运行 42 个优化步，以最后一个有效 checkpoint 为 `M_A`。不基于开发集挑中间 checkpoint。A 的两项输出是 `(M_F,E_A)` 在搜索面板的运行时增益，以及 `(M_A,min) − (M_F,min)` 的主对照。

### 3.3 何时收线

| 观测 | 下一步 | 可写入结果的结论 |
|---|---|---|
| `M_A` 在 `decision_dev` 两种子均值至少 +2.0 pp，且两种子的差值均 ≥0 | 进入 A 的 final 复核 | 有值得复核的增量 |
| A final 均值至少 +2.0 pp，配对区间下界 >0 | 交付 `M_A` + min，结束 | 全量再迭代流程得到可复核的部署增益 |
| 信号与训练健康，A 到任一增益门槛未通过 | 进入 B1 | 本次固定进化和训练预算下，额外全量内化的收益未获确认 |
| 无可投影候选、aux 未生效、运行身份错误或未完训 | 一次针对性修复。仍失败则进入 B1 | 记录具体失败层，避免把实现问题写成性能瓶颈 |

`+2.0 pp` 是本轮排期用的实用阈值，开跑前冻结。A 的投影和信号问题合计留一次定向修复机会。同轮平台故障按已存 checkpoint 恢复。A 的 final 一旦触发，只读这组预先登记的对照。即使随后进入 B，也继续用开发面板编辑 Harness 和选择能力。

## 4. B · 用行为探针选一项可剪的能力

### 4.1 探针回答的三个问题

本轮采用决策前行为探针。用公开历史决定「能力何时适用」，在同一前缀观察有无引导时的原始动作，再在训后观察模型接手后的原始动作。保留实际运行时收益与剪除后回归检查。三类证据分别落盘。

| 问题 | 最小检查 | 用法 |
|---|---|---|
| 该能力能从决策前的公开信息判断吗 | 有可抽取的证据字段、明确触发谓词、可判定的目标动作 | 过滤掉依赖 hidden state、额外判定结果或未来反馈的职责 |
| 这项能力能提供训练信号吗 | 固定前缀看 plain/guided 动作差异，同时在正式消费路径检查 `d_bank` | 检查信号来自所选能力，且进入 `L_H` |
| 学完后能删这段运行时行为吗 | 固定同一 residual 上，比较新旧模型的 pre-veto 动作，复核剪除后的任务成功率 | 决定实际发布哪个 Harness |

每轮主选 1 项，允许一次范围收窄或换候选。优先复用已记录的 `pre_sample_v1` trace，缺失时从 `probe_dev` 采集，最多 32 个 episode。固定一组约 48 个前缀，目标是 32 个触发、16 个不触发的对照，覆盖至少 8 个任务。优先按任务分散采样，再补同任务的不同状态。少数触发状态要如实报告分母。对照前缀与触发前缀尽量匹配动作深度和任务类型。

在目标前缀上用原 parser 和相同解码配置各采一次 plain/guided 的第一条原始提议。统计 `good_plain`、`good_guided`、`bad_to_good`、`good_to_bad`。相同 prompt 的对照复用输出。优先选择已有 runtime 干预实例、且 `bad_to_good` 至少比 `good_to_bad` 多 2 次的职责。只有非零 logprob 差时，复查信号是否仅来自格式变化。排期紧时可省去额外的 guided 动作生成，按可观测性与已有干预记录选一项，在入口 smoke 复用日志验证训练信号。训后保留最小的固定前缀复放与部署评测。理论判断可以支持启跑，训后的行为变化才支持学习结论。

### 4.2 第一轮拆分 ALFWorld CompletionGate

27B runtime champion 只有一个 CompletionGate，按 Python 文件或组件数做消融会把几种职责一起删除。先按 **互斥的决策范围** 拆其运行时所有权，再用现有 `alfworld_bank_adv_v1_27b` 的 `before_model` 作为投影参考。仅为实际删除的范围制作辅助提示。

| 职责 | 实现方式 | B1 去向 |
|---|---|---|
| 明显未完成时推迟 finish | 公共前缀能识别明确未完成状态，例如尚未执行有效交互且公开目标仍待完成，或前一次尝试的公开反馈明确否定所需步骤且状态尚无变化。调用 runtime 的实际 finish 意图判定 | 候选 `finish_clear_pending`。引导下一条合法格式的继续动作，剪除相同范围的外部 finish 干预 |
| 证据不足或冲突时核验完成 | 保留现有关键词放行、有限额辅助判定和超限行为。可复用原实现和上限 | 放进 residual。对于不属于第一项的状态，仍走原 gate |
| 环境终止、工具格式、动作计数 | 由原 runtime 和环境负责 | 始终由原运行时处理 |

在代码里实现 `finish_owner(predecision_public_view)`。命中 `clear_pending` 时由第一项独占 finish 决策的 bank 路由，其余状态交给 `verify_other`。在采样边界冻结 owner，`before_finish` 读取同一 owner。两项都启用时委托原 gate，复测固定前缀和 verifier 计数下的放行、拦截及预定辅助调用。剪除第一项时，其范围返回运行时定义的中立结果。可在原组件内用两个显式 owner 分支和 manifest 参数实现。若源码检查发现「明确未完成」只能靠辅助判定才能识别，缩小到可以用公开证据稳定判定的子集。仍无法判断的状态归 residual。

探针从真实 pre-veto `finish` 决策判断过早终止。目标状态上的改善是「少尝试 finish，改为可解析的继续动作」。对照覆盖非触发状态和可识别的完成线索，避免把所有状态都教成继续行动。记录 actual veto 以及第几步出现 finish。环境自动终止的轨迹按真实语义处理。

### 4.3 第二轮从实际部署对出发

1. 从 B1 验收后的模型和发布 bank 出发，使用 `search_dev` 当前失败片段重跑相同的 4 候选预算。把 B1 已删除的职责及适用范围放入候选约束，避免以其他组件重新承担。旧 bank 行为的变化和新增行为分别写入候选 manifest。
2. 优先验证「同一状态下失败命令的重复尝试」是否还占主要错误。适用条件为一个可解析命令已收到明确失败反馈、公开状态未变化、接下来应避免立即重复。新组件的运行时行为可用局部提示或重复动作拦截。探针指标是减少同状态下紧邻的同命令重试并产出可解析的替代动作。状态已改变或重复具有任务语义时走对照。
3. 若这是当前失败中可投影的有效编辑，将其作为 B2 唯一内化项。否则使用本轮最优候选中通过同一判定规则的一项。全局开发分数可以持平，入选的编辑需在至少一类当前失败上产生可观察的作用。保留验收后的 residual 为父 bank，将进化后的 runtime 产物记为 `E_2`。B2 的 rollout、剪除和验收沿用 B1。一次定向修复后仍无可用职责时，保留本轮进化结果和停止原因。

## 5. 训练实现 · residual 与选中能力对齐

### 5.1 三个 Harness 视图

对 B 的第 `r` 轮（`r ∈ {1,2}`），`E_r` 是以轮首模型 `M_{r-1}` 进化后的 runtime bank，`q_r` 是选中的运行时职责，`R_r` 是从 `E_r` 移除 `q_r` 后计划部署的 residual。训练开始就用 `R_r` 进行学生 rollout，使训练数据覆盖剪除之后的行为分布。

| 视图 | 执行语义 |
|---|---|
| Student rollout | 用 `R_r` 真正与环境交互。官方 outcome 仍对实际执行轨迹计分 |
| Teacher plain | 用轮首冻结模型，输入学生当时的实际 `R_r` 决策前 prompt |
| Teacher guided | 同一冻结模型和同一学生前缀。只增加 `q_r` 的决策前指导 |

`q_r` 的运行时实现与训练投影拥有同一个 `capability_id` 和触发范围。教师评分只渲染提示和计算 logprob。辅助 verifier、动作重写和运行时拦截由实际运行一侧执行。训练投影不得把 `Observation.structured` 的官方合法动作表、隐藏 reward/won、被评分动作的执行反馈写入视图。

建议在 `DecisionRecord` 上保留 `pre_sample_v1`、公开事件边界、`residual_bank_digest`、渲染视图所需的消息或现有 prompt 引用、`student_prompt_hash`。发生同一决策内重试时记录原有的 decision/attempt identity。对 plain 使用采样时实际渲染的输入并检查 token 级一致性。对 guided 在隔离视图中做一次附加指导，走同一 chat template 与 tokenizer。检查工具 schema、公共历史边界和 action token 序列保持一致。指导挤掉公共历史或任一侧打分失败时整对无效，保留原因和样本计数。stateful residual 使用已记录的实际视图，避免为了构造两侧前缀再次执行有副作用的 hooks。

```python
# 拟实现。复用现有 DecisionRecord、score_student_decision 和 PG row。
snapshot = decision.pre_sample_snapshot
plain = render_recorded_actor_input(snapshot)
assert plain.input_ids_hash == snapshot.student_prompt_hash

applies = selected_capability.applies_to(snapshot.public_view)
guided = add_predecision_hint(plain, selected_capability, snapshot) if applies else plain
if not preserves_public_context(plain, guided):
    return invalid_pair("public_context_changed")

with frozen_round_start_teacher():
    plain_score = score_sampled_tokens(plain, decision.sampled_action_ids)
    guided_score = (
        plain_score
        if same_model_input(plain, guided)
        else score_sampled_tokens(guided, decision.sampled_action_ids)
    )

return build_paired_row(
    plain_score=plain_score,
    guided_score=guided_score,
    capability_applies=applies,
)
```

实际实现先检查 `pre_sample_v1` 和记录身份。在训练前缀或历史能力过滤失败的路径使用既有无效行契约。相同教师输入可以复用确实计算过的一次分数，两侧都实际有定义。聚合时把这种结构零与打分失败分开记。采样提议被 residual 重写或 veto 时，teacher/actor logprob 仍对原始采样 token 对齐，reward 从真实执行轨迹获得。

### 5.2 损失与分布式计数

沿用现有 `harness_opd_adv_rl` 的 `L_R + λL_H`，沿用 CISPO 比率权重、动作内均值和 `training.aux_weight: 0.01`。对入选职责定义前缀门控 `g_i`。它只影响老师项的分子。outcome 优势、token 归约和 optimizer 共用现有实现。

```text
g_i     = 1 if selected capability applies before sampling, else 0
d_it    = clip(lp_guided_it - lp_plain_it, -2, 2) * paired_token_mask_it
L_H     = -(1 / D_valid) * Σ_i [g_i * mean_t(w_it * d_it * new_lp_it)]
L_total = L_R + training.aux_weight * L_H
```

`D_valid` 按现有全局有效 paired decision 口径计算，先于能力门控。沿用 `aux_skip_zero_outcome_batches` 的实际训练分支与记录，稀有触发也沿用同一分母与 λ。动作内均值只取配对有效 token。`opd.lambda` 与 `legacy_projected_gap_weight` 保持 0。沿用 `official` outcome、现有零奖励与零梯度看门狗。

排查顺序按 `n_decisions → n_trigger → n_views_differ → n_valid_pairs → n_nonzero_trigger_pairs → n_aux_rows_used`。额外记录缺失原因、非零有效 token 的绝对差、奖励方差跳过次数，以及 `L_H` 是否真正进 merged backward。`n_aux_rows_used` 从实际损失资格门后计数，区分热路径里的有效非零行。预检跑通前两批，第三批仅用于补稀有触发。至少需要一次带有效非零辅助项的实际优化更新。读数从 rank0 的 `metrics_global.jsonl` 取，不能只看配置值或上游 paired 数。预检放进正式 run 的头部，健康并继续的批次计入该轮预算。

### 5.3 跨轮 adapter 初始化

在 `training/lora.py` 增加可选 `frozen_round_start` 打分模式。用同一个 base 与同一套 LoRA wrappers，固定一份轮首 adapter 的只读张量快照，并维护一份可训练副本。教师评分通过 scoped selector 在同进程上串行切换到快照并关梯度，结束后恢复 actor 模式。原基座轮允许使用空快照。将快照排除在 optimizer 参数列表之外。禁止通过原地覆盖训练参数来切换教师。按现有 LoRA r32/α64 和目标模块校验 checkpoint 结构，沿用 27B 现有梯度 checkpointing 设置。

| 路径 | 初始化/恢复语义 |
|---|---|
| A | 加载 `M_F` 到学生和冻结教师。新建本轮 AdamW |
| B1 | 学生使用现有基座 LoRA 初始化。教师为冻结基座 |
| B2 | 加载 B1 验收模型到学生和冻结教师。新建本轮 AdamW |
| 同轮重试 | 恢复最近合格的学生、优化器、RNG、游标和冻结父指纹。教师仍从本轮锁定的父 adapter 加载 |

启动时用固定输入检查学生 step 0 与指定父模型输出一致，教师 plain 与轮首父模型输出一致。优化后校验教师快照、父指纹和同条件 logprob。A/B2 若 teacher 与禁用 LoRA 后的原基座一致，排查实际加载或路径串线。模型以原生 adapter 形式在新 runtime 注入，避免引入大模型合并路径。

## 6. 具体代码落点与提交顺序

| 顺序 | 既有文件或入口 | 所需改动 |
|---:|---|---|
| 1 | `training/service.py`、`training/lora.py`、`providers/factory.py` | 在构建 optimizer 前解析父模型，加载独立训练副本和冻结快照。锁定 round identity。新增路径只在本轮配置显式启用 |
| 2 | `harness/{component,composition,loader}.py`、`banks/` | 优先在组件与 bank 层编译三份产物，即完整 runtime、剪除后的 runtime、只渲染该能力提示的 overlay。沿用现有 manifest 与 digest。第一轮实现互斥 finish owner |
| 3 | `runtime/loop.py`、`training/collector.py`、`opd/decision_scoring.py` | 明确 `student_bank` 与 `teacher_overlay_bank`。沿用采样前边界，增加精确 actor-input identity 和能力门控元数据。启用新输入路径时，teacher 直接基于 residual 的实际采样视图配对评分 |
| 4 | `opd/advantage.py`、`training/{joint,hf_reference,service}.py` | 把能力适用性接入既有逐行资格检查，保留全局归一。补充有效行漏斗与消费端指标，保持 rank0-only 汇总 |
| 5 | 进化入口、`evaluation/service.py`、现有 eval 收集器 | 进化显式接收模型 adapter 和父 bank。评测收集器支持非空 bank 的预期 digest。补一个驱动脚本串接固定面板、进化、探针汇总和跨轮 manifest |
| 6 | `scripts/entry_1ep_threearm_27B_16gpu_20261130_r1.sh` | 派生一个 train-only 入口，沿用依赖链、双节点屏障、OOM 设置与续训逻辑。原脚本训练后会自动打 final，新入口将 formal eval 交给阶段判定单独触发 |

派生配置的母本为 `configs/adv_pilot_20261122/alfworld_1ep27b_harnessopd.yaml`。以下为 B2 差量示意，路径由 round manifest 解析。其他已验证项从母本继承。

```yaml
training:
  method: harness_opd_adv_rl
  outcome_advantage: official
  learning_rate: 2.0e-06
  aux_weight: 0.01
  aux_skip_zero_outcome_batches: true
  episodes_per_rank_per_step: 1
  target_optimizer_steps: 21
  max_rollout_batches: 21
  # Proposed inputs to the round-specific training entrypoint.
  init_adapter: "<accepted B1 adapter>"
  episode_schedule: "<frozen schedule>"
  batch_start: 21
  harness_plan:
    student_bank: "<B2 residual bank>"
    teacher_overlay_bank: "<B2 selected capability overlay>"
    selected_capability_id: "<B2 capability>"
policy:
  teacher_sync: frozen_round_start
opd:
  lambda: 0.0
```

A 将 `target_optimizer_steps/max_rollout_batches` 都设为 42，`batch_start: 0`，`init_adapter` 指向 `M_F`。A 关闭 `harness_plan`，沿用原入口的 minimal 学生与 CLI 训练 bank 注入，把已有训练 bank 路径换成 `T_A`，只需公共的轮首加载、调度和预检改动。B1 从 `batch_start: 0` 取 21 批，`init_adapter` 为空。启动时一次性解析运行角色并报出最终 bank digests。开启 `harness_plan` 时由它指定训练 rollout bank，拒绝冲突的 CLI bank 覆盖。无该计划的入口沿用原 bank 路由。

最少补齐以下回归检查，复用脚本现有的 prefix、paired、family gate 和 parity 测试。

- **轮首身份**。对有 LoRA 的父模型检查 step 0 一致、更新后教师不变、同轮恢复不重置冻结父。对旧入口检查空 bank 和冻结基座行为。
- **前缀与作用域**。残余 bank 下 plain 与 actor 逐 token 对齐。guided 只加入选中指导，且动作执行反馈进不了同一决策。未触发、成对失败、长度截断和实际 veto 分开验证。
- **可删性与信号**。全启用时拆分 gate 与原 gate 对照。删除明确未完成的 owner 时，`verify_other` 在该范围不接管。在至少一个固定触发前缀和实际 rollout 上验证非零 teacher 信号通过消费端门控。旧 WebShop 型「配置缺键」在新运行预检中要能被识别。
- **产物有效性**。训练成功要求 `optimizer_steps_done` 实际等于 42 或 21，rollout 批次数和跳步原因另记。禁止用跳过的 rollout 填充优化步。若某轮受自然全零批或故障截断，按实际预算写为未完训。评测记录同时核对模型身份、发布 bank digest 和精确任务集合。

## 7. 每轮验收与最终比较

### 7.1 B1/B2 验收

在同一 residual 和固定目标前缀上，比较轮首与训后的 pre-veto 提议。从同一个动作 parser 得到目标行为命中数，记录正确继续、误 finish、必要 finish 被拖延或失败后重复。探针报告给出对应分母。在触发集上，新模型的目标行为命中率较轮首提高 10 pp（32 个触发前缀约需 4 个净改善）作为小样本的发布参考。轮首已达 90% 且训后维持时可记录为候选可删，但归因于训练的新增长需有独立的前后变化证据。没有足够触发案例时，在报告标明证据不足并保留职责，最多从已登记开发集补一次。完成线索对照若出现系统性拖延 finish，同样保留该职责。

在 `decision_dev` 比较轮首模型挂进化 bank 的 `(M_{r-1},E_r)` 与训后 `(M_r,R_r)`。成功率差值至少 −2.0 pp，且探针和身份检查过关时，发布 `H_r=R_r`。这个门槛只用于小面板剪除验收。若证据不足或降幅较大，在同面板核实恢复职责后的 `(M_r,E_r)`，验证通过则发布这一对。恢复组合也退化时，沿用已通过验证的上一对。B2 从 B1 **实际验收**的运行对出发，轮次记录区分「训练完成」和「职责确实删掉」。同一轮只训练一个更新版本。未通过技术验证的更新或没有发生的剪除，如实留档。

每轮落盘下列三条变化，判断继续进化的是 Harness，接手行为的是模型。

| 证据 | 表达 |
|---|---|
| 进化收益 | 固定轮首模型，比较 `E_r` 与父 bank |
| 行为变化 | 固定 residual 和决策前缀，比较轮首模型与新模型的原始动作 |
| 部署表现 | 比较 `(M_{r-1},E_r)` 与最终接受部署的 `(M_r,H_r)`，登记删掉的职责和 verifier 使用量 |

### 7.2 Final 评测与报告

- 用现有 ALFWorld eval-only 入口，原模板 `configs/rsi_alfworld_react_27b_v3.yaml`，134 题 × 3 seeds。A 挂 min，B 挂实际接受的 `H_2`。评测前后都对照 bank、adapter 和 split 身份，检查每个 `(task_id, seed)` 恰好出现一次。B 保留运行时所需特殊组件。评测指标沿用 scorer replay 的二元 `task_success`。
- 复用经过身份、配置和覆盖校验的 `M_F` 逐题评测。缺少逐题数据时按同一模板补一次参考评测。保留各 seed 样本标准差的旧展示口径。主差值用 task/seed 对齐后计算，按任务重采样，在每次重采样中保留该题全部三个 seeds。可用 10,000 次固定随机种子的 paired bootstrap。注明区间以现有训练 checkpoint 和评测 seeds 为条件。
- A 和 B 各有一次预登记的正式对照。两项统一给 97.5% 双侧配对区间，权衡可能触发的两次比较。B 最终差值与区间下界都大于 0 时，写「部分内化部署超过原全量内化部署」。若点估计为正而区间跨 0，写正向幅度和不确定性。B 的主结论针对模型与 residual 的组合，固定 residual 的探针另外提供权重接手证据。
- 汇总成功率、配对差值、每任务平均 actor 输出 token、辅助 verifier 调用/输出 token、运行时干预数、每轮实际 optimizer steps 与 episode 数。含 runtime verifier 的部署另给耗时或调用成本。保持同一 token 计数口径。A 的成对估计包含继续训练 outcome 和教师信号的联合变化。B 的成对估计包含剩余 bank 的运行时作用。

| 实际走到的阶段 | 收线产物 |
|---|---|
| A 通过 formal 复核 | `M_A` adapter、min bank identity、`E_A/T_A` 进化与投影记录、配对报告 |
| B2 完成 | `M_2` adapter 或最终接受的 checkpoint、`H_2` 发布 bank、两轮前后 digests、能力取舍与探针表、可视化、配对报告 |
| 未完成健康的两轮 | 最近一次通过验收的模型和 bank，列出实际完成轮次、剩余职责及阻塞位置 |

在 `pair_manifest.json` 登记 `base_model_id`、`adapter_path/sha256`、`deploy_bank_path/digest`、`runtime_config`、`split_digest`、`parent_pair`、已迁入权重的职责和继续由运行时承担的职责。分开登记实际开销与发布模型血统中的累计优化步。以这个 manifest 为统一验收和部署入口。

## 8. 比较两次进化的方向

在轮前冻结一批约 64 个非 final 决策前缀，可覆盖 `probe_dev` 的触发与对照，并追加其他任务类型。每个 bank 都用同一批前缀作 shadow replay。`before_model` 只接收前缀，`after_proposal` 和 `before_finish` 使用同一份冻结提议。重放时记录可见的指导注入、观察改写、过早 finish 拦截、辅助 verifier 请求、重复失败动作拦截。需要实际判定器结果的分支只记录「会请求」和命中的可信缓存结果，未知状态记为缺失。按特征记录可比较的配对分母。重放依赖已公开的历史事件，旁路真实环境动作。

先生成**能力触发率热图**。行是 `min → E_1 → H_1 → E_2 → H_2`，列是同名可解释特征。每次进化都在原特征空间计算平均差值，画出增减最大的三项。将进化与剪除的箭头区别着色，可读出本轮新 Harness 是否从「结束核验」转向「失败恢复」。仅在 A 完成时用相同格式画 `min → E_A`，并标明哪一个模型驱动了候选搜索。

若保留 UMAP，把每个 `(bank, prefix)` 的同列特征拼成一张矩阵，在全部保留版本上**一次拟合**同一个投影。使用同一预处理、固定 `random_state`，记录版本与参数。按 bank 画点并连其版本中心，配热图解释箭头。在投影样本稀疏或大量相同向量时，以热图和原空间差值为主。报告中把 probe 的模型行为变化单列，避免把模型走到不同状态造成的分布变化解释为 Harness 编辑方向。[UMAP 对同一嵌入空间的说明](https://umap-learn.readthedocs.io/en/latest/transform.html) · [UMAP 可复现性说明](https://umap-learn.readthedocs.io/en/latest/reproducibility.html)

## 9. 可直接排期的执行顺序

1. **复用基线并跑通公共改动。** 解析 `M_0/M_F/H_C` 的身份和已有逐题结果。冻结调度与面板。先接通轮首冻结 adapter 和训练消费端日志。这两处同时服务 A 与后续 B2。
2. **先排 A。** 同一已训模型上进化一次，构造并验证 `T_A`，训练 42 步。先验 `decision_dev`。只有通过该门槛才触发 A 的 final。final 复核成功即收线。
3. **触发 B 时才改部分内化入口。** 拆第一代 CompletionGate，用理论检查和最小探针选定一项。在 21 步训练后完成剪除验收，落盘实际的 `M_1/H_1`。
4. **从该运行对跑 B2。** 一次受限进化，选一项能力，消耗剩余 21 步。验收 `M_2/H_2`，当轮冻结产物，做 final 对照和可视化后结束。
5. **控制评测车、复用缓存。** 保持已有 `RSI_PANEL_WORKERS=8` 和 eval 产物命名契约。相同身份的完整评测直接复用。不同 bank 使用不同 digest，防止收集器误拿 minimal 的结果。附件中的 27B adapter 评测节拍约 69–73 分钟/seed，三种子串行约 3.5 小时，带 verifier 的新部署按实际节拍记账。预留这段复核时间优先于增加候选和训练设置。

**运行数量上限**为 A 一次追加训练，若进入 B 再做两次半轮训练。候选投影和 smoke 的定向修复走原运行职责。把计算留给可交付的模型与 Harness，最终以部署成功率、实际删掉的职责以及剩余运行成本回答两条主线的问题。

依据材料为随附《HarnessOPD 在 WebShop 与 ALFWorld 上的详细实现》第 4–7 节、附带实验结果表，以及该说明索引的 ALFWorld 27B 入口、formal 报告和 runtime champion。
