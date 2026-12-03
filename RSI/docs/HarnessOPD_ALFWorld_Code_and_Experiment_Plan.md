# ALFWorld HarnessOPD 代码改进与实验计划

**日期** 2026-11-27  
**审计基线** Capability_Evolution 的 `rsi-implementation` 分支，提交 `709e21af6ce27844db5c4d2758eca4fc5dc85f68`  
**实验记录** `alfworld_experiment_record_20261127.md`  
**执行范围** 优先修复 9B 的 8 卡训练与评测，再把通过验证的链路迁移到 27B。本文中的新字段和试验臂为实施建议，预算与阈值均为首轮设置。

## 1. 当前判断与实施顺序

| 9B 实验臂 | 134 题 final_test 成绩 | 目前能确认的内容 |
| --- | ---: | --- |
| 训练前 H0 | 20.71 ± 2.23% | 附件报告的裸模型成绩，4 个评测 seed |
| 训练前 H0 + guidance bank | 24.81 ± 1.87% | 附件报告的 guidance bank 运行时成绩，沿用当时的采样配对方式 |
| Only-OPD | 28.85 ± 3.11% | 该训练产物的 H0 成绩，teacher 实际输入待用正式作业源码核对 |
| T3am | 53.49 ± 0.86% | 该训练产物的 H0 成绩，相对旧裸模型为 +32.78pp |
| Only-RL | **66.67 ± 1.14%** | 当前最强 H0 训练基线，比 T3am 高 13.18pp |

三条训练臂使用同一个训练 seed 17 与三个评测 seed。附件的 −21.32pp 是四个分数的算术交互项，其中裸模型用了四个评测 seed。对 bank 的因果判断需要重新对齐 teacher 输入、动作随机流和训练预算。分支上的两处数据链路问题已用 toy rollout 复现。正式 r12b 和消融作业实际加载的文件仍要同启动记录核对。

| 优先级 | 改动 | 验收后进入 |
| --- | --- | --- |
| P0 | 修复决策前历史边界，让训练和审计共用同一套 teacher 打分 | 小批真实模型审计 |
| P1 | 对齐初始 LoRA、动作 seed、有效更新数与样本预算 | 9B 三臂约 10 步筛选 |
| P2 | 蒸馏经验证的动作纠正，单独控制辅助损失的归一和强度 | 9B 完整预算复验 |
| P3 | 复测 27B 的 champion 与转换 bank | 27B 小规模训练 |

最先交付 **P0 和 P1**。沿用 9B 当前的基础模型、LoRA r32/α64 和学习率 5e-6，先把数据链路对齐。首轮放大 27B 或增大旧 `alpha_adv` 都会增加定位成本。

## 2. 已定位的代码问题

### 2.1 8 卡训练走学生前缀，teacher 随学生 LoRA 更新

调用链为 `cli train → run_train → collect_rollouts → score_student_decision → backward_token_adv`。`harness_opd_adv_rl` 走 v2 sampled-action 评分，`MethodSpec.use_opd=False`，所以旧的 teacher fork 分支不会为 v2 行准备前缀。`collector.py` 省略 `teacher_prefix_token_ids`，评分函数进入 `student_prefix_fallback`。bank digest 会写入打分记录，即使 bank 没有参与这次前缀构造。分布式入口还传入 `teacher_policy=policy`，评分使用同一个学生模型对象上当时的 LoRA，配置的 `frozen_initial` 在此路径尚未落实。

本地复现用同一个 `8d1f0e01` bank 在 toy rollout 生成两条 v2 决策。两条 teacher 前缀与学生前缀逐 token 相同，teacher token coverage 同时为 1.0。正式作业若同版，原先的 gap 主要需要按同权重、同前缀重打分来解释。HF 的 KV-cache 生成和整段 teacher forcing 可产生数值差异，真实差异大小仍需从正式 9B batch 上测量。

[方法路由](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/training/joint.py#L54-L77) · [8 卡入口](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/training/service.py#L462-L491) · [collector](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/training/collector.py#L231-L287) · [前缀回退](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/opd/student_scoring.py#L121-L132)

### 2.2 teacher 审计的时间边界晚了一个事件

`MinimalLoop` 在采样前获取环境快照，执行动作并写入事件后才填 `public_event_end=len(events)`。`teacher_audit.py` 按这个边界切历史，teacher 前缀于是可能包含正在评分的动作及其观测。仓库里的空 bank 对照直接使用学生的原始 prompt，跳过了这一步。toy 复现中，空 bank 走相同的审计重建路径就能改变 prompt。改用真正的决策前边界后，空 bank 重建的 prompt 恢复为逐 token 一致。

9B 的 `delta_abs_mean=0.151`、27B veto audit 的 `0.2364` 和 `changed_view_rate=1.0` 都需要按新边界重算。27B 的原 champion 据附件有依赖 `finish_attempts` 的 reactive 提示，而审计里的 `TeacherForkRunner` 每个决策重新初始化组件并捕获第一次采样前缀。要测 reactive 提示，应在真实的 teacher 事件序列里保留前一次 veto 的状态，并单独统计首次尝试前和 veto 后的决策。

[运行时记录](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/runtime/loop.py#L406-L435) · [审计与旧空 bank 对照](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/opd/teacher_audit.py#L216-L294) · [teacher 组件初始化](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/opd/teacher.py#L150-L197)

### 2.3 相同任务与数值 seed 仍可能走不同训练轨迹

`_derive_actor_seed()` 使用 `campaign_id`，而它读取的 episode key 还间接依赖 bank digest。T3am 和 Only-RL 的训练 campaign、评测 campaign 各不相同。当前分支的相同任务、相同环境 seed 在不同 campaign 下产生了不同的 actor seed，toy 已复现。`cfg.seed` 也没有在 8 卡入口显式喂给 rank 0 的 LoRA A 初始化。rank 间广播保证本次作业内的初始张量一致，跨作业需共享初始化张量或显式初始化 seed 并核对 digest。

此外，`global_step` 当前每轮 rollout 都加一，真实 optimizer 更新有独立计数，续训还重置了本次进程的计数。当前 sampler 每批重新洗牌取任务，42 批 × 16 局只确定了采样配额。分支 manifest 的 `work_train` 有 664 题，需要看实际唯一题数才能说明覆盖。正式复验统一用“42 个 rollout batch”描述主预算，另记有效更新数。

[Actor seed 与 episode ID](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/runtime/loop.py#L127-L147) · [Seed 派生](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/runtime/loop.py#L473-L516) · [LoRA 初始化](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/training/lora.py#L78-L93) · [训练采样器](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/training/service.py#L126-L165) · [步号与 checkpoint](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/training/service.py#L781-L806)

## 3. P0 逐文件改法

### 3.1 固定决策前事件边界

**`src/rsi/runtime/loop.py` 与 `src/rsi/contracts/trace.py`**

1. 构造本次决策 `PublicView` 时就保存 `pre_sample_event_end`，它对应供 actor 使用的公开事件序列在完整 trace 里的切片边界。五处 `_record_decision()` 都传这个值。覆盖正常 tool call、正常 finish、解析错误、proposal veto、finish veto。
2. 让 trace 能区分新旧边界语义，例如在 `DecisionRecord.extra` 写 `public_prefix_boundary_version=pre_sample_v1`。v2 teacher 数据只接受明确语义或通过空 bank 前缀重建校验的记录。历史 trace 里有不同路由的事件，离线迁移须逐条验证 actor 原始 prompt。
3. 保持决策快照和前缀指向同一时刻。对 H0 空 bank，重建结果应和原始 `student_prompt_token_ids` 逐 token 一致。解析失败或 veto 的反馈可以出现在**下一次**采样的历史里。
4. 顺带核查 `opd/pipeline.py` 与 `teacher_audit.py` 中所有切片消费者。修正时间合同后补跑旧对齐损失的 smoke，检查另一条训练方法的输入行为。

```python
# runtime/loop.py 的关键改动示意
pre_sample_event_end = len(events)
view = PublicView(
    task=task,
    tool_catalog=catalog,
    history=tuple(events[:pre_sample_event_end]),
    remaining_action_budget=ledger.remaining_actions(),
)
view = composition.apply_before_model(view)
snapshot = self.env.snapshot()
sample, prompt_ids = self._sample_with_network_retry(view, ledger)

# 处理动作并按现有逻辑写入结果事件之后
# 各路由都把采样前缓存的 pre_sample_event_end 交给 _record_decision。
```

### 3.2 训练和审计共用 teacher 前缀与评分

**`src/rsi/opd/student_scoring.py`、`teacher_audit.py` 与 `training/collector.py`**

| 环节 | 实现要求 |
| --- | --- |
| 重建决策前视图 | 用经过验证的 `trace.events[:public_event_end]`、任务、当时的工具目录、同一个 `ContextPolicy` 和 tokenizer。存在影响渲染的额外公开状态时，记录它并通过重建校验。 |
| 生成两种前缀 | 在同一公开视图上构造 H0 与 H0 + bank。9B 的 guidance 用独立组件实例执行 `before_model`。该评分路径只执行可由公开前缀构造的指导。记录组件触发和最终前缀变化两个字段。 |
| 固定评分输入 | 两个前缀 teacher-force 同一组原始 `sampled_action_token_ids`。逐 token 检查长度、有限值、交集 mask。空 bank 控制也走此入口。 |
| 处理状态与缓存 | 9B 的 `_n_decisions` 只计数，文本规则从公开历史得出。可按 episode 初始化实例并按决策顺序执行。27B 的 reactive 状态要从真实的因果事件重放，或单独跑 teacher 真实轨迹以捕获 veto 后的前缀。 |
| 处理失败 | prefix 为空、长度异常或评分失败时标记来源，保留对应有效的 RL 行与官方 reward，将该行辅助 mask 置零。系统性错误按全局一致的分支终止作业。`alpha=0` 且关闭审计时跳过 teacher 评分。 |

建议抽成一个可复用入口，接收同一个 `DecisionRecord` 和决策前公开视图，返回 `plain/guided` 前缀 hash、pair logprobs、valid mask 和失败原因。把 `collector.py` 和 `teacher_audit.py` 都接到这个入口。审计只需要评分时，无需每个决策都跑完整 `TeacherForkRunner.run_branch()`。需要验证替代动作时才从快照 fork，按匹配预算运行。

**`src/rsi/training/service.py`、`training/lora.py` 及 v2 行 schema**

- 在 8 卡调用链上显式执行 `frozen_initial`。9B 首轮 teacher 是冻结 base，可复用同 GPU 权重，teacher 双前缀评分期间临时禁用 LoRA residual。先保存 LoRA 开关和模型 train/eval 状态，再在 `finally` 恢复，评分按 rank 串行执行。学生 rollout 与梯度计算均使用本轮学生 LoRA。若后续试验的 teacher 包含初始 adapter，应冻结该 adapter 的快照并打上独立 digest。
- 现有 `teacher_logprobs_on_student` 可以保存 guided 分数，新增配对的 plain 分数及 `teacher_snapshot_digest`、`plain_prefix_hash`、`guided_prefix_hash`、`teacher_status`。也可以在一层明确版本的配对评分结构里封装这些数据。更新 `PolicyGradientRowV2` 的读写与校验。旧 v2 行缺少配对分数时可用于环境优势回放，辅助项为零。有效位置由 mask 决定，缺失评分不得进入 logprob 差值。
- 先把 `opd.teacher_failure_policy`、`opd.min_teacher_token_coverage` 等已有配置接到实际 scorer 报告。若引入新字段，同时补上 `src/rsi/config.py` 的配置允许项和 CLI 参数传递。本阶段验收路径为正式使用的 8 卡分布式入口。若单进程和 panel-worker 分支暂未补齐 v2 行，让它们尽早报出能力限制。
- 明确区分近期观测与指导标签。teacher 前缀只读决策前的公开输入。官方 outcome、候选验证和任务进展只在 scorer 或训练侧做权重和标签计算。

### 3.3 把旧 gap 拆成可测的 bank 效应与数值差异

对同一决策、同一组动作 token，记录以下三项。$p_0$ 是冻结 teacher，$H_0$ 是空 bank 前缀，$H_B$ 是有 bank 的因果前缀。$\ell_{\mathrm{old}}$ 是真实学生生成时的 logprob。

$$
\begin{aligned}
d_{\mathrm{bank},t}
  &= \log p_0(y_t\mid H_B,y_{<t})-\log p_0(y_t\mid H_0,y_{<t})\\
d_{\mathrm{base},t}
  &= \log p_0(y_t\mid H_0,y_{<t})-\ell_{\mathrm{old},t}\\
d_{\mathrm{raw},t}
  &= d_{\mathrm{bank},t}+d_{\mathrm{base},t}
\end{aligned}
$$

训练用 `d_bank` 归因 bank。`d_base` 包含冻结 base 与当前学生的策略差异，以及生成和 teacher forcing 的数值差异，可用于诊断。另测冻结 teacher 在同一 H0 prefix 上重复评分的数值底噪。两次 teacher 打分使用相同 dtype、tokenizer 和 logprob 计算路径。记录指导导致的历史窗口变化。有必要区分文本语义与上下文挤占时，加入等长的占位 guidance 对照并匹配可见历史。

明确分母。`changed_view_rate` 用成功生成前缀的决策作分母，将“前缀变化”与“组件触发”分别统计。`scored_token_coverage` 用合格决策上的动作 mask 作分母。按真实解析后的动作类型、任务家族、episode 早中晚分桶，报告 signed mean、绝对值、正负占比和被 clip 的比例。teacher coverage 阈值只对评分合格的目标集合解释。

## 4. P1 配对、计数与数据可靠性

| 位置 | 修改 | 验收 |
| --- | --- | --- |
| `runtime/loop.py`、`evaluation/service.py`、`evaluation/parallel.py` | 增加独立于输出目录和 bank 的动作 seed 命名空间。用比较组 seed、任务 ID、episode seed、轨迹序号、决策序号和 attempt 派生。serial、torchrun、评测 worker 接收同一个定义。 | 改 campaign、输出目录或 bank digest 时，同一配对任务起始 actor seed 保持相同。实际动作可随策略变化。 |
| `training/service.py`、`training/lora.py` | 在 rank 0 用明确的初始化 seed 生成 LoRA 后广播，或让同一个训练 seed 的各臂从同一份初始化 adapter 起跑。固定基座与 tokenizer digest。 | 记录 `init_adapter_digest`，同训练 seed 各臂必须一致。 |
| `training/service.py`、`evaluation/task_resolver.py` | 使用冻结 `work_train` manifest 的任务 ID 生成一份有序 episode plan。短跑与正式跑分别固定 matched task 序列、环境 seed、分片和预算。 | 记录 plan digest、assigned/scored episodes、唯一 task 数及任务家族覆盖。 |
| `training/service.py`、`training/checkpoint.py` | 分别保存累计 `rollout_batch_index`、`optimizer_steps_done`、下一条 sampler 位置。加载时验证模型、初始 adapter、bank、目标及 sampler 的身份。将“有实际更新”与 `report.n_optimizer_steps` 对齐。 | 在固定 replay 上比较连续跑与中断续跑至同一位置的行序、seed、optimizer 状态与 adapter digest。 |
| `training/joint.py`、`training/backend.py` | zero-signal 判定使用最终 mask 与实际系数。区分“全局值未传入”和“全局值为零”，避免 global=0 时各 rank 回退到自己的有效 token 数。全局归约后统一做 skip。 | 全败、全胜、某 rank 无 teacher 行、所有 teacher mask 为零四类 fixture 均完成同步，RL 有效时可更新，双路无信号时不记步。 |
| `environments/alfworld_env.py` 与作业入口 | 训练作业显式设独立的 `RSI_ALFWORLD_OUT`。若同一作业可能并发重用任务或分叉落盘，产物进一步按 episode 隔离，并校验 scorer 读到的内容 digest。 | 共用数据挂载的两条作业对同一任务生成不同轨迹时，各自 scorer 读取自己的命令序列。 |

正式评测保留每个任务的 `score`、`terminated_reason`、`n_decisions`、命令数、task group 和 worker error。`task_error`、不可用 worker 和真正的环境失败分别计数，评测有效样本数需完整对齐。另记录训练和评测的实际预算。旧训练配置的 runtime `max_actions=48`，旧正式评测底配置为 `100`，环境 adapter 另有命令步数上限。分析步数膨胀时使用对应阶段生效的上限。复验中同一面板各臂共享这组参数。

[评测 worker](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/evaluation/parallel.py#L258-L325) · [环境轨迹产物](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/environments/alfworld_env.py#L398-L417) · [官方 scorer 读轨迹](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/environments/alfworld_env.py#L451-L489) · [评测底配置](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/configs/rsi_alfworld_react_9b_v3.yaml#L14-L34)

## 5. P2 让辅助训练集中在 bank 真能纠正的动作上

### 5.1 先验证方向，再扩覆盖面

9B guidance bank 有多条持续劝模型继续探索的规则。`history_len > 20 and "nothing changed" in tail or "still in" in tail` 中的 `still in` 会绕开长度条件。失败判断也在最近一串观测上搜关键词，却用“上一步失败”的措辞。先用当前状态的明确反馈、当前命令是否合法、同一命令是否重复和观测是否有进展做触发，记录每条规则的命中数量。ALFWorld 的 `state_digest()` 是命令前缀的 hash，新增命令就会改变它。判断停滞应看可见反馈、可见状态和最近命令序列。

| 目标决策 | 先审计什么 | 首轮如何给监督 |
| --- | --- | --- |
| 提前 `Finish` | 当前是否已获胜，是否为真实的 `Finish` 动作，有 bank 是否降低该动作的偏好 | ALFWorld 获胜时环境自动终止。对已验证的提前退出，使用方向一致的负反馈。分析 teacher 能否提供一个合法的替代命令。 |
| 失败后重复动作 | 最近一次失败或无进展是否明确，学生是否原样重试，替代动作是否在当前状态可执行 | 只对有证据的重复动作加反馈。对部分样本从同一个快照执行候选并用共同的后续 policy 验证。 |
| 合法但无效的探索 | 按任务家族查看成功所需关键交互，区分有价值的信息获取和空转 | 首轮记录失败类型与候选产出率。经过验证的目标积累起来后再扩到这个桶。 |

从每种目标状态抽一批配对样本，保留同一快照、可见状态、学生采样动作、teacher 候选、动作有效性、剩余预算和结果。遇到多步 recovery，给两条分支相同的后续策略、步数与 seed，记录终局 `won` 及可核查的进展事件。候选合法只证明可执行。衡量动作方向时同时报告被接受候选比例、同快照获胜差和重复动作下降。用 `parse_action()` 和工具参数归类，避免通过整段字符串寻找 `finish` 等子串。

首轮在当前 **on-policy** 动作上使用辅助优势。teacher 生成的替代动作可用于方向校验和覆盖分析。若后续加入替代动作的对比或模仿损失，使用单独的监督目标及配对的无 bank 候选对照，CISPO 仍消费具有真实 behavior logprob 的原始采样动作。

[9B guidance 条件](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/banks/alfworld_bank_adv_v1/components/predecision_guidance.py#L39-L90) · [获胜自动结束](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/environments/alfworld_env.py#L305-L324) · [ALFWorld replay digest](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/environments/alfworld_env.py#L326-L375)

### 5.2 分开归一和测量两条梯度

旧实现把环境 advantage 广播到每个有效 token。`action_mean` 先取有效 teacher gap 的动作均值，再除以有效 token 数分给动作内部各 token。如果一个动作有 40 个有效 token，mean gap 为 0.002，`alpha_adv=0.05`，每 token 的辅助系数约为 2.5e-6。相对 `A_R=0.3` 是约 8.3e-6 的系数比。梯度相对大小还受 token 梯度方向、CISPO ratio 和优化器状态影响。全胜或全败 batch 的中心化环境优势为零，应单列这种 batch。

建议在 `opd/advantage.py`、`training/hf_reference.py` 和分布式 normalizer 上实现清晰的两项损失。$L_R$ 继续用当前 Only-RL 的 CISPO 计算方式与有效动作 token 分母。$D_H$ 是通过验证且有有效辅助 token 的决策集合，$M_i$ 是该决策的有效 token 集合。$w_{it}$ 是原有的 stop-gradient CISPO ratio 权重，$\ell_{\theta,it}$ 是学生当前 logprob。

$$
L = L_R+\lambda L_H,\qquad
L_H = -\frac{1}{|D_H|}\sum_{i\in D_H}\frac{1}{|M_i|}
       \sum_{t\in M_i} w_{it}\,
       \operatorname{clip}(d_{\mathrm{bank},it},-c,c)\,\ell_{\theta,it}.
$$

- $D_H$ 为空时辅助项置零。将有效决策数和 RL 有效 token 数分别做全局归约。针对一条决策复用一次 student forward，合并两项后逐行 backward，延续现有的显存控制。
- 用 3–5 个固定 replay batch 单独测 $g_R$ 和 $g_H$。在 LoRA 参数上先跨 rank SUM，再测 clip 前的 $\|\lambda g_H\|/\|g_R\|$、cosine 和合并梯度。记录零梯度状态，避免计算无定义的比值或余弦。常规线上训练可以继续用合并后的单次 backward。
- 首轮在有 RL 信号的 replay batch 上，以辅助梯度约占 RL 梯度 **5%–10%** 作为保守标定起点，选择一个固定 $\lambda$ 供短跑。这个范围供 pilot 使用，后续以 dev 表现定档。环境优势全零的批次单列。首轮可预注册屏蔽该批的辅助更新以降低不稳定性，纯 teacher 能否稳定补足此类 batch 留给后续消融。
- 汇报每类规则的有效动作占比、teacher gap 方向、失败原因、动作长度分布和受影响的任务家族。若多数行为变化出现在通用 JSON 结构 token，可在验证过的 tokenizer offset 对齐后，只对语义动作字段施加辅助项。首轮以 token 合同完备为先。

[旧优势构造](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/opd/advantage.py#L69-L107) · [后端逐行更新和现有统计](https://github.com/ZijunSong/Capability_Evolution/blob/709e21af/RSI/src/rsi/training/hf_reference.py#L169-L280)

## 6. 实验计划与放行标准

### 6.1 审计和训练分四轮

| 实验 | 配置与资源 | 核心对照 | 放行条件 |
| --- | --- | --- | --- |
| E0 旧作业审计 | 无 GPU。读正式作业配置、源码指纹、train result、checkpoint 和逐题评测。 | 对齐 r12b T3am、Only-RL 与 Only-OPD 的有效更新、rollout 数和任务 ID。按失败类型复核 13.18pp。 | 得到可追溯的样本数、错误数和真实步号。现有 artifact 的来源未能确认时，报告为历史成绩。 |
| E1 代码与固定 batch 回放 | 先用 scripted toy，再用 9B 的 16–32 个 train episodes 或可验证的固定轨迹。先放少量 GPU 跑 teacher 审计，真实梯度检查复用 8 卡训练入口。 | 相同 adapter 和 optimizer 状态下，比较 A0 Only-RL、A1 RL + 空 bank、A2 RL + 真实 bank。 | A0/A1 行集、reward 和 normalizer 一致，更新在预先约定的数值容差内。真实 bank 在匹配前缀上有变化，分桶方向合理。teacher 失败时还能保留 RL 样本。 |
| E2 9B 约 10 步筛选 | 8 卡 × 2 局/rank。LoRA r32/α64，lr 5e-6，seed 17。固定 10 个 rollout batch。 | 同一个初始化、任务表、actor seed 和 outcome 目标。A2 使用经验证决策及 E1 定下的一个辅助权重。 | A2 的目标失败类型明显减少，dev 成功率有正向趋势，且截断率、infra error、更新跳过率和 GPU 成本有完整记录。 |
| E3 9B 完整对照 | 固定 42 个 rollout batch，每臂最多 672 个 assigned episodes。A0 和通过筛选的 A2，建议训练 seeds 17/29/43。A1 若在 E1/E2 已通过一致性，可减少后续资源。 | 在冻结的 `weight_dev` 上选候选并提前定稿，最终 H0 评测使用 134 题和 seeds 42/123/2024。 | 汇报 A2 − A0 的配对差与按任务组的区间，另报告各训练 seed 的结果和方差。只有预算可比且成功率能稳定超过 A0，才主张优于 Only-RL。 |

E2 的 dev 面板可先固定 96 题，按任务家族抽样并保存 task IDs。配对比较中报告在相同题目上 A2 独赢、A0 独赢和打平数。使用 bootstrap 时以任务组为采样单位，同一组的不同评测 seed 一起重采。评测 seed 衡量推理采样波动，训练 seed 反映训练重复性。最终结果同时给等 episode 配额下的成绩、有效更新数、实际环境动作数、teacher 额外推理和 GPU 小时。两臂的局长可能不同，环境交互预算可另画 success-rate versus environment-steps 曲线。

筛选阈值可在作业启动前定为 E2 的 A2 相比 A0 在同一 dev 面板上高至少 3pp，至少一项目标失败率下降，且训练中打满动作上限的比例最多上升 2pp。目标失败样本少时，先补一份固定的针对性验证面板，再决定是否扩预算。这些是短跑筛选阈值。E3 可预先约定至少两个训练 seed 上差值为正，三 seed 平均差为正，按任务组计算的配对区间下界也高于零。任务区间与训练 seed 波动分开解释。

**结果出来后的决策**

| 观察 | 下一步 |
| --- | --- |
| A1 与 A0 在同 batch 回放就出现差异 | 回到 P0/P1，检查 reward 行被过滤、normalizer 变化、采样 seed 或 optimizer state。 |
| bank 改了前缀与 logits，提前退出或反复失败的方向不改善 | 检查作用的动作类型和触发规则。收紧规则，使用同一快照的替代动作验证。 |
| 行为指标改善，整体成功率持平 | 看成功前的关键步骤是否增加、目标类型有多少剩余题可改善、其它家族是否退步。只改一个诊断出的规则或权重做下一轮。 |
| 整体胜率上升，GPU 开销也明显增加 | 在相同环境交互预算与相同 GPU 小时各给一组比较，确认收益实际来自哪里。 |
| A2 能稳定复现超越 A0 | 保留最简单的通过方案，再做逐条规则消融或迁移到 27B。 |

### 6.2 运行配置与命令模板

从 `configs/adv_pilot_20261122/alfworld_t3am_50step_r2.yaml` 派生三份配置，冻结 `episode_plan` 和初始化 adapter。A0 的辅助权重为零，`--bank empty`。A1 打开配对 scorer 和辅助损失，仍传 `--bank empty`。A2 使用同一权重和 scorer，`--bank banks/alfworld_bank_adv_v1`。三臂共用 `training.outcome_advantage=official`、`reference_beta=0` 和 rollout 上限，分别使用唯一的输出 campaign。用 `max_rollout_batches` 固定主预算，确认 optimizer 目标不会在达到约定的 rollout 预算前提前结束。

实现 P0/P1 并通过回归后，在已具备 ALFWorld 和 HF 依赖的作业环境中运行下列入口。变量由作业入口传入。每臂的训练 YAML 和评测 YAML 都需要指向已经验证的冻结 split。短跑评测 YAML 使用预先固定的 dev 任务子集。

```bash
cd Capability_Evolution/RSI
export PYTHONPATH="$PWD/src"
RSI_ALFWORLD_OUT="$rsi_train_artifacts" +  torchrun --standalone --nproc_per_node=8 -m rsi.cli train +  --config "$rsi_train_cfg" --bank "$rsi_bank_ref"

RSI_ALFWORLD_OUT="$rsi_eval_artifacts" +  RSI_POLICY_ADAPTER="$rsi_eval_adapter" +  RSI_POLICY_ADAPTER_RANK=32 RSI_POLICY_ADAPTER_ALPHA=64 +  python3 -m rsi.cli eval --config "$rsi_eval_cfg" +  --harness minimal --split weight_dev --seed 42
```

独立的输出目录能保留各臂的 adapter 和评测结果。所有臂使用相同的配对 seed 命名空间。按 `train_result.json` 和 checkpoint 里的身份选择 adapter，记录实际用于评测的 digest。

### 6.3 27B 的复跑顺序

1. 用修复后的 actor seed 机制重做 H0 vs 原 champion 的配对 confirm，可沿用计划中的 24 groups。保留成功、回退和打平的逐题结果。
2. 对同一组分层的 64 个任务，分别审计空 bank、原 champion、转换 bank。三臂共用决策前构造器与对照定义。分别报告 veto 前和真实 veto 后的评分、覆盖率和动作方向。27B 里 `"you have"`、`"picked up"` 等宽松关键词容易把部分进展读成完成，单独查这些命中。
3. 每个 audit 使用独立进程。跳过已有产物时同时匹配 code commit、bank digest、seed、任务数、panel digest、评分版本与时间边界版本。烟测和 formal 用不同输出目录。
4. 转换版在干净前缀上有独立的、方向正确的动作信号后，再以 9B 的 E1/E2 设计做短跑。沿用 27B 自己验证过的规则与对照，分别报告 runtime champion 的收益和训练后 H0 的收益。

## 7. 回归测试和日志清单

### 7.1 实现后应覆盖的回归用例

| 用例 | 验证内容 |
| --- | --- |
| 决策前边界 | 正常工具调用、finish、解析失败和两类 veto 都只看到采样前事件。空 bank 重建 H0 与原 prompt 逐 token 一致。 |
| 评分接线 | bank 注入可识别的 toy guidance 后，train 与 audit scorer 观察到相同的 guided token IDs。token coverage 高但没有前缀传入时能识别配置错误。 |
| 冻结 teacher | 修改学生 LoRA 后，固定前缀上的 teacher 分数保持稳定。teacher 评分异常后 LoRA 开关与模型模式正确恢复。 |
| 空 bank 与失败 | A0 与 A1 在相同 batch 上梯度和单步更新相同。teacher 超时、长度不符或非有限值只屏蔽辅助项，真实 reward 和 RL token 正常进入后端。 |
| 多 rank | 某个 rank 无有效辅助行，另一个 rank 有。验证 global denominator、skip 和 optimizer step 在各 rank 一致。覆盖全胜、全败两种中心化后无 outcome 的情况。 |
| 配对与续训 | 改 campaign 或 bank digest 不改配对 actor seed。续训从同一个 sampler 位置恢复，累计 rollout 和 optimizer step 分开核对。 |
| 行语义 | 原始 token IDs、有效 action mask 和 behavior logprob 一一对应。旧 v2 行缺少配对分数时能安全回放环境项。 |

仓库现有相关用例可在具备 torch/transformers 的开发环境里这样执行。上表属于需要补齐的行为场景，可优先加入已有用例附近。

```bash
cd Capability_Evolution/RSI
PYTHONPATH=src python -m pytest -q \
  tests/unit/test_opd_advantage.py \
  tests/unit/test_teacher_runtime_parity.py \
  tests/integration/test_training_updates.py
```

### 7.2 正式作业要留下什么

| 粒度 | 最小字段 |
| --- | --- |
| Run | 代码 commit 和实际源码 digest、生效 YAML、模型与 tokenizer digest、初始化 adapter digest、teacher snapshot 与 bank digest、seed 命名空间、episode plan digest、训练与评测上限 |
| Global batch | rollout index、有效更新累计数、assigned/scored/infra episodes、reward 均值、全胜/全败标记、RL token 数、有效辅助决策数、global skip 原因 |
| 固定 batch 梯度探针 | `norm_rl`、`norm_harness_before_weight`、`norm_harness_weighted`、`cosine`、clip 前后范数、一次更新的 adapter digest |
| 决策抽样 | task/episode/decision ID、actor seed、public prefix 边界与版本、plain/guided prefix hash、guidance 规则、采样动作类型、mask 长度、pair gap、拒绝原因 |
| 评测逐题 | task/group ID、seed、score、termination、命令数和决策数、错误类别、policy/adapter digest |

旧 `metrics_global.jsonl` 含多个 rank 对同一个全局 batch 的记录。全局 reward 列保留一份，局部列按同一次 attempt 和 rollout index 聚合。新日志可由 rank 0 写统一全局指标，各 rank 另写局部明细。正式评测同时输出原始逐题评测 JSON 和 summary，方便复核差异来自提前结束、耗尽预算还是任务家族。

### 7.3 优先从现有作业导出的材料

每个实验臂优先提供以下小文件，已有的 T3am 和 Only-RL 足够开启 E0。

1. 实际启动的完整命令、job attempt 与 resume 行、生效 YAML、代码 commit 或 `runtime/loop.py`、`training/collector.py`、`training/service.py`、`opd/student_scoring.py` 的文件 hash。
2. `train/train_result.json`、`train/step_0042/checkpoint.json`。若存在续跑，再带上恢复来源的 `checkpoint.json`。
3. `eval/eval_final_test_*.json` 的三份逐题文件。若文件体积较大，导出 task ID、group、seed、score、终止原因、步数和错误字段即可。
4. 如果完成路径还有疑问，追加最早 1–3 批所有 rank 的 `metrics_global.jsonl`、对应 decision dump 和启动日志。现阶段无需传模型权重。

本方案所依据的分支审计与 toy 复现已完成。正式作业的源码版本、通道各自的梯度大小，以及修复后能否超过 Only-RL，留给上述复核和配对实验验证。
