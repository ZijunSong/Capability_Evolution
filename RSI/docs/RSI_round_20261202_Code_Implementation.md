# RSI 轮次线（A 全量再迭代 / B1+B2 部分内化）代码实现记录

**日期**：2026-12-02
**依据文档**：`/mnt/songzijun/HarnessOPD_RSI_Code_and_Experiment_Plan.md`（下称"计划文档"）
**代码库**：`/mnt/songzijun/Capability_Evolution/RSI`
**本轮任务**：把计划文档第 6 节列出的全部代码改动落地（第 9 节执行顺序的第 1 步"跑通公共改动"），并补齐第 6 节末尾要求的回归测试。本文只记录代码实现，不含正式训练结果。

---

## 1. 实验目的（白话）

上一轮已经证明：把"进化出来的外挂 Harness"通过训练塞进模型（HarnessOPD），比只挂外挂更好。本轮计划做三件事：

- **A 线**：从已经训好的全量模型（M_F，134 题 72.89%）出发，再进化一轮、再训练一轮（42 步），看能不能继续涨分。
- **B1/B2 线**：从原始基座出发，把外挂里"能用公开信息判断的职责"一项一项拆出来训进模型，训完一项就删掉对应的外挂代码（21 步一轮，共两轮），最后交付"更聪明的模型 + 更小的外挂"。

要支撑这三条线，训练框架需要补一批公共能力：轮首冻结教师、学生/教师分开挂不同 bank、能力门控的老师项、训练漏斗指标、面板冻结与调度导出、以及只训不评的入口脚本。

## 2. 名词解释（白话）

- **M_F**：上一轮 27B harnessopd 臂训完 42 步的模型，adapter 在 `runs/harnessopd_adv_alfworld_1ep27b_harnessopd_r1/train/export`。
- **轮首冻结教师（frozen_round_start）**：训练开始时把"本轮起点 adapter"的权重拍一张只读快照；整个训练过程中，"老师打分"永远用这张快照（不会跟着学生一起变），学生自己继续更新。
- **residual（残余外挂）**：从完整外挂里删掉"已内化职责"后剩下的部分。训练时学生挂残余外挂跑，这样训练数据就是"删掉之后"的行为分布。
- **overlay（能力提示）**：只渲染"选中能力"的决策前提示文本的最小外挂。老师打分时对比"残余(plain)"和"残余+提示(guided)"的差别，这个差别就是训练信号。
- **finish_owner（finish 决策归属）**：把外挂里的完成闸门按"决策依据"拆成两块——(1) 公开信息就能看出"明显没做完"，(2) 证据不足需要核验。B1 只内化第 (1) 块。
- **能力门控 g_i**：老师项损失里，只对"该能力触发的前缀"计算差距项；没触发的样本老师项为零（但分母不变）。

## 3. 实现清单（对应计划文档第 6 节）

| # | 文件 | 改动 |
|---|---|---|
| 1 | `training/lora.py` | 轮首快照捕获/作用域切换/初始 adapter 严格加载 |
| 2 | `training/service.py` | harness_plan 路由、轮次身份锁、batch_start、episode_schedule、教师快照与身份预检、漏斗指标 |
| 3 | `providers/factory.py` | init_adapter 解析辅助 |
| 4 | `harness/` + `scripts/build_round_banks.py` | 三产物编译（完整/残余/overlay）+ FinishOwnerGate 模板 |
| 5 | `runtime/loop.py` | DecisionRecord 补 student_prompt_hash / residual_bank_digest / sampling_attempt |
| 6 | `training/collector.py` | teacher_overlay_bank、教师模式分派、能力元数据、公共上下文检查 |
| 7 | `opd/decision_scoring.py` | 能力触发判定、学生输入逐 token 对齐、preserves_public_context |
| 8 | `opd/records.py` | v2 行补 capability_applies / capability_id |
| 9 | `opd/advantage.py` | L_H 行级门控乘子 |
| 10 | `training/hf_reference.py` | 门控进入损失资格门 + 漏斗计数 |
| 11 | `training/joint.py` | 不改分母（全局归一保持） |
| 12 | `evolution/service.py` | 进化入口显式接收模型 adapter 与父 bank |
| 13 | `evaluation/service.py` | 期望 bank digest / 模型身份 / 任务集合核对 |
| 14 | `src/rsi/rounds/`（新模块） | 面板冻结、调度导出、探针、shadow replay、pair manifest |
| 15 | `scripts/entry_round_train_27B_16gpu_20261202_r1.sh` | 只训不评入口（formal eval 由阶段判定单独触发） |
| 16 | `configs/round_20261202/` | A / B1 / B2 三个派生配置 |
| 17 | 回归测试 ×4 | 轮首身份 / 前缀与作用域 / 可删性与信号 / 产物有效性 |

## 4. 关键设计决定

1. **教师快照捕获点**：LoRA 挂载 + 初始 adapter 加载 + 跨 rank 广播 + 一致性校验之后、optimizer 构建之前。快照存 CPU fp32，教师打分时按"存现值→载快照→关梯度打分→还原现值"作用域切换，退出时强制还原（try/finally）。
2. **空快照语义**：轮首是原始基座（B1）时允许空快照——教师打分等价于"关闭 LoRA 残差"（沿用旧 frozen_initial 行为）。
3. **能力触发判定**：overlay bank 的组件源码必须暴露模块级 `CAPABILITY_ID` 和 `capability_applies(view)`（纯函数，只读公开视图）。缺失即报错——这是把 WebShop"配置缺键死信号"事故的教训做进预检。
4. **plain 侧逐 token 对齐**：新 DecisionRecord 在 extra 里记录 `student_prompt_hash`；教师侧重建 plain 前缀后必须逐 token 等于记录值，不等 → 整对无效（覆盖"残余 bank 非空"场景，旧代码只对空 bank 校验）。
5. **公共上下文保护**：引导文本占 header 预算，会把 History 窗口挤小。`preserves_public_context` 校验 guided 渲染里必须包含 plain 渲染里的全部历史事件编号，挤掉 → 整对无效。
6. **分母不动**：能力门控只乘在 L_H 的分子行上；|D_H| 仍按全部有效配对决策计（先于门控），与 M2 家族门控同一语义。
7. **A 线也走 frozen_round_start**：学生加载 M_F，教师快照 = M_F；harness_plan 关闭时沿用 minimal 学生 + CLI 训练 bank（换成 T_A）。
8. **B2 调度续接**：`training.batch_start: 21` 让 episode 规格、种子、actor seed 的 batch_index 都从全局 batch 21 起算，实现"第二轮从全局 batch 21 开始计算种子和游标"。

## 5. 问题与解决记录（迭代追加）

### 迭代 1（2026-12-02，代码实现）

- 问题：`teacher_sync` 键在所有配置里存在但代码无消费者，纯文档键。解决：本轮让 `policy.teacher_sync: frozen_round_start` 成为真实开关（service.py 解析），旧值 `batch_snapshot`/`frozen_initial` 保持原行为不报错。
- 问题：引导文本挤占 header 预算导致 History 变小的风险真实存在（render_view 的 budget = max_chars − len(header) − 64）。解决：preserves_public_context 做文本级历史编号包含校验，失败整对无效并落盘原因。
- 问题：champion 组件实例读不到自己的 manifest，无法用 manifest 参数选 owner 模式。解决：按计划文档"优先在组件与 bank 层编译三份产物"，用编译期常量（模板替换）生成三个产品 bank，digest 天然区分。

### 迭代 2（2026-12-02，收口+回归测试，本节按时间顺序记当天问题）

1. **调度文件格式对不上（真 bug，发车前抓到）**：`export_episode_schedule` 导出的是"一行一个 step、内含 16 条 episodes"的格式，而 training/service.py 里的旧内联加载器按"一行一条 episode"读——B1/B2 一发车就会 KeyError。解决：删掉内联加载器，统一走 `rounds/schedule.load_episode_schedule`；缺 step 的检查收口成 `require_step` 助手（测试可测）。
2. **编译产物运行时 NameError（导入烟测没拦住）**：三个 owner-split 产物 bank 的钩子方法引用模块级 `OWNER_MODE` 常量，但模板只替换了类属性——`before_model`/`before_finish` 一进就被 composition 守卫吞成 component error，行为静默回退。根因是模板漏了两样东西：模块级 `OWNER_MODE` 常量 + 顶层 `from rsi.harness.component import FinishEffect, ...` 导入（champion 原文件有，模板重写时丢了）。烟测为什么没拦住：probe 只断言了模块级纯函数和类属性，没驱动任何钩子。解决：模板补常量与 import；烟测探针升级为真的驱动一次 `before_finish` 并断言模块级常量。教训：**导入成功 ≠ 行为正确，编译类产物烟测必须驱动到真实钩子路径**。
3. **shadow replay 特征读错键**：`apply_before_model` 把引导文本折进 `extra["appended_instructions"]`，shadow 读的是不存在的 `patched_view.append_instructions` → guidance_injection 恒 0。解决：改读 extra 键。
4. **P0 边界测试标签回归**：`build_decision_prefixes` 重构后，legacy 记录（无版本标记）错位重建的失败标签从 `legacy_boundary_unverified` 变成 `student_prompt_mismatch`（两者都拒绝、只是诊断标签变了）。解决：按记录血缘分流标签——legacy 记录保持 P0 §3.2 的旧标签，新记录报 `student_prompt_mismatch`。
5. **测试可用性重构（行为不变）**：service.py 的角色解析抽成模块级 `_resolve_round_plan`（单一事实源，run_train 调用它）；evaluation/service.py 的三个期望摘要核对抽成 `_ensure_expected_*` 助手。
6. **回归测试补齐（计划 §6 四类）**：`test_round_start_teacher.py`（轮首身份：快照捕获精确性/作用域内教师冻结跨优化步/退出位级还原/空快照=旧 frozen-base/角色解析五种拒绝）、`test_capability_pair_scope.py`（前缀与作用域：plain 逐 token 对齐演员输入/未触发 guided==plain/探针失败整对无效/采样边界后的事件不进判定/触发行 capability_applies=True/模块契约违规）、`test_finish_owner_split.py`（可删性与信号：full==champion 特征逐列相等/residual 摘除 clear_pending 职责零开销/overlay 只提示不拦截/aux 验证者信号真实消费/三种 OWNER_MODE 与模块契约）、`test_round_artifact_validity.py`（产物有效性：pair manifest 字段强制与防篡改/调度往返+缺步拒绝/面板组完整+互斥+确定性/eval 三重身份门/探针计数与 §4.1 选择提示/§8 矩阵序列化）。全量 103 用例通过（含原 gate 9 文件）。
7. **测试假设纠错两次**：toy 轨迹里工具交互记成 tool_call/finish 类事件（没有 tool_result 类）→ 所有 toy 决策都落在"过早 finish"触发区，未触发场景必须合成显式 success 的 tool_result 事件；空 plain bank 下重建即演员输入 → 合成决策的 `student_prompt_token_ids` 必须与合成事件渲染一致，否则按设计拒绝。
8. **入口脚本收尾**：`entry_round_train_27B_16gpu_20261202_r1.sh` 完成——沿用母脚本全部机制（依赖链/pytest 门/模型预拷贝/逐节点 /tmp 配置+断言/后端溯源探针/双节点屏障/torchrun 2×8/续训/训练健康检查），去掉 final eval；CLI bank 由 launch 配置解析（A 臂 `training.cli_bank: banks/alfworld_bank_adv_v1_27b` 已落进生成配置，B1/B2 回落到 `harness_plan.student_bank`）；训练健康检查新增漏斗断言（funnel_n_trigger>0、存在实际消费 aux 的更新）。
9. **驱动脚本补齐 evolve 子命令**：`run_round_pipeline.py` 文档里承诺的 evolve 落地——包装 `run_evolve`，显式接收 T_r bank / 内化 adapter / 父 bank，结果落盘 runs/round_20261202/。
10. **配置未知键注册（本线已知事故类的再次命中）**：五个新 training 键（`batch_start`/`episode_schedule`/`init_adapter`/`cli_bank`/`harness_plan`+`aux_capability_gated`）没进 `config.py` 的 KNOWN_TRAINING_KEYS，`load_config` 直接拒绝派生配置。解决：注册进已知键集合（与 11-30 事故 4 同类——新键必须连 runtime 且登记，不做静默忽略）。
11. **§6.5 链路端到端验证通过**：freeze-panels（真实 weight_dev 池 788 任务 → 176 冻结：48/32/96，按 ALFWorld 任务型分层、group 完整不拆）→ export-schedule（42 步 × 16/步，唯一任务数/repeat 统计落 sidecar）→ prepare-launch（占位符全解析、身份摘要齐备：bank digest/adapter sha256/schedule sha256/config sha256）→ evolve / probe / shadow / manifest 子命令就位 → train-only 入口断言对 roundA 配置干跑通过。

### 迭代 3（2026-12-03，§9.2 A 线进化发车准备）

按计划 §9 顺序推进实验：先排 A（M_F 上进化一次 → T_A 投影 → 42 步训练 → decision_dev 门槛 → final）。本迭代完成 A 线进化（搜索层）的发车准备。

**预算映射的关键决定（偏离记录）**：计划 §3.1 写的是"4 个候选、先 16 题筛选、第一名用 32 题补齐到 48、父 bank 同 48 题对照、最多 144 episode、复用相同身份 rollout"。核算发现 144 的算术**依赖跨阶段同身份 rollout 复用**（4×16 + 胜者+32 + 父 48 = 144），而代码里没有这个复用层——`evolution.exact_cache` 是个从未被消费的文档键（全库 grep 无 runtime 消费点），跨 panel 的 rollout 不会重用。照抄两阶段流程会花 176+ episode，超预算。采用**预算精确的替代映射**：单代（max_generations=1）× 2 候选，直接在完整冻结 search_dev 48 题上评——父 48 + 候选 2×48 = **恰好 144 episode**，父与候选同 48 题配对（§3.1 的选择指标原样保留），"筛选上限 4 个候选"作为上限遵守（2 ≤ 4）。用信息量换流程形状：直接 48 题比 16 题粗筛信息更多，每 episode 花得更值。此偏离已在本节记录。

**实现清单**：

| # | 文件 | 改动 |
|---|---|---|
| 1 | `contracts/task.py` | DATA_ROLES 登记 4 个轮次角色：search_dev / probe_dev / decision_dev（计划 §2.2 冻结面板）+ search_dev_smoke（烟测专用，只出现在 smoke manifest，与 search_dev 不同时声明——任务不得跨角色重复的校验规则不放行） |
| 2 | `evolution/service.py` | ① `suite.evolution_role` 为空 → 关闭独立 analysis pass（省 48 episode；packet 仍从 panel 遥测的 per-task steps 拿到真实动作/观察证据）；② adapter ref 解析对齐训练侧约定（相对 ref 走 `cfg.resolve_path`，修掉 `runs/runs/` 双重拼接——run_evolve 原来按 runs_root 相对解析，与 training/service.py 的 init_adapter 约定不一致） |
| 3 | `scripts/build_round_split_manifest.py` | 从 e1_alfworld_v2_confirm.json + 冻结面板 JSON 生成两个自校验 manifest：formal（search_dev 48 / probe_dev 32 / decision_dev 96，weight_dev 788→612——面板任务是"改挂角色"不是复制，严格不重复规则继续生效）+ smoke（search_dev_smoke = 48 题前 4 题）；面板与其他角色重叠即硬断言（计划 §2.2 身份核查）；digest 用 SplitManifest.digest() 计算，`data prepare` 冻结语义（不重生成）直接生效 |
| 4 | `scripts/make_round_evolve_configs_20261203.py` | 生成 formal / smoke 两个进化配置（母模板 = E1 的 rsi_alfworld_react_27b_v3.yaml）：campaign_id round_a_evolve_{,smoke_}27b_20261203_r1、seed 42（计划 §2.2"search_dev，seed 42"）、selection_role=search_dev、evolution_role=""、1 代 × 2 候选、policy_adapter=M_F export、parent_bank=banks/empty；**配置必须放 configs/ 顶层**（config_dir.name=="configs" 才把相对路径解析到 RSI_ROOT，放 configs/round_20261202/ 子目录会把 data/splits 解析到子目录下——第一版就踩了这个，接线烟测抓到） |
| 5 | `scripts/entry_round_evolve_alfworld_27B_8gpu_20261203_r1.sh` | 进化入口（ROUND_EVOLVE_MODE=formal|smoke）：沿用 E1 已验证的依赖预检块/模型预拷贝/configs 目录 runtime 副本/prepare+validate/LOAD_CACHE 预热（bwozi 修复）/RSI_PANEL_WORKERS=7+proposer cuda:7/流过滤；加轮次断言（selection_role、evolution_role 空、adapter/bank 引用、1 代 × 候选数、seed 42）和幂等跳过（已有完整 evolve_result.json 且 evaluated ≤ 上限则跳过）+ 尾部结构检查（generations ≥ 1、evaluated ≤ 上限、champion 落盘打印） |
| 6 | `scripts/submit_round_evolve_alfworld_27B_8gpu_20261203_r1.sh` | cml 提交（8 卡单节点、队列 2334、优先级 5、retry 2 次、P2 告警）；ROUND_EVOLVE_MODE 经 --env 注入 |

**烟测记录**（进程内接线烟测，无需 GPU）：两配置 load_config 通过、data validate 通过、search_dev=48 / search_dev_smoke=4 物化正确、角色互斥（formal 无 smoke 角色、反之亦然）、M_F adapter ref 解析到 adapter.pt、banks/empty 可加载、analysis 门控关闭判定正确。全量 13 文件回归门 103 用例通过（DATA_ROLES 扩展与 evolution service 改动后重跑）。

**无 rollout 复用层的事实**（记录给后续迭代）：`evolution.exact_cache` 是配置里存在但全库无消费点的文档键。若后续轮次要真正执行 §3.1 的 16→48 复用流程，需要先实现按 (bank digest, task_id, seed, policy digest) 键控的 rollout 记录缓存层——这是新基础设施，不在本轮预算映射内。

### 迭代 4（2026-12-03 凌晨，A 线进化 smoke 车事故链与修复）

smoke 车 attempt 1（t-20261203004043-lo4mw）在 evolve 阶段 0 候选失败，验尸揪出**两个代码缺陷 + 一个流程洞**，全部修复后以 r2（t-20261203035216-6koad）重提。

**事故 1：panel worker 测的是基座模型（身份谎言）。** `run_evolve` 只在 master 进程里显式 `load_policy_adapter`，而 `run_panel_mp` 的 worker 在各自进程里 `build_policy`——adapter 只从 `RSI_POLICY_ADAPTER` 环境变量加载，没人设它。结果：7 个 worker 全在评基座 27B，失败片段是基座模型的失败；worker 一致性检查（parallel.py）只查 worker 之间一致，查不出"全都错了"。**修复**：adapter 接线抽成 `_wire_policy_adapter_env`（config ref → 绝对路径 → 在 `build_policy` **之前**设 `RSI_POLICY_ADAPTER`），master 与 worker 走同一机制；env 已有不同值时拒绝（防静默遮蔽）；`_adapter_info` 记录 provenance（ref/resolved/loaded_via/master_policy_artifact）。

**事故 2：M_F 提议者格式退化（3/3 全被证据契约拒绝）。** RL 训过的 M_F 在"提议者角色"下输出退化为裸 flat-file 信封 `{path, content, entrypoint}`——hypothesis 空、无 evidence_refs，被 guide §4.3 证据契约拒收（`hypothesis too short; no failure_evidence_refs cited`），重试 3 次全灭 → `CANDIDATES_REPEATEDLY_INVALID` → 0 候选。先例早有（12-01 3b1bb/evimr 两辆 27B 自提议车同款裸信封）。**修复**：`SelfProposer.use_base_weights`（配置键 `evolution.proposer_policy: base`）——生成期间关掉同一 policy 对象上的 LoRA 残差（`set_lora_residual_enabled`，教师打分同款机制，零额外显存），try/finally 强制还原（同一对象还是串行路径的演员）。E1 的已验证提议者就是基座 27B，编辑是基座技能。

**事故 3（流程洞）：幂等跳过把坏结果当"已完成"，attempt 2 假绿。** attempt 1 的 CLI 在崩溃**前**已写 `evolve_result.json`（stopped_reason=MAX_GENERATIONS、evaluated=0、champion=null），入口 set -e 死在 evolve 行，没走到结构检查。attempt 2（平台自动重试）在 03:44 命中幂等跳过：`stopped_reason` 存在 + evaluated ≤ 上限 → 判"已完成"exit 0 → **job succeed，修复完全没被锻炼**。**修复**：幂等门与 post-run 检查都加 `evaluated ≥ 1`——0 候选的"完成搜索"是提议者坏了，不是合法的 §3.1 无冠军结局；毒结果改名归档（`evolve/_archive_attempt1_broken/`，不删，保血统）。另一处加固：入口对 evolve 管线 `set +e` 收 rc，post-run 以"结果完整性"判成败——完整搜索 champion=null 合法（打印 NO_CHAMPION 明确行），不完整才 fail。

**回归测试**：新增 `tests/unit/test_evolve_adapter_wiring.py` 8 用例（env 接线 5：config ref/绝对路径/空 ref 不动 env/拒绝遮蔽/幂等；proposer 开关 3：生成期关+还原/默认不关/失败也还原）。全量门 **231 绿**（原 223 + 8）。

**军规沉淀**：①编译产物烟测必须驱动真实钩子（迭代 2 军规①的进化层版本）——幂等跳过也是"钩子"，跳过条件必须验产物实质（evaluated≥1）而非只验字段存在；②`succeed≠有效` 再次命中（与 search_agent_latency 线同款）：job succeed 必须核对产物内容才算烟测通过；③给 worker 建 policy 的一切入口（panel/analysis/eval）都要从 env 拿 adapter，master 单独显式加载 = 身份谎言；④毒产物改名归档不删除。

**发车状态**：r2 = t-20261203035216-6koad（ROUND_EVOLVE_MODE=smoke，提交于 03:52，读取 ecee4b9+87db8ae 修复后代码）。smoke 绿 → 提交 formal（同脚本，不加 TAG）。

### 迭代 5（2026-12-03 上午，r2 验尸：两个修复被证实生效但瘦 packet 下提议者仍 3/3 拒收）

r2 排队到 ~07:50 后上车（前面是两辆 6h 的 A4 收官评测车）。跑出一次完整 attempt（08:33-08:40）后死于 post-run 门（修复③正确判死），平台重试 attempt 1（08:41 起）复现同样结局，**人为杀车止损**（结局确定性 0 候选，无可抢救状态，省 ~1.5h 8G）。

**验尸收获（好消息为主）**：
- **修复①（env adapter 接线）证实生效**：result JSON 的 `policy_adapter.loaded_via = "RSI_POLICY_ADAPTER env (...)"`、`master_policy_artifact kind='trained'`；父面板 4 题正常跑完（3 成功 + 1 budget_tools 失败），worker 全部带 M_F adapter。
- **修复②（base-weights 提议者）证实生效**：提议者输出跟着 packet 的失败类别走（`action_budget_guard.py`/`budget_sentinel.py`/`budget_guard.py`——对照 lo4mw 时 M_F 口径的 loop_* 文件名，行为完全不同）。
- **修复③（幂等/post-run `evaluated≥1` 门）证实生效**：attempt 0 的 evaluated=0 结果被幂等门 assert 拒绝（"stale/partial result found"），post-run 门判死，没有再出假绿。
- 新增地面真值：SelfProposer 每次尝试打印 200 字符原始输出预览（`[proposer] raw preview`），以后不用再靠验尸。

**残余根因（第三次失败的真因）**：base 口径提议者在**瘦 packet** 下依然 3/3 输出裸 flat-file 信封（不填 hypothesis/evidence_refs）。E1 的提议者能合规是因为它的 packet 富（analysis pass 开、失败证据多段）；smoke packet 只有 4 题 1 个失败片段，抽象的契约重述不足以让模型补全字段。注意：**裸信封 coercion 是个漏斗**——任何畸形输出都被统一成 `{path, content, entrypoint}` 再撞契约，所以光看拒绝信息分不清"格式退化"还是"截断"——这就是加 raw preview 的原因。

**修复（commit d77cada）**：契约拒收的 retry note 从抽象重述改为**携带字面缺失件**——完整信封 JSON 形状示例 + 具体机制示例 hypothesis + 从本 packet 失败片段里取的真实 task_id（"Copy an evidence ref VERBATIM … e.g. 'alfworld:train/…'"）。不改提示模板本体（E1 已验证），不改契约判定，纯引导层。

**毒结果归档**：`evolve/_archive_attempt1_broken/` 下两个 JSON（attempt1_proposer0candidates / attempt0_envFixed_still0candidates），血统齐全可追溯。

**军规新增**：⑤ 幂等跳过/完成判定验产物实质（evaluated≥1）是对的，但要意识到**平台重试会继承磁盘上的毒产物**——修完代码必须同时清/归档旧结果再重提，否则修复被幂等门短路；⑥ 裸信封 coercion 是漏斗，提议者失败必须看原始输出（raw preview），拒绝信息不可作定性依据；⑦ 杀确定性死车止损合理（0 候选结局无抢救价值），杀前先取 pod 日志（杀后 pod 404）。

**发车状态**：r3 = t-20261203090036-gjxdn（09:00 提交，读 d77cada）。若 r3 仍 3/3 拒收（即字面引导也无效），按 3 次未解决规则升级 .md 交用户决策（备选：提示模板加首尝试硬约束 / smoke 也开 analysis pass / 提议者换 API 模式）。

### 迭代 6（2026-12-03 上午，3 连败触发升级 + few-shot 修复，commit 4f28430）

r3 attempt0（09:25 止）仍 0 候选——字面 retry note 也无效。至此**三辆车 9/9 次提议者尝试全部裸信封**，按 CLAUDE.md 三次未解决规则升级：`/mnt/songzijun/RSI_roundA_evolve_proposer_contract_3strikes_升级决策.md`（证据链+已排除项+四个选项+推荐）。

**关键定性证据（解析器洗清嫌疑）**：`_coerce_flat_file_envelope` 只在"缺 `operation` 且有 `path`+`content`"时触发，而三辆车 9/9 次命中 normalize 标记 → 模型真实输出就是 `{path, content, entrypoint}` 裸信封（非完整信封被解析错、非截断——max_new_tokens=4096，输出 2777-3869 字符）。同时查实：retry_notes 确实注入 prompt（tpl+notes+packet+skeleton）；证据契约 11-07 已存在而 E1 提议者合规过（bank manifest 本就不落 hypothesis 字段，E1 合规性未被推翻）——结构差异指向 packet 瘦（smoke 4 题 1 失败片段 vs E1 富 packet）。

**修复（选项 A，few-shot beats schema）**：提示骨架后追加**完整合规输出示例**，且示例与 packet 亲缘——evidence_refs 槽位直接注入本 packet 的真实失败 task_id（照抄即合规，杜绝虚构引用）、机制句用本 packet 主导失败类别开头。新增 2 用例（有失败片段注入真 id/无片段回退占位符），回归门 **233 绿**。

**军规新增**：⑧ few-shot beats schema——对自提议者，完整输出示例（带 packet 真实 id）比 schema 重述+重试留言都有效得多；⑨ 提议者失败定性必须先排除解析器（看 normalize 标记是否命中+触发条件），再谈模型行为。

**r3 已杀**（同一 prompt 重跑只剩确认价值）；r4 = t-20261203094317-o9oyu（09:43 提交，读 4f28430）。**r4 仍败则停手等用户决策**（选项 B/C/D 见升级文档）。

### 迭代 7（2026-12-03 上午，用户拍板：第二轮进化回 E1 完全相同方式，commit c2703f4）

用户指示："能否先用第一轮 Harness 自进化相同的方式推进？要不然很难说是一个连贯的 RSI 过程。" 该指示覆盖了计划 §3.1 的预算映射偏离——连贯性优先于 144 episode 精确预算。

**E1-way 配置（commit c2703f4）**：以 E1 母配置 `rsi_alfworld_react_27b_v3.yaml` 为底，**只改两处语义**——①`policy_adapter = M_F export`（第二轮的本质：进化对象从基座换成第一轮训练产物）；②`proposer_policy: base`（忠实复刻 E1 `proposer_policy: current` 在"无 adapter"时的实际状态=基座权重做提议者；M_F 口径已被三辆 smoke 车证实格式退化）。其余全部 E1 原样：**analysis pass ON**（evolution_role=work_train，packet 带真实失败窗口——这正是 E1 提议者能合规的条件，也顺带化解了三次烟测失败的根因）、**harness_select 全面板**（662）、8 代×2 候选、caps 16/24、plateau_patience 3、seed_mode=empty_each_round、bank_only。轮次冻结 manifest 保留（§2.2 的 probe_dev/decision_dev 角色供下游门槛）。few-shot 示例修复保留在 prompt 里（双保险）。

**E1 实测画像**（runs/e1_alfworld_27b_r5 地面真值）：4 代 plateau 收敛、8 次候选面板评测、**champion 第一代就产出**、~6.6k episode（parent 662 + analysis 664 + 8×662），一夜级。

**smoke 变体**：selection 与 analysis 都用 4 题 smoke 角色（analysis 同路径但不跑 664 题——E1-way formal 的 analysis 是全量 work_train，smoke 跑全量要 2-3h）、1 代×1 候选、caps=1。

**r4 已杀**（thin-packet few-shot 判定已无决策价值）；旧结果归档；233 门绿。**E1-way smoke r5 = t-20261203095850-bdo2x**（09:58 提交）。smoke 绿 → E1-way formal（预计一夜级，plateau 自动停）。

### 迭代 8（2026-12-03 中午，r5 验尸：时间线证据推翻"E1 提议者合规"前提 → e1_salvage 契约模式）

r5 平台两次 attempt 全部 0 候选（attempt0 = CANDIDATES_REPEATEDLY_INVALID，attempt1 = MAX_GENERATIONS；毒产物归档 `_archive_r5_e1way_doom/`）。**analysis ON + few-shot + base 口径三重条件下提议者 6/6 裸信封被契约拒收**——E1-way smoke 的全部增量都无效。

**决定性取证（改写整个问题的定性）**：
1. `runs/e1_alfworld_27b_r5/evolve/evolve_result.json` 与 `candidates/` 的 mtime = **11-05 19:53**；
2. PR-04 证据契约 commit 0c6830f = **11-07 17:55** —— **E1 跑在契约存在之前两天**；
3. coercion 漏斗 dc4b2c9 = 11-03，早于 E1；
4. `git diff 0c6830f HEAD -- src/rsi/evolution/proposer.py`：prompt 骨架自 E1 以来一字未改（diff 只含 12-03 新增的 few-shot/toggle/preview）；
5. E1 gen0 packet 其实也只有 6 个失败片段（env_done×4 + finish×2）——"富 packet"假说同样不成立。

**结论**：E1 的提议者（同样的基座 27B）输出的同样是裸 flat-file 信封，漏斗把它打捞成 `hypothesis=""` 的合法候选直接评测——当时没有契约拒它。**12/12 裸信封不是格式退化，是模型一贯输出形态；变化的是 11-07 加进的契约**。迭代 5/6/7 里"packet 瘦导致不合规"的因果链全部作废，few-shot 修复注定无效。

**修复（e1_salvage 模式）**：`evolution.evidence_contract` ∈ {enforce（默认，不变）, e1_salvage}。e1_salvage = E1 的实际机制：裸信封照常打捞进物化，**provenance 盖章**（`evidence_contract=e1_salvage` + `salvage_problems`）进组件 manifest → 银行 manifest → 训练侧可追溯；**不捏造任何字段**（hypothesis 保持模型原样可为空）；面板评测 = 唯一质量过滤，与 E1 完全一致。组件 manifest 只有带 id 时才盖章（空 manifest_patch 会破坏 ComponentManifest.from_json）；salvage 事件进 evolve_result history。用户"第一轮相同的方式"的指示恰好就是解法——E1 实际协议里从来没有 prose 门。升级文档第 7 节已更新终局（选项 B 的"自动补字段"本质上就是 E1 的实际行为，e1_salvage 连字段都不补、更忠实）。

**实现**：EvolutionSearch `evidence_contract` 参数（非法值 ValueError）+ `stamped_e1_salvage_patch`（frozen dataclass 用 replace 返新对象）+ service 接线与结果 JSON 留痕 + maker 两个配置都设 e1_salvage + 入口断言。7 新用例；**门 240 绿**（233+7）。r5 已杀（attempt2 重试注定同结局）；旧毒产物已归档。

**r6 = t-20261203112317-kl2hx（11:23 提交）→ succeed，产物实质全绿**：evaluated=1（裸信封被打捞、物化、上面板）；salvage 事件 provenance_stamped=true；selection=NO_SUPPORTED_IMPROVEMENT（候选真实评了、输给 parent 基线=**合法无冠军**，4 题空 bank smoke 无提升空间属预期）；盖章耐久验证=候选 bank manifest 里 `provenance.evidence_contract=e1_salvage` + `salvage_problems` 完整、hypothesis 诚实为空；组件名 budget_guard 跟着 packet 失败证据走。post-run 门放行（evaluated≥1）。

**E1-way formal = t-20261203115212-dk53w（11:52 提交，无 TAG）**：全 E1 协议（parent 662 + analysis 664 + ≤16×662，8 代×2 候选，plateau 自动停，E1 实测 ~6.6k episode 一夜级）+ M_F adapter + base 提议者 + e1_salvage。预期产出 champion bank → T_A 投影 → 42 步训练。

### 迭代 9（2026-12-03 下午，用户指示扩展为 (9B,27B)×(ALFWorld,WebShop) 四组并行，commit d973c5d）

用户确认 dk53w 是 **27B×ALFWorld**（不是 9B）后指示："那就并行发起下（9B,27B）*（ALFWorld,WebShop）的四组任务"。四组矩阵 = 同一套 E1-way 协议按**各组合自己的 E1 实况**实例化：

| 组合 | 母配置 | M_F adapter（已验证存在） | 面板 | seed | 预算画像 |
|---|---|---|---|---|---|
| 27B×ALFWorld | rsi_alfworld_react_27b_v3 | …alfworld_1ep27b…（dk53w 在跑） | 轮次冻结 662/664 | 42 | 一夜级（E1 实测 ~6.6k ep） |
| 9B×ALFWorld | rsi_alfworld_react_9b_v3 | …alfworld_1ep9b…（94MB） | 同 27B（面板与模型无关，跨尺度可比） | 42 | 一夜级 |
| 9B×WebShop | rsi_webshop_react_9b_v3 | …webshop_v1_s17_t3am_1ep_fresh（94MB） | e1_webshop_9b.json 12+12 | **17** | 小时级（12+12+≤16×12） |
| 27B×WebShop | rsi_webshop_react_27b_v3 | …webshop_27b_s17_t3am_1ep（247MB） | 同上（r12 27B 当年就用这份文件） | **17** | 小时级 |

**关键发现（避免队列里才炸）**：①WebShop 母配置的 `webshop_v3_frozen.json` 引用是**死的**（文件不存在）——E1 入口脚本当年就是 override 成 `data/splits/e1_webshop_9b.json`（12 work_train + 12 harness_select 官方人工目标）跑的，r12 27B 也在用这份；本轮照抄。②WebShop seed=17（E1 s17 实况）：plan §2.2 的轮次面板只覆盖 ALFWorld，WebShop 无轮次种子条款，E1-way 按组合自己的 E1 协议取母配置 seed；ALFWorld 两臂保持 42（§2.2 不变量）。③adapter 大小可辨模型尺寸：94MB=9B LoRA、247MB=27B LoRA。

**实现**：maker 重构为 COMBOS 表（--combo 可选，alfworld27b 保持旧文件名零 diff——dk53w 所读版本未动）；6 份新配置（formal+smoke × 3 组合）+ 3 入口（ALFWorld 9B = 27B 已验证脚本换模型/adapter/campaign；WebShop ×2 = **r12 已验证依赖链**（链内 torch 重钉/cleantext tgz/spacy tgz/web_agent_site 解包/search_engine+data 符号链接/JVM）+ round-A 机械（E1-way 断言/幂等 evaluated≥1/post-run 门/RSI_WEBSHOP_FULL_ALLOW/OPENAI_API_KEY 占位符））+ 3 提交脚本。接线烟测全绿：6 配置 load_config + 角色存在于面板 + **e1_webshop_9b.json digest 重算 = 11-06 存储值（4a46047d，无漂移）**；门 240 绿。

**发车**：三辆 smoke 并行提交（16:15，队列 2334 优先级 5）——9B×ALFWorld = t-20261203161539-**maawa**、9B×WebShop = t-20261203161540-**xbfin**、27B×WebShop = t-20261203161542-**fxuy9**；dk53w 继续跑。smoke 绿 → 各组合 formal（WebShop formal 小时级，可当日收）。

### 迭代 10（2026-12-03 下午，两辆 WebShop smoke r1 秒死验尸+修复，commit dcc3a3a）

**xbfin/fxuy9 三次 attempt 全部 ~40 秒死**（16:18:01 pod 日志实锤：`ModuleNotFoundError: No module named 'torch'`），retryTimes=2 烧尽即 failed。**根因是我加的"提前 GPU 门"加错了位置**：webshop 入口的 `import torch as _t0` 落在 need-loop pip 守卫**之前**——而新节点出厂不带 torch（E1/E0 脚本的 need-loop 之所以存在就是这个原因）。ALFWorld 入口顺序正确（need-loop 先装再 import），所以 maawa/dk53w 无恙——**同一次"加固"在不同文件里一好一坏**。

**修复**：恢复 E1 顺序——need-loop（缺则装 torch==2.10.0/transformers==5.17.0）→ ≥8 GPU 门 → webshop `--ignore-installed` 链（链内再重钉，4uavu 双保险）。本地 import 顺序烟测：块走到 GPU 门才停（本机无 8 卡，预期 FATAL），无 import 崩溃。**军规⑬：给入口脚本加"前置检查"时，前置检查自身依赖的模块必须晚于安装守卫——把 E1 的 need-loop 顺序当承重墙，不许重排**。

**重提**：r2 = 9B×WebShop t-20261203162509-**m52en**、27B×WebShop t-20261203162510-**fplj0**（16:25，TAG=r2）；监视器 v2（b753lqse0）覆盖 dk53w + maawa + 两辆 r2。

### 迭代 11（2026-12-03 傍晚，9B×ALFWorld smoke 实质全绿 → formal xiofa 上车）

maawa = succeed 后按军规核产物实质：**evaluated=1**（裸信封打捞→物化→面板全链通）、salvage 事件 stamped=true、adapter loaded_via=RSI_POLICY_ADAPTER env、selection=NO_SUPPORTED_IMPROVEMENT（候选 858bbbc9 真实评了输给 parent=合法无冠军，4 题空 bank smoke 预期）；**盖章耐久**：候选 bank manifest 里 completion_gate 组件带 `evidence_contract=e1_salvage`+salvage_problems、hypothesis 诚实为空——与 27B r6 smoke 同款绿色形态（组件名跟 packet 失败证据走 = 9B 基座口径提议者行为正常）。

**9B×ALFWorld formal = t-20261203164622-**xiofa**（16:46 提交，无 TAG，一夜级）**。监视器 v3（bq8psdy19）覆盖 dk53w + m52en + fplj0 + xiofa。

### 迭代 12（2026-12-03 傍晚，9B×WebShop smoke r2 实质全绿 → formal o4fp2 上车，WebShop 域链路打通）

m52en = succeed 后核实质：evaluated=1、salvage stamped=true、adapter env 接线、selection=NO_SUPPORTED_IMPROVEMENT（候选 08653116 合法无冠军）、**盖章耐久**（候选 bank manifest 里 verify_and_plan 组件带 `evidence_contract=e1_salvage`、hypothesis 诚实空）——组件名跟 WebShop packet 失败证据走。**r12 依赖链 + round-A 机械在 WebShop 域全链路验证通过**。

**9B×WebShop formal = t-20261203165207-**o4fp2**（16:52 提交，无 TAG，小时级）**。监视器 v4（b1tcx87g7）覆盖 dk53w + fplj0（27B WS smoke 在跑）+ xiofa + o4fp2。

### 迭代 13（2026-12-03 傍晚，fplj0 实质绿 → 27B×WebShop formal kalzl 上车 = 矩阵四 formal 全在轨）

fplj0 = succeed 后核实质：evaluated=1、salvage stamped=true、adapter env 接线、候选 600fc358（constraint_guard 组件）合法无冠军、盖章耐久进候选 bank manifest（hypothesis 诚实空）。**至此矩阵四组合 smoke 全部实质绿**。

**27B×WebShop formal = t-20261203165748-**kalzl**（16:57 提交，无 TAG，小时级）**。监视器 v5（b41wma4q8）只盯四辆 formal：dk53w（27B ALF）+ xiofa（9B ALF）+ o4fp2（9B WS）+ kalzl（27B WS）。

### 迭代 14（2026-12-03 晚，首个 formal 终局：o4fp2 完整搜索、合法无冠军）

**9B×WebShop formal（o4fp2）= succeed，完整搜索结束：stopped_reason=PLATEAU（3 代 plateau_patience 停机）、evaluated=6（cap 16 未触顶）、champion=None。** 实质核验：7 个候选 bank 全部带 `evidence_contract=e1_salvage` 耐久章（组件名七代各异：action_validator/plan_validator/product_id_extractor/constraint_verifier/action_tracker/iteration_guide/convergence_guard——搜索健康非退化）；结果 JSON 顶层 `/evidence_contract=e1_salvage`（此前误查不存在的 provenance 子块——**e1_salvage 章在 evolve_result.json 顶层**）；adapter env 接线在案。每代候选均真实上面板、均输给 parent 基线（NO_SUPPORTED_IMPROVEMENT，tolerance=0.01）。

**科学定性**：M_F（已内化第一轮 harnessopd 训练）做进化对象、空 bank 起步，在 12+12 官方门禁面板上三代找不到超越基线 ±1% 的候选——与"第一轮训练已把进化层能提的东西内化"的假说一致（E1 时代同面板同基座**有过 champion**；变化的是起点从基座换成了 M_F）。**下游影响：webshop9b 无 champion → 无 T_A → 该组合无 round-A 训练臂**；no-champion 本身即该组合 round-2 进化层的正式结论（formal artifact）。三组合剩余 formal（dk53w/xiofa/kalzl）继续在轨。

### 迭代 15（2026-12-03 晚，kalzl 收口 = WebShop 域双组合以"无改进空间"正式结题）

**27B×WebShop formal（kalzl）= succeed，与 o4fp2 完全同构：stopped_reason=PLATEAU（3 代）、evaluated=6/cap16、champion=None**；结果 JSON 顶层 `/evidence_contract=e1_salvage`、adapter env 接线在案、6 个候选 bank 全带耐久章（constraint_verifier/constraint_validator/constraint_tracker×4——27B 提议跟着自身 packet 失败证据走，比 9B 的七名各异更集中但同样是真实多样提案），每代真实上面板均输 parent（tolerance=0.01）。

**WebShop 域总结论（两组合 formal artifact）**：M_F 起点在 12+12 官方门禁面板上三代均无超越基线 ±1% 的候选——round-2 进化层对 WebShop 无供货，无 T_A、无 round-A 训练臂。与 E1 对照（同面板同基座当年有 champion）指向同一解释：第一轮 harnessopd 训练已内化该面板上进化层能提的改进。**矩阵剩 ALFWorld 两辆 formal（dk53w 27B / xiofa 9B，一夜级）在轨。**

### 迭代 16（2026-12-04 凌晨，dk53w/xiofa 双硬挂验尸 + 三级看门狗加固 + r2 重提）

**事故**：两辆 ALFWorld formal 硬挂死——dk53w（27B）17:33 冻结于父面板 566/662（85%，gpu2-6 各剩 7-28 题），xiofa（9B）18:38 冻结于父面板 662/662 刚完成、analysis 面板刚起步（2 条任务加载行后静默）。冻结前吞吐均正常（dk53w ~113 eps/h、xiofa ~196 eps/h）。**远程取证链**：①GPU 每 10 分钟采样时间线显示面板期 7 卡满载 → 冻结点起恰好 1 卡 ~10-17% 低活跃、其余 7 卡归零、持续 4-5 小时；②冻结后日志零字节，无报错/Traceback/propose/packet/candidate（两车都没进提议阶段）；③episode 看门狗（90min 硬杀）未开火、ProcessPoolExecutor 的 BrokenProcessPool（kygt9 修复）未触发 → 卡点在**看门狗覆盖不到的 episode 间隙区**（provider 加载/环境构建/策略装载），且既有看门狗的 STALL 行不含入口过滤器关键词——就算开火了在流日志里也看不见；④平台无 exec 通道，dmesg 拉不到，无法对卡死进程 py-spy 定罪。**用户拍板：杀车+加固+重提 r2**。

**加固（commit 40bef11，三级）**：①worker 级间隙看门狗（parallel.py）：daemon 线程盯"最后一个 assignment 完成"的时间戳，静默超 `RSI_PANEL_WORKER_STALL_MINUTES`（默认 30min，0=关）即 `os._exit(70)` 响死 worker（→BrokenProcessPool 响败）；死线在重 import/策略装载**之前**武装，skipped/success/error 三条完成路径都刷新；STALL 行刻意带 `panel_worker` 令牌过入口过滤器。②master 级 payload 超时：`RSI_PANEL_PAYLOAD_TIMEOUT_MINUTES`（默认 480min，按 27B 95 题/批 ~6h 最坏健康值定）封顶整个面板，超时 `os._exit(70)`（不能 raise——executor 的 atexit join 会在卡死子进程上永久阻塞）。③四个入口脚本流过滤器加 `watchdog`/`STALL` 关键词。**军规⑭：看门狗/报警的日志行必须自带能通过入口流过滤器的关键词，否则响了也看不见**。**军规⑮：run_in_background 的长 pytest 管道（`| grep`）输出全缓冲到退出才落盘，中途 tail 永远是空的——要中途可读就写文件**。

**验证与重提**：门禁 288 passed + 6 新测试；12 failed 全数定性为 `ModuleNotFoundError: appworld`（本机无引擎，环境性，与加固无关）。两辆 smoke 旧产物归档至 `runs/_archive_r1_smokes_pre_watchdog_20261204/`（幂等门会吞旧结果——归档不删）后双 smoke 重提（jmdgt 9B / mvb04 27B，TAG=r2）；绿后重提两 formal（同 cid，磁盘干净无 evolve_result，任务顺序同 seed 复现——若卡点任务特异，r2 会在同位置被新看门狗 30min 内响败，失败证据即卡点定位）。

### 迭代 17（2026-12-04 上午，重大误诊修正：xiofa"硬挂"实为 11h 串行 analysis 静默磨题；r3 四件套修复）

**r2 重提后 9B formal（rj7qp）在父面板完成点（10:11:06，7 worker × 94/95=662 全齐）复现 xiofa 同款签名（2 条尾部 cache-hit 后静默）→ 逐字确定性复现。** 代码追踪找到结构性事实：`run_eval` 的并行路由条件是 `workers>=2 and policy is None`（evaluation/service.py），而 `analysis_runner` 注入的是 **master 自建 policy 对象** → **analysis 面板走串行路径在 master 进程逐题跑**；且 r2 三级看门狗全部住在并行路径/episode 内部，master 串行路径零覆盖。

**然后证据反转**：杀车前先固化 pod 日志（军规：取证再杀），随后发现 9B formal cid 目录里有 05:42/06:34 写入的 gen0 候选 bank（c2388370）与 `evolve/archive/runtime_archive.jsonl` 条目（**status=legal、macro=0.3973、带 scores**）——早于 r2 发车（08:21）。核对 xiofa describe：runTime=52805s（16:46→**07:26 被杀时仍在运行**）。**时间线复原：xiofa 从未挂死**——父面板（16:46→18:38）→ 664 题串行 analysis **静默磨 ~11h**（每小时仅偶尔 cache-hit 行）→ 05:42 完成 analysis+提议 gen0 → 05:42-06:34 候选评测（legal）→ 06:35 提议 gen1 → 07:26 被我们当挂死杀掉。**rj7qp 是同一磨题段被杀（杀时仅进行 24 分钟）**；to5bk（27B）被杀时父面板健康在跑，但其后续同样会进入该磨题段。

**根因（E1-way 复用的真实 divergence）**：E1 时代 `work_train` 池 = provider 默认 `dev_pool[:64]`（task_providers.py:326）→ E1 的 analysis pass 每代 64 题串行，一夜可承受；冻结面板时代 `evolution_role: work_train` 解析到权威 manifest 的 **664 题** → 每代 664 题串行 ≈ 11h（9B）~22h（27B），8 代不可行，且日志上与硬挂死无法区分。**dk53w（27B）仍是真卡**：面板中途 566/662 停止产出、单卡 10-17% SM 持续数小时——卡点=episode 间隙/环境构建区（r2 worker 看门狗+r3 loop.py 修序已覆盖）。

**修复（commit a3490e5，r3 四件套）**：①`analysis_runner` 给 analysis 池加 E1 几何上限（`RSI_ANALYSIS_MAX_TASKS`，默认 64=单域 64 题/代）——可行性修复的主件；②串行 `run_panel` 每题完成打一条 `[serial-panel] done ...` 可见性行（**两次误诊的直接根源就是串行阶段零 stdout**），入口过滤器四脚本加 `serial-panel` 令牌；③串行路径 per-task 看门狗（`RSI_PANEL_TASK_WATCHDOG_MINUTES` 默认 100min，os._exit(70)，覆盖 adapter 构建→env.reset→episode 全段，真卡死响败）；④loop.py 的 episode 看门狗武装点提到 `tool_catalog()/env.reset()` **之前**（原在 reset 后——环境构建区盲区正是 dk53w 卡点类）。单元门 267 全绿。

**军规⑯：日志静默 ≠ 挂死**。串行阶段零输出是常态；定性"挂死"前必须先算该阶段的健康最坏耗时（题数×单题耗时），并用**产物 mtime 时间线**（candidates/、archive/ 写入点）与 job runTime 交叉验证活性——xiofa 的候选 bank mtime 是唯一能推翻误诊的证据。**杀车前先固化 pod 日志与产物清单**（本次正是杀前取证使反转有据可查）。

**r3 重提**：xiofa 孤儿产物整目录归档 `runs/_archive_xiofa_r1_e1way_gen0_alive_at_kill_20261204/`（含 gen0 legal 候选=管线在 formal 配置下端到端跑通的实证）；r2 双 smoke 产物归档 `_archive_r2_smoke{9b,27b}pre_r3_20261204/`；r3 双 smoke = bgsu7（9B）/gt3yj（27B），10:45 提交，绿后同 cid 重提 formal r3（预期：analysis 段 ~70min/代可见推进、总时长从不可行的 4-5 天降回一夜~一天级、真卡死 30-100min 内响败）。

**r3 双 smoke 收口（11:45）**：bgsu7（9B）/gt3yj（27B）双 succeed 且实质绿——evaluated_candidates=1、e1_salvage 契约在案、`[serial-panel]` 逐题可见性行工作正常（4/4 打印 value/reason/wall_ms）。**形态注记**：r3 候选（9B=verification_guard、27B=budget_guard）为提议者**自然合规**输出（hypothesis 完整、证据 refs 引用真实、provenance 仅 generation 无章）——e1_salvage 章只在裸信封打捞发生时才盖（r2 归档候选带章+salvage_problems 对照在案），契约机制本身无回归。**formal r3 = t-20261204111346-7xu1o（9B）/ t-20261204111348-qk2il（27B），11:13 提交**；预期 analysis 段 ~64 题/代可见推进、总时长一夜~一天级、真卡死 30-100min 内响败。

**formal r3 在轨事件（17:55 更新）**：9B（7xu1o）健康零重试，gen0 全周期 ~5h（父面板 1.4h + serial analysis 0.5h + 2×候选面板 2.5h），gen1 父面板收口中；gen0 候选2 走了 e1_salvage 打捞（"hypothesis too short"→stamped→ACCEPTED，打捞机制在 formal 实证工作）。**27B（qk2il）旧 pod 瞬时死亡一次**：最后日志 16:47（serial analysis 44/64，慢题 364s）→ ~17:30-45 死亡 → 平台 JobFailed 自动重试（retryTimes=1/2）→ 新 pod `qk2il-1-master-0` 从零重跑（17:46 起依赖链+模型预拷贝正常）。**死因取证受限**：旧 pod 日志已被平台轮换清空（history_logs 0 行、logs_files 无 stdout 归档）；时间线上两个看门狗（episode 90min/串行 task 100min）均来不及开火（最后完成→死亡仅 ~50min）→ 瞬时死亡类（OOM/CUDA 崩/节点问题），非卡死；cid 目录零残留（串行 analysis 不落盘）。若重试在同一相位（~6h、analysis 44/64 附近）再死 → 确定性击杀（疑特定 analysis 场景 OOM/CUDA），届时按冻结 work_train 前 64 题清单排查慢重场景；FAILED P2 告警已按 alert_config 发给用户。

**formal r3 在轨事件（12-05 01:20 更新，27B 第二次 pod 死亡+重试预算耗尽）**：qk2il 重试 1（pod `qk2il-1-master-0`，17:46 起）**活过了第一次死亡的相位**——serial analysis 44/64→54/64→61/64→64/64 全过（~6.3h 累计点安然无恙），进入提议者窗口后在 **~00:10-01:00（累计 ~7h）再次瞬时死亡**→ 平台最后一次自动重试（**retryTimes=2/2 用尽**）→ 最终 pod `qk2il-2-master-0`（~01:00 起）从零重跑，01:04 已进父面板（26/95，并行 7 worker 正常）。**两次死亡取证同样受限**（死 pod 日志被平台轮换清空，metrics 也只回存活 pod 曲线）；时间线上看门狗（episode 90min/串行 task 100min）均来不及开火 → 瞬时死亡类。**"确定性击杀"假说降权**：重试 1 活过死亡相位（analysis 44/64 与 ~6.3h 累计点）→ 两次死亡不共享确定性触发点，剩余候选=节点级基础设施抖动（两次 pod 可能同节点）或累计态（但重试 1 从零重跑后 ~7h 死，"纯进程内累计 OOM"被削弱）。**"-"-2-" pod 是最后一次机会**：若再死 → job 终态 FAILED（P2 告警）→ 按既定"杀车+重提"模式提全新 job（新重试预算）；届时构成该 job 类第 3 次不明死亡，按 CLAUDE.md 三连规则整理升级 .md 交用户（备选：换节点亲和/拆 job 分相提交）。9B（7xu1o）全程健康零重试：gen1 候选 c2406d69 接纳 20:03、gen2 候选 4ed33da0 接纳 23:30（~3.5h/代，快于早期估计）、gen3 analysis 64/64 于 23:28 完成、01:02 父面板在跑。

**【9B×ALFWorld formal r3 结题（12-05 02:36，7xu1o=succeed，runTime 55331s≈15.4h）】**：stopped_reason=**PLATEAU**（patience 3 打满停于 gen2 后）、evaluated=6/16、**champion=None 合法无冠军**——与 WebShop 双组合完全同形态。选拔证据：三代 selection ordered 列表 baseline:1beba6d6d709（M_F 在位）全第一（tolerance=0.01），gen1 附注"最佳候选在容差内但 quality+cost 未超越"。**矩阵第三格结论：M_F 起点在 662 题冻结面板 3 代/6 候选内无 ±1% 改进 → 无 T_A、无训练臂，round-2 进化层对 9B×ALFWorld 无供货**；与 E1（base 起点、同面板、有 champion）对照 → 第一轮训练已内化该面板可达改进（计划 round-2 假说三格成立）。**实质核验**：e1_salvage 打捞章在 8 候选 bank manifest 中 5 存（salvage_problems 诚实留痕"hypothesis too short"/"no failure_evidence_refs"）、3 候选自然合规无章——打捞+自然合规双路径 formal 实证；archive 6 条全 status=legal；gen3 两提议（bb4c8b47/f9157154）已物化未评（plateau 停机所致，属预期）。注记：候选面板评测值不落独立 JSON（选拔进程内完成），evolve_result 的 selection ordered=持久证据。早前"gen1/gen2 候选 accepted"读数更正：那是物化接纳（archive legal）非选拔冠军，实况=gen1 c2406d69 评后落选。**矩阵只剩 27B×ALFWorld（qk2il，最终 attempt "-2-"）在轨**。

**qk2il "-2-" pod 在轨事件（12-05 04:45-05:19，stdout 静默虚惊——误诊假设当场撤销）**：父面板 B 域收官后 stdout 自 04:45 起在平台两通道（history_logs/live logs）同时静默 ~33min，GPU 有 2→1 张卡在算 → 拟出"collector 停消费→管道冻结→看门狗 print→exit 路径同死"假说，决策点设在 ~06:30。**05:19 三通道实测推翻假说**：stdout 恢复且 serial-panel 已 28/64（wall_ms 46-156s 全程真实推进=打印从未阻塞）、单卡 16-17% SM=串行 analysis 标准形态。**真机制=平台 collector 滞后 ~30min 后追平**（27 题×done 行在滞后窗口内已产出）。**教训（军规⑱雏形）**：stdout 静默+GPU 活动=先怀疑采集滞后非进程冻结；判冻死的金标准是"GPU 全零+产物 mtime 停+runTime 不动"三联而非单看 stdout。**顺手加固**：27B ALF 入口脚本 evolve 段去管道化（`python ... > $RUN_DIR/evolve_stream_formal.log 2>&1` 直写共享 FS——本机可实时直读、无下游消费者可阻塞、看门狗 print→exit(70) 路径免疫该风险类；管道冻结作为风险类真实存在，只是本次不是它）。当前 "-2-" pod 时间线：01:00 起 → 父面板 ~04:45 完 → analysis 28/64（~73s/题）→ 预计 analysis ~06:00 完、gen0 候选面板 2×~2.5h → gen0 收口 ~10:30-11:00。

**【qk2il 第三次死亡=真凶落网，OOM 根因闭环（12-05 06:48，retryTimes 2/2 用尽 job 终败）】**："-2-" pod 于 analysis 64/64 完成后 06:45:08→06:45:29 崩溃，**这次 traceback 完整进 stdout**：`torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.06 GiB. GPU 7: 79.18 GiB total, 474.31 MiB free, process 78.71 GiB in use（72.54 GiB PyTorch allocated + 5.49 GiB reserved-but-unallocated）`，栈=search.py:468 _propose_materialize→proposer.py:420 propose→generate prefill。**机制**：串行 analysis 的 64 episode 与 proposer 共用 cuda:7（master policy 所在卡），64 轮 KV 分配/释放把卡磨到 78.7/79.2 GB，proposer 第一个 prefill 分配即爆。**三死归一**：死亡 2/3=analysis 完碎片满卡 proposer 必爆（同栈）；死亡 1（r1 pod，analysis 44/64 处，日志已清）=同类的长 episode KV 峰值（59-61 号题 wall_ms 427-598s）在 analysis 中段爆掉——"基础设施抖动"假说作废，三次全是本 bug。**9B 不死的原因=模型小余量大**；E1 27B 活下来的差异待考（当年 analysis 池/任务混合不同），不影响本轮修复。**修复（commit e35be24，门禁 294 绿含 2 新 source-pin）**：①run_panel 串行体每题 env.close() 后 `torch.cuda.empty_cache()`（碎片每题清底，长 episode 每次从干净基线起跑）②SelfProposer.propose 开跑前 `empty_cache()`（保住 5.49GB reserved→~6GB 余量，1.06GB prefill 从容）③入口 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。**注**：本次能抓到 traceback 全靠 stdout 未被清（进程是 rc=1 崩溃非被杀，pod 日志保留）——死亡 1/2 的"瞬时死亡"其实很可能是同样的 OOM 崩溃，只是当时日志轮换清空了取证。r4=smoke 先行（去管道化+OOM 修复），绿后 formal r4。

### 迭代 18（2026-12-05 上午，r4 smoke 实质绿 → formal r4 上车；同日 B1 探针线开线）

**r4 smoke（t-20261205065820-34tfh，06:58 提交）= succeed 27min，实质核验过**：evaluated_candidates=1、e1_salvage 契约在案、候选 bank（loop_breaker 组件）真实物化且 hypothesis 有真实内容、`[serial-panel]` 可见性行正常——去管道化（流直写共享 FS）+OOM 修复（e35be24）双改动下车即验证。**r4 formal = t-20261205072902-chqvl（07:29 上车）**，同 cid（runs/round_a_evolve_27b_20261203_e1way_r1），evolve 流直写 `evolve_stream_formal.log` 本机可实时直读；11:22 时点父面板 ~75-78/95 per-worker 健康推进（~4h，与 qk2il -2- pod 的 01:00→04:45 父面板节奏一致），M_F adapter 装载与采样身份解析正常。预期：gen0 收口 ~16-17 时、若 plateau 3 代则 12-06 白天级收口；OOM 修复后重点盯 analysis→proposer 交界相位（原三次死亡点）。

**B1 探针线开线（并行，无信息依赖）**：27B×ALFWorld B1 回合探针（计划 v2 §4.2）基建落盘并发车——M_0=基座 27B + `banks/round_20261202/round_b1_{residual,full}` 配对完整回合，smoke 加 champion 臂做逐字节 parity 门；探针用第一代 champion（H_C，digest 7e1ee5ec）与轮首基座，不依赖 chqvl 产物。细节与新实验文档见 `docs/alfworld_roundB1_probe_partial_internalization_20261205.md`。

### 迭代 19（2026-12-05 晚，chqvl gen0 中期判读：双候选结构性零触发 → NO_SUPPORTED_IMPROVEMENT 可判读）

**时序实况**（流直写日志 `runs/round_a_evolve_27b_20261203_e1way_r1/evolve_stream_formal.log` 本机全程直读，军规⑱三通道复核均健康）：gen0 父面板 07:29→~11:30 → 串行 analysis 64/64（11:30→13:45，原三次死亡点干净通过）→ proposer 双候选 13:45 接受（b3acf171 / 906cabdb，均 e1_salvage 盖章）→ 候选1面板 13:47→17:25（macro 0.4592）→ 候选2面板 17:26→21:07（macro 0.4577，`evolve/archive/runtime_archive.jsonl` 双记录落盘）→ gen0 选拔 21:08 进程内静默完成 → **gen1 父面板 21:12 起在轨**（search.py:206 确认每代重跑父面板是协议内行为）。

**gen0 中期判读（选拔结果落盘前的逐题配对证据）**：候选面板与父面板同 seed 同任务，逐题配对 n=501 **win=0 lose=0 mean_delta=+0.0000**（两候选皆然）——即候选 bank 挂载后对 501 条轨迹**零行为改变**。根因在组件源码层面坐实为**结构性空转**，非 harness 漏挂（反证：gen1 父面板重放 vs gen0 父面板 185/185 逐题全同，测量链确定性完好；E1 27B r5 冠军同路径产生过非零差）：
- 候选1 `error_recovery.py`：触发条件 = `obs.ok=False`（协议级观测错误）。M_F 27B 在 harness_select 上几乎不产生协议级错误（输出格式完好），invalid action 走的是 env 级 "Nothing happens"（obs.ok=True）→ 永不触发。
- 候选2 `invalid_action_recovery.py`：触发条件 = 观测文本含 `"invalid action format"`。ALFWorld invalid action 实际返回 "Nothing happens."，该签名在观测流中不存在 → 永不触发。
- 机理要点：**proposer 把 analysis 遥测里的 `invalid_action` 组件错误分类（runtime 决策层标签）误读成了 env 观测文本签名**——假说层命名了真问题，机制层却挂在了不存在的观测面上。这正是"failure_windows 引用真实 action/obs 片段"设计想防的失配形态的变体：证据在包里，组件作者（proposer LLM）没把触发条件接到证据所在的层。
- 逐题零差 = 选拔统计下 NO_SUPPORTED_IMPROVEMENT 的最干净形态（候选不仅没赢，根本没有行为差异）；gen1 proposer 换采样可能提出接线正确的组件——run 的科学价值要看 gen1/gen2 是否出现首个非零差。

**watch 面板身份修正（探测方法教训）**：`grep panel_worker | sort 进度取最大` 会把历史面板的最大进度当当前进度（本次 90-95/95 误读实为 cand1 面板的历史残留）；正确做法 = 按 tiny_hf worker 启动簇分段后取各段尾部进度。gen 世代周期实测 ≈13.3h（父面板 3.7h + 串行 analysis 2.25h + proposer + 双候选面板 7.4h）；若 plateau 3 代无冠军，chqvl 预计 12-06 深夜~12-07 凌晨收口。

### 迭代 20（2026-12-06 上午，chqvl gen1 收口：首个真实激活候选变差落选；流文件本地直读判不可信）

**方法修正（重要）**：本机直读 `evolve_stream_formal.log` 出现行号漂移/行数缩水/新旧内容混合（同一文件两次读取 md5 稳定但与历史读取矛盾，P1 段 done 行数 565→348 漂移）——**JuiceFS 陈旧页缓存使流文件的本地行级考古不可信**（pod 侧为 append-only 单写者，pod 未重启、entry 仅一次、retry=0，实时日志核验过）。此前的"截断重写/行号分段"推断作废；**可信源=cml describe/logs/metrics + evolve/archive/runtime_archive.jsonl（小文件新写）+ 候选目录 mtime**。迭代 19 的 gen0 零差结论不受影响——它如今由归档宏分独立印证（gen0 双候选 0.4592/0.4577 vs incumbent 推断 ~0.459，±0.002=无行为差的签名），组件源码触发面分析（结构性零触发）依然成立；流配对零差降级为"佐证（带缓存警告）"。

**gen1 全段收口（可信源时间线）**：gen1 父面板 21:12→~00:50（与 gen0 父面板确定性重放，浪费但协议内）→ 串行 analysis 64/64（→~02:30）→ proposer 双候选（03da7374 dir 02:34 / 28f0dcf1 dir 05:31，均 e1_salvage）→ 候选1面板 →05:30 宏 **0.4305**、候选2面板 →08:23 宏 **0.4366**（archive mtime=08:23，4 记录齐）→ gen1 选拔 ~08:23 → **NO_SUPPORTED_IMPROVEMENT（stale=2）**。

**科学实质（矩阵首个"真被试过"的候选）**：gen1 双候选组件接线到了真实错误面——cand1 监听观测文本 `"invalid action"` 子串；cand2 监听 `error_kind∈{invalid action, no action json}` 或观测文本 `'no action JSON object found'`（与 runtime 实际错误消息逐字对应，即 gen0 想接而没接对的那一层）。**真触发了、真改变了行为，宏分比 incumbent 低 ~0.023-0.029 = 提示注入式恢复（"CRITICAL: 只输出 JSON"）在 M_F 27B 上净负**——无效动作后的强制格式指令扰乱了模型原本的自然恢复路径。这是比"结构性空转"更有信息量的负结果：机制面找对了，干预本身有害。

**gen2 预期（收口预计 ~20:30-21:00 12-06）**：gen2 父面板 ~08:25 起（又一轮确定性重放）→ analysis → proposer → 双候选面板 → 选拔 ~20:30；若再 NO_SUPPORTED_IMPROVEMENT（stale=3=plateau_patience）→ **PLATEAU 停机**，矩阵四格全部"无冠军"结题。watch 要点=gen2 双候选宏分是否继续低于父（负结果加固）或出现 >tolerance 的正差（首冠）。

### 迭代 21（2026-12-06 17:17，chqvl 终局：PLATEAU 收口，A 线矩阵四格全部"无冠军"结题）

**gen2 全段时间线（可信源：archive jsonl + 候选目录 mtime + cml metrics）**：gen2 父面板 08:25→~11:30 → 串行 analysis 64/64 →~13:15（第三次 analysis→proposer 交界干净通过，OOM 修复全周期实证稳定）→ proposer 候选1 fbb54e58（dir 13:18）→ 候选1面板 13:18→15:17 宏分 **0.3837**（archive 第 5 记录）→ 候选2 53fecc7f（dir 15:18）→ 候选2面板 15:18→17:16 宏分 **0.3807**（archive 第 6 记录）→ 选拔 17:16 进程内完成 → **stale=3 → PLATEAU 停机 → job succeed 17:17**。全程 07:29 12-05 → 17:17 12-06 = **33.8h，3 代，0 重试**。

**gen2 判读（先验修正过程如实记录）**：候选1 提出时的先验判读是"结构性空转复发"（签名同 gen0 幻影）——**被证伪**：宏分 0.3837 远低于空转带（±0.002）。读组件后修正：fbb54e58 与 53fecc7f 是**同机制近克隆**（`before_model` 扫 last-3 条 history 找 `"invalid action format"`，命中则每次模型调用重注入同款 "CRITICAL: 只输出 JSON" 指令），双候选宏分几乎重合（0.3837/0.3807，差 0.003）。选拔排序 baseline > fbb54e58 > 53fecc7f → **父面板基线高于两候选 → "gen2 服务栈漂移拖低候选"的替代假说被排除，机制性效应坐实**。

**剂量-反应链闭合（本 run 最重要的科学产出）**：同一"无效动作恢复"主题的四个候选，伤害随**注入持续性**单调加深——
- gen0 906cabdb：仅查当前 obs、flag 单次注入 → 0.4577 ≈ 空转带（签名在当前观测面几乎不存在）；
- gen1 28f0dcf1：真错误签名（error_kind + obs 文本）flag+注入 → 0.4366（−0.023）；
- gen2 fbb54e58/53fecc7f：last-3 history 扫描 + 每次模型调用重注入 → 0.3837/0.3807（**−0.075~−0.078**）。
即 `"invalid action format"` 签名在 history 低频存在，组件确实触发；**提示注入式恢复的净负效应与注入持续性正相关**——强制格式指令反复覆盖 prompt，扰乱 M_F 27B 的自然恢复路径。gen1 结论（"机制面找对了、干预本身有害"）升级为剂量单调。

**终局字段核验（evolve/evolve_result.json）**：stopped_reason=PLATEAU、champion=null（champion_id 三代恒为 baseline:1beba6d6d709）、evaluated_candidates=6、evidence_contract="e1_salvage"（gen0/gen1 均有 evidence_contract_salvaged + provenance_stamped=true 盖章；history 14 条含 "candidate marked protocol-failed" 记录——salvage 流按设计把协议失败候选盖章后继续评分）、ok=False（无冠军的预期形态）。孤儿候选 aa298e30（12-06 05:30 gen1 期间物化、无档案记录=被拒/修复替换，不占面板额度）收进终局记录。

**A 线矩阵终局表（§9 round-2，四格全部结题）**：

| 格 | run | 终局 |
|---|---|---|
| 9B×ALFWorld | round-2 r1（12-04） | 无冠军（NO_SUPPORTED_IMPROVEMENT） |
| 9B×WebShop | round-2 r2（12-04/05） | 无冠军 |
| 27B×WebShop | gen0 中期判读线（12-05） | 无冠军 |
| 27B×ALFWorld | **chqvl（12-05/06，本 run）** | **PLATEAU @ gen2，无冠军** |

**A 线（完全内化）进化层结论**：从 M_F（E1 冠军）起点出发的单代组件插入式进化，在四个 (模型×环境) 组合上全部未产出冠军——3 格结构性空转（触发面挂错层），激活即净负（27B×ALFWorld 的 gen1/gen2 实证，剂量单调）。E1 训练出的策略在插入式组件进化下已无可挖掘的"免费改进"。**计划内剩余验证 = B1/B2 部分内化线（已开线：B1 探针 formal 在轨）——这是用户决策点，见结题汇报。**

**收口方法沉淀**：①同机制克隆双候选同分落选 = 区分"机制效应 vs 服务栈漂移"的自然对照——选拔排序里的父面板基线就是漂移裁决器（漂移假说活到排序读数为止）；②先验判读（"幻影签名→空转"）被 gen2 候选1 证伪的教训：幻影签名在"当前 obs"层与"last-3 history"层的存在性不同，触发面分析必须区分事件层级，不能只看签名字符串。
