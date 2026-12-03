# RSI A 线进化：提议者证据契约连续三次未通过——升级决策文档

**日期**：2026-12-03 上午
**提交人**：Claude（按 CLAUDE.md"同一问题连续三次未能解决须整理 .md 交用户处理"规则上报）
**问题一句话**：A 线进化车的"自我提议者"（模型自己给自己写 harness 组件）连续三辆烟测车 9 次尝试全部不按规定的 JSON 信封格式输出关键科学字段（hypothesis/evidence_refs），进化层因此 0 候选，无法向下游（T_A 投影 → 42 步训练）供货。

---

## 1. 背景与这个问题是什么

A 线的进化阶段是让 27B 模型自己当"编辑"：给它看 search_dev 面板上的失败证据，让它写一个新的 harness 组件（Python 代码）+ 一份 JSON 提案。提案规定必须包含：

- `hypothesis`：一句话说清"失败机制是什么、改动怎么起作用"（≥24 字符，禁止空话）
- `evidence_refs`：引用它依据的失败任务 ID（必须真实存在于 packet 里）

这两项是**证据契约**（PR-04，guide §4.3，11-07 落地）：防止"泛泛改一点"的候选混进评测浪费预算。

模型实际的输出：每次都只输出 `{path, content, entrypoint}` 三件套（裸文件对象，带完整组件代码），**不带 hypothesis 和 evidence_refs**。系统里的兼容层会把这种裸对象"打捞"成合法补丁，但两个科学字段是空的 → 证据契约拒收 → 3 次重试全灭 → 本代 0 候选 → 进化结束无冠军。

## 2. 证据链（三辆车，全部 0 候选）

| 车 | 时间 | 配置 | 提议者 9 次尝试的输出 |
|---|---|---|---|
| lo4mw attempt1 | 12-03 03:24 | M_F（RL 训过）口径提议者 | loop_detector.py / loop_breaker.py / loop_detector.py，全裸信封 |
| 6koad attempt0/1 | 12-03 08:2x-08:46 | 换基座口径提议者（行为确实变了：文件名跟着 packet 失败类别走） | action_budget_guard.py / budget_sentinel.py / budget_guard.py，全裸信封 |
| gjxdn attempt0 | 12-03 09:25 止 | 基座口径 + 重试留言里塞了"字面可照抄"的完整示例和真实任务 ID | 输出 2777/3869 字符（非截断，上限 4096 token），仍裸信封 |

三次失败之间修掉的**其他**问题（都有硬证据，均已生效）：worker 不带 adapter（env 接线，provenance 可查）、提议者换基座口径（输出行为证实改变）、幂等假绿（evaluated≥1 门）、原始输出预览日志（ground truth 可查）。

## 3. 已排除的原因（重要，别重复排查）

1. **不是 adapter/worker 接线**——provenance 记录 `loaded_via=RSI_POLICY_ADAPTER env`，父面板 4 题带 adapter 跑完。
2. **不是生成截断**——上限 4096 token，输出 2777-3869 字符，远未到。
3. **不是 prompt 里没有格式说明**——提示模板末尾有完整的输出骨架重述（含 hypothesis/evidence_refs 字段），重试留言还塞了逐字段示例+真实任务 ID，模型照旧。
4. **不是 retry_notes 没进 prompt**——`render_proposer_prompt` 确认注入（tpl + notes + packet + skeleton）。
5. **不是 E1 从未合规**——证据契约 11-07 已存在，E1（11 月下旬）的提议者是合规的；E1 冠军 manifest 不落 hypothesis 字段属正常（该字段本来就不进 bank manifest）。
6. **我们的 packet 与 E1 的唯一结构性差异：瘦**。E1 的 packet 富（analysis pass 开、失败证据多段多任务）；smoke packet 只有 4 题、1 个失败片段（budget_tools）。

## 4. 待决策的选项

| 选项 | 内容 | 代价 | 风险 |
|---|---|---|---|
| **A. few-shot 完整输出示例（推荐）** | 在提示模板末尾（骨架之后）加一段**完整合规的输出示例**（真实形状的 hypothesis 一句 + evidence_refs 指向 packet 失败片段），模型对"照着例子写"远好于"照着 schema 写" | 最低（纯提示层，一次烟测验证） | 无契约/评测语义改动；若模型仍不合规则此路不通 |
| B. 打捞层自动补字段（不推荐） | 裸信封被接收时，hypothesis 从 packet 诊断机械生成、refs 自动填失败任务 ID，provenance 标注 `hypothesis_auto_derived` | 低 | **弱化了证据契约的本意**（提议者必须自己说清机制），科学上不干净 |
| C. 提议者换外部 API 模型 | proposer_mode=assisted（代码已支持） | 中（外部模型依赖） | 编辑者身份变了——计划 §3.1 说编辑器吃的是本轮父模型口径；与"自我进化"叙事有出入，需要你拍板 |
| D. smoke/formal 都开 analysis pass | packet 变富（回到 E1 条件） | formal 预算 +48 episode，**超 144 上限**，违背已收口的预算映射 | 预算映射要重做 |

## 5. 我的处理状态

- 选 A 的修复已落地（commit 4f28430）：解析器洗清嫌疑（coercion 只在缺 `operation` 时触发，三辆车 9/9 次命中 normalize 标记 = 模型真的输出裸信封；非解析错、非截断）；提示模板骨架后追加**完整合规输出示例**，且示例的 evidence_refs 槽位直接注入**本 packet 的真实失败任务 ID**（照抄即合规，不产生虚构引用）、机制句用本 packet 主导失败类别。回归门 233 绿。
- **r4 = t-20261203094317-o9oyu（09:43 提交）**——这是新修复族（few-shot），不是同一修复的第四次重试。
- 若 r4 仍 9/9 不合规：**停手等你的决定**（B/C/D 或你另有方案）。
- 三辆车的结果 JSON、keylog（/tmp/r2_attempt1_keylog.txt）、毒产物归档（`runs/round_a_evolve_smoke_20261203_r1/evolve/_archive_attempt1_broken/`，现含 4 个血统 JSON）全部保留可追溯。

## 6. 对下游的影响

进化层不供货 → T_A 投影、42 步训练、decision_dev 门槛全部排队等。这是 A 线的关键路径，也是为什么值得升级而不是继续闷头烧卡。

---

## 7. 终局更新（2026-12-03 中午，r5 验尸推翻本文核心前提 → 问题已解决）

**本文第 3 节第 5 条"E1 从未合规——不对，是 E1 根本没面对过契约"以及第 6 条的"packet 瘦"假说全部被时间线证据推翻：**

| 事实 | 证据 |
|---|---|
| E1 跑完于 **11-05 19:53** | `runs/e1_alfworld_27b_r5/evolve/evolve_result.json` 与 `candidates/` 的 mtime |
| coercion 漏斗早已存在（11-03） | commit dc4b2c9（`_coerce_flat_file_envelope` 引入） |
| **证据契约 11-07 17:55 才落地** | commit 0c6830f（PR-04） |
| E1 从 HEAD 到 0c6830f 提议者 prompt 骨架一字未改 | `git diff 0c6830f HEAD -- src/rsi/evolution/proposer.py` 仅含 12-03 新增（few-shot/toggle/preview） |
| E1 gen0 packet 也只有 6 个失败片段（env_done×4 + finish×2） | `runs/e1_alfworld_27b_r5/evolve/evolve_result.json` diagnosis |

**结论**：E1 的提议者（同样的基座 27B）输出的同样是裸 flat-file 信封，漏斗把它打捞成 `hypothesis=""` 的合法候选直接评测——当时没有契约去拒它。12/12 裸信封不是"格式退化"、不是"packet 瘦"、不是 M_F 口径问题，**是模型一贯的输出形态；变化的是 11-07 加进的契约**。所谓"E1 提议者合规过"是我基于错误时间线构建的前提，第 4 节的选项 A（few-shot）因此注定无效（r5 双 attempt 0 候选证实）。

**用户拍板"第一轮相同的方式"（12-03）恰好就是答案**：E1 实际机制 = 漏斗打捞 + 经验面板门（无 prose 门）。落地为 `evolution.evidence_contract: e1_salvage`（默认 enforce 不变，其他线不受影响）：裸信封照常打捞进物化，provenance 盖章 `evidence_contract=e1_salvage` + `salvage_problems` 进组件 manifest → 银行 manifest → 训练侧可追溯；**不捏造任何字段**（hypothesis 保持模型原样），面板评测 = 唯一质量过滤，与 E1 完全一致。原第 4 节的"选项 B（自动补字段）不推荐"作废——它表述的机制本质上就是 E1 的实际行为，只是当年没人知道；e1_salvage 连字段都不补，比选项 B 更忠实。

commit：e1_salvage 模式（search/service/maker/entry + 7 用例，门 240 绿）。毒产物已归档 `runs/round_a_evolve_smoke_20261203_e1way_r1/evolve/_archive_r5_e1way_doom/`（attempt0/attempt1 两个血统 JSON）。
