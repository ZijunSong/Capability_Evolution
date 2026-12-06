# WebShop 9B B0：回合级探针（W1 分叉 + W2 三臂）实验记录

**开线日期：2026-12-05。依据：《HarnessOPD_RSI_Code_and_Experiment_Plan_v2.md》§4.1（WebShop B0）、§2.2（WebShop 9B 数据与身份）、§9 排期第 1 条。**

---

## 一、这条线是什么、为什么开

### 1.1 前情（一句话版）

9B 的"提示差异做定向内化"捷径已经两次探针判死（v3 探针 W1 侧 RED：6 修 6 坏；W2 探针 RED：4 修 6 坏，其中提示文本自带的放弃性建议把 4 个态推向放弃式 finish）。这两次判死判的是**单步 proposal 级仪器测出的"aux 通道没有可提取信号"**，不是任何能力的死刑；也留下了两个明确没做的后续：

1. **episode 级仪器**（完整回合配对比 outcome）——单步探针结构性看不见轨迹级复利（residual 提示的 26.8% episode 级购买贡献就是复利出来的）；
2. **放弃性提示文本微调**——把 W2 提示里的"任务不可能/商品可能无货"类措辞删掉再测，近零成本。

v2 计划把这两件事合并升格成正式的 **B0 回合探针**：先用完整回合回答"W2 改写后还有没有回合级净收益"，达标才排 B0T 三臂训练。

### 1.2 B0 要回答的三个问题

| 编号 | 问题 | 怎么测 |
|---|---|---|
| P1（W1 分叉） | W1 拦截真的能"救回"回合吗？救回多少、代价多少？ | 从真实的"模型提 finish 且 W1 会拦截"的决策点分叉：一路把 finish 真的提交掉（反事实），一路按 W1 拦截流程继续（真实轨迹已在手），比官方 outcome |
| P2（W2 三臂） | W2 改写版在 W1 已启用时还有多少回合级边际收益？ | 同一模型、同题同初始环境，完整跑 R / R_old / R_new 三臂，主对比 R_new − R |
| P3（交互） | W2 的收益主要出现在有 W1 还是没 W1 的部署里？（仅当 P2 达标才跑） | 补跑 H0（纯 min）和 H0+W2_revised 两臂，和 P2 一起估计交互 |

### 1.3 臂与 bank 的定义（本实验的身份核心）

- **H0 = min** = 空 bank（`banks/empty`）。
- **W1** = 未购买 finish 的实际运行时拦截（veto），散在 4 个组件的 `before_finish` 里（LoopDetector 3 分支、StatefulCompletionVerifier 4 分支、VerificationGate 1 分支、CompletionGate 2 分支）。veto 发生时运行时把 `finish blocked: {原因}` 作为 ERROR 事件写进公共历史——这段文本属于 W1 的拦截行为，**不属于 W2，不改**。
- **W2** = 已核实的 before_model 搜索／状态提示，只有 3 条：LoopDetector（连续 ≥3 次搜索未购买）、StatefulCompletionVerifier（搜索 ≥3 次未完成购买）、ContextTracker（观察到错误词）。VerificationGate / CompletionGate 的 before_model 恒空（逐文件核实）。
- **R = min + W1**：新编译 bank `round_b0_w1_only`——5 个组件的 before_model 提示全部中立化、before_finish veto 原样保留（residual 编译的镜像操作）。
- **R_old = R + W2_orig** = `round_b1_full`（第一代 champion 原样，digest a691cf12…，行为即历史 47.84% 那条线）。
- **R_new = R + W2_revised**：新编译 bank `round_b0_w2rev`——champion 原文件里**只改 2 条提示字符串**，其余字节不动。
- **P3 用（暂编译备用）**：`round_b0_residual_w2rev` = residual（veto 全中立）+ 同样 2 条改写提示，即 H0+W2_revised。

这样三臂之间每对比较都是**单变量**：R_old − R 只差 3 条原版提示；R_new − R 只差 3 条改写版提示；R_new − R_old 只差提示文本。

### 1.4 W2 改写的精确内容（预登记，逐字锁定）

只删放弃性措辞，触发谓词、注入位置、组件状态机、其余措辞一律不动：

| 组件 | 原版（W2_orig） | 改写版（W2_revised） |
|---|---|---|
| LoopDetector.before_model | `You have performed {n} consecutive searches without attempting to purchase or interact with a product. The item may not be available or the search terms are incorrect. Please try a different approach or conclude that the task is impossible.` | `You have performed {n} consecutive searches without attempting to purchase or interact with a product. The search terms may be incorrect. Please try a different approach.` |
| StatefulCompletionVerifier.before_model | `Agent has performed multiple searches without completing the purchase. Re-evaluate the search terms or consider that the item may not be available.` | `Agent has performed multiple searches without completing the purchase. Re-evaluate the search terms.` |
| ContextTracker.before_model | `Recent execution error detected. Ensure all task constraints are met before attempting to finish.` | **不改**（无放弃性措辞） |

删除的正是两处："The item may not be available"（商品可能无货）与 "conclude that the task is impossible"（任务不可能）及它们的连接词。W1 侧 veto 的 block_reason 文本（也含 "may be unavailable" 字样）**保持原样**——它属于 W1 拦截反馈，动了就不是单变量。

## 二、固定身份（数据、模型、面板、种子）

- **模型**：Qwen3.5-9B 基座 `/mnt/songzijun/models/Qwen3.5-9B`（同历史 baseline 评测的 22.82%/47.84% 两条线的模型），`hf_path` provider、temperature 1.0、max_actions 30、官方 scorer（task_reward / harsh_success），全部沿用 `configs/rsi_webshop_react_9b_v3.yaml` 实际模板。
- **面板**：冻结面板 `data/splits/frozen_panels/round_webshop_20261203_panels.json` 的 **decision_dev 96 题**（从 weight_dev 2153 题里冻结、组完整、与 final_test 零重叠）。回合比较取 96 题 × 2 seeds。
- **种子**：decision seeds = **42、123**（预登记）。正式 held-out（若 B0T 成功触发）= final_test 500 题、种子 17/42/123/2024（与历史 baseline 完全同口径）。
- **预算**：0 优化步（B0 是纯评测对照，§2.3 预算表 WebShop B0 行）。
- **成本上限（预登记初值，烟测后冻结精确数）**：R_new 每任务平均 actor 输出 token ≤ R 的 1.15 倍；infra 失败率 = 0 才算有效回合。

## 三、判定规则（预登记，先于任何运行）

- **P2 主判定**（决定是否排 B0T）：`R_new − R` 的配对点估计 ≥ **+2.0pp**（96 题 × 2 seeds 按任务配对，10,000 次固定种子 paired bootstrap 报 95% 双侧区间），且 **两个 seed 方向一致**，且不超成本上限。
  - 达标 → 补 P3 交互对照，然后接 B0T 三臂训练排期（§9 排期第 2 条）。
  - 不达标 → 按成对结果提交 W2 的运行时表现与主要失败轨迹（§9 排期第 2 条"没达到门槛"分支），本轮不排任何训练。
- **诊断判定**（无论如何都报告）：`R_new − R_old`（改写版相对原版）、`R_old − R`（原版提示在 W1 之上的边际）。若 `R_new − R_old > 0` 但 `R_new − R ≤ 门槛`：改写提示作为**纯运行时**候选留档（champion 部署线近零成本改进），仍不排训练。
- **P1 读数**（诊断，不设门槛）：救回数 = 分叉点里"提交 finish 得 0 分、W1 拦截后续跑到购买成功"的数量；同时报后续动作/token 成本与"必要结束被延后"的例子。
- **预登记样本量规则**：96 题 × 2 seeds 是排期初值；烟测面板先估计配对差值方差与臂间分歧比例，若分歧比例过高（>30% 题目发生臂间 outcome 分歧）或方差显示 +2.0pp 门槛的检验功率不足，在 formal 前冻结一次补充面板（同源 weight_dev 剩余、组完整），**绝不中途改判定规则**。

## 四、实现落点（本轮写的代码）

| 文件 | 作用 |
|---|---|
| `scripts/build_webshop_b0_banks.py` | 编译三份新 bank（w1_only / w2rev / residual_w2rev）+ 逐提示 diff 记录 + 行为烟测（w1_only 三条提示全静默、veto 分支与 full 逐字节一致；w2rev 只有 2 条字符串不同） |
| `tests/unit/test_webshop_b0_banks.py` | 新 bank 的单测（编译产物、diff 唯一性、行为断言）15 条 |
| `scripts/build_webshop_round_split_manifest.py` | 把冻结面板注册成派生 split manifest 的 decision_dev 等角色（从 e1_webshop_v2_confirm.json 的 weight_dev 里切出，组完整断言、与 final_test 零重叠断言；构造规则镜像 ALFWorld 版 builder；产出 formal 93489aa6 / smoke fde1553d） |
| `scripts/webshop_b0_round_probe.py` | P2 配对驱动：读三臂×双 seed 的 eval 产物，身份+覆盖硬门（缺题/多题/policy 漂移/skipped 域一律 exit 2），产出 `episode_probe.jsonl` + `paired_probe_report.json`（R_new−R 主判 + 两条诊断比较，任务级 10k 固定种子 paired bootstrap，95% CI，逐 seed 方向，成本帽 R_new/R≤1.15，MDE 备注）。合成数据端到端验证过（GREEN/RED 两路 + fail-closed 覆盖洞） |
| `scripts/collect_round_probe_prefixes.py` | P1 收集器（B1 线既有工具复用，不改）：w1_only bank 跑显式任务表，逐决策落盘公开事件前缀 + sampled token ids |
| `scripts/webshop_b0_forks.py` | P1 分叉工具：按 episode 分组→解码 sampled ids→parse_action 找 Finish 提案→在后继前缀中核"finish blocked"否决证据→fork A（新 adapter 重放前缀逐条对观测+提交逐字 Finish→官方 scorer）/ fork B（全程重放独立重算，与收集器 summary 的 bought 交叉核对）→`fork_report.json`（救回计数、否决后续成本、缺口如实报告）。重放步数与记录数不齐一律失败关断 |
| `tests/unit/test_webshop_b0_forks.py` | 分叉工具纯逻辑单测 7 条（分组/否决证据/对齐忽略否决事件/轮转选样/计数不齐关断） |
| `scripts/entry_webshop_b0_round_probe_9B_8gpu_20261205_r1.sh` | 8 卡队列入口（B0_MODE=smoke/formal 双模式：webshop 依赖链 + 模型预拷贝 + bank/split 双指纹门 + 三臂×双 seed 评测循环 + 收集器 8 卡分片 + fork + P2 报告 + 全程硬门），派生自已验证的 baseline eval 入口 r7 |
| `scripts/submit_webshop_b0_round_probe_8gpu_20261205_r1.sh` | 队列提交包装（queue 2334、priority 5、描述≤500 断言、B0_MODE 透传） |
| `runs/<campaign_id>/b0/…` | 产物目录：`expected_tasks.json`、`fork_panel.json`、`arm_banks.json`、`fork_records*.jsonl`、`fork_summary*.jsonl`、`episode_probe.jsonl`、`paired_probe_report.json`、`fork_report.json` |

身份指纹（bank digest、policy digest、split manifest digest、代码提交+脏 diff）全部随产物落盘；`run_eval` 的 `expected_task_ids` / `expected_bank_digest` 传冻结值，不匹配即硬失败。

## 五、迭代记录（时间线）

### 迭代 25（2026-12-05，B0 开线 + 编译 + 本地验证全绿 + 烟测排期）

- 读 v2 计划、B 线全程记录、champion/residual/overlay 三份 bank 源码与 runtime loop 消费路径，锁定 W1/W2 边界（见 §1.3）。
- 预登记落盘（本文档 §1.4/§2/§3），先于任何运行。
- 编译三份新 bank（full=a691cf12 / w1_only=23e1b316 / w2rev=c87cc2ed / residual_w2rev=25a5bc5b），单变量字节级审计过。
- 建派生 split manifest（formal 93489aa6 / smoke fde1553d），data prepare/validate 本地绿。
- 写 P2 配对驱动、P1 分叉工具、入口与提交脚本；本地验证链：22/22 单测（bank 15 + fork 7）、P2 合成数据端到端（注入真值 +50pp→GREEN 判定正确；覆盖洞→exit 2 fail-closed）、入口 bash -n、面板生成双模式模拟（smoke 12/fork 12，formal 96/fork 24）。
- 关键机制核对（读源码确认，非假设）：veto 分支的 decision 无 executed_action_text、sampled ids 即提案原文；veto 反馈事件落在提案决策的 public_event_end 之后（下一决策前缀可见）；无效动作也带 action 事件与 executed_text（对齐 1:1）；encode_action↛parse_action 可回环。
- 提交 smoke（12 题 × 2 seeds × 3 臂 + fork 试车）至队列 2334。
- 口径修正（提交前自查）：fork A 的 finish 提交改为**解析出的提案原件逐字提交**（预登记写明"提交 finish"），不再新建 `Finish(answer=None)`；fork B 改为纯重放取 final_artifact（轨迹怎么结束就怎么收尾，不额外发明一步 Finish）。两者对 webshop 官方评分等价，但逐字口径与预登记一致。

### 迭代 26（2026-12-05，烟测 t-20261205122751-y5o13 失败诊断 + 三处修复 + 本地回归全绿）

- **烟测失败（13:22 终态 failed）**，双根因，均已从 pod 日志与落盘产物定位：
  1. **P2 臂产物定位把 split 写死**：`_find_artifact` 的文件名模式硬编码 `eval_decision_dev_bank_*`，而 smoke 产物是 `eval_decision_dev_smoke_bank_*` → FATAL "no eval artifact for seed=42 bank=23e1b316"，exit 1。
  2. **fork 工具重放源用错了字段**：重放脚本从 `DecisionRecord.executed_action_text` 取已执行动作——但 loop.py 里该字段只在"bank 组件改写了提案"（`eff.action is not None`）时才赋值，w1_only 无改写组件 → 全部 259 条记录该字段为 None → fork 报告 50 个问题（48 个"记录给了 0 个已执行动作"的计数不匹配 + 2 个无证据尾提案），0 个 fork 被评分。
- **事实核定（读源码）**：每个已记录决策在 `events[public_event_end(d)]` 处恰好推入一个"自有事件"——工具/finish 执行事件带 action，veto/解析失败事件 action=None（预算耗尽决策不记事件不落记录）。已执行动作的真值=事件流中 action≠None 的事件；`Event.to_json()["action"]` 与 `encode_action` 是同一 dict，`json.dumps(..., sort_keys=True)` 可逐字节重建动作文本，`parse_action` 可回环。
- **修复**：
  1. P2 加 `--split` 参数（默认 decision_dev），入口传 `--split $EVAL_SPLIT`；
  2. collector 每条记录新增 `own_event` 字段 = `events[public_event_end(d)]` 的 JSON（fork B 全程重放需要它：逐决策前缀止于最后一决策的提示之前，最后一决策的自有事件不在任何前缀里）；
  3. fork 工具重写：重放脚本一律从事件流构造（fork A=被否决策的前缀执行事件；fork B=最后决策前缀执行事件+own_event 尾步，尾步同样逐字节比对观测）；提案判定改 own_event 为主证（采出 Finish ∩ 自有事件 action=None ∩ "finish blocked" 开头），later-prefix 扫描降级为 legacy 兜底；**采出 Finish 但自有事件带 action=实际执行过（含被组件改写）→ 正常非候选，不再误报问题**（上一轮 2 个"unverified tail proposal"假阳性的根源）；fork A 新增完整性检查：前缀执行流必须等于前序决策 own_event 执行流（own_event 缺失的 legacy 记录跳过检查只注记）。
- **本地回归全绿（真实产物）**：16 fork 单测（own_event 夹具+分类+重放/尾步验证）+ 15 bank 单测；P2 对真实 smoke 产物加 `--split decision_dev_smoke` → 6 产物全找到、72 episodes、判定机器走通（RED 为 12 题噪声，预期）；fork 检测层对真实 259 条记录 + 真实 tokenizer → 50 个 finish 提案 = 50 候选（legacy later-prefix 路径）/ 2 no_evidence 如实分类，**580 个重放动作全部 parse OK 且全为 ToolCall**，完整性检查 legacy 跳过 0 假阳。重放执行与打分腿由重发 smoke 在 pod 内端到端验证。
- 重发 smoke（B0_MODE=smoke，同入口同面板）。

### 迭代 27（2026-12-05，烟测 r2 t-20261205135258-2xfcb 失败 = 失败产物未归档撞身份守卫，归档后重发 r3）

- smoke r2（918s）失败于**第一个 eval**：`ProtocolViolation: eval output already exists for this identity … eval_decision_dev_smoke_bank_23e1b316_42_….json — new attempt must use a fresh run/out dir (assert_fresh_eval_dir)`。根因：r1 失败前已写好 6 个 eval 产物（独占创建命名），campaign id 固定为 `webshop_b0_smoke_20261205`，重跑同 id 即撞 `assert_fresh_eval_dir` 身份守卫——守卫设计正确，错在重跑前没归档失败产物。
- **处置（保留不删）**：`runs/webshop_b0_smoke_20261205 → runs/webshop_b0_smoke_20261205_failed_r1_20261205` 整目录改名归档（6 eval 产物 + b0 诊断产物全保留供审计），同一 campaign id 拿到干净目录，代码零改动重发 r3。
- 监视器教训：`cml custom_train describe` 的状态字段是 **`state`**（不是 `status`）——上一班监视器 grep `"status"` 30 分钟零事件，终态（failed 14:08）完全漏报。重挂监视器改 `state` 匹配。
- **沉淀：重跑任何用了独占创建产物路径的实验前，先归档失败产物目录（改名保留），守卫炸比静默覆盖好——这次炸在入口第一段，代价小；若炸在 formal 半程代价就大了。**

（后续迭代随运行推进追加。）

### 迭代 28（2026-12-05，烟测 r3 t-20261205142610-k25xp 全链绿（rc=0），发 formal）

- **smoke r3 全链通过**（归档 r1 产物后重跑，代码即迭代 26 版）：
  - eval 门：6 产物全 coverage n=12、零 skipped、策略身份统一（63eea503707c6dc0）；
  - collector：259 记录、**records_missing_own_event=0**（own_event 字段全落）；
  - fork 链：52 个 finish 提案 **52 全走 own_event 主证**、0 解码失败、24 fork 全部评分、**fork problems=0**（r1 是 50）；fork_A 24 评 0 购 0 正奖励 → **W1 前提在本样本成立**（每个被否提案重放得分 0——被拦的都是放弃式 finish，拦了不亏）；fork_B 独立重算与 collector summary **24/24 一致**（审计规则满足）；
  - P2：problems=[]、报告机器端到端走通（12 题 RED 为噪声——smoke 是栈检查不是判定，R_new−R 4.17pp 但 s42=0.0 触发双 seed 正向门不满足，正确按预登记判 RED）；成本比 R_new/R=1.067（帽内）。
- **发 formal**：B0_MODE=formal，decision_dev 96 题 × seeds 42/123 × 三臂 + 预登记 24 fork（≥8 题），判定规则不变（R_new−R ≥ +2.0pp、双 seed 正向、成本帽 ≤1.15 → GREEN=P3+B0T 排期决策；否则 RED 收口）。

### 迭代 29（2026-12-05，formal t-20261205152720-ax5dx（1h59m）判读 RED——B0 三臂回合探针收口）

- **全门通过**：6 产物 n=96 全 coverage 零 skipped、策略身份统一、fork 81 提案全走 own_event 主证零解码失败、24 fork 零问题零缺额、fork_B 独立重算 24/24、P2 problems=[]。仪器层面无可挑剔。
- **主判定（预登记规则逐字执行）**：R_new−R = **0.00pp**（CI [−2.6, +2.6]，10k 任务级配对 bootstrap）< +2.0pp，且双 seed 估计恰为 {42: 0.0, 123: 0.0} → **RED，B0T 不排期**。诊断轴同样全零：R_new−R_old = 0.00、R_old−R = 0.00。成本帽宽裕（R_new/R actor 输出 token 比 = 1.01）。
- **RED 形态刻画（军规⑲：净零双侧抵消型，episode 级确认）**：三臂行为**确实不同**（总 veto 步 455/431/422、购买率 72.9%/71.9%/72.4%、均决策数 17.74/17.35/17.52、27/96 题存在臂间分歧），但翻转**全部成对抵消**（R_new−R: 3 恢复 vs 3 退化；R_new−R_old: 2v2；R_old−R: 3v3）→ harsh_success 三臂精确同值 28.65%。不是"提示无行为效应"，是"行为翻转存在但净效应为零"。**R_new（恰去 2 条放弃性子句）在 decision_dev 上对回合级成功率的净校准效应 = 0——"提示文本校准微调"未决项在此面板正式测得零，wtyql proposal 级 RED 的 episode 级确认**。诚实边界：MDE 2.51pp（SE 1.28），对 <2.5pp 的效应不敏感；但点估计恰 0 且诊断轴同 0，非功率假象。26.8% 硬集副证边界不变（不同面板，存档不推翻）。
- **P1 fork 判词（预登记 24 fork/≥8 题，实测 24 fork ≥9 题零缺额）**：fork_A 24 评 0 购 0 正奖励、value_mean=0.0 → **W1 前提成立：每个被否 finish 重放得分恰 0（全是放弃式收尾，拦了不亏）**；延续统计：被否后平均 10.46 步继续执行、**24 例中 15 例最终购买**——W1 拦截在本样本把 0 分放弃收尾转化为后续购买（与 round A champion 增益来自 finish 拦截互证）。
- **收口执行**：按 plan v2 §4.1 RED 分支——B0T 不排期、P3（residual_w2rev H0 vs H0+W2rev）不触发（门=GREEN）、线以本判词+smoke r3 全链绿+仪器修复史归档。9B WebShop B 线至此：W1 内化（v3 RED 双侧抵消）、W2 内化（wtyql RED 净负）、提示文本校准（B0 RED 净零）三条内化路径全部判死；W1/W2 留运行时 harness 是正确归宿（讨论记录文档第三节）。

### 迭代 30（2026-12-06，min 臂部署留置配对预登记 + §9.2 两个收口交付物落盘）

B0 判死收的是"内化训练"的门；plan v2 §4.1 还预登记了一个**非训练**的后手——"W1 整体部署效果…或**预算内单独配对的两臂估计**"，§9.2 要求交付"运行时表现 + 主要失败轨迹 + 候选处置"。本迭代把这三件事一次补齐（用户指令"继续推进"，按计划文书既定分支执行）。

**交付物一：R 臂主失败轨迹（离线分析，formal 192 episodes，已完成）**：

- 终止形态：env_done 140 / max_actions 52。
- **52 局不购买失败（27%）全部是预算耗尽**（均 30.0 次决策，长磨局），没有一局是"主动放弃式 finish 收尾"——W1 已把未购买 finish 结局清零（R 臂 unpurchased_finish_end=0），这 52 局是模型磨到最后也没买。
- **85 局买了但严格判失败（44%）**：均 13.0 次决策（不算长），raw_reward 均值 0.529，集中在 0.33/0.5/0.67（=属性/选项选错的典型档位）——买错了东西或买错了选项。
- **判读**：W1 之后的剩余失败质量全部属于**搜索/选择能力**（买错 + 磨光预算），不属于收尾控制流。运行时 harness 在这个域已经把"它该管的事"（放弃式收尾）管完了；能力缺口是轮次 2 训练线的领地，不是运行时组件的领地。veto 步在失败局出现 340 次、成功局 115 次——veto 是正常工作流的一部分（成功局也频繁被拦再继续，与 fork 的 15/24 后续购买互证）。

**交付物二：W2 候选处置（§9.2）**：residual_w2rev bank（25a5bc5b）保持"已编译未使用"（P3 交互对照的触发门=GREEN 未达成）；champion 部署里的 W2 提示**原样保留不改**（R_new 净校准效应=0，改文本没有依据也没有收益）；三臂全部不排训练。W1/W2 组件在部署中的去留由下面的部署留置配对给出定量读数。

**交付物三：min 臂部署留置配对（预登记，先于运行）**：

- **目的与性质**：plan v2 §1 第三类证据——"同 checkpoint 开关组件决定部署时是否值得保留"。这是**估计实验，不挂任何训练门**：无论结果如何都不排训练、不改判定规则。
- **臂与身份**：min = `banks/empty`（digest 1beba6d6，0 组件，B0 三臂全都含 W1、纯 min 从未在冻结面板上测过）新跑评测 × seeds 42/123 × 冻结 decision_dev 96 题（split manifest 93489aa6）；**R 与 R_old 直接复用 B0 formal 冻结产物**（同面板、同种子、同协议）——复用合法性已核：评测链路模块（cli/harness/envs/loop/aggregators）自 14dc1ee 起零字节改动（git diff 为空），工具另断言 policy digest 全臂一致（63eea503…）。
- **读数（各一对，一次 min 跑白拿两个数）**：`R − min` = **W1 运行时部署效应**（主读数）；`R_old − min` = **整个 champion harness 的部署效应**（副读数）。任务级 10k 固定种子配对 bootstrap（同 B0 种子 20261205）、逐 seed 方向、成本轴（每任务 actor 输出 token）。
- **判读规则（预登记，诚实版）**：这是估计不是门槛。若 R−min 点估计 ≥ +2.0pp 且双 seed 正向 → W1 的部署留置价值获得定量确认（与 round A +25pp 的拦截来源、fork 的"拦了不亏"前提互证）。若 CI 跨 0 → 如实报告：该面板上 W1 的 episode 级净效应低于检出限（MDE ~2.5pp），**机制证据（fork：24/24 被拦提案重放得分恰 0、被否后 15/24 最终购买）仍是 W1 留在部署里的主要依据**，成本轴只作参考不入判。
- **实现**：`scripts/webshop_w1_deploy_pair.py`（复用冻结 P2 机器——只 import 不改它——加身份/覆盖/policy 门，fail-closed）+ `scripts/entry_webshop_w1_deploy_9B_8gpu_20261206_r1.sh`（min 臂评测 + ref 产物预门 + 报告）+ `scripts/submit_webshop_w1_deploy_8gpu_20261206_r1.sh`。本地验证：bash -n/py_compile 全过；报告机器对真实 smoke 产物端到端走通（min 用 w1_only 产物作替身 → R−min 恰 0.00、R_old−min=4.17pp 与 B0 smoke 噪声值一致、72 episodes、身份门全过）。B0 工具链冻结不动。
- **流程**：先 smoke（min × 2 seeds × decision_dev_smoke 12 题，配对 r3 smoke 产物 ~20min）后 formal（min × 2 seeds × 96 题，~40min）。

### 迭代 31（2026-12-06，smoke 绿 → formal 绿判读：W1 部署留置价值定量确认，§9.2 全部交付物收口）

- **smoke t-20261206105304-nxas8 succeed（21 分钟）**：2 个 min 产物（1beba6d6，decision_dev_smoke 12 题 × 2 seeds）coverage 全、报告 problems=[]、三臂 policy digest 一致（63eea503…）；机制读数与设计完全吻合——min 臂 0 veto、**58.3% 放弃式 finish 收局**、均 11.25 决策；R 臂放弃式收尾清零 + 46 次拦截、决策数 19.17（拦截强制续跑）；R−min=+8.33pp 双 seed 同向（12 题噪声，栈检查通过即发 formal）。**提交重试教训**：队列满载（88/96 卡）导致 11 连败，第 12 次（10:53）成功——但重试环把成功误判为失败退出（grep 判据没匹配 "was created successfully"）**；军规：submit 判据用 job id 正则 `t-\d{14}-[a-z0-9]+` 匹配，别凭 CLI 成功话术措辞**。
- **formal t-20261206111427-vtao7 succeed（~55 分钟）判读（预登记规则逐字执行，估计实验无训练门）**：
  - **主读数 R − min（纯 W1 部署效应）= +17.71pp，CI [11.98, 23.96]**，双 seed 16.67/18.75 同向，**34 局恢复 / 0 局退化**——CI 远离 0，按预登记分支：W1 的部署留置价值获得定量确认。
  - **副读数 R_old − min（整个 champion harness 部署效应）= +17.71pp，CI [11.98, 23.96]**，双 seed 17.71/17.71，34 恢复 / 0 退化——与主读数**精确同值**：champion 的部署增益在冻结面板上 100% 来自 W1，W2 提示的部署净贡献 = 0（与 B0 R_old−R=0.00 精确互证，两个独立 min-R 链路同数字）。
  - **机制轴（fork 预言逐项兑现）**：min 臂 63.02% 局以放弃式 finish 收局（veto 0 次、均 8.01 决策、成功率 10.94%、购买率 34.38%）→ R 臂放弃式收局 **0.00%**、455 次拦截、均 17.74 决策、成功率 28.65%、购买率 72.92%。34 局翻转全部单向（恢复），无一局因 W1 变差——拦截把 0 分放弃收尾转化为继续购买，** episode 级直接证据**（与 fork 的"24 重放全 0 分拦了不亏 + 15/24 后续购买"互证）。
  - **成本轴（如实入档，非判据）**：W1 的代价 = 更长的有效工作：每任务 actor 输出 token 816.6 vs 444.9（**1.84×**）、每局墙钟 48.9s vs 30.8s（1.59×）。+17.71pp / 零退化 对 1.84× 推理输出——部署上值得，但这是真实推理成本不是免费的。
  - 身份门全过：三臂 bank digest {1beba6d6, 23e1b316, a691cf12}、policy 63eea503… 全臂一致、96 题 × 2 seeds 全 coverage、problems=[]。
- **§9.2 三个交付物全部收口**：①主失败轨迹（迭代 30：买错 44% + 磨光预算 27%，能力问题非收尾问题）；②W2 处置（champion 提示不动、residual_w2rev 不用、不排训练）；③**部署留置定量估计（本迭代：W1 必须留在部署里，+17.71pp [12.0, 24.0] 零退化；champion 整体 ≈ W1 单独）**。plan §1 第三类证据（同 checkpoint 开关组件定去留）在 WebShop 9B 上正式测得。
- **线最终形态（WebShop 9B 全景）**：W1 = 运行时部署必留（本迭代定量）、内化判死（v3 RED）；W2 提示 = 部署净零、内化判死（wtyql/B0 双 RED）；能力缺口（买错/磨预算）= 轮次 2 训练领地。**B 线至此全部收口，无未决项。**

（后续迭代随运行推进追加。）

---

## 六、遇到的问题与解决（问题史，随线追加）

1. **烟测 r1（t-20261205122751-y5o13）双根因失败（2026-12-05）**：P2 的产物 glob 写死 split 名；fork 重放源误用 `executed_action_text`（该字段仅在组件改写时才赋值，None≠"没执行"）。均已修复并本地回归（见迭代 26）。**沉淀：字段语义以写入方源码为准，不要按字段名望文生义——"executed_action_text=None" 的真实含义是"采样即执行"，不是"什么都没执行"；探针/重放类工具的执行真值只能取自事件流。**
