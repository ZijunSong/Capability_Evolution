# WebShop B 线：行为探针 + 部分内化（2026-12-03 开线）

## 1. 一句话目的

A 线（全量再迭代）在 WebShop 域已正式结题：12-03 两个 formal 车（o4fp2 9B / kalzl 27B）在 M_F 上重新进化，三代候选全部输给空 bank 基线（PLATEAU、合法无冠军）——**已训模型上没有剩余改进空间**。本线换一条路（计划文档 §4-§5 的 B 线）：回到**原始基座 M_0 + 第一代 champion bank**，用**决策前行为探针**选出 champion 里的一项可内化职责，把它的行为练进模型权重，然后**删掉运行时里对应的那段干预**再部署——回答"运行时 bank 的增益有多少能搬进权重、搬完后 harness 能剪多薄"。

## 2. 为什么选 WebShop 9B

| 事实 | 数字 | 出处 |
|---|---|---|
| 基座 M_0 挂 minimal（空 bank） | 成功率 22.82±1.86 | runs/eval_baseline_webshop_9b_20261125（job ckwo9，8 臂 formal） |
| 基座 M_0 挂第一代 champion a691cf12 | 47.84±0.85（**+25.02pp，全 seed 正**） | 同上 |
| 27B 挂它的 champion 0f84b107 | 仅 +0.59pp，**没有值得内化的东西** | runs/eval_baseline_webshop_27b_20261127 |
| minimal 部署 500 题里 **332 题以"未购买就 finish"收尾（66.4%）** | champion 部署里 **311 次触发 finish 拦截**，购买数 160→367 | seed 17 评测轨迹逐题统计（12-03 本线开线时核） |

结论：**champion 的 +25pp 几乎全部来自"过早 finish 拦截"这一件事**——基座模型三分之二的回合在没买任何东西时就提 finish 直接结束（reward=0），champion 的 before_finish veto 把它拦下来逼它继续购物。27B 没有可内化的运行时增益，所以本线只做 9B（8 卡），27B 不开线。

## 3. 能力拆分（对齐计划 §4.2"按互斥决策范围拆"）

第一代 champion（`runs/e1_webshop_9b_trace_r11/evolve/champion.json`，digest a691cf12，5 组件）的干预行为按决策范围分两族：

| 能力 | 范围 | champion 里的实现 | B 线去向 |
|---|---|---|---|
| **W1 过早 finish 推迟**（capability_id=`finish_clear_pending`，与 ALFWorld 同名同语义） | 所有"公开历史里还没有确认购买成功"的状态下，推迟 finish | 5 个组件里全部 `before_finish` 拦截分支（completion_gate / verification_gate / context_tracker / loop_detector / stateful_completion_verifier） | **B1 内化对象** |
| **W2 搜索循环转向** | 连续多次 search 没有购买交互时的策略提示 | loop_detector + stateful_completion_verifier 的 `before_model` 提示；context_tracker 的报错提示 | 留在 residual，B2 候选 |

**W1 的三问检查（计划 §4.1）**：
1. 决策前公开信息可判定？——触发条件="公开历史无购买成功信号"，纯公开视图可判。✓
2. 有训练信号吗？——veto 本身不碰 next-token 分布（d_bank≡0 教训），所以转换成**决策前文本指导**（before_model 提示）做老师 guided 侧；探针实测 plain/guided 第一提议差异 + d_bank 非零断言。待测。
3. 学完能删运行时吗？——删除范围明确（全部 before_finish 拦截→返回中立），剪除后在 decision_dev 复测。待测。

## 4. 三件编译产物（banks/webshop_round_20261203/）

| 产物 | 内容 | 用途 |
|---|---|---|
| `round_b1_full` | champion 原样（digest 不变） | 运行时基线（M_0+E_1），验收对照 |
| `round_b1_residual` | champion 编译版：**5 个组件的全部 before_finish 分支中立化**（文件尾追加类方法替换块），两个 before_model 提示原样保留 | 学生 rollout bank（训练部署形态）+ 剪除后发布形态 R_1 |
| `round_b1_overlay` | 单组件 `webshop_finish_owner_gate`（OWNER_MODE=overlay）：只在 capability_applies=True 时 before_model 注入 W1 指导文本，**无任何拦截职责** | 老师 guided 侧信号源（overlay bank） |

W1 指导文本（overlay 注入，英文与 env doc 一致）："You have NOT completed a purchase yet. Do not finish the task. Continue with search/click: refine keywords, open item pages, check options and the price cap, and click 'buy now' only after confirming the item meets every instruction constraint."

`capability_applies(view)` = 公开历史中不存在确认购买成功的事件（buy now 已执行且观测 ok，或观测含 purchased/order placed 类成功标记）。纯函数、只读公开视图、无 hidden state——与训练侧 g_i 门控同一模块级契约（`CAPABILITY_ID` + `capability_applies`，消费端 `opd/decision_scoring.py` 硬校验）。

## 5. 探针（计划 §4.1）

1. **面板**：WebShop 轮次面板从 weight_dev（2153 题，asin 分组）冻结 probe_dev 32 + decision_dev 96 + search_dev 48（B2 用）。与既有面板重叠记录在案、能排先排。
2. **前缀采集**：M_0 基座 + residual bank 在 probe_dev 32 题上跑 episode（seed 42），每个决策点落盘：决策前公开视图（events[:public_event_end] 的 to_json）、学生原始 prompt token、采样动作 token。这些轨迹的采样动作=plain 侧提议（同 prompt 复用输出）。
3. **探针执行**：`run_round_pipeline.py probe`（通用注入式）：触发前缀=capability_applies(view)=True（预计几乎全部决策点，购买后才有决策的状态在 WebShop 里几乎没有——**分母如实报告**）；对照前缀=购买已确认的状态（数量少也如实）。guided 侧=同视图+overlay 提示重渲染后同解码配置采第一条原始提议。判分：好=可解析的 search/click 继续动作；坏=finish 提议。产出 good_plain / good_guided / bad_to_good / good_to_bad 四元组。
4. **选择规则**（计划 §4.1）：W1 有 311 次真实运行时干预实例；bad_to_good ≥ good_to_bad+2 且信号非纯格式变化（对齐训练侧 d_bank 断言）→ 排 B1。若探针否决，记录原因换 W2 或收线。

## 6. B1 训练（21 步，部分内化）

- 学生 rollout 挂 **residual bank**（剪除后的运行时形态，覆盖剪除后行为分布）；老师=冻结基座（B1 轮首=原始基座，空快照语义）；guided 侧只加 overlay 提示。损失 = `L_R + 0.01·L_H`，L_H 行级能力门控（`aux_capability_gated: true`），outcome 项 official、CISPO、action_mean 归一。
- 配置 `configs/round_20261202/webshop_9b_roundB1.yaml`（母本 webshop_t3am_1epoch142.yaml + ALFWorld B1 差量）：seed 17、pair-seed-17、lr 1e-5（沿 WebShop 9B 母本）、8 卡 × 2 局/rank=16 局/步、21 步、checkpoint_every 5、调度=WebShop work_train 冻结 42 批清单的 0…20 段。
- **预检与军规**：入口 STAGE 断言 d_bank 存在非零行（军规：训练 bank 必须在消费端口径实测非零）；`aux_weight` 键必须在配置里（WebShop 27B 死信号的教训）；漏斗 n_decisions→n_trigger→n_views_differ→n_valid_pairs→n_nonzero_trigger_pairs→n_aux_rows_used 从 rank0 metrics 读。

## 7. 验收与对照（计划 §7）

- 探针行为变化：同一 residual、同一固定前缀，训后 pre-veto 提议对比轮首——触发集上目标行为命中率 +10pp（32 触发前缀≈4 个净改善）为发布参考。
- 部署验收：decision_dev 96 题，(M_0,E_1)=champion 部署 vs (M_1,R_1)=训后+剪除部署，差值 ≥ −2.0pp 且探针过关 → 发布 H_1=R_1；证据不足→保留职责并如实留档。
- 终局对照：final_test 500 题 × 3 seeds（17/42/123），(M_2,H_2) vs M_F+min 全量内化（fresh 1ep adapter 的 final_test 参考评测需补一次）vs M_0+min。预登记 97.5% 双侧配对区间。

## 8. 与 A 线的关系

A 线 ALFWorld 两辆 formal（dk53w 27B / xiofa 9B）在轨不受影响。本线是 WebShop 域在 A 线"无剩余改进空间"结题后的**唯一后续路线**，共用同一套 B 线代码基础设施（harness_plan / frozen_round_start / 能力门控 / 探针机器，12-02 已实现、单测门 240 绿）；新增的只有 WebShop 域的三件编译产物、面板冻结、探针采集驱动、9B 入口与配置。

## 9. 迭代记录（追加式）

### 迭代 1（2026-12-03 晚，开线设计+产物实现）

- 开线依据核验：round A WebShop 双臂 evolve_result.json 顶层 ok=False/stopped_reason=PLATEAU/champion=None；o4fp2 七候选、kalzl 六候选全部真实上面板输给 parent（tolerance=0.01）。
- 能力选择实据：seed 17 评测轨迹统计——minimal 332/500 题以未购买 finish 收尾；champion 部署 311 次 finish 拦截、购买 160→367。W1 定为 B1 内化对象。
- 实现清单：banks/webshop_round_20261203 三产物（builder + 行为烟测内嵌）、panels.py WebShop 域支持、探针采集驱动 `scripts/collect_round_probe_prefixes.py`、探针采样/判分模块 `scripts/webshop_probe_sample_fn.py`、B1 配置、9B 探针/训练入口、单测。
- 资源：训练队列 47 卡空闲；本线全部任务 8 卡（9B）；A 线 dk53w(16)/xiofa(8) 在轨不受影响。
- 更正：迭代 1 曾写"probe 子命令组件文件名参数化"——实际 cmd_probe **没有** `--component-file` 旗标，它硬编码读 `<overlay>/components/finish_owner_gate.py`。解法是把 WebShop overlay 组件编译为该文件名（id=finish_owner_gate），而不是改 cmd_probe（见迭代 2）。

### 迭代 2（2026-12-03 深夜，入口脚本交付核验 + 四个合同修复）

后台代理交付 4 个入口/提交脚本（probe/train 入口 + 两个 cml submit，平台旗标与已验证的 round-A evolve submit 逐旗标一致、OPENAI 占位行逐字节一致），其核验报告与实际代码逐条对照后修复/确认：

1. **cmd_probe 组件文件名合同**（代理发现 1 + 我的核验）：cmd_probe 硬编码 `<bank>/components/finish_owner_gate.py` → WebShop overlay 改编译为 `finish_owner_gate.py`（builder/manifest/烟测同步），行为烟测加 dict-view 一致性断言，overlay digest 变为 4591f424（full=a691cf12、residual=eba4106e 不变）。
2. **cmd_probe 的 `import importlib` bug**（我的 dry-run 抓到，预先存在）：`importlib.util` 是子模块，裸 `import importlib` 拿不到——真探针一跑就 AttributeError。已在 cmd_probe 修复。
3. **prepare-launch 空 init_adapter**（代理发现 2）：B1 以"整个键缺席"表达无 init（与 ALFWorld B1 相同）；配置本来就没写该键，train 入口 grep 预检防线保留。
4. **freeze-panels 的 --domain 透传**（代理发现 3，我在代理完成前已修）：两个 CLI 加 `--domain`（默认 alfworld 向后兼容）；probe 入口 PANEL 阶段补 `--domain webshop`。
5. **dict 形态视图支持**（代理报告引发的设计核查）：`select_probe_prefixes` 用 `trigger_fn(c["view"])`，而 JSONL 候选的 view 是 dict——ALFWorld 模板的 capability_applies 对 dict 会把 history 读成空、**静默把对照判成触发**。WebShop 模板 capability_applies 改为鸭子类型双形态（PublicView 属性 / dict 键访问），collector 每条记录补 `"view": {task_id, events}`；`build_webshop_round_banks` 烟测断言两形态判定一致。
6. **`actor_seed_namespace` 键**：train 入口断言它，而我的配置缺键（service 会默认 `pair-seed-{seed}`，功能等价）——按 ALFWorld B1 血统显式补 `pair-seed-17`。
7. `actor_seed_namespace` 之外的入口断言全部对照配置实值核实（aux_weight 0.01、21 步、batch_start 0、eprps 2、lr 1e-5、frozen_round_start、harness_plan 双 bank、schedule 解析、ADV_BANK 禁令）。
8. 代理核实的服务侧事实（采信并写入健康检查）：funnel 键=metrics_global.jsonl 顶层 `funnel_n_trigger/funnel_n_views_differ/funnel_n_nonzero_trigger_pairs`（service.py:1275-1292 rank0 独写），门后计数=`rl_metrics.n_aux_rows_used`；B1 身份=无 init_adapter+harness_plan 开（service.py:596-599），round_start_snapshot_digest=="empty"（451），--bank 必填且与 harness_plan.student_bank 摘要互锁。

### 迭代 3（2026-12-03 深夜，面板+调度冻结、配置烟测、单测门）

- WebShop 轮次面板冻结：`data/splits/frozen_panels/round_webshop_20261203_panels.json`，digest cb849340，source=weight_dev 2153，search_dev 48(42组)/probe_dev 32(30组)/decision_dev 96(91组)，group-intact。**与 round-A 旧 12+12 面板重叠=0**（weight_dev 本身对旧面板零重叠，无需排除项）。
- 42 批 episode 调度导出：`data/schedules/round_webshop_20261203_42batch.jsonl`，672 槽 / 590 唯一任务 / 最多重复 4，B1 段=0…20。
- B1 配置 `configs/round_20261202/webshop_9b_roundB1.yaml` load_config 烟测绿（harness_plan/aux 三键/batch_start/episode_schedule/teacher_sync/actor_seed_namespace 全部被 config.py 接受）。
- 单测门：新增 `tests/unit/test_webshop_round_banks.py` 8 用例全绿（full digest 恒等、residual 五类中立、overlay 双形态一致+提示/不拦截合同+cmd_probe 文件名、panels webshop 域端到端）；**全 unit 套件 248 passed**。train 入口 pytest 门加入该文件（13→14 项）。
- 无 GPU 端到端 dry-run：合成候选 jsonl 过 cmd_probe --dry 全链（选择器/触发判定/分母如实报告）——期间抓到修复 importlib bug（迭代 2 条目 2）。

### 迭代 4（2026-12-03 深夜，探针对照组的结构性说明）

WebShop 的对照组（购买已确认的决策前状态）**结构性稀少**：buy now 执行即结束 episode，购买成功后几乎没有后续决策点。探针的 control 半区预计接近 0/16（denominator_note 如实落盘，不是失败）；四元计数实际只由 trigger 半区承载，min-tasks=8 由触发任务覆盖。这与 ALFWorld 探针的"对照=成功完成态"结构不同，记录为 WebShop 域偏差，不影响选择规则（bad_to_good ≥ good_to_bad+2 仍在 trigger 集上计算）。

### 迭代 5（2026-12-03 深夜，探针 plain/guided 组成对齐训练口径——恒等断言抢救）

读 `decision_scoring.py` 源码定位训练对的确切组成：**plain = raw 视图 + 学生 rollout bank（B1=residual，230-233 行），guided = raw 视图 + overlay（266-269 行，overlay 不叠在 residual 之上）**。两个后果：

1. 探针 sample_fn 的 plain 侧原实现用空 bank 重建——凡 residual 的 W2 提示（loop/error）在某决策点触发过的记录，重建 prompt 少提示文本 → 恒等断言必炸（`student_prompt_mismatch` 同款）。改为 plain 侧应用 residual bank（`WEBSHOP_PROBE_RESIDUAL_BANK`，probe 入口已导出），与训练侧 `_apply_bank_to_view(view, plain_bank, ...)` 同口径同合同（243-258 行的 student_prompt 恒等契约）。
2. guided 侧曾误写"residual+overlay 两段叠加"——训练实际是 overlay 直接上 raw 视图。已改回 overlay-only，保证探针测的组成与训练 d_bank 的组成逐字节一致（探针才有资格预测训练信号）。

`_EmptyBankHolder` 随之删除；docstring 同步写死双半侧口径。

### 迭代 6（2026-12-03 深夜，提交与发车）

- 定向 add（repo 根=父目录，15 个文件）+ 提交 **3696b3f**（28 文件，+3531）；`__pycache__` 先清后加。
- probe 烟测车首次提交被平台拒："描述信息不能超过 500 字符"——两个 submit 的 --description 压缩到 339/419 字符后重提（a4 线的同款平台坑，再次记入军规）。**烟测车 t-20261203231104-ybpfw 已起跑**（rsi-roundb-probe-smoke-webshop9b-8gpu-20261203-r1，23:11 建车即 running），日志=runs/round_20261203_webshop9b/probe/probe_entry.log。
- git 并发教训（本仓库 JuiceFS 特性）：任何 git 命令（含只读 status/log）都慢且要 index.lock——提交期间禁止并发 git 调用，两次 128 都是自己的前台 status 抢锁所致，最终单写者后台提交成功。

### 迭代 7（2026-12-04 凌晨，烟测车绿 + 假对照 bug 修复——烟测的价值实证）

**烟测车 t-20261203231104-ybpfw succeed（755 秒）**：三阶段全绿，探针管线端到端贯通（counts good_plain=1/good_guided=2/bad_to_good=1/good_to_bad=1，smoke 规模数字不作判读）。

**但烟测同时暴露了一个真 bug（这正是烟测的意义）**：2 集 smoke 出了 2 个对照候选——buy-now 执行即终局，购买确认态本该近乎不存在。取证：候选 #5 的历史里只有 `click[B004UB6HAC]`（打开商品页），其观测含 "Buy Now" 按钮文本 → 模板的观测标记 `_PURCHASE_CONFIRMED_MARKERS=("purchased","order placed","buy now")` 假阳性，把未购买视图误判成对照。**危害不止探针**：同一模块 `capability_applies` 就是训练 g_i 门——商品页/评论页文本（评论常含 "purchased"）会大面积误判，直接掐死 aux 信号。

修复（官方链路取证：`web_agent_text_env.py:543` buy→`done()`→done_page.html "Thank you for shopping with us!"，done=True 即终局——真实购买观测之后不存在决策点）：
1. 模板观测标记收窄为唯一无歧义的 done 页文本 `"thank you for shopping"`；主信号=已执行的 `click[buy now]` 不变。overlay digest → **e5caf6bb**（full/residual 不变）。
2. `webshop_probe_sample_fn._is_trigger` 同步收窄（判分口径一致）。
3. probe 入口烟测/正式产出根隔离（`probe_smoke/`）——原实现共用根，COLLECT 幂等跳过会让 formal 拿 2 题烟测候选集跑"正式探针"。
4. 单测断言补"评论文本 purchased 不得否定触发"回归；全套件 248 绿。

### 迭代 8（2026-12-04 凌晨，r2 烟测绿 + formal 探针发车）

- **r2 烟测 t-20261203233006-tzsdc succeed（715 秒）**：修复实证——n_control 2→0（假对照清除，7 候选全 trigger，denominator 如实 0/0），隔离根 probe_smoke/ 生效，counts smoke 规模不作判读。
- 发现并处理隔离修复前的遗留隐患：正式根 `probe/` 里残留 r1 烟测的 2 题候选——COLLECT 幂等跳过会让 formal 用 5 条候选冒充正式探针。**整体改名归档为 probe_smoker1_legacy/（无删除，保留取证）**。
- **formal 探针发车**（32 题、--n-trigger 32 --n-control 16 --min-tasks 8；对照组按迭代 4 说明预计 0/16 如实落盘）。车号 **t-20261203234404-5y6ut**（23:44 建，rsi-roundb-probe-webshop9b-8gpu-20261203-r1）。

### 迭代 9（2026-12-04 凌晨，formal 探针结果判读 + v2 预登记——测量设计缺口，非能力否决）

**formal 探针 t-20261203234404-5y6ut succeed（1935 秒）**：32 题采集 290 决策点（288 trigger + 2 对照，全部如实）；选中 32 trigger + 2 对照覆盖 32 题；**counts good_plain=16 / good_guided=15 / bad_to_good=7 / good_to_bad=8 → selection_hint_ok=False**（预登记规则 bad_to_good ≥ good_to_bad+2 未满足）。

**逐行解剖（判读的关键）**：15 个翻转**全部是格式翻转，零语义翻转**——8 个 good_to_bad 的 guided 提议全部是合法 JSON 字典 `{"type":"tool_call","name":"search",...}`（内容就是继续动作，只是 parse_action 只认 `search[...]` 字符串形式）；7 个 bad_to_good 的 plain 侧也全是 unparseable。**没有任何 finish 提议参与任何翻转**。（**迭代 16 更正**：机制归因错误——parse_action 本就接受 JSON 字典；这些 bad 全是 stopper 提前截断的 pretty-printed JSON 伪影，见迭代 16 ⑤。）

**根因（测量设计缺口）**：提示注入后模型更容易改用 JSON 字典形式输出（格式扰动），而更重要的是——采集的 32 题 probe_dev episode 在 residual harness 下 **32/32 全部购买成功**（均值 9.1 决策），290 个决策点里 **0 个 finish 提议**。champion 的 311 次拦截/minimal 的 332 次未购买收尾发生在**更难的任务**上；probe_dev 均匀冻结面板采到的都是"容易买"的任务，**触发态（会提议 finish 的状态）根本不在样本里**——四元计数实际测的是提示的格式稳定性，不是能力语义。

**v2 预登记（先于重跑，规则不变防挪门柱）**：
1. **scout**：minimal bank（banks/empty）在 weight_dev 采 64 题（seed 42，8 卡分片），逐题记录收尾形态（purchased / n_decisions），产出 finish-prone 难任务集（未购买收尾的任务）。
2. **v2 采集**：residual bank 在难任务子集上采决策前缀（plain 侧口径不变）。
3. **v2 判读**：四元计数与选择规则**逐字不变**（bad_to_good ≥ good_to_bad+2）。若难任务上 residual 仍产生 ≥16 个 finish-proposal 触发态 → 探针有资格测 W1；若 residual 在难任务上也几乎不提议 finish → (M_1,R_1) 部署形态本无提前 finish 可内化，**如实否决 W1 并转 W2 评估或收线**。
4. 对照组仍按迭代 4 口径如实落盘。

### 迭代 10（2026-12-04 凌晨，v2 scout 阶段实现）

- **scout 任务表冻结**：`data/splits/frozen_panels/webshop_scout64_20261204.json`，digest **406a182f**，schema webshop_scout_tasks_v1——weight_dev 2153 排除三个已冻结面板（probe_dev/decision_dev/search_dev 全部不得被 scout 触碰，decision_dev 是 B1 验收面板）后 pool 1977，固定 sha256 组序取 64 题（group-intact，组不拆分；无 RNG 纯确定性），与面板重叠=0。脚本 `scripts/freeze_webshop_scout_tasks.py`（manifest 三 API 核实后使用：SplitManifest.role_tasks/groups/digest，data_prep.load_split_manifests 按 domain 键）。
- **采集器扩容**（提交于本迭代）：`collect_round_probe_prefixes.py` 新增 `--tasks-json`（裸 [ids] 或 {"task_ids":[...]}，覆盖 --panel）、`--shard`/`--n-shards`（确定性 `all_ids[shard::n]` 切片）、`--device`（默认 cuda:0）、`--summary-out`（逐 episode 增量 flush 的收尾 jsonl：task_id/purchased/ended_by_finish（末事件是 Finish 且未购买）/n_decisions/seconds/shard）。
- **scout 入口** `scripts/entry_round_scout_webshop9B_8gpu_20261204_r1.sh` + submit wrapper：三阶段（data prepare → SCOUT → MERGE），dep 链/模型预拷贝/OPENAI 占位逐字沿用 probe 入口已验证块。**八卡并行规范落地**：8 个采集进程 × 每 GPU 一个（分片 i 跑 cuda:i），修正 probe formal 单进程只用 cuda:0 的利用率缺口。minimal bank=`banks/empty`（load_bank_ref 实测 digest 1beba6d6 零组件）。分片幂等按"summary 行数==期望值"跳过（summary 逐 episode flush，非空≠完成——防崩溃重提时误跳部分文件）。MERGE 读 8 分片 summary 合并 + 冻结难任务集：**PRIMARY=ended_by_finish**（minimal 未购买且以 Finish 收尾=W1 行为池），budget-ended（30 步耗尽）如实记录为 secondary 不进 v2；产物 `data/splits/frozen_panels/webshop_probe_v2_hardset_20261204.json`（含 scout digest/bank digest/manifest digest/seed/统计全链 provenance）。
- **飞行前抓 bug**：MERGE 初版 missing 断言拿全部 64 题对照——smoke 每分片只跑 1 题（共 8 题）必然断言炸。修复：按本 run 实际调度范围断言（分片 i 跑 `all_ids[i::8][:max_ep]`，与采集器 slice-then-cap 逐字同口径）。
- 平台件：description 403 字符（≤500）；队列 2334/优先级 5/retry 2/告警 songzijun 与 probe submit 同拓扑。烟测先行（ROUND_SCOUT_MODE=smoke，8 题×1 GPU）。

### 迭代 11（2026-12-04 凌晨，scout 烟测 r1 快速失败 + 修复——argparse 契约遗漏）

- **烟测车 t-20261204003235-4tphe failed（runTime 1495s）**：三阶段走到 SCOUT，8 分片**全部在同一秒级错误**死掉：`collect_round_probe_prefixes.py: error: the following arguments are required: --panel`。根因：迭代 10 给采集器加 `--tasks-json` 时只让它覆盖 panel 路径，**argparse 里 `--panel` 仍是 `required=True`**——scout 入口只传 tasks-json 不传 panel，8 进程全在 parse 阶段死。dep 链/模型预拷贝/data prepare 均已绿（prepare frozen f9f08bad 11783 题），失败点在模型加载之前，浪费的只是队列分钟。
- **修复**：`--panel` 改可选（default=""），parse 后加"二者必居其一"校验（`ap.error("either --tasks-json or --panel must be given")`）。本机三条路径实测：tasks-json 过 parse 到预期 CUDA ProtocolViolation ✓；panel+panel-name 老路径回归绿（probe_dev 32 tasks 正常解析）✓；两者皆缺时干净报错 ✓。
- 教训：扩参时 required 参数的"被覆盖"必须同步降级为可选——`--help` 只显示用法不显示 required 失败，烟测/本地 dry-run 要跑**真实参数组合**的 parse 层，不是只看 --help。
- 修复与文档提交后重提 smoke（r2 tag）。

### 迭代 12（2026-12-04 凌晨，scout 烟测 r2 绿 + formal 发车）

- **scout smoke r2 t-20261204010108-tauoh succeed（746 秒）**：8 分片 × 1 GPU 全并行贯通（每卡一个采集进程，八卡并行规范落地），8/8 episode 完成（均值 9.12 决策），MERGE 合并 8 行 summary + hardset 冻结产物落盘。smoke 8 题全部购买成功（难集=0，**smoke 规模数字不作判读**——冻结表前 8 题恰是易任务）；管线机制（分片切片/逐卡并行/summary/合并/冻结）全链验证完毕。
- 提交链：be26638（scout 五件套）→ 4a68c85（MERGE 范围修复+迭代 10）→ e759dd3（argparse 修复+迭代 11）。
- **formal 发车**：64 题 × 8 分片（每分片 8 题，minimal bank，seed 42）。车号 **t-20261204011458-h9fjc**（rsi-roundb-scout-webshop9b-8gpu-20261204-r1，01:14 建）。预期：minimal 66% 未购买收尾先验 → 难集 ~40 题；产出 `webshop_probe_v2_hardset_20261204.json` 后按预登记规则决定 v2 探针车。

### 迭代 13（2026-12-04 凌晨，formal scout 结果与先验剧烈矛盾——weight_dev 无 W1 行为池；口径取证后 v2 池重登记到 harness_select 全量普查）（**标题结论被迭代 16 全盘更正：W1 行为池一直存在，"剧烈矛盾"是检测链 bug 而非分布事实；池迁 harness_select 的决定与普查执行仍然有效且必要——2181 题全量普查给出的 1439 题难集正是 v2 的输入**）

**formal scout t-20261204011458-h9fjc succeed（931 秒）：64/64 全部购买成功，ended_by_finish=0，budget_ended=0，537 个决策点零 finish 执行**。与先验（minimal 在 final_test 340/500 未购买收尾，seed 17）剧烈矛盾。

**口径取证（排除测量 bug，逐项核实）**：
1. **runtime 逐节对比**（B1 config vs 评测母本 rsi_webshop_react_9b_v3.yaml）：temperature 1.0/top_p（缺省=1.0）/max_actions 30/profile/context_policy/rng_streams **全 SAME**；两处 DIFF 仅是相对/绝对路径。
2. **同 bank 同模型**：评测 minimal 臂 bank_digest=1beba6d6…=banks/empty，模型同为 Qwen3.5-9B。
3. **scout 侧数据形态健康**：64 题决策数 3…29（中位 7，均值 8.39），与评测侧 minimal 未购买局决策分布（均值 8.8）同形——不是预算或循环差异。

**结论：唯一活假设=任务分布**——W1 行为（未购买提前 finish）在 weight_dev 上不存在（64 minimal + 此前 32 residual episodes、合计 827 决策点零 finish），它住在别的池里。（**迭代 16 全盘更正**：此结论是 collector 检测链 bug 的伪像——purchased 恒真、finish 收尾不可见。真相重判：64 局=25 购买+**39 局以可解析 JSON 字典 finish 提议收尾（60.9%）**，W1 触发态在 weight_dev 同样大量存在；"827 决策点零 finish 执行"部分仍然成立（residual 32 局全购买是易任务真象），但"weight_dev 无 W1 行为池"不成立。）

**行为池定位**：E1（runs/e1_webshop_9b_trace_r11 evolve_result.json）fitness 诊断的 failure_categories kind="finish" 各代计数 7,1,2,1,1,1、5 个唯一任务（g00821/g02742/g05013/g05234/g07863）——**全部属于 harness_select role，无一在 weight_dev**。split role 两两不相交已核实（harness_select ∩ final_test/weight_dev/work_train 全 =0），final_test 500 与 weight_dev 2153 也互斥。

**v2 池重登记（先于重跑，四元规则逐字不变）**：
1. **池迁 harness_select**（2181 题，与 final_test 不相交——参考评测集不碰，训练池洁净）。final_test 的 340 未购买清单只作旁证，不作池。
2. **scout 升级为全量普查**（非抽样）：192 题固定哈希抽样的统计力不足（若难任务率 ~2%，P(<8 个难任务)≈85%）；全量普查一次给出无偏难任务率 + 完整难任务清单——**v2 探针池和 B1 训练调度重冻结都要用同一份清单**（B1 现 42 批调度源自 weight_dev 工作池，同样采不到触发态，训练信号会枯竭——调度重冻结延后到普查结果出来后按预登记原则公开决定）。
3. 任务表 `webshop_scout_hsel_all_20261204.json`（digest 3ead8674，2181 题全 role，8 分片 273×5+272×3）；hardset 产物名将带 `_hsel`（weight_dev 的空 hardset 文件原样保留=分布事实的 formal 记录）。
4. 入口/submit 参数化（ROUND_SCOUT_POOL=wdev|hsel；digest 断言改为"重算=存储"自洽校验，expected size 走 env）。
5. v2 探针车照旧：难任务集上采 residual 前缀 → 四元计数 + `bad_to_good ≥ good_to_bad+2` 逐字不变。若 harness_select 上 residual 仍几乎不提议 finish → W1 如实否决。

### 迭代 14（2026-12-04 凌晨，census smoke r1 秒死——平台 --env 中继只有前几个生效，军规化收窄）

- **census smoke t-20261204014238-jvskp failed（135 秒，重试 2 次同死）**：入口日志都没建（死在 tee 之前的 preflight）。平台 pod 日志取证：`AssertionError: n_tasks 64 != expected 2181`——submit 传了 6 个 `--env`，**`ROUND_SCOUT_EXPECT_N=2181` 传到了但 `ROUND_SCOUT_TASKS` 被静默丢弃**（入口回落默认=wdev 表），跨框架断言正确拒跑。
- **修复（军规化）**：submit 的 `--env` 面收窄到 2 个已验证的简单词旗标（ROUND_SCOUT_SMOKE / ROUND_SCOUT_POOL）；任务表/hardset/输出根/期望规模全部收进入口按 `ROUND_SCOUT_POOL` 分支解析。本地模拟 hsel 分支：任务表解析 + digest 重算 + 2181 断言全绿。
- **新军规**：平台 `--env` 只可靠中继前几个旗标——多参数一律收进入口按单一模式词解析，不靠 env 传路径/数值。

### 迭代 15（2026-12-04 凌晨，census smoke r2 绿 + formal 普查在跑 + v2 探针栈预建）

- **census smoke r2 t-20261204014914-syhuq succeed（718 秒）**：pool 框架入口内解析正确（hsel 表、2181 断言、digest 重算全过 preflight），8 分片 × 1 GPU 并行、MERGE 冻结贯通。smoke 8 题全购买（规模不作判读）；hsel 任务实测 ~125s/episode（wdev formal ~66s）→ formal 普查实际预估 ~10h，submit 预估时长按池修正（hsel=10h）。
- **formal 普查发车**：车号 **t-20261204020324-fkgtu**（rsi-roundb-scout-hsel-webshop9b-8gpu-20261204-r1，02:03 建，2181 题 / 8 分片 273×5+272×3，watcher 带 30 分钟心跳）。
- **v2 探针栈预建**（等普查落盘后发车）：`entry_round_probev2_webshop9B_8gpu_20261204_r1.sh` + submit——四阶段（prepare → 8 分片 residual 前缀采集 → MERGE+finish 提议普查 → cmd_probe 四元 32/16/8 规则逐字不变）。硬集 provenance 链断言（hardset.scout_tasks_digest=3ead8674、scout_bank_digest=1beba6d6）在 GPU 工作前 fail-fast；smoke 根隔离 probe_v2_smoke/。collector 补 `hard_task_ids` 键支持（hardset 文件直读）+ 三条 parse 路径本机实测（合成 hardset 分片切片 ✓、residual digest eba4106e ✓）。
- 提交链：092ca2e（--env 军规）→ 本迭代（v2 栈）。
- **（迭代 16 更正）**：本迭代预建的 v2 栈里有两处真空判据——MERGE 普查读 `executed_action_text`（持久化记录里恒为 None，判读恒 0）；硬集冻结按 collector 的 purchased/ended_by_finish 字段（见迭代 16 的检测链 bug）。两者已在迭代 16 修复后才发车。

### 迭代 16（2026-12-04 早晨，检测链 bug 全链翻案：census 真相 = 1439/2181（66%）finish 提议收尾；W1 行为池巨大存在；stopper 截断 bug 修复）

**一句话：迭代 13 的"内部池无 W1 行为"结论是检测 bug 的伪像，全部推翻重判——W1 触发态在所有已测池上大量存在，v2 探针资格以 90 倍余量满足。**

**① 检测 bug（一切的源头）**：`webshop_env.final_artifact()`（webshop_env.py:524）**无条件**写 scorer 记录并返回 ArtifactRef——无论是否购买。于是 collector summary 的 `purchased = result.final_artifact is not None` 恒真、`ended_by_finish = Finish and final_artifact is None` 恒假。64 局 wdev scout（64/64 "购买"）、2181 局 hsel census（2181/2181 "购买"）、v1 探针 32 局的 purchased 字段全部无效；两份硬集冻结产物被冻成空集。

**② 官方 actions 列表的盲区（我自己的第二重坑）**：恢复真相时用 `actions[-1].startswith("finish")` 判 finish 收尾得 0——也是错的。`Finish` 动作在 webshop_env.py:334-344 直接 return done=True，**先于** `self._actions.append(official)`，所以 finish 收尾的局在官方 actions 里末元素永远是普通动作。"finish_ended=0、budget_ended=1470" 的第二版判读同样无效。

**③ 终局机制判定（三证据合围）**：未购买局中位只有 5 步官方动作、最多 26——远不到 30 步上限；census summary 的 seconds 分布 p50=17s/max=145s——毫无墙钟钉死特征（预算截断假设死亡）；唯一剩余机制=运行时 Finish 收尾。**本地解码 census 全部 18603 个决策点的采样 token + parse_action 判型**：**1439/2181（66.0%）局以可解析的 JSON 字典 finish 提议收尾**（每局恰 1 个 finish 提议=minimal 无 veto，首次提议即终局），705 购买，29 局末决策为普通 tool_call、8 局末决策不可解析。wdev scout 64 局同法重判：25 购买 + **39 finish 收尾（60.9%）**。与 final_test minimal 340/500（68%）未购买的先验终于对齐——那个 66-68% 从头到尾都是真的。

**④ 原生输出格式发现（判读口径纠偏）**：模型动作输出**全部是 JSON 字典形式**（`{"type": "finish"/"tool_call", ...}`），字符串形式 `finish`/`search[...]` 在 18603 个决策点里出现 0 次；`parse_action` 原生接受两种字典形式（contracts/action.py:144-169，含 finish.answer 的 null/"null" 宽容）。我第一版全量解码脚本用 `startswith("finish")` 又得 0——同一盲区第三重踩踏，改为 parse_action→Finish isinstance 才判对。

**⑤ v1 探针四元计数翻案（截断噪声，非语义）**：bad 提议（19 guided+18 plain）全是 **pretty-printed 多行 JSON 被截断**——`extract_json_object` 的"从每个 `{` 找平衡区域"候选逻辑在**外层对象未闭合时返回内层 arguments 对象**，这同时毒害两端：stopper `generation_complete` 在内层闭合处提前停（生成截断）+ parse 时返回内层 dict（`unknown action type None`）。census 全量影响：**3969/18603（21.3%）决策点是截断伪影**。迭代 9 的机制归因（"parse_action 只认字符串形式"）错误，予以更正——四元翻转全部是此 bug 的采样噪声，v1 数字不作为任何能力证据。

**⑥ 修复（全部落地并验证）**：
1. `contracts/action.py` 新增 `has_unclosed_outer_object`（字符串感知深度扫描）；`providers/tiny_hf.generation_complete` 加守卫——外层对象未闭合不停。新单测 `tests/unit/test_generation_stopper.py` 6 用例（含 census 截断原例回归）；全套件 **254 passed**。parse_action 语义不动（截断产物仍应报错）。
2. collector summary 改真相判据：purchased 读 final_artifact.json 的 `bought` 字段、ended_by_finish=末事件 action 是 Finish、新增 `artifact_truth_missing` 旗标。
3. v2 入口 MERGE 普查改解码判据（废字段 executed_action_text 弃用），分析 schema 升 v2（含 unparseable/episodes_with_finish_proposal）；终判读块加 **bad 原因分解**（finish vs unparseable，规则逐字不动、噪声如实分列）。
4. 两份硬集从真相重冻结（schema v2，带完整 provenance：census 车号、判据脚本、bug 说明）：**hsel hard=1439（66.0%）**、wdev 39（60.9%，分布记录）；旧空集归档为 `*.buggy_empty_detector_20261204` 不删除。v2 入口门升 v2 断言（hard_task_ids==finish_ended_task_ids 一致性校验）。

**⑦ v2 资格判定（预登记规则对照）**：迭代 13 预登记"若 harness_select 上 residual 仍几乎不提议 finish → W1 如实否决"——真相是 minimal 在 hsel 上 66% 局提议 finish；v2 前缀池=1439 局的 finish-prone 触发态，资格条件（≥16 触发态）以 90 倍余量满足。**v2 探针车（烟测先行）随即发车**；B1 训练调度是否重冻结，等 v2 探针给出 residual 侧 finish 率后再按预登记原则公开决定（work_train 池的 finish 率未测，是调度决定的输入之一）。

**⑧ 新军规**：
- **恒真/恒假检测链必须对照 env adapter 源码验证**——`final_artifact is not None` 恒真这类检测，smoke 数据"全 8 题购买"恰好掩盖；formal 2181/2181 百分之百均匀结果与 66% 先验剧烈矛盾时应立即怀疑检测链而非急着改池。
- **官方 artifact 的 actions 列表不含 Finish**（Finish 不进 `_actions`）——从官方文件判读收尾机制必须解码运行时采样 token 或查事件 trace，不能看官方 actions 末元素。
- **判 finish 提议的唯一判据=parse_action→Finish isinstance**；字符串 startswith 在 JSON 字典原生格式下恒 0（本线三重踩踏：collector 恒假、真相恢复判据、全量解码脚本）。
- 修复记录：stopper 截断修复落地于 census 之后（census 数据在旧 stopper 下采集，已在 provenance 注明；硬集判据用的是已正确解析的收尾决策，不受影响）。

### 迭代 17（2026-12-04 清晨，v2 探针烟测车发车——修正判据后的重启）

- 提交链：9017d0f（迭代 16 全部修正：stopper 修复+单测、collector/v2/scout 入口判据、硬集 v2 重冻结+归档、文档更正；11 文件 +3329）。
- **v2 烟测车发车**：车号 **t-20261204045838-g3t7e**（rsi-roundb-probev2-smoke-webshop9b-8gpu-20261204-r1，04:58 建）。烟测范围：8 分片 × 1 硬题（1439 硬集分片首题，shard7=g00592 即 census 解码确认的 finish 收尾局）、探针 2/2/1、输出根隔离 probe_v2_smoke/。本烟测验证三件事：①修正后的 collector truth summary（purchased=bought 字段、ended_by_finish=Finish instance）在硬题上产生非零 ended_by_finish；②MERGE 解码普查（finish 提议数>0、unparseable 数应较 census 的 21.3% 大幅下降——stopper 修复生效）；③cmd_probe 四元在真触发态上贯通。
- 烟测绿→formal（1439 硬题全采，预估 ~2-3h + 探针）→四元判读（规则逐字不变，bad 原因分解如实分列）→B1 调度重冻结决定。

### 迭代 18（2026-12-04 清晨，v2 烟测绿——修正判据全部实证生效 + formal 发车）

- **v2 烟测 t-20261204045838-g3t7e succeed（770 秒）**，三项判据全过：
  1. **collector 真值 summary 非退化**：8 硬题局 = 3 购买 + **5 ended_by_finish** + 0 真值缺失——被翻案的检测器现在如实看见行为（5/8=62.5% 与普查 66% 吻合）。
  2. **stopper 修复生效**：50 决策点解码普查 = 5 个 finish 提议（每 finish 局恰 1 个，与 minimal 同构）+ **仅 2 个不可解析（4.0%，census 旧 stopper 下 21.3%）**。
  3. **四元管线贯通**：counts good_plain=2/good_guided=2/bad_to_good=0/good_to_bad=0，bad_reason_breakdown 空（smoke 规模不作判读）；denominator 2/50 触发、0/0 对照如实落盘。
- **重要副证**：residual bank（W2 提示在位）在硬题上照样提议 finish（5/8 局收尾）——W2 提示不抑制 finish 提议，v2 探针的预登记前提（触发态存在于 residual 部署形态）实证成立。
- **formal 发车**：车号 **t-20261204052539-6o1nw**（rsi-roundb-probev2-webshop9b-8gpu-20261204-r1，05:25 建；1439 硬题全采 + 四元 32/16/8，规则逐字不变 + bad 原因分解）。

### 迭代 19（2026-12-04 早晨，formal 探针车 PROBE 阶段崩溃——有状态提示不可重建，plain 侧改采记录 ids）

- **formal v2 t-20261204052539-6o1nw failed（runTime 7286 秒）**：采集段 1439/1439 全部完成（91 分钟），MERGE 普查也过，死在 PROBE 阶段的 **plain 侧恒等硬断言**：`g02086#15: 2103 rebuilt vs 2134 recorded`。采集产物（prefix_candidates.jsonl 11710 候选、shard summaries）完好，重跑只需 MERGE+PROBE（入口幂等按 1439 行跳过采集）。
- **根因**：residual bank 的 before_model 提示有两个**有状态**组件（loop_detector / 报错指导），其触发依赖该回合**前面决策点积累的组件内部状态**；探针从落盘 events 重建视图时组件状态是全新的，重建不出这些注入（差 31 token）。易任务的 probe_dev/烟测上这些提示几乎不触发，所以 v1/烟测恒等全过——硬任务决策点上才爆。
- **修复（契约重定义，非绕过）**：记录里的 `student_prompt_token_ids` **就是运行时采样该动作用的 plain prompt 本身**——plain 侧直接采记录 ids（恒等按构造成立）；从零重建降级为**软漂移指标**（`plain_rebuild_drift()`，终判读块打印漂移率=有状态提示频率，不再 fatal）。guided 侧不变（overlay 单组件无状态，capability_applies 纯函数）。新单测 3 例（硬断言回归守卫+记录侧契约+漂移助手），全套件 **263 passed**。提交链：迭代 16=9017d0f、17-18=50e4e85、本修复=bnvgm0gse 车待录。
- **烟测 r2**：t-20261204073646-ek3wx（采集幂等跳过，只验 MERGE+PROBE 新路径）。绿→formal r2。

### 迭代 20（2026-12-04 上午，用户指令"27B 也一起推进"——27B B 线开线：前提复核 + census 栈落地 + 烟测发车）

- **27B 前提复核（判据修正后重读旧数据）**：27B baseline（runs/eval_baseline_webshop_27b_20261127）四 seed 均值 minimal **32.5%** vs champion 0f84b107 **33.1%（+0.59pp）**——champion bank 在 27B 上几乎无增益，与 9B 的 +25.02pp 完全不同。27B minimal 已远高于 9B minimal（22.82%）。**eval 落盘 steps 是截断存储**（479/500 行 actions 数 ≠ n_decisions），收尾分类不能从 eval 文件判读——27B 的 W1 行为池真相必须靠一次普查（修正判据 collector 自带 truth）。
- **27B census 栈落地（克隆 9B 已验证栈，差异仅命名/路径）**：配置 `configs/round_20261202/webshop_27b_roundB_census.yaml`（model_path=/tmp/rsi_models/Qwen3.5-27B，runtime 块与 9B 全同，load_config 烟测绿）；入口/submit 克隆自 9B census（判据已是修正版 v2 schema），产出根隔离 `runs/round_20261203_webshop27b/`，27B bf16 ~54GB 单卡放得下（训练线已验证单卡加载），8×1GPU 同拓扑。任务表 digest 3ead8674 + 空 bank 1beba6d6 与 9B census 完全一致（同清单同 bank，纯模型换）。diff 逐行审过：13 处替换全部为命名/路径，无逻辑差异。
- **27B champion bank 定位**（后续 probe/B1 栈的编译原料）：`runs/e1_webshop_27b_r12/candidates/1e6cec65…/bank`（digest 0f84b107，components/+manifest 在位）。
- **烟测发车**：车号 **t-20261204075220-soylr**（rsi-roundb-scout-smoke-hsel-webshop27b-8gpu-20261204-r1，07:52 建，8 题 ×1 分片）。绿→formal（2181 题全量，预估 ~8h）。（迭代 21 更正：提交时用错了开关变量名——submit 脚本认 `ROUND_SCOUT_MODE=smoke`，我传的是 `ROUND_SCOUT_SMOKE=1`——MODE 落回 formal，jobName 实为 rsi-roundb-scout-hsel-webshop27b-8gpu-20261204-r1（无 -smoke- 段），该车直接在跑全量 formal 普查，见迭代 21。）
- 决策树（预登记）：census finish 率 ~0 → 27B 无 W1 行为池，如实否决 27B 的 W1 内化（与 +0.59pp 互证），27B 线转记录性收尾；finish 率显著（~60%+）→ 27B 有 W1 池 → 编译 27B 三件 bank（full/residual/overlay from 0f84b107）→ 27B 探针车。

### 迭代 21（2026-12-04 上午，9B v2 formal r2 判读 **RED** + 27B census 在途重大发现（27B 四成决策输出思考散文））

**一、9B 探针 v2 formal r2（t-20261204074731-xqprv，runTime 841s）——预登记规则判读：RED，B1 不排期**

- collect 幂等跳过（1439 行沿用崩溃车产物），MERGE+PROBE 14 分钟完成，"PROBE V2 COMPLETE"。
- 四元计数（原文规则 bad_to_good ≥ good_to_bad+2，不改门）：good_plain=48、good_guided=47、**bad_to_good=0、good_to_bad=1 → selection_hint_ok=False，RED**。
- 诚实性输入全落盘：bad_reason_breakdown={"guided_finish":1}（唯一一次坏翻转是 guided 侧比 plain 多提了个 finish，即 overlay 反而帮倒忙一次）；plain_rebuild_drift=**0/48**（迭代 19 修复后重建恒等成立，有状态提示在 48 个采样点上无一触发）；denominator_note="32/11362 trigger candidates used; 16/348 controls used"。
- collect analysis（residual bank 重采 1439 硬题）：purchased=386（**26.8%**）、ended_by_finish=1023（71.1%）、truth_missing=0；候选 11710，finish 提议 1023，unparseable 463（3.9%）。迭代 19 修复提交号确认为 **34f683e**。
- **判读与决定（按预登记原文）**：overlay（finish_owner_gate）在这些硬任务状态上**几乎惰性**——48 个采样状态里 plain 侧全部是好提议（48/48），guided 侧 47 个同样好、1 个变坏、0 个把坏变好。规则 0 ≥ 1+2 不成立，RED。**B1 部分内化训练不排期**。
- **重要的正面副证（留给用户决策）**：residual hints（W2 搜索环提示）在同样的硬题上把 **26.8% 直接买下来了**（这些题在 minimal 下 0% 购买——硬集就是这么定义的）。W2 在硬任务上有真实咬合力；"内化对象应该是 residual 侧而非 overlay 侧"的方向得到支持，但探针规则本身没给 residual 内化开门（它测的是 overlay），是否转向=用户决策。

**二、27B census（t-20261204075220-soylr）在途——烟测开关失误 + 思考散文发现**

1. **烟测开关用错（提交失误，如实记录）**：submit 脚本的烟测开关是 `ROUND_SCOUT_MODE=smoke`，提交时用了探针脚本的约定 `ROUND_SCOUT_SMOKE=1` → MODE 落回 formal，jobName 无 -smoke- 段，**车直接跑全量 2181 题**。因所有 setup 阶段（依赖链/52G 模型拷贝/prepare 冻结 11783 题/8 分片启动）已在本车内通过、且 9B census 同栈绿过全程，决定让它作为 formal 继续跑，不杀车重排队。**教训：克隆 submit 脚本时开关变量名必须逐字核对，不能凭肌肉记忆。**
2. **重大发现：27B 在同栈下 ~40% 决策输出思考散文（9B 仅 1.4%）**。量化（各取前 1500 候选解码）：27B pure_json **59.7%** / prose_then_json 19.7% / **no_json_at_all 20.6%**；9B 对照 98.5% / 1.1% / 0.3%。带特殊 token 解码确认散文**没有 `<think>` 标签**——模型把推理直接写成正文（"Wait, the observation text... Let's look at..."），512 token 上限处戛然而止 → 无 JSON → 解析失败 → 错误观察回合 → 磨 30 步预算。**栈侧排除**：9B/27B chat_template.jinja 完全一致、provider 显式传 enable_thinking=False（tiny_hf.py:134）、11-27 baseline eval 与 census 同栈同 bank digest（1beba6d6/0f84b107/944c658d）→ 这是 27B 模型在该 runtime 下的真实行为，census 与前提数字（32.5% vs 33.1%）可比。
3. **早期配对切片（同前 188 题、同 seed 同分片序）**：9B minimal **100% 购买**（188/188）vs 27B minimal **44.7%**（finish_ended 22.9%）。不是 27B 更弱——是 ~20% 无动作回合吃掉 30 步预算（9B 平均 ~5 步买下，27B 磨到预算终局）。这也解释了时长：均 20.7 决策/题、271s/题（9B census 全程仅 2.1h）。
4. **进展与投影**：186+/2181（12-04 09:47），8 分片全部实时推进，投影剩余 **~19-20h**，预计 12-05 早晨落地；车带 FAILED 告警+重试 2，终态看门狗在位。
- **附注（给轮次 2 的线索，本轮不行动）**：27B 的"无动作输出"（~20% 决策）是运行时可修复缺陷，可能比 W1 是更大的 harness 改进空间——27B 上轮次 2 自进化的优先级可能高于 W1 内化，待 census 全量 truth 落地后再议。

（后续迭代按时间追加）

### 迭代 22（2026-12-04 下午，用户指令"继续推进探针+内化"→ v3 探针预登记 + 实现；触发框对准 plain-finish 目标态，规则逐字不动）

**一、用户决策入口**：用户指令"继续推进 9B 的探针实验和 HarnessOPD 部分能力内化"——即采纳总汇总文档第五节选项 A（v3 探针，推荐项）：先把探针仪器对准 W1 的目标态重测一次；GREEN 则按预登记衔接 B1 内化训练，RED 则 W1 内化如实判死。选项 B（绕过探针直接训练）违反预登记纪律，不取。

**二、v3 预登记（先于任何运行落盘，运行后不改）**：

1. **触发框定义（逐字）**：触发半区 = 候选中"记录采样动作（采集时 seed 42 流的 plain 侧动作 token）解码为 Finish 实例"**且** capability_applies 为真的状态。对照半区不变：capability_applies 为假的全池（348），抽 16。四元规则**逐字不动**：bad_to_good ≥ good_to_bad + 2（run_probe 的 selection_hint_ok 原代码，零改动）。min-tasks=8、n_trigger=32、n_control=16 不变。
2. **帧普查（本地 CPU，13:11 落盘）**：全池 11710 候选中 finish 提议 1023；与 capability_applies 交集 **939 态**（84 个 finish 提议落在假对照态——buy now 点击失败后 episode 继续、后续决策被 capability_applies 判成对照的态，finish 在那里并不"坏"，必须剔除）；939 态覆盖 939 个不同任务（每硬题恰 1 个收尾 finish 态）。min-tasks=8 与 n_trigger=32 均可达。
3. **帧完整性三条（预登记）**：① 选帧只看**记录动作**（采集流抽样），绝不看探针自己的重采样——条件化对探针抽样无偏；② 帧是"finish 易发态富集"，判读解释为"在这类状态上提示能否把提议从 finish 掰回继续动作"，不是"全状态平均效应"（与训练信号 d_bank 的消费路径同构：训练对也正是打在这些状态上）；③ 温度 1.0 下 plain 重采样与记录动作可以不同——这是设计而非缺陷，四元计数本身处理两侧翻转。
4. **决策分支（预登记）**：GREEN（bad_to_good ≥ good_to_bad+2 成立）→ B1 内化训练排期（21 步，配置 webshop_9b_roundB1.yaml 已在位）；RED → W1 内化如实判死并记录，不排期 B1，不挪门。无论结果，denominator/bad_reason_breakdown/flip 明细/drift 全部落盘。
5. **实现（提交号见 git log）**：`webshop_probe_sample_fn.make_plain_finish_filter`（记录动作解码=Finish 的帧过滤器，tokenizer 惰性、路径缺失显式报错）；`rsi/rounds/probe.select_probe_prefixes` 加 `trigger_frame_filter`/`trigger_frame_label` 参数（默认无 filter=v2 行为逐字节不变）；`run_round_pipeline probe` 加 `--trigger-frame {capability,plain_finish}`；新入口 `entry_round_probev3_webshop9B_8gpu_20261204_r1.sh`（复用 v2 formal r2 采集产物，sha256+计数门写入 reused_inputs_provenance.json，不重新采集）+ submit 脚本（拓扑与 v2 逐字同：queue 2334/priority 5/retry 2/8 卡）。单测新增 7 例（tests/unit/test_webshop_probe_plain_finish_frame.py），全套件 270→**277 绿**。 实现过程中发现并修复一个 v2 取证漏洞：**v2 入口 summary 均值块的 plain_rebuild_drift 是新进程读样函数模块的进程内账本——恒空，v2 报告的"drift 0/48（重建恒等成立）"实为结构性恒零、什么都没量过**；v3 起 cmd_probe 在采样同进程内把 drift 账本持久化进 probe_report.json（fa039b7），入口 summary 改从报告读。全套件最终 **278 绿**（+1 源码守卫）。

**四、GREEN 分支准备（与烟测排队并行完成，提交 410c86c）**：B1 训练入口此前从未以本形态执行过一步（骨架 proven 自 27B round train 入口，但 WebShop B1 接线是新的）——补 `ROUND_TRAIN_SMOKE` 烟测模式（2 optimizer 步、smoke-only cid `round_b1_webshop9b_20261203_r1_smoke`、decision/rows 产物目录全部隔离进 smoke run dir，烟测产物永不混入正式目录）；launch 替换→烟测重写→冻结断言链已本地 CPU 干跑全通（student_bank=round_b1_residual、batches=2、全部断言绿）。探针 GREEN 后先发训练烟测车，绿了再发 21 步 formal。
**五、运行记录**（发车后回填）：
- 探针烟测 **t-20261204132752-p0dk9：14:47 succeed（584s），全绿**。帧选择精确落位（2/939 trigger，plain_finish frame: 939 of 11362 trigger-pool states；2/348 controls），reused_inputs_provenance sha256=84de9ef9… 落盘；**首个触发态即打出机制信号：g00515 plain 提 finish、guided 在提示下改提 search 继续（bad_to_good=1，v2 中结构性恒零的计数首次可测）**；good_to_bad=0；plain_rebuild_drift=0/4 从进程内报告真实读出（取证修复生效）；采样栈与 v2 formal r2 同栈可比。烟测判据全过 → formal 发车。
- 探针 formal **t-20261204145953-y33sn：16:xx succeed（2537s），判读落盘**。帧选择 32/939（plain_finish frame: 939 of 11362 trigger-pool states）+ 16/348 对照，48 任务。
- **四元计数：good_plain=41、good_guided=41、bad_to_good=6、good_to_bad=6 → 6 ≥ 6+2 不成立，selection_hint_ok=False，判 RED。B1 部分内化训练按预登记不排期。**
- 与 v2 RED 的性质区别（关键判读）：**v2 是仪器问题（采样功率不足，bad_to_good 结构性归零）；v3 是真实测量结果**。v3 里 bad_to_good=6——overlay 提示对 6 个 plain-bad 触发态**全部修正成功**（6/6：finish 被掰回 search/click 继续），W1 的修正力真实存在；但 good_to_bad 也=6——提示把 6 个本来好的提议弄坏（bad_reason_breakdown：guided_finish=4，提示没拦住 finish 4 次；guided_unparseable=2，提示扰动后 512 token 截断解析失败）。**净效应为零，双侧抵消型 RED**。这不是"提示无用"，是"提示净收益不够开训"。
- 翻转明细落盘：bad_to_good = g00515/g00649/g00700/g00703/g00836/g00955；good_to_bad = g00554/g00584/g00603/g00730/g00821/g00833。
- plain_rebuild_drift=4/48 **首次真实非零**（g00603#6 2286vs2317、g00767#17 1833vs1864、g02086#15 2103vs2134 等，~31 token 差=有状态 residual 提示真实触发）——同时闭环了 v2 那行"0/48 恒等成立"实为空证的取证漏洞（见本迭代第三节）。
- 按预登记分支执行：RED → W1 内化如实判死并记录，不排期 B1，不挪门。**residual 侧（W2）内化转向仍是用户决策项**（26.8% 硬题买下证据不变；探针规则测的是 overlay，未给 residual 开门，转向=改预登记目标须拍板）。本地 dry 全链验证：n_trigger_available=939、n_control_available=348、denominator_note="32/939 trigger candidates used (plain_finish frame: 939 of 11362 trigger-pool states); 16/348 controls used"。

**三、运行记录**（发车后回填）：

- 烟测：待发。
- formal：待发。

### 迭代 23（2026-12-04 下午，用户拍板"C. 转向 W2 residual 侧内化"→ W2 探针预登记 + 实现）

**一、用户决策入口**：v3 RED 收口后 AskUserQuestion 问 9B 线去向，用户选 **"C. 转向 W2 residual 侧内化"**——内化对象从 W1（overlay 提示，v3 判死）改为 W2（residual 的搜索环提示），依据是迭代 21 的 episode 级副证（residual hints 把 26.8%=386/1439 的 minimal-finish-prone 硬题直接买下来）。这是改预登记目标，已由用户拍板；本迭代先写探针预登记（先于任何运行），再实现，走烟测→formal。

**二、W2 对象定义（先读 residual bank 五组件源码，逐个核实，不凭印象）**：residual 对决策前 prompt 的修改通道**只有 3 个有状态 before_model 提示**：

1. **LoopDetector**：`consecutive_searches >= 3`（连续 search 未被任何购买类动作打断）→ 追加 "You have performed N consecutive searches without attempting to purchase or interact with a product... Please try a different approach or conclude that the task is impossible."
2. **ContextTracker**：`has_seen_error`（观察文本命中 error/failed/invalid/unable/cannot/not found/oops/problem 任一后**锁存**，直到命中 success/added/found 才清除）→ 追加 "Recent execution error detected. Ensure all task constraints are met before attempting to finish."
3. **StatefulCompletionVerifier**：`search_count >= 3` 且未完成购买 → 追加 "Agent has performed multiple searches without completing the purchase. Re-evaluate the search terms or consider that the item may not be available."

VerificationGate / CompletionGate 的 before_model 恒为空 patch；residual 的 before_finish 全部编译为中立（迭代 19 之前就如此），after_proposal 恒 `ProposalEffect(action=None)` 不改动作。**推论：记录 prompt 与 raw 渲染的差异⟺上述 3 条提示在该决策点真实注入。**

**三、W2 训练对方向（若探针 GREEN，B1-W2 用）**：plain = **raw**（无 bank 的最小部署 rollout）/ guided = **raw + residual**。d_bank = residual 提示的行为增量；内化目标 = 学生学会提示引导的搜索环行为，使运行时最终可以甩掉 residual。探针的 plain/guided 方向与此训练对严格一致（探针预演 d_bank 的方向性）。

**四、探针设计（v3 的镜像，仪器逐字同栈）**：

1. **plain 侧 = raw 重建**（dump → PublicView → context_policy 渲染，**不套任何 bank**）——这是与 v3 相反的方向：v3 plain=记录 ids（residual 部署形态）、guided=raw+overlay；W2 plain=raw、guided=**记录 ids**（residual 部署形态=运行时真值，W2 提示已含在内）。两侧都采温度 1.0/top_p 1.0/512 上限、派生种子，与 v3 完全同构。
2. **触发帧（逐字）**：触发半区 = 候选中"raw 重建 token 序 ≠ 记录 student_prompt_token_ids"（即 W2 提示在该决策点真实注入）**且** capability_applies 为真的状态。对照半区不变：capability_applies 为假的全池，抽 16。四元规则**逐字不动**：`bad_to_good >= good_to_bad + 2`（run_probe 原代码零改动）。min-tasks=8、n_trigger=32、n_control=16 不变。
3. **等价性与功率论证（预登记内给出，不是运行后补）**：五个组件的 before_model 在全新状态下的触发条件全部不满足（LoopDetector fresh consecutive_searches=0<3；ContextTracker fresh has_seen_error=False；StatefulCompletionVerifier fresh search_count=0<3；其余两个恒 no-op）→ **residual-fresh 重建 ≡ raw 渲染** → v3 formal 已测得的 plain_rebuild_drift 计算（residual-fresh 重建 vs 记录 ids）**就是** W2 帧检测的同一计算。v3 实测 drift **4/48 ≈ 8.3%** → W2 帧预计 ~900+ 态（11362 触发池 × 8%+），n_trigger=32 与 min-tasks=8 功率可达（帧规模以 smoke/formal 实测 census 为准，若实测过小 selection 门会诚实 FATAL）。
4. **judge 逐字沿用 v3**（`webshop_probe_sample_fn.judge_fn` 原函数：trigger 上可解析 search/click=good、Finish=bad、不可解析=bad；对照态上任何可解析动作=good）。

**五、帧完整性预登记（运行前落盘，运行后不改）**：

1. **选帧只看记录真值**：帧判定 = raw 重建（确定函数）vs 记录 ids（采集流真值）的 token 序比较，绝不看探针自己的重采样——条件化对探针抽样无偏。
2. **测量层级边界**：W2 探针是 **proposal 级一阶测量**（提示在触发态上对首个提议的修正方向）；迭代 21 的 26.8% 副证是 **episode 级**结果（多步轨迹累计）。RED 结论=“proposal 级净收益不达标、本设计下不开训”，不推翻 episode 级副证（副证照实存档），也不据此挪门——若要 episode 级仪器须另立新预登记。
3. **帧语义与 v2 仪器缺陷的本质区别**：W2 帧是"提示触发"富集，**不是**"plain 坏"富集。若 raw 模型在这些态上本来就行为良好（如连续 3 搜索后自己会换策略），bad_to_good 结构性偏低——这是对 W2 价值的**真实测量**而非仪器缺陷：W2 帧就是能力自身的触发条件（champion 组件状态机定义），提示在这些态上若无增量，内化它就没有价值。
4. **帧普查账本（军规⑩）**：帧过滤器的普查计数（渲染数/有差数/恒等数/无记录数）由采样同进程持久化进 probe_report.json（cmd_probe 已有 drift 持久化钩子，泛化复用）；入口 summary 块只从报告读。
5. **512 截断噪声**照 v3 惯例进 bad_reason_breakdown 单列（guided_unparseable/plain_unparseable），不与语义翻转混算。
6. **帧内假对照剔除（军规⑪）**：帧必须 ∩ capability_applies——buy now 点击失败后的决策态上 error 提示可能已锁存注入，但那里 finish 并不"坏"，不得混入触发半区。

**六、决策分支（预登记）**：GREEN（bad_to_good ≥ good_to_bad+2 成立）→ 进入迭代 24：W2 训练对设计预登记 + B1-W2 训练烟测→formal；RED → W2 内化在**本设计**下不排期并如实记录，9B 线转入收线归档决策（总汇总第五节 D）。无论结果，denominator/帧 census/bad_reason_breakdown/flip 明细全落盘。

**七、运行记录**（发车后回填）：

- 烟测 **t-20261204173335-ofvjc：17:41 succeed（9m34s），全绿**。帧选择精确落位（2/1281 trigger，hint_fired frame: 1281 of 11362 trigger-pool states；2/348 controls）；**全池帧 census 首次实测落盘：rendered=11362、hint_fired=1281（11.3%）、identity=10081、no_recorded_ids=0**——功率充足（预登记估计 ~900+，实测更高），军规⑩同进程持久化在真实运行中验证生效（census 从报告读出，非新进程空账本）；judge 恒等复用 v3。**首个机制信号：g00603 上 plain 提新搜索（好）、guided 提 finish("unable_to_find_exact_match")（坏）**——正是预登记第五.3 条担心的情形：提示文本自己写着 "conclude that the task is impossible"，把模型推向放弃式收尾；该任务在 v3（overlay 弄坏它）与 v3 drift（提示注入态）中同样出现，是提示扰动敏感案例。烟测判据全过 → formal 发车。
- formal **t-20261204220231-wtyql：22:02 发车，23:34 succeed（1h30m，32/16/8，帧 1281 态，47 任务），判读落盘**。
- **四元计数：good_plain=43、good_guided=41、bad_to_good=4、good_to_bad=6 → 4 ≥ 6+2 不成立，selection_hint_ok=False，判 RED。按预登记分支：W2 内化在本设计下不排期，9B 线转入收线归档决策（总汇总第五节 D）。**
- 与 v3 同属**真实双侧抵消型 RED**（帧=能力自身触发条件、功率充足 1281/11362=11.3%、零缺记录，非仪器问题）：提示对 plain-bad 态的修正力真实（4/5 修复），但同一批 32 态上弄坏 6 个好提议。**bad_reason_breakdown 给出新机制成分：good_to_bad 的构成 = guided_finish 4 次 + guided_unparseable 2 次（+1 双坏行）——提示文本自带的放弃性建议（"conclude that the task is impossible" / "consider that the item may not be available"）在硬题上恰好把 4 个态推向放弃式收尾**；硬集上 26.8% 的题其实买得下来，提示的"可能没有货"建议校准错位。另 plain_unparseable=5（4 修复 + 1 双坏行）：raw 模型在提示触发态上有真实垃圾输出率，提示也修不稳它。
- 翻转明细落盘：bad_to_good = g01562/g02201/g02364/g02523；good_to_bad = **g00603**/g01151/g01244/g01741/g01913/g02258（g00603 在 v3/drift/W2 三台仪器上连续出现，提示扰动敏感案例实锤）。
- **测量层级边界（预登记第五.2 条执行）**：RED = "proposal 级净收益不达标、本设计下不开训"；26.8% episode 级副证照实存档不推翻，episode 级仪器须另立新预登记（本轮不做）。
- 诚实性输入全落盘：denominator_note（32/1281 + hint_fired frame: 1281 of 11362 trigger-pool states; 16/348 controls）、hint_frame_census（rendered=11362/hint_fired=1281/identity=10081/no_recorded_ids=0，烟测与 formal 两次运行逐字节一致）、bad_reason_breakdown、flip task_ids 全进 probe_report.json（runs/round_20261203_webshop9b/probe_w2/）。

### 迭代 24-27B（2026-12-04 晚，27B 轨（本轨号独立于 W2 线，避免撞号）：champion 缺 W1 组件发现 → 移植决策 + 27B 探针 v3 栈预登记落地 + 烟测发车）

- 用户指令"继续推进27B的实验即可"；本轨由 27B 会话专责推进（9B 轨见迭代 22/23）。
- **27B champion 结构发现**：runs/e1_webshop_27b_r12 champion bank（0f84b107）**只有 1 个组件 goal_constraint_tracker——没有任何 W1 finish 组件**。这解释了 +0.59pp（27B round A 自进化没有进化出 finish 拦截），也推翻了迭代 20 预登记中"census 显著 → 从 0f84b107 编译 27B 三件 bank"的可行性——从无 W1 的 champion 编不出 W1 bank。**决策：移植 9B 已编译三件 bank**（full/residual/overlay；组件为纯 before_model 文本提示，模型无关，仅 docstring 带 9B provenance 字样）；移植 provenance 由探针入口落盘 transplant_provenance.json。
- **候选池设计（免 ~15h 采集）**：27B census 产物（t-soylr，minimal bank，harness_select 2181 题，seed 42）的 prefix 记录带全量探针 schema（view/events/student_prompt_token_ids/sampled_action_token_ids 已核实）→ 探针完全复用 census 产物，**零新 GPU 采集**。census 是 minimal 部署，其记录正是"裸模型运行时真值"。
- **27B 线 plain 侧组成预登记（与 9B v3 的差异，先于任何运行落盘）**：plain = census 记录 ids（minimal 真值；residual 提示双侧都不在场 → 四元计数隔离 overlay 单一效应）；guided = raw + 移植 overlay（e5caf6bb）。drift 账本（重建=raw+residual vs 记录=raw）在采样态上量化 residual 提示触发率，把 residual 贡献从 overlay 效应中诚实分离。若探针过门且 drift 显示 residual 在采样态有实质触发，再决定是否需要 residual 校正重测（预登记为应急分支，非默认路径）。四元规则逐字不动：bad_to_good ≥ good_to_bad + 2。
- **栈落地（三件套，验证全绿）**：configs/round_20261202/webshop_27b_roundB1.yaml（对 9B roundB1 逐字段 diff 恰 6 处预期置换：campaign_id/model_path/两个 dump 目录/round_id/readiness_ref；runtime 块完全一致；load_config 构造绿）；entry_round_probev3_webshop27B_8gpu_20261204_r1.sh（**单模式词 ROUND_PROBEV3_MODE=smoke|formal 入口自解析**——军规⑧ census 开关失误的直接应用；pool 构建带 sha256 pin + 27B tokenizer 解码普查 → pool_census.json；移植 provenance 落盘；partial=烟测仅验栈无完备门 / full=formal 门 census 2181 完备 + 27B 硬集 v2；PROBE 调用与 verdict 块逐字沿用 9B v3——drift 从 report 进程内读，不重蹈 v2 空证）；submit_round_probev3_webshop27B_8gpu_20261204_r1.sh（拓扑逐字同 9B v3：queue 2334 / priority 5 / retry 2 / 8 卡；desc 413 字）。bash -n ×2 绿。
- **烟测发车**：**t-20261204220250-xpesl**（22:02 建，ROUND_PROBEV3_MODE=smoke，partial census 池快照 sha256 pin，2/2/1 仅验栈不作判读）。绿 → 等 census 完车（投影 12-05 凌晨）后发 formal（32/16/8，帧=记录 finish 态 ∩ capability_applies）。
- 预登记决策分支：GREEN → 27B B1 训练排期决策（与 9B v3 RED 后的 W2 转向并列汇报用户）；RED → 27B W1 内化如实判死，27B 线以 census truth + 散文发现 + 探针判读记录性收口。无论结果，denominator/帧普查/bad_reason_breakdown/flip 明细/drift 全落盘。
- **烟测 r1 失败与修复（t-20261204220250-xpesl，190s failed）**：pod 日志定位——池普查块 `from transformers import AutoTokenizer`（块内第 19 行）在 dep preflight（pip 装 transformers）**之前**执行，且 tokenizer 依赖的模型预拷贝也在其后 → ModuleNotFoundError。9B v3 入口没有池普查段（其池直接复用 v2 采集产物带 sha256 门），故该顺序缺陷只在 27B 克隆时引入。**修复：池普查整块移到 dep preflight + model pre-copy 之后**（依赖 transformers + 本地 tokenizer，顺序即其依赖序）；本地用真实 census 分片（partial，36207 候选 / 312 finish 提议 / 1804 行）复跑该块 rc=0 验证逻辑不变。修复后烟测重发 r2（tag 后缀），绿后才发 formal。**军规⑭：克隆入口新增的 python 段若引第三方库/本地大文件，其位置必须在对应依赖准备段之后——按依赖序排段，不按叙事序。**

### 迭代 25-27B（2026-12-05 中午，烟测 r2 全绿收读 + census 2181 完备确认 + formal 探针发车）

- **烟测 r2（t-20261204234538-rviyf）succeed（23:45→01:20，1h35m），判读全绿**。依赖顺序修复生效：池普查块正常执行落盘 `pool_census.json`（partial 池 40,164 候选 / 346 finish 提议 / 8,673 unparseable / census 快照 2,034 行）；`transplant_provenance.json` 落盘（overlay/residual manifest sha256 + rationale：27B champion 无 W1 组件、9B 编译 bank 移植）。探针 2/2/1 仅验栈：帧选择落位（2/175 trigger，plain_finish frame: 175 of 35,440 trigger-pool states；2/4724 controls），`probe_report.json` schema 完整，drift 账本从进程内报告真实读出（plain_rebuild_drift 0/4）。**栈侧新观察（不作判读）**：27B 控制态 g00554 plain 侧输出思考散文（无 JSON），guided 侧在 overlay 提示下输出可解析 click——散文病在探针采样侧同样可见，与迭代 21 census 发现互证；27B finish 帧密度显著低于 9B（175/35,440 vs 9B 939/11,362），符合 census truth（finish_ended 仅 17.5%）。
- **census（t-soylr）完备确认**：8 分片 summary 行 273×5+272×3=**2181/2181 齐**，`SCOUT COMPLETE`；27B 硬集 v2 落盘（schema `webshop_probe_v2_hardset_v2`，hard=381，stats：episodes 2181 / purchased_truth 1034（47.4%）/ finish_ended 381（17.5%）/ other_unpurchased 766（35.1%）/ artifact_truth_missing 0 / avg_decisions 20.01）。formal 门两个前提（2181 完备 + 硬集 v2）全部满足。
- **formal 发车**：**t-20261205112703-xydgk**（rsi-roundb-probev3-webshop27b-8gpu-20261204-r1，ROUND_PROBEV3_MODE=formal，pool_mode=full，32/16/8，min-tasks 8，queue 2334 / priority 5 / retry 2）。输出根隔离 `runs/round_20261203_webshop27b/probe_v3/`（与 smoke 目录分离）。预估 ~1.5h。判读块逐字沿用 9B v3：四元计数 + selection_hint_ok + denominator_note + bad_reason_breakdown + flip 明细 + drift。
- **预登记决策分支（重申，运行后不改）**：GREEN（bad_to_good ≥ good_to_bad+2）→ 27B B1 部分内化训练排期决策（与用户拍板）；RED → 27B W1 内化如实判死，27B 线以 census truth + 散文发现 + 探针判读记录性收口。

### 迭代 26-27B（2026-12-05 下午，GREEN 分支准备：27B B1 训练栈落地（入口+submit+配方预登记），probe formal 在途并行完成）

- **目的**：与 probe formal（xydgk 在途）并行，把 GREEN 分支的排期前置时间压到零——探针一绿、用户一拍板，直接发训练烟测。与迭代 21 的"GREEN 分支准备（410c86c，9B ROUND_TRAIN_SMOKE）"同方法论。
- **配方预登记（先于任何训练运行落盘；这是 27B B1 训练配方的首次预登记）**：
  1. **拓扑**：2 节点 × 8 卡 = 16 rank（27B 16 卡 formal 先例：t3am 1ep / ALFWorld threearm / ALFWorld round train 同形），torchrun --nnodes=2 + 2 节点 barrier + NODE_RANK/MASTER_ADDR 平台环境变量。
  2. **episodes_per_rank_per_step 2→1**：16 rank × 1 = 16 局/步，与冻结 42 批调度（16 槽/批）对齐，同 ALFWorld 27B formal（"episodes_per_rank=1, 16 eps/batch 与 9B 同批量"）。源配置从 9B 克隆带的是 2（8 卡形态），27B 下不改正会导致 32 局/步与调度错位。
  3. **learning_rate 1e-5→5e-6**：WebShop × 27B 域×尺度先例 = t3am 1ep formal（configs/adv_pilot_20261122/webshop_27b_t3am_1ep_onlyrl.yaml lr 5.0e-06）。对照：9B B1 用 9B 先例 1e-5、ALFWorld 27B B1 用 ALFWorld 27B 先例 2e-6——规则统一为"B1 lr=本域×尺度已验证 RL formal lr"。源配置克隆带的是 9B 的 1e-5（探针不消费训练键所以烟测/formal 探针均未暴露）。
  4. 其余逐字同 9B B1 配方：21 步（42 批调度 0..20 段）、seed 17、pair-seed-17、aux_weight 0.01、aux_capability_gated、outcome official、CISPO、checkpoint_every 5、无 init_adapter（空快照=冻结基座教师）、harness_plan=移植 residual+overlay 双 bank、student rollout 挂 residual、capability finish_clear_pending。
- **源配置遗留问题登记→已修复（同日晚）**：`configs/round_20261202/webshop_27b_roundB1.yaml` 的 lr/eprps 两键原为 9B 残留值（克隆时探针用不到训练键，未置换）。核查确认 probe 入口对配置只做存在性检查（entry 第 77 行）、probe 阶段不消费训练键 → **xydgk 在途期间即安全修复**：lr→5.0e-06、eprps→1（sed 逐字段+行号定位），load_config 验证绿（lr 5e-06/eprps 1/aux 0.01/21 步/cid 对）。入口运行时 fixup 覆写保留为 belt（现与源值一致，变纯断言）。
- **落地物**：`scripts/entry_round_train_webshop27B_16gpu_20261205_r1.sh`（9B WebShop B1 入口接线 + ALFWorld 27B round train 多节点脚手架嫁接：node0 独占 pytest/prepare-launch、双节点各自 model 预拷贝与 /tmp 配置拷贝、2 节点 barrier、torchrun 2x8、node0 独占 train-health 漏斗断言、ROUND_TRAIN_SMOKE 单模式词=军规⑧）；`scripts/submit_round_train_webshop27B_16gpu_20261205_r1.sh`（nodeNumber 2 拓扑、queue 2334/priority 5/**retry 5**——27B 多节点先例 t3am formal 用 5，qk2il 2/2 烧尽教训（军规⑰）；RSI_TRAIN_RESUME=1+train_valid 幂等使重试=续跑）。bash -n ×2 绿。
- **本地 CPU 干跑全绿**：prepare-launch（scratch 目录，不碰真 launch 目录——身份不可变）→ fixup+断言链（两条 recipe override 按预期触发：lr 1e-05→5e-06、eprps 2→1，其余断言全绿，bank digest 与预登记一致 eba4106e/e5caf6bb）；smoke 改写分支干跑绿（cid→_smoke、batches=2、产物目录隔离）。
- **军规（新）⑱：克隆配置当探针/训练双用途时，训练键必须在训练入口 fixup 处显式覆写+断言，不信任克隆值**——本次 lr/eprps 两个 9B 残留值若不在入口兜住，multinode 下会以 32 局/步撞碎调度合同（或 lr 2 倍于域先例）。克隆≠配置正确，入口断言≠可以放克隆值溜过去。
- **发车门**：probe formal（xydgk）判读 GREEN + 用户拍板排期 → ROUND_TRAIN_SMOKE=1 烟测 → 绿 → formal。RED → 本栈封存（不删，27B 线收口记录引用）。

### 迭代 27-27B（2026-12-05 午后，formal xydgk 判读 RED——27B W1 内化按预登记判死，B1 不排期，线记录性收口）

- **formal（t-20261205112703-xydgk）succeed（11:27→12:05，38 分钟；池普查 ~13 分钟建全池 43,634 候选 + prefix_candidates.jsonl 2.9GB，探针采样 11:40→12:05 约 25 分钟——烟测推的"reference-impl 慢速 ~3h"投影过于悲观，实测 ~31s/帧）**。
- **判读输入（probe_report.json + summary，judge 计数逐字）**：good_plain=34 / good_guided=36 / **bad_to_good=5 / good_to_bad=4** → 规则原文 `bad_to_good ≥ good_to_bad + 2`：**5 ≥ 6 不成立 → RED**（入口自算 selection_hint_ok=false 一致）。denominator：**32/189 trigger 候选**（plain_finish frame: 189 of 38,390 trigger-pool states）+ 16/5,244 controls，tasks_covered 48；bad_reason_breakdown（trigger 行）={"guided_unparseable": 4, "plain_unparseable": 4, "plain_finish": 1}；flip 明细：bad_to_good=[g00997,g01239,g01292,g01598,g01865]、good_to_bad=[g00656,g01119,g01339,g01569]；plain_rebuild_drift **0/48**（采样态上 residual 零触发，与帧=finish 决胜态、W2 提示=搜索环触发的机制一致，隔离干净）。
- **判读性质（诚实刻画，不挪门）**：这是本线四台探针里**第一个净方向为正**的 RED（9B v2 RED=仪器功率不足 0v1；9B v3 RED=真实双侧抵消 6v6 净零；9B W2 RED=净负 4v6；27B=**净正 +1 但低于 +2 裕度门**）。且 9 个翻转里 **8 个是格式介导的**（plain_unparseable 4 个=散文/无 JSON 把 plain 判坏、guided_unparseable 4 个=overlay 增补文本把 27B 推过 512 上限判坏——census 发现的 20.6% 散文病在探针两侧都显形），**真正的 W1 语义翻转只有 1 个**（plain_finish 提前收尾被 guided 拦下修好——W1 拦截语义在 27B 上确实存在并起效过一次）。+2 裕度门本就是为"32 触发行上 +1 净差落在采样噪声内"这种情形设的防噪声闸——按预登记逐字判 RED。
- **按预登记分支执行（运行后不改）**：**27B W1 内化判死，27B B1 部分内化训练不排期**；GREEN 分支备好的训练栈（提交 0b2b769：entry+submit+配方预登记 lr 5e-6/eprps 1）**封存不删**，源配置修复（f854763）保留。27B 线以三件真发现记录性收口：①census truth（2181 局：购买 47.4% / finish 收尾 17.5% / 无动作散文 20.6%——模型真相非栈 bug）；②散文病=运行时可修复缺陷的轮次 2 线索；③本探针判词（净正欠裕度 + 格式介导主导 + 语义拦截在场）。与 9B 线讨论记录文档（WebShop_9B_B线尝试与讨论全程记录_20261205.md 第三节）互引：判死=分类非死亡，W1/W2 的正确归宿是运行时 harness。
- **军规⑲（判读类）**：四台探针四种 RED 形态（功率不足/净零抵消/净负/净正欠裕度）——**RED 不是单一结论，判读必须把"仪器问题 vs 真实抵消 vs 裕度内噪声"的形态刻画写进判词**，否则后续轮次会把不同性质的 RED 混为一谈（本线 9B v2 RED 与 v3 RED 的判读性质变更即为先例）。

### 迭代 28-27B（2026-12-05 午后，用户拍板"优先推进 b 和 c"——(b) overlay 校准复探预登记 + 发车）

- **背景与决策**：迭代 27 判死后向用户呈报三个方向，用户拍板 (b)（提示文本校准后复探）+ (c)（散文病修复线，另立新文档 docs/webshop27b_prose_defect_fix_20261205.md）双线并行。本节只登记 (b)。
- **病灶定位（xydgk 行级取证，迭代 27 判读的深化）**：行级数据 + judge 源码核对确认——探针两侧都是**探针期重采样**（plain=记录的 student_prompt ids 派生种子重绘、guided=raw+overlay 重建后重绘），四元只在触发行计。4 个 good_to_bad 全部是 **guided 侧散文漂移打满 512 上限**（g00656/g01119/g01339/g01569，guided 提议全部以 "The user wants..." 清单式散文开头——镜像原提示的枚举清单结构）；5 个 bad_to_good 里 4 个是 guided 把 plain 的散文/提前 finish 修成干净 click JSON——**校准假设：原提示的 search/click 枚举清单在 27B 上充当叙述诱饵，诱发长推理散文；拦截句本身（句 1）是 9B 验证过的语义力，保留**。
- **校准变体（唯一改动=提示文本，hook/gate/模块契约与父 bank 逐字节一致，本地 diff 断言 28 行全在 docstring/注释/常量内）**：
  - 父：`round_b1_overlay`（e5caf6bb / manifest 2075da56，9B 编译）。
  - 校准：`round_b1_overlay_27bcal_20261205`，bank digest **8f5b7a4d**（loader 口径）/ manifest sha **b15bddc8**（sha256 口径），两句钉死进入口断言（军规⑱式）。
  - 文本变更（逐字记录）：句 1 `Hint: you have NOT completed a purchase yet, so do NOT finish the task.` **逐字节保留**；删枚举清单（refine keywords, open item pages, check options and the price cap, and click 'buy now' only after...）；加格式锁 `Choose the next search or click now — reply with only the JSON action object, no prose.`
  - 本地验证全绿：capability_applies 与父 bank 4/4 合成视图一致（含 t-ybpfw 的两个假阳性守卫）、before_model ViewPatch 注入校准提示、load_bank_ref digest 复算一致。
- **复探预登记（先于任何运行落盘；仪器/判读/规则与 xydgk 逐字同，唯一变化=overlay bank + n 倍增）**：
  - 帧不变：plain_finish（记录动作=Finish ∩ capability_applies，189 候选全池）；judge 不变（严格 H0 解析+触发行 Finish=bad）；plain 侧不变（记录 ids 重绘）；guided 侧=raw+**校准** overlay。
  - **n 倍增提功率**：trigger 32→64、control 16→32、min-tasks 8→16（池 189 候选，64≈1/3 帧覆盖）；规则原文不动 `bad_to_good ≥ good_to_bad + 2`。
  - 栈：entry_round_probev3b_webshop27B_8gpu_20261205_r1.sh（v3 入口克隆，两处变化=bank 路径+n 值+digest 钉死断言，dep 链/池普查/formal 双门逐字保留）+ submit_round_probev3b_webshop27B_8gpu_20261205_r1.sh（同拓扑 2334/p5/retry 2）。本地：bash -n 绿；选择器干跑绿（64/189+32/5244，96 任务覆盖）。
  - **判读分支（运行后不改）**：GREEN（bad_to_good ≥ good_to_bad+2）→ 27B B1 部分内化训练重新回到排期桌面（与用户拍板，栈 0b2b769 解封候选）；RED → W1 内化维持判死，校准变体作为"提示文本可校准但语义净收益仍不足"的记录入档，(b) 线收口。
- **诚实边界**：格式锁句是对称加在 guided 侧的——若 GREEN，其收益归因是"校准提示整体"（拦截语义+格式稳定），不单独归因于格式锁；这与 9B v3 以来的四元测量口径一致（能力的价值主张本来就包含"引导续行且不破坏格式"）。
- **烟测（t-20261205134259-citkm）succeed（13:43→14:0x，~20 分钟）全绿，formal 发车**：校准 bank digest 钉死断言过（manifest b15bddc8 / bank 8f5b7a4d）、池普查重建齐（43,634/381 finish）、2/189 帧落位、probe_report 完整、drift 真读 0/4。smoke 计数 3/4/0/0 仅验栈不作判读。**formal（t-20261205141613-swvna）14:16 发车（64/32/16，全池）**；判读分支不变（GREEN→B1 回排期桌面；RED→(b) 收口）。

### 迭代 29-27B（2026-12-05 下午，formal swvna 判读 GREEN——校准提示翻案成功，27B B1 回排期桌面）

- **formal（t-20261205141613-swvna）succeed（14:16→15:10，54 分钟）判读输入**：good_plain=69 / good_guided=82 / **bad_to_good=15 / good_to_bad=3** → 规则原文 `bad_to_good ≥ good_to_bad + 2`：**15 ≥ 5 成立 → GREEN**（selection_hint_ok=True）。denominator：64/189 trigger + 32/5244 controls，tasks_covered 96；drift 0/96 干净。
- **机制（行级取证，口径=入口判读块）**：**plain 侧 15 个 bad 触发行（plain_unparseable 13 + plain_finish 2）被 guided 全部修复**（bad_to_good=15=100% 修复率；13 个散文废→干净 click/search 续行（含多个 buy-now 点击），2 个提前 finish→被拦下转续行）——校准提示的**格式稳定效应**直接可见：guided_unparseable 率 12.5%（xydgk 4/32）→**4.7%（3/64）**，行数翻倍坏行反而 4→3。plain 侧 unparseable 13/64=20.3% 与 census 散文病 20.6% 一致（plain 不变=模型缺陷恒在，校准只修 guided 侧=效应隔离干净）。**3 个 good_to_bad 的失败模式换形**：guided 侧不再散文截断，而是输出 "action"-包裹的错误 schema JSON（g01230/g02707/g03562）——格式锁把主要失败模态从"截断"压成"包裹错误"，残余 3/64。
- **判读性质（军规⑲）**：真 GREEN，净 +12（xydgk 净 +1），且修复率 15/15 + 坏行率下降——非噪声形态（行数翻倍后效应放大而非稀释）。
- **按预登记分支执行**：**27B B1 部分内化训练回排期桌面（与用户拍板；栈 0b2b769 解封候选：2×8 卡 entry+submit、配方 lr 5e-6/eprps 1/21 步、ROUND_TRAIN_SMOKE=1 烟测先行）**。诚实归因边界（迭代 28 预登记）照旧：GREEN 归因于"校准提示整体"，不单独分解格式锁贡献。
- **与 (c) 线的关系**：(c) formal 再生诊断（dlz7d）在途；B1 训练配方是 512 身份（与被探针验证的配置一致）。若 (c) 后续落 768 新运行时身份，属轮次 2 部署形态，不回溯改本轮 B1 配方——两线独立推进，组合形态留待新预登记。

### 迭代 30-27B（2026-12-05 晚，用户拍板"现在发 B1 烟测"——B1 训练烟测发车 + (c) formal 判读达成（另文档））

- **B1 烟测发车（用户拍板，迭代 29 GREEN 后的预登记分支）**：**t-20261205223431-lcacb**（rsi-roundb1-train-smoke-webshop27b-16gpu-20261205-r1，ROUND_TRAIN_SMOKE=1，2 节点×8 卡，queue 2334/priority 5/retry 5）。栈=0b2b769（入口 entry_round_train_webshop27B_16gpu_20261205_r1.sh + 配方 lr 5e-6/eprps 1/21 步/seed 17/aux 0.01 capability-gated/outcome official/CISPO），校准 bank round_b1_overlay_27bcal_20261205（digest 8f5b7a4d 断言钉死）。smoke 形态：2 步、smoke-only cid、产物目录隔离（军规⑧单模式词；军规⑰ retry 5=t3am 先例；RSI_TRAIN_RESUME=1+train_valid 幂等=重试即续跑）。
- **submit 坑复踩（第三次，跨线共通）**：首次提交被平台拒——"描述信息不能超过 500 字符"（desc 567 字）。按军规裁到 407 字后重发成功。此前 (c) 线 submit（本会话）与并行会话 B0 线（42e73e7）各踩过一次同坑——**克隆/新写 submit 脚本时 description 长度必须在发车前自检 ≤500 字**。
- **判读分支（预登记，运行后不改）**：smoke 全绿 → 按 0b2b769 预登记配方发 B1 formal 训练（frozen 42 批调度、train_valid 幂等、RSI_TRAIN_RESUME=1）；smoke 失败 → 按 entry 日志逐段排查（重试不救代码病）。
- **(c) 线 formal 判读（同晚，全文见 docs/webshop27b_prose_defect_fix_20261205.md 迭代 3）**：t-20261205141614-dlz7d succeed，截断层 512 重绘 53.7% → 768 67.3%（**+13.7pp ≥ +10pp 预登记规则达成**）→ 1024 74.7%；早停负对照层 82%→92%（噪声地板性质照常，但"早停=硬状态"的推断被削弱）。诚实分解：54% 截断态同上限换种子即恢复=**散文病大头是种子方差（生成双峰）**，上限净边际效应 ≈ +8pp(768)/+11pp(1024)；人口级投影废回合率 21.6% → ~10%(768)。按预登记分支：推进**配对整局评测预登记**（512 minimal 真值 vs 768 minimal，唯一变化=max_new_tokens，同面板同种子，官方指标主判）——属轮次 2 部署形态，不回溯改本轮 B1 配方。
- **两线状态板**：(b) GREEN（迭代 29）→ B1 烟测在途（lcacb）；(c) 诊断规则达成 → 配对整局评测预登记是下一步（新栈，烟测先行）。

### 迭代 31-27B（2026-12-06，B1 烟测 lcacb 实质全绿 → formal b4dpk succeed 收口——训后部署验收预登记 + 栈落地）

- **B1 烟测（t-20261205223431-lcacb）succeed 实质全绿（12-06 晨核验）**：STAGE 2/7 pytest 门绿、2 步 mean_r 0.281→0.193（奖励活）、d_bank 0.01993→0.01846（bank 梯度在）、trigger 210→275、health OK、rc=0 → 按预登记发 formal。**B1 formal 训练（t-20261206083922-b4dpk）succeed（10:14→14:32 attempt-3 rc=0，~4h18m）实质核验全绿**：STAGE 1-7 全过、pytest 门绿、**21/21 优化步**（opt_done=21 at step=20）、mean_r 全程 0.42-0.70 无塌缩、**d_bank 每步非零**（0.012-0.029，训练 bank 消费端口径实测非零=军规要求）、trigger 140-205/步、aux_used 非零（2.0-28.0）、`train health OK: batches=21 opt=21 d_bank_max=0.02854`、EXIT rc=0。教训：**训练/eval 监视器从默认 list 分页（page size 10）翻页后变盲（轮询 `?` 9h）——watcher 必须用 `--name <jobid> --output json` 查询（分页免疫）**。
- **训后身份（train/export/policy_artifact.json）**：policy_id `2be0edc3…`、parent `944c658d…`（=27B minimal M_0）、adapter_digest `f551853d…`；T_R 评测 worker digest = sha256(base|adapter) = `1c787cb2…`（factory.py:91 公式）。
- **下一步预登记（主线 §7 部署验收，运行后不改）**：**双格同面板 decision_dev 96**（冻结 manifest `data/splits/round_20261203_webshop_split.json` role=decision_dev，96 题已核）× seeds {42,123}，官方 scorer，(task,seed) 配对 bootstrap 10k（seed 20261206）95% 双侧：
  - **T_R = 训后 adapter + residual bank eba4106e**（剪除部署 H_1=R_1 候选；RSI_POLICY_ADAPTER=train/export，factory 严格 LoRA 装载 r32/α64/Qwen3 targets）
  - **M_E = 父（无 adapter）+ 校准 overlay bank 8f5b7a4d**（被 (b) 探针 GREEN 的运行时形态 E_1）
  - **发布规则：pooled delta T_R − M_E ≥ −2.0pp → PASS → 发布 H_1=R_1（剪除部署）；FAIL → 保留运行时 harness 并如实留档**。
  - 身份纪律：run_eval(expected_policy_digest=…, expected_bank_digest=…) 服务内硬拒绝（full digest 由 driver 用服务同款 loader 算并断言前缀）；产物级幂等（同身份 artifact 采信/异身份归档 _stale_*，prose-eval r4 同款）；expected 文件名=eval_decision_dev_bank_<bank8>_<seed>_<policy16>.json（确定性）。
  - 副指标（非门槛）：废决策率（T_R 是否降低散文病）/平均决策数/terminated_reason 分布/infra+model failures 全零断言。
- **栈（本迭代落盘，提交见 git）**：driver `scripts/run_round_b1_adapteval_webshop27b_20261206.py`（紧凑双格 run_eval Python API 直调 + 产物级幂等 + 配对聚合）+ 入口 `scripts/entry_round_b1_adapteval_webshop27B_8gpu_20261206_r1.sh`（克隆 prose-eval dep 链逐字 + ALFWorld adapteval 的 fresh-namespace 归档/adapter 预检/报告门模式）+ submit（proven CLI 形态，desc 462 字≤500 已自检，queue 2334/p5/retry 5）。本地干跑：driver 语法+身份链+decision_dev=96+产物路径确定性全绿。
- **判读分支（预登记）**：smoke（8 题×1 seed）全绿 → formal（96×2 seeds）；smoke 失败 → pod 日志逐段排查。

### 迭代 32-27B（2026-12-06 深夜，adapteval smoke khl7f r1 死因闭环：漏克隆一行 export → 全员 domain_skipped 静默 → 身份回退裸 base → T_R 门拒——修复 r2 重提）

**结果**：r1（t-20261206231539-khl7f）第一实例 23:28:11 rc=1 死于 T_R 格身份门
`ProtocolViolation: eval policy digest mismatch: got 944c658da474face, expected 1c787cb21ec50993`。
平台自动重试第二实例注定同死（入口嵌在 job spec 里），已 cml stop 收殓，r2 修复重提。

**死因链（pod console + tee 实时日志 + 本地 CPU 复现，五步闭环）**：
1. worker 层完全正常：8 worker 逐个 `loaded trained adapter ... strict=True`（rank32/alpha64/wrapped160/matched160）→ 领到任务 → **之后零输出**。
2. `parallel.py` per-task except 分支**静默吞错不打印**（错误只写进 record 的 details.error，门拒后 record 全部丢弃）——console 看不到任何东西，这是本轮取证最大阻碍。
3. 真凶（本地 CPU 复现 registry 探针直接命中）：`probe_executable("webshop")` → `adapter not ready: flavor=all (full 1.18M-product corpus) needs a large-memory node ... run on CloudML with RSI_WEBSHOP_FULL_ALLOW=1`。**我的入口克隆 prose-eval dep 链逐字时漏了 line 223 的 `export RSI_WEBSHOP_FULL_ALLOW=1`** → probe False → 每个任务走 `domain_skipped` 静默分支（也不打印）→ 全部 record `policy_digest=""`。
4. 身份聚合：`run_panel_mp` 收尾 `_present=∅` → `worker_identity_out` 不填 → 父进程回退 `policy_identity_digest(cfg)` = 裸 base id 944c658d → T_R 门（expected 1c787cb2）拒。M_E 格永远不会暴露此病（它的 expected 恰好=base id）——**该门在 adapter 格上是"面板是否真的跑了任务"的间接探针**。
5. 身份链公式本地逐位验证（排除 expected 本身错的假设）：`PolicyArtifact.make("/tmp/rsi_models/Qwen3.5-27B").policy_id` = 944c658da474face ✓；`adapter_digest(export/adapter.pt)` = f551853df7dd6f42 ✓；`sha256(base|adapter)` = 1c787cb21ec50993 ✓ —— expected 无误，纯面板空转。

**修复**：入口补两行 export——`RSI_WEBSHOP_FULL_ALLOW=1`（根因）+ `PYTHONUNBUFFERED=1`（prose-eval 有、我没有；console 缓冲把取证搅成迷雾的帮凶）。重提 r2（`ADAPTEVAL_TAG=r2`，job 名 …-smoke-…-r2）。

**取证方法军规（新）**：
- ㉜ **克隆 dep 链 = 连 export 行一起逐字**（此前 ㉓ 是"连 image_url"，这次是 export 行——同一军规的第二张面孔：环境变量属于依赖链）。
- ㉝ **panel worker 的失败有两种静默形态**（domain_skipped 与 per-task except 都不打印）——"worker 领到任务后零输出"不是卡死，是静默 skip/error；判读必须先查这两分支。`policy_digest` 门拒时 got=裸 base id 恰是"面板空转"的指纹（正常应报 worker 组合 id 或至少逐 task 值）。
- ㉞ **adapter 格的 expected≠base 是身份门的意外红利**：M_E 格 expected=base 永远过门，掩盖面板空转；T_R 格让空转显形。写双格验收时把 adapter 格放第一个跑（本栈就是如此），空转最先炸。
- ㉟ pod console 是缓冲冲刷（时间戳≠事件时间、缺行），**入口 tee 到共享盘的实时日志才是真现场**——本次真凶是在本地 CPU 复现 registry 探针命中的，不是 pod 日志。

**遗留观察项**：parallel.py 两条静默分支（per-task except / domain_skipped）应加 print——但 ALFWorld 27B formal（duohi）正在跑且 spawn worker 会从共享盘重新 import 该文件，修 src 需等 duohi 终态后另行提交，本线不阻塞。

### 迭代 32-续（2026-12-07 凌晨，r2 evych 同门再炸 → 真凶二段：pyserini 导入链 OPENAI_API_KEY——zuoee r8 军规二次踩坑；r3 mli6a 已发车）

**r2（evych）死因**：环境变量补齐后 panel 真跑了（gym 警告+JVM incubator 警告=env 构建链真启动），但 0 个 done、~90s 内仍死于同一 T_R 身份门（got=base）。本地 CPU 复现（1TB RAM + Java 21，逐步装齐 thefuzz/spacy/gym/selenium/cleantext/rank_bm25/pyserini 走到 env.reset）命中决定性现场：

```
pyserini/search/lucene/_impact_searcher.py → pyserini/encode/_openai.py line 30:
  client = openai.OpenAI(api_key=api_key, ...)   # 模块导入时执行！
openai.OpenAIError: Missing credentials → NotImplementedCapability:
WebAgentTextEnv not importable → worker 静默 task_error → 身份空 → base 回退 → 门拒
```

**prose-eval 入口 line 224-226 的"zuoee r8 postmortem"注释早就写明了这个坑**（"dropping this export fake-greens the whole panel with task_error zeros"）——`export OPENAI_API_KEY="${OPENAI_API_KEY:-**-***-*******-***********}"` 里看似打码的串是**哨兵占位值**：pyserini 导入链只要求非空、不验证真伪。我克隆 dep 链时把它当敏感凭据跳过了。**同一条 export-行军规的第二、三次踩坑**（RSI_WEBSHOP_FULL_ALLOW=1 → OPENAI_API_KEY → 此前 PYTHONUNBUFFERED）：**"逐字克隆"必须逐到每一行 export，包括看似打码的哨兵值。**

**处置**：入口补 OPENAI_API_KEY 哨兵行；r3 = t-20261207012541-mli6a 已发车（监视器 bbuil3oyx）。本地复现栈已装齐可复用（gym 0.26.2/selenium/cleantext tgz/nltk/emoji/unidecode/rank_bm25/pyserini 2.0.0 + RSI_WEBSHOP_FULL_ALLOW=1 + OPENAI_API_KEY 哨兵 → env.reset 本地可跑通到 GPU 步之前）。

**军规升级（合并进 ㉜）**：克隆 dep 链 = 连**全部** export 行逐字照搬，含哨兵占位值（看似打码≠敏感凭据，pyserini 导入链需要非空 OPENAI_API_KEY）；判读"面板是否真跑"的指纹 = got 是否为裸 base id + 是否有 done 打印，两者组合才能区分 skip/error/真跑。

### 迭代 33-27B（2026-12-07 凌晨 02:1x，r3 mli6a 烟测实质全绿 → formal o5e2c 按预登记发车）

**r3 = t-20261207012541-mli6a succeed，实质全绿（哨兵 key 修复生效，一次过）**：
- **身份链端到端实证**：T_R 记录 policy_digest=1c787cb21ec50993（组合 worker digest，与本地公式 sha256(base|adapter) 逐位一致）；M_E=944c658da474face（base）。worker 身份链 pod 上完整工作——r1/r2 的"面板空转→base 回退"根因闭环确认。
- **episode 实跑健康**：T_R 97 决策/2 废（2.1%）vs M_E 145 决策/20 废（13.8%）——剪除部署废决策率大幅下降（散文病改善方向）；terminated：T_R 7 env_done+1 max_actions，M_E 3 env_done+2 finish+3 max_actions。
- **配对方向**：T_R−M_E=+46.88pp（4 up/0 down/4 same，n=8 仅验栈不作 formal 结论）——方向强烈正向。
- **formal 发车 = t-20261207021200-o5e2c**（decision_dev 96 × seeds {42,123} 双格，监视器 bwibvo9te，外推 panel ~12× smoke ≈ 4-6h 全程）。判读规则不变：pooled paired delta T_R−M_E ≥ −2.0pp（bootstrap 10k seed 20261206）→ 发布 H_1=R_1 剪除部署；FAIL → 保留运行时 harness 如实留档。

### 迭代 34-27B（2026-12-07 上午，§7 部署验收 formal o5e2c = PASS 决定性——训后 adapter 剪除部署显著超越运行时 harness，B1 部分内化主线收口）

**formal = t-20261207021200-o5e2c succeed（实质全绿，02:12 发车 ~1h 内收车，远快于 4-6h 外推）**：

| 格 | seed | score | n | 废决策 | infra/model |
|----|------|-------|---|--------|-------------|
| T_R（剪除部署=adapter 2be0edc3+residual eba4106e） | 42 | **0.6813** | 96 | 24/848=2.8% | 0/0 |
| T_R | 123 | **0.6691** | 96 | 17/735=2.3% | 0/0 |
| M_E（运行时 harness=父+校准 overlay 8f5b7a4d） | 42 | 0.3678 | 96 | 168/1517=11.1% | 0/0 |
| M_E | 123 | 0.4217 | 96 | 205/1730=11.8% | 0/0 |

- **配对判据（预登记）：T_R−M_E = +28.05pp，CI95 [21.68, 34.32]**（192 对=96×2 seeds，bootstrap 10k seed 20261206，95% 双侧）；95 up / 17 down / 80 same。
- **判定：PASS_release_pruned_deploy** —— 不仅过 −2.0pp 非劣线，是 CI 下界 +21.7pp 的显著超越。
- **身份链 formal 级复核**：四格 episode 96 行×4 全一——T_R 两 seed 全=1c787cb21ec50993（组合 worker digest），M_E 两 seed 全=944c658da474face（base）；服务内 expected 硬门全过。
- **科学结论（§7 预登记问题的答案）**：B1 训后 adapter（21 步、残差 bank 剪除运行时 overlay）在 decision_dev 96×2 seeds 官方 scorer 下**显著优于**它要替换的运行时 harness（+28pp），且废决策率 ~4× 改善（2.3-2.8% vs 11.1-11.8%，散文病灶收敛）、terminated 分布更干净（env_done 88-93/96 vs 51-53/96）。**部分内化路线成立：训练内化 > 运行时注入，剪除部署可发布（H_1=R_1）。**
- 与 ALFWorld 线结论同构（内化>运行时挂 harness），跨环境第二次复制该方向。

### 迭代 35-27B（2026-12-07 晨，bank 概念核对 + 两条更正 + 用户拍板"用当前学生教师训完 1 epoch"——B2 续训预登记与栈落地）

- **概念核对结论（回答"残差 bank / 校准 overlay bank 是什么"）**：残差 bank = 配方在编译时预定义的分区（把被内化能力 q=finish_clear_pending 的职责从 9B 冠军 a691cf12 里摘除，W1 veto scope 中性化、W2 循环提示保留，5 组件），探针做的是验证（finish 决胜帧零触发 drift 0/48、0/96）而非发现；校准 overlay bank = q 能力本体的单组件独立重编译（finish_owner_gate，hint-only no veto），27bcal 版叠加 27B 文字再校准（句 1 逐字节保留/删枚举/加格式锁，xydgk 行级取证 → swvna GREEN）。**全线（训练/探针/部署）无运行时 veto**——被内化的是"提示引导的收尾时机"行为，不是运行时拦截机器。
- **更正①（迭代 30 笔记错误，launch yaml+入口断言为准）**：B1 训练车 b4dpk 的教师 overlay 是**原版 round_b1_overlay（e5caf6bb，9B 编译原文）**，不是校准版 8f5b7a4d。迭代 30 写"校准 bank 断言钉死"有误。影响评估：教师触发帧带原版文本（xydgk 实测 27B@512 guided_unparseable ~12.5%），该部分教师信号受损；训练 formal 仍全绿（mean_r 0.42-0.70、trigger 140-205/步）；**部署验收双格均不消费训练 overlay，+28.05pp PASS 不受影响**。
- **诚实边界②（M_E 构成）**：adapteval 的 M_E = 父+校准 overlay 单 bank（迭代 31 预登记原文，程序有效）；plan §7.0 的完整运行时 harness E=R+q（=残差+overlay，即训练教师形态）未单测。+28.05pp 的准确含义 = "内化部署 vs 校准提示运行时形态"，非 "vs 完整运行时 harness"。方向不明（残差剩余现役职责 W2 提示在 9B 探针净负 4v6、finish 帧零触发），量级大概率在 CI 下界 +21.7pp 裕度内。补齐路径（可选）：M_0（base+residual）+ M_E_full（base+残差+校准 overlay，需新编译合并 bank+新预登记）。
- **用户拍板（12-07）："就用当前的学生和教师，HarnessOPD 训练一个 epoch 看看"**。epoch 口径 = plan §4 的 42 全局批（B1 已完成 batch 0-20）；B2 = batch 21-41 续训，**从 B1 验收模型加载**（plan §5.3："B2 从 B1 验收模型加载"；service.py role 解析器原生支持 init_adapter+harness_plan→"B2"，batch_start 注释逐字 "B2 continues B1's numbering at 21"，首步 global_step=21 无 checkpoint 恢复）。
- **B2 身份（预登记，运行后不改）**：学生 = base + B1 adapter（2be0edc3，cumulative，新轮 optimizer reset）+ residual 底座（eba4106e）；教师 = **冻结轮首快照（base + B1 adapter）+ overlay guided 视图**（teacher_sync: frozen_round_start 原样；B1 轮首=裸 base，B2 轮首=B1 adapter——师生差保持纯 overlay）；教师 overlay 文本 = **原版 e5caf6bb**（与 B1 相同=整个 epoch 单一教师定义；校准文本保持运行时形态身份不动）；capability=finish_clear_pending、aux 0.01 能力门控、lr 5e-6、eprps 1、16 rank×1 局、seed 17/pair-seed-17 全部照抄 B1 formal。
- **栈（本迭代落盘）**：源配置 configs/round_20261202/webshop_27b_roundB2.yaml（B1 逐字节克隆，**恰七处 delta**：campaign_id/round_id/batch_start 21/init_adapter 占位符/dump 目录×2/readiness_ref——diff 脚本断言）；入口 scripts/entry_round_train_webshop27B_16gpu_20261207_b2_r1.sh（B1 入口克隆：B1 export 身份门 policy_id 2be0edc3/parent 944c658d/adapter_digest f551853d、--init-adapter 传绝对路径、4c 断言 batch_start==21+init_adapter、STAGE 7 断言 role=="B2"+round_start_snapshot 非空+init_adapter_digest 前缀）；submit scripts/submit_round_train_webshop27B_16gpu_20261207_b2_r1.sh（queue 2334/p5/retry 5，desc 460 字≤500 自检）。
- **本地干跑全绿**：bash -n 双绿；YAML 七 delta 精确断言；prepare-launch 干跑（scratch 目录，不碰真 run 目录——迭代 26 军规）渲染正确（init_adapter 绝对路径、banks/schedule 解析、identity.adapter_sha256=4c90c27d…）；**STAGE 4c 断言块对干跑产物逐字模拟——抓到并修复一个真 bug**：断言初版把 adapter_mode/cross_round_optimizer 写在 training 段（实际在 policy 段），真跑会死在 4c。军规㊺：**入口断言块必须对 prepare-launch 渲染产物真跑模拟，不能只对源配置断言**（渲染可能换段/替换路径形态）。
- **判读分支（预登记，运行后不改）**：smoke（ROUND_TRAIN_SMOKE=1，2 步，smoke cid，跑调度批 21-22）全绿 → 发 B2 formal（21 步，批 21-41）；smoke 失败 → 按 entry 日志逐段排查。formal 绿后的 readout：**用 B2 export 重跑同款部署验收**（同面板 decision_dev 96 × seeds {42,123}、同规则 pooled paired delta ≥ −2.0pp vs M_E）+ **B2 vs B1 同面板配对头对头**（同 seeds 同题，= 续训增益），对照 B1 的 +28.05pp；B2 发布对 (C,R) = B2 adapter + residual bank。

### 迭代 36-27B（2026-12-07 午，B2 烟测 r1 (pwgza) 死因闭环——lora.py 缺 import，修复+门补覆盖+重发）

- **死链（t-20261207081235-pwgza，08:12 发车）**：STAGE 6 首个 torchrun 尝试 08:34 全灭。表面症状 = 跨节点 NCCL `socketPollConnect: connect to 10.44.142.190<55041> refused`（另一节点 ranks 级联死）；**真根因 = `src/rsi/training/lora.py:392` `load_init_adapter` 里 `Path(adapter_ref)` 触发 `NameError: name 'Path' is not defined`——函数缺 `from pathlib import Path`**（类型注解 `str | Path` 在 `from __future__ import annotations` 下不求值，掩盖了缺 import）。16 rank 同点全灭，节点间互见"对端过早退出"。**按军规⑬杀车**（确定性代码病，retry 5 会逐次同死；cml stop 已执行）。
- **为什么 pytest 门没抓住**：STAGE 2 的 14 个测试文件**零引用** load_init_adapter（B1=裸 base 从不走 init 路径；该函数自 plan §5.3 落地以来从未端到端执行过）。门在此路径形同虚设。
- **修复 + 门补覆盖**：①lora.py 补 `from pathlib import Path`（一处）；②新增 `tests/unit/test_init_adapter_load.py` 6 用例钉死整条严格装载合同（missing-ref violation / dir→adapter.pt 位精确往返 / digest 稳定 / unknown-key 拒 / shape-mismatch 拒 / 模块缺键拒），本地 6/6 绿——STAGE 2 门从此覆盖此路径。
- **本地 CPU 合同验证（合成 LoRA 模型，无 GPU）**：全路径 5 场景全绿后才重发。验证中的两个教训：装载键名合同 = **装载目标模型 named_modules 的全路径**（合成测试两次键名对不齐后才对上——这正是 strict 门的语义）；conftest 只加 tests/ 不加 src/，新测试文件必须自带 sys.path 引导（照抄 test_round_start_teacher.py 头）。
- **军规㊻（死因类）**：**NCCL 连接拒绝/远端早退是级联症状不是根因——多 rank 全灭时先找 FIRST traceback（rank7 在 rank1 的 NCCL 崩溃之前就 NameError 了），真根因总在第一个异常行**。附：`from __future__ import annotations` 让类型注解里的缺 import 不炸，只有运行时真调用才炸——新函数必须有"真调用一次"的测试或干跑，注解通过≠可用。
- **重发（attempt-2）**：t-20261207112404-ecsdm（同栈同配方，仅 lora.py + 新测试文件进车；entry 以内容随 job 提交，python 源码经共享盘读取=spawn worker 重导入即取修复版）。判读分支不变：烟测全绿（2 步、role=B2、轮首快照非空、init_adapter_digest=f551853d 前缀、d_bank 非零）→ 发 B2 formal；再红 → 按首 traceback 继续。

### 迭代 37-27B（2026-12-07 午，用户指令"先把教师和学生测评上"——四格基线面板预登记与栈落地，不扰动在轨车）

- **背景**：用户问"本轮 iter1 student/teacher before training 三次测评均值±标准差有吗"——**没有，从未跑过**（此前表格是上一轮探针车的格位，不可跨轮读数；o5e2c formal 只有 T_R/M_E×seeds{42,123} 四个 artifact）。用户拍板："OK，不影响先把教师和学生帮我测评上"。本迭代把面板补成全四格×3 seeds。
- **四格身份（预登记，运行后不改）**：同面板 decision_dev 96（冻结 manifest round_20261203_webshop_split）、官方 scorer、按 (task, seed) 配对，seeds {42, 123, **2024**}（2024=plan v2 新终评 seed）：
  - **M_0 学生训前** = 裸 base 944c658d + residual bank eba4106e（adapter=None）
  - **E_full 教师训前** = 裸 base + **合并 bank 5bccafbd**（residual 5 组件 + 27bcal overlay finish_owner_gate 共 6 组件，= plan §7.0 的完整运行时 harness **E=R+q**，此前从未实测——补迭代 35 诚实边界②的缺口）
  - **T_R 学生训后** = B1 adapter 2be0edc3 + residual（剪除部署）
  - **M_E** = 裸 base + 27bcal overlay 8f5b7a4d（q-only 运行时形态）
- **跨 campaign adopt**：T_R/M_E 的 seeds 42/123 直接采用 o5e2c formal artifact（runs/eval_round_b1_adapteval_27b_webshop_formal/eval/ 4 个文件，内嵌 policy/bank digest 与面板一致 0.6813/0.6691/0.3678/0.4217 已核对），adopt 前身份重门（bank 前缀/policy 前缀/component_errors=0/formal n=96），采用后字节拷贝进本 campaign 留自洽 provenance；seed 2024 的 T_R/M_E 新跑。
- **合并 bank（本轮新实物）**：banks/webshop_round_20261203/round_b1_residual_plus_27bcal_20261207/——6 组件源码逐字节拷贝（无 __pycache__）、组件 dict 逐字合并（按 (hook_order, id) 排序=loader 装载序）、extra 记录合并目的与两个源 digest（residual eba4106e32d8631c / overlay 8f5b7a4d37d1180e）；本地 load_bank_ref 验证绿：6 组件全载、bank_digest=5bccafbdac37c42d…、finish_owner_gate 模块 CAPABILITY_ID=finish_clear_pending + capability_applies 可调（与残差同 capability id，selected_capability_id 无需改）。共存性由冠军 a691cf12 背书（两个源 bank 都是从它编译的分区）。
- **归因读数（无 pass/fail 判定，纯基线/归因面板）**：六组配对差（bootstrap 10k seed 20261206 同验收仪器）：T_R−M_0=训练增益；**T_R−E_full=内化部署 vs 完整运行时 harness**（§7 的 +28.05pp 是 vs 校准提示 q-only 形态，此格给出真正"vs 完整 harness"读数）；E_full−M_0=完整 harness 增益；E_full−M_E=R+q 与 q-only 的构成差；M_E−M_0=校准提示单增益；T_R−M_E=验收差重读。每格 3 seeds 均值±std（ddof=1）。
- **栈（本迭代落盘）**：driver scripts/run_round_b1_baselines_webshop27b_20261207.py（4 格 CELL_ORDER=E_full 先跑新 bank 失败即停、跨 adopt、6 配对、problems 门=formal n=96+零 infra/model 失败+任务集一致）；entry scripts/entry_round_b1_baselines_webshop27B_8gpu_20261207_r1.sh（adapteval 入口逐字克隆：军规㉜两 export 原样、BASELINE27B_DEPS_OK dep 链、模型预拷、cfg 渲染 decision_dev==96 断言、adapter 预检、fresh-namespace 归档、STAGE 5 报告门适配 summary+paired 列表）；submit scripts/submit_round_b1_baselines_webshop27B_8gpu_20261207_r1.sh（8 卡 queue 2334/p5/retry 5，desc≤500 自检，entry 自检含合并 bank 锚点 5bccafbd）。
- **本地验证全绿**（军规㊻：新路径真调用；军规㊺：断言对真实产物模拟）：py_compile/bash -n 三绿；4 bank 全 digest 门绿（E_full=5bccafbd…）；12 个 artifact 文件名零碰撞（M_0 与 T_R 同 bank 不同 policy、M_E 与 M_0 同 policy 不同 bank、E_full 独占）；**跨 adopt 对真实 o5e2c 产物命中 4/4**（分数逐位 0.6813/0.6691/0.3678/0.4217）+ M_0/E_full 零假阳性 + 篡改 bank digest 拒收 + bootstrap 确定性；entry STAGE 0/3 断言本地仿真全绿（decision_dev=96、3 bank manifest 在位、adapter policy 2be0edc3/parent 944c658d）。
- **判读分支（预登记）**：smoke（8 题×4 格×seed 42，E_full/M_0/M_E/T_R 各跑 8 题 panel，跨 adopt 在 smoke 不触发——旧产物 n=96≠8 会拒收走新跑）全绿 → 发 formal（96 题×4 格×3 seeds；fresh 跑 8 个 panel ≈ 3-4h 队列）；formal 绿 → 六组配对差 + 均值±std 表落文档。**扰动检查：ecsdm（B2 烟测 r2，16 卡）与 10hhj（prose-eval formal）不动、不占其队列位（本车 8 卡独立）。**
- **发车补充（11:47）**：烟测首次提交被**用户级 GPU 配额拒**（在轨 88/96：jvzwk QREG formal 32 + ecsdm 16 + k3gr7/o9mjg/xcxui/nyh12/10hhj 各 8；配额上限=「gm402-80g｜20 CPU｜224 GiB * 96」，队列 2334 本身空闲 54 卡充足，卡的是 songzijun 用户配额）。处置 = 不扰动在轨车，挂链式后台：等 ecsdm（B2 烟测 2 批）终态释放 16 卡 → 自动重提烟测 → 盯到烟测终态（/tmp/chain_baselines_smoke.log）。

### 迭代 38-27B（2026-12-07 午后，B2 烟测 r2 (ecsdm) 死因闭环——双 pod 双 NODE_RANK=0 + barrier 互删，协议级修复+四场景仿真全绿；同车窗内基线烟测已在轨）

- **死链（t-20261207112404-ecsdm，job 状态 "running" 但实质 13:52 已死——军规①再次验证）**：node2 控制台 12:59 才打第一条 START（pod 起步比 node1 晚 ~1.5h，平台调度错峰）；node1 12:26 进入 STAGE 6 barrier 等待，**12:55:58 EXIT rc=0 line=1 无任何 FATAL**（30 分钟静默后外部杀，形态同军规㊱ 的看门狗 _exit 家族）；node2 13:20:51 进 STAGE 6 barrier，**13:52:27 EXIT rc=1 同样无 FATAL**。**torchrun 从未启动、零训练发生**；僵尸 pod 吊住 job 状态 1.5h+，16 卡空占。15:20 按 实质已死即止损 停车（cml stop，释放配额给基线烟测）。
- **根因（协议级，非代码级）**：①平台 env 给**两个 pod 都注入了 NODE_RANK=0**（双方 START/EXIT 横幅均为 node_rank=0）→ 都走 node0 分支；②STAGE 4b/6 的 barrier node0 分支都会 `rm -rf` 整个 barrier 目录（BD=runs/.barrier/<cid>/<MASTER_ADDR>，因 launch 解析复用与 pwgza 同路径同残留）→ 双 node0 互删对方的 ready 文件；③两 pod 起步时差 1.5h → 4b 在幻影就绪（上次尝试残留 ready）上放行、STAGE 6 互相等一个已被删掉的 ready。**pwgza/b4dpk 同协议能跑通纯属两 pod 同时起步的时序运气**——本次错峰把它暴露。
- **修复（entry_round_train_webshop27B_16gpu_20261207_b2_r1.sh）**：①**角色改选举**——`mkdir "$BD/.leader"` 原子锁选 leader（持锁者跑 pytest 门/launch 解析/STAGE 7 断言；holder 文件支持 leader pod 重启续位），彻底摆脱平台 NODE_RANK 语义（torchrun 仍用 env NODE_RANK，elastic rendezvous 自行定秩——pwgza/b4dpk 已证可用）；②**barrier 目录每提交一份**：BD=…/<cid>/$ATTEMPT_TAG，ATTEMPT_TAG 由 submit 脚本在提交时刻生成并 --env 注入（entry 缺它即 FATAL fail-closed），同次提交内双 pod 共享、pod 重启存活，跨尝试绝不串目录；③**barrier 只清一次**：leader 首进 4b 时清 ready_*（.leader 锁与 holder 存活），STAGE 6 重入只做幂等检查，不再 rm；④entry 无 ATTEMPT_TAG 时 FATAL（fail-closed），START 横幅增印 attempt/leader 字段供法证。
- **仿真验证（军规㊻：协议必须真跑）**：从 entry 按行提取真实选举+barrier 代码（仅把 sleep 10→0.2s、720→100 次改时序），四场景全绿：**A 复现 ecsdm 死法**（双进程同时起步且都模拟 NODE_RANK=0）→ 恰好选出一个 leader、双 barrier 双过；**B 迟到者**（4s 后到）→ 迟到者当选 leader、早到者按设计等待后同过；**C 上次尝试残留目录**（同 cid 旧 tag 目录带幽灵 ready）→ 新 tag 全新目录不受污染；**D 双 pod 重启同 tag** → 选举续位正确、不重清、幂等通过。
- **军规㊼（2 节点编排类）**：**平台注入的角色 env（NODE_RANK 等）不可作为唯一真源——多节点互斥角色必须用共享 FS 原子操作选举，且任何"先清理后放行"的 barrier 只能由持锁方执行一次**；时序运气不是正确性证据（同协议过去跑通≠协议正确，pod 错峰即塌）。
- **同窗事件**：ecsdm 停车释放 16 卡 → 基线烟测（四格×seed42，用户"先把教师和学生测评上"）于 15:28:51 自动发车成功（t-20261207152851-runuz；首段链的 jobid 正则写成 {12} 位误报 FATAL——实际提交成功，时间戳实为 14 位，已修正并改挂直盯 runuz 的第二段链）。B2 烟测 attempt-3 排在基线 formal 发车后按配额余量重提。
- **B2 烟测 attempt-3 绿（18:30，t-20261207163149-7qtfz，修复版协议实战首验）**：follower 正确跳过 pytest/4a、双 barrier 10s 秒过、2 批训练完成（global 21-22：mean_r 0.647/0.590、d_bank 0.0099/0.0127 双步非零、trigger 86/165、aux 5/3 行）、STAGE 7 断言过 → job succeed。**按预登记分支 B2 formal 已发**：t-20261207183157-ehjxl（18:31，21 步批 21-41，attempt 20261207_183156，配额余量充足=在轨 48 卡时直发，未走排队）。判读分支不变：formal 绿 → adapteval 验收重跑（B2 export + B2 vs B1 头对头）。

### 迭代 39-27B（2026-12-07 晚，用户指令"训练前的student和teacher在final test上的测评结果有吗？没有就补一下"——final_test 500 题基线补测预登记与栈落地）

- **缺口核实**：本线全部既有正式产物（adapteval o5e2c 验收、四格基线面板 bulru）都在 decision_dev 96 面板上；**final_test role 从未为本线任何身份测过**（runs/ 下仅有的 final_test 产物属 ALFWorld 1ep 三臂线）。plan v2 line 38 冻结口径："已有 final 逐题数据只作冻结参考，新的 final 评测使用 42/123/2024"。
- **补测设计（两格 × 3 seeds × 500 题）**：`M_0`（base 944c658d + residual bank eba4106e = 学生训前）与 `E_full`（base + 合并 bank 5bccafbd = 教师训前、完整运行时 harness E=R+q）——与迭代 37 四格面板同一身份定义、同一冻结 manifest（round_20261203_webshop_split.json，final_test=500）、同一官方打分、同一 bootstrap 乐器（10k，seed 20261206）。**无 adapter 格**：T_R / M_E 训后格按预登记属于 B2 验收后的 final 触发，不在本次范围。**无跨车 adopt**：这两格身份在 final_test 上无既有产物（已核实），仅保留本 campaign 内 re-gate adopt（平台重试续跑不重付费面板）。
- **栈（三件套新文件，克隆自已验证的 decision_dev 基线栈）**：`run_round_b1_baselines_webshop27b_finaltest_20261207.py`（SPLIT=final_test、FORMAL_N=500 门、CELL_ORDER=("E_full","M_0") 新 bank 先行快速失败、配对 delta 仅 E_full−M_0）+ `entry_round_b1_baselines_finaltest_webshop27B_8gpu_20261207_r1.sh`（STAGE 3 增 final_test==500 断言、去 adapter 预检、军规㉜ 两 export 原文保留）+ `submit_round_b1_baselines_finaltest_webshop27B_8gpu_20261207_r1.sh`（job 名 rsi-b1ftbase-*，desc 421 字符）。本地验证：py_compile/bash -n 全过、两 bank loader digest 门过、产物名含 final_test 与 decision_dev 零碰撞。
- **发车**：配额 72/96 时烟测直发 t-20261207203913-fshjf（8 题 mini 面板 ×2 格）；自动链 bdj3xcqgj 已挂（烟测绿 → 验 driver OK 行 → 配额门 ≤79 → formal 直发 → 盯到终态）。**formal 预估 ~16h**（实测 decision_dev 96 题 ≈31 分钟/面板 → 500 题面板 ≈2.7h × 6 面板），绿了之后训练前双身份即有 final_test 三次测评均值±std。

### 迭代 40-27B（2026-12-07 晚，B2 formal (ehjxl) 收官实质全绿——穿透验证 + §7 验收重跑按预登记落地）

- **B2 formal 终态与实质验证（t-20261207183157-ehjxl，18:37 running → 21:19 succeed，单 attempt 无重试）**：军规①穿透 train_full_n0/n1.log：①**21 步全训完**（d_bank_abs_mean 计数=21、checkpoint 到 step_0021、train_result.json 21 条 optimizer_steps=1/skip_reason=null/16 局/步）；②**d_bank 21/21 非零且整体走强**（首步 0.0127 → 后段 0.03-0.056，paired 教师信号持续承重）；③**奖励全程健康**（global_reward_mean 0.51-0.92，无塌陷，末步 0.6646，与 B1/烟测同区间）；④**出口完整**：export_error=null、adapter.pt+policy_artifact.json 落盘（export policy_id **d257b2fd384db80e**、parent 944c658d=base、adapter 内容 digest **b430acb7b92f158c**、init_adapter=B1 export f551853df7dd6f42/320 tensors）；⑤barrier 目录 runs/.barrier/round_b2_webshop27b_20261207_r1/20261207_183156/ 内**双 pod ready 文件在位**（slave114+slave131）——迭代 38 的选举协议实战首验通过。
- **eval-worker digest 公式落定（可本地算，不再依赖烟测反推）**：adapter 格的 eval-worker policy digest = sha256(base_policy_id + "|" + adapter 内容 digest)。用 B1 逐位验证：sha256(944c658d…|f551853d…)=**1c787cb21ec50993** == adapteval 驱动里既钉的 worker digest，公式成立。由此 B2 的 worker digest = sha256(944c658d…|b430acb7…)=**d45e1e26ac52faf6**（64 位全量见驱动常量）。
- **§7 验收重跑栈（三件套新文件，克隆自 B1 adapteval 栈）**：`run_round_b2_adapteval_webshop27b_20261207.py`（T_R=B2 export+residual eba4106e；M_E=base+overlay 8f5b7a4d **cross-adopt o5e2c s42/s123**（身份同格、re-gate 实测 PASS——formal 只需新跑 T_R 两面板）；规则不变 pooled T_R−M_E ≥ −2.0pp → PASS_release_pruned_deploy；**新增只读头对头** B2 T_R − B1 T_R（o5e2c 的 eba4106e/1c787cb2 产物，同面板同 seed 配对 bootstrap）回答"后半 epoch 是否延续内化增益"）+ `entry_round_b2_adapteval_webshop27B_8gpu_20261207_r1.sh`（STAGE 3 适配器预检升级：parent/policy/worker 三重 digest 断言，worker 用公式门本地重算）+ `submit_round_b2_adapteval_webshop27B_8gpu_20261207_r1.sh`（job 名 rsi-b2adapteval-*，desc 425 字符）。本地验证：py_compile/bash -n 全过、双 bank loader 门过、M_E cross-adopt re-gate PASS、B1 T_R 头对头产物在位。
- **发车**：配额 72/96 烟测直发 t-20261207212626-y9e1v；自动链 bi39i5c33 已挂（烟测绿 → 验 driver OK 行 → 配额门 ≤79 → formal 直发 → 盯到终态）。formal 预估 ~1.5h（T_R 两面板 ×~31min + M_E adopt 秒过）。判读分支不变：绿 → B2 剪除部署放行判定 + B2vsB1 读数；红 → first-traceback 法证。

### 迭代 41-27B（2026-12-07 深夜，四格基线面板 formal (bulru) 收官——全绿收官、cross-adopt 逐位复核、六配对读数全表）

- **终态**：t-20261207163007-bulru 22:47 succeed（单 attempt，STAGE 5 报告门 assert 通过 = report ok=true、n=96×12 全齐、infra/model failures=0）。
- **cross-adopt 逐位复核**：T_R s42/s123 = 0.6813/0.6691 与 o5e2c 验收产物逐位一致；M_E s42/s123 = 0.3678/0.4217 同样逐位一致——身份 re-gate + 字节复制的采纳纪律实战零漂移。
- **四格 × 3 seeds 全表（decision_dev 96，官方打分，配对 (task,seed)）**：

| 格 | 身份 | s42 | s123 | s2024 | mean±std |
|----|------|-----|------|-------|----------|
| M_0 | 学生训前（base+residual） | 0.3352 | 0.3134 | 0.4055 | **0.3513±0.0481** |
| E_full | 教师训前（base+合并 R+q，plan §7.0 首测） | 0.3494 | 0.3863 | 0.4359 | **0.3905±0.0434** |
| M_E | 运行时 harness q-only | 0.3678 | 0.4217 | 0.4218 | **0.4038±0.0311** |
| T_R | 学生训后（B1 剪除部署） | 0.6813 | 0.6691 | 0.6897 | **0.6800±0.0103** |

- **六配对读数（每对 n=288，bootstrap 10k seed 20261206）**：
  1. **T_R−M_0 = +32.87pp CI[+27.39,+38.23]**（152↑/24↓/112=）——训练增益决定性；
  2. **T_R−E_full = +28.95pp CI[+23.73,+34.32]**（143/28/117）——**剪除部署显著超越从未测过的完整教师 harness E=R+q**，"内化>运行时"在完整形态下复现（B1 验收口径的加强版读数）；
  3. E_full−M_0 = +3.92pp CI[−0.95,+8.76]（55/43/190）——运行时 harness 对训前学生的增益不显著（CI 跨 0）；
  4. E_full−M_E = −1.32pp CI[−4.63,+1.91]（22/25/241）——**R+q vs q-only 组成差为零**：运行时 harness 的价值全在校准 overlay q，residual 分量对训前学生无可见贡献（甚至点估计为负、不显著）；
  5. M_E−M_0 = +5.24pp CI[+0.05,+10.45]（63/49/176）——q-only 提示增益贴线显著；
  6. T_R−M_E = +27.63pp CI[+22.49,+32.81]（138/26/124）——§7 验收 delta 三 seed 重读，与 o5e2c 两 seed 判定（+28.05pp PASS）方向与量级一致。
- **判读**：①T_R 跨 seed 稳定性异常好（std 0.0103 vs 基线格 0.031-0.048）——训练把方差也收敛了；②教师信号的价值路径清晰：训前学生吃 harness 只 +3.9~5.2pp 且组成上 R 不承重，但训后学生（内化了 R）比同 harness 高 +28pp——**教师信号的主要价值经由训练内化兑现，而非运行时挂载**；③E_full 作为教师训前形态首次有数：0.3905±0.0434，供后续 B2/final 对照。

### 迭代 39-补（2026-12-07 深夜，用户追问"我要的是final test的结果啊"——final_test formal 提速：拆双车并行，ETA 砍半）

- **澄清**：迭代 41 交付的四格表是 decision_dev 96 面板（响应的是当日午间"先把教师和学生测评上"的指令）；**用户晚间问的 final_test 结果在 ruoyw 车（21:58 提交的 final_test 500 题两格 formal）上，串行 6 面板预估 16-26h——本轮拆车提速**。
- **拆车**：ruoyw（在轨，不动）跑满 6 面板（CELL_ORDER E_full 先行）；新增 M_0 分车 **t-20261207224511-u3ted**（BASELINE_SMOKE=0 + FBASE_CELLS="M_0"）只跑 M_0 ×3 seeds。两车并行后所有正式数字 ~8-13h 内齐（原串行 16-26h）；ruoyw 尾段的 M_0 面板自然成为独立复测（不同 campaign 无 adopt 交叉，纯 replication bonus）。
- **机制（复用烟测过的栈，仅新增过滤路径）**：driver 顶部读 `FBASE_CELLS` env（逗号子集过滤 CELL_ORDER，非法值/空集 assert 拒绝；默认 all=原行为）；entry/submit 按 CELLS 推导命名空间后缀（campaign/OUT_DIR/job name 加 `-m-0` 等），**拆车必须隔离 campaign**——entry 的 fresh-namespace 归档守卫会吞掉共享 campaign 里另一车的产物。本地单测：filter 四种取值 + 非法值 assert 全过；entry/submit bash -n 过。watcher 已挂（u3ted → 终态）。
- **合并读数**：两车落齐后本地合并 episode jsonl（同冻结 500 面板同 seeds，(task,seed) 配对合法）算 E_full−M_0 配对 delta，与单车跑法同一 bootstrap 乐器。
- **烟测 8 题预览（fshjf，非正式仅看接线）**：E_full 0.3125 vs M_0 0.1875（n=8，配对 +12.50pp）——final_test 上训前教师>训前学生的方向在迷你面板可见，正式数以 ruoyw/u3ted 为准。

### 迭代 42-27B（2026-12-08 凌晨，B2 §7 验收 formal r1 (y7sjv)：验收本体 PASS 但被头对头 gate 自伤 bug 拉红——修复 + r2 重提）

- **y7sjv 失败法证（03:41 failed，first-traceback = driver PROBLEMS 行）**：`PROBLEMS: ['B1 cross-read s42: re-gate reject policy mismatch 1c787cb2', s123 同]`——**根因是驱动自伤 bug**：头对头读数块复用了 `re_gate(d1,"T_R")`，而 BANKS["T_R"] 已是 B2 身份（worker d45e1e26…），拿它去 gate o5e2c 的 B1 T_R 产物（worker 1c787cb2…）必然全拒。验收本体在 PROBLEMS 之前已完整算出（report 落盘 ok=false，fail-closed 按设计红了 job）。
- **验收本体读数（r1 已含全部四个产物，n=96 无 infra/model 失败）**：T_R(B2) s42=**0.6898** / s123=**0.7141**（两新面板）；M_E s42/s123=0.3678/0.4217（cross-adopt o5e2c 逐位一致）；**T_R−M_E = +30.72pp CI[+24.61,+36.93]（100↑/14↓/78=）→ PASS_release_pruned_deploy**——B2 剪除部署显著优于运行时 harness，且绝对水平高于 B1（0.6800±0.0103 → 0.7020 两 seed 均值）。
- **修复**：头对头改专用 `re_gate_b1_tr()`（B1 身份三元组：bank eba4106e + worker 1c787cb2 + n=96 + component_errors=0），并留注释说明为何不能复用 B2 的 re_gate。本地用**真实产物**实跑修复路径：**B2 vs B1 头对头 = +2.67pp CI[−0.94,+6.44]**（37↑/27↓/128=，n=192）——后半 epoch 延续增益方向为正、CI 微跨 0（读数性结论：B2 内化水平 ≈ B1 + ~2.7pp，非决定性）。
- **r2 重提**：t-20261208034311-yvjzz（BASELINE_SMOKE=0 TAG=r2，active 41 卡时直发）。entry 的 fresh-namespace 守卫将把 y7sjv 产物归档、r2 全新重跑两 T_R 面板（~1.5-2h）——判定预期不变（同面板同 seed 确定性重放），provenance 更干净。watcher 已挂。
- **军规㊾（跨版本产物比对类）**：**复用 re-gate 函数做跨版本产物校验前，先核对函数内钉的身份常量属于哪个版本——BANKS 常量随版本改写，跨版本必须用显式独立 gate**（本轮 bug 正是版本常量被 B2 覆写后拿旧产物来 gate）。

### 迭代 42-续（2026-12-08 晨 06:08，B2 §7 验收 r2 (yvjzz) 干净收官——PASS 判定逐位复现，formal 关闭）

- **yvjzz succeed（06:08:41，runTime 2665s）**：report ok=True、problems 空。两 T_R 面板全新重跑（17 分钟/面板——无节点争抢），**s42=0.6898 / s123=0.7141 与 r1 逐位一致**（同面板同 seed 确定性重放实证）；M_E cross-adopt o5e2c ✓；修复后的头对头正式落数：**B2 vs B1 = +2.67pp CI[−0.97,+6.39]**（37↑/27↓/128=，与本地实跑一致）。
- **最终判定（B2 §7 部署验收，formal）**：**T_R(B2)−M_E = +30.72pp CI[+24.61,+36.93] → PASS_release_pruned_deploy**——B2 剪除部署放行，两 seed 均值 0.7020 高于 B1 的 0.6800，后半 epoch 小幅延续增益（+2.67pp，CI 微跨 0）。
- **小坑（无伤但记录）**：b2adapteval 的 submit 脚本漏了 `--env BASELINE_TAG` 透传 → TAG 回落 r1，yvjzz 的 OUT_DIR 覆盖了 r1 报告目录（campaign 归档重建无影响；r1 数字已存档于文档与 git）。已修复 submit 脚本。教训：**submit 脚本新增 tag 参数时必须同步加 --env 透传**（与军规㊼同族：任何"入口参数"要落到 pod 内，链上每一跳都要显式传递）。

### 迭代 43（2026-12-08 晨 07:35-08:00，final_test 补测两车被外部停止——幸存数据盘点 + M_0 脏格定性）

- **事件**：ruoyw（满 6 面板车）终态 **stopped**（07:33:34，非 succeed）、约 4 分钟后 u3ted（M_0 分车）也 **stopped**（~07:37）。两车间隔仅数分钟、同为 8 卡 formal、preemptible=false——系统性停车。describe 接口不暴露停止发起方/原因字段；**本会话未停止任何任务**。按"停车先查真伪、不得臆断"军规，此处如实记录并交用户裁决。**用户裁决（12-08 晨）**：两车均为用户手动停止，原因=需先跑业务部署拿卡；用户追问为何占"部署的4张卡"——复盘：两车各占 1 个完整 8 卡节点（GUARANTEED_PUBLIC、preemptible=false，队列 2334），合计 16 张卡被占近 10h；其中"双车并行"是迭代 39-补 的提速决定（单车 8 卡即可完成同样工作、footprint 减半）。教训：**长占卡 formal 车提交前应确认近期有无业务部署/其他线拿卡需求，拆车加倍 footprint 属于可省的激进决定**。M_0 补测挂起等用户指示。
- **幸存产物（全部逐位核验身份门）**：
  - **E_full（教师训前）×3 seeds 完整、干净（CE=0、零 task_error、零 infra/model 失败）**：s42=0.3624 / s123=0.3581 / s2024=0.3831 → **mean 0.3679 ± 0.0134**（n=500/seed，campaign `eval_round_b1_ftbase_27b_webshop_formal`）。**教师训前 final_test 基线已齐**。
  - **M_0 s42 已落盘但为脏格**：0.3333 n=500，**component_errors=2**——task `webshop:g00008`、`webshop:g00376` 双双 `task_error`@0 决策（任务起跑即死，非策略侧）。**定性为格侧环境抖动而非面板固有**：同面板同两任务 E_full 三 seed 全部跑通。按预登记零容差门（component_errors=0）此格不过 formal 门；driver 的 adopt/re-gate 路径会在任何重提时自动归档该脏产物（re_gate 对 component_errors 非零直接 REJECT→archive→重跑）。
  - **M_0 s123 / s2024 从未起跑**（u3ted 05:07 进入 s123 面板后被停，无产物）。u3ted 自报告也未生成（被停在面板中途）。
- **当前缺口**：M_0（学生训前）final_test 干净 ×3 seeds。补齐方式已就绪：单 8 卡车重提 M_0 分车（BASELINE_SMOKE=0 + FBASE_CELLS="M_0"），3 面板串行约 7h（无争抢 ~2h/面板 + 启动段）；entry 的 fresh-namespace 守卫把现 m-0 campaign 归档（脏 s42 随档保留，provenance 不丢）。
- **过程教训**：①final_test 500 题面板存在低频 task_error@0（本例 2/500，E_full 三 seed 零发生）——大规模面板的 formal 门零容差下，重提即自动清洗，无需手工修补；②外部停车（非 failed）不触发 retry_config（policySets=JobFailed），幸存产物依赖"逐面板落盘"设计才得以保留——per-artifact 落盘再次证明是正确架构。

### 迭代 44（2026-12-08 上午，用户指令"3seed并行发起三个八卡实验并充分利用各自的八卡"——M_0 final_test seed 拆分三车并行重提）

- **栈改动（proven 栈 + 与 FBASE_CELLS 同型的 seed 过滤，全部离线验证）**：
  - driver：模块级 `FBASE_SEEDS` 过滤（逗号子集 of 42/123/2024，非法值 assert 拒绝，空/未设=全部；`main()` 用 `list(SEEDS)`，smoke 模式仍强制 [42]）；功能测试 5 用例+拒绝路径全过（42/123/2024 精确过滤、999 拒绝、默认不受扰、多 seed 合法）。
  - entry：`FBASE_SEEDS` → campaign/OUT_DIR 追加 `s<seeds>` 后缀（与 cell 后缀叠加）——**拆 seed 必须隔离 campaign**（fresh-namespace 守卫 + per-campaign adopt，与军规 39-补 同理）。
  - submit：job 名带 `-s<seed>`、日期改 20261208、`-r1${TAG}` 改 `${RUN_TAG}`（消除 "-r1r2" 丑名）；`--env FBASE_SEEDS` 透传（军规㊼族：每跳显式传参）；desc 更新为 seed 拆分语境（468≤500）。
- **三车落地（09:54:35-37，全 running）**：s42=t-…5435-5sgom / s123=t-…5436-m5auk / s2024=t-…5437-8ov5f；campaign 各自隔离（eval_round_b1_ftbase_27b_webshop_formal_m-0_s42/-s123/-s2024）；旧脏 s42 格在新 campaign 全 fresh 不 adopt（脏产物留在 u3ted 旧 campaign 归档位，provenance 不丢）。每车 RSI_PANEL_WORKERS=8 单 500 题面板满 8 卡，三车 24 卡合计；联合监视器已挂（终态白名单法）。
- **重犯事故与处置（诚实记录）**：首轮循环提交后我用窄 grep（jobId|jobName|error|FATAL）看回显——**cml submit 成功句是英文 "The CustomTrainJob [<id>](<name>) was created successfully"，一个模式都不匹配** → 误判"未提交" → 补发 s42(vfyso)/s123(p6ko1) 成 DUP、s2024 补发撞个人配额上限 96 卡被平台拒 → list 复查发现原三车早已 running。**DUP 与原车同 campaign 同 OUT_DIR（日志/报告互踩），立即 kill 两辆 DUP（09:57 stopped），保留先发原车**。配额拒单反而是拦截 DUP 恶化的哨兵。
- **军规㊿（重犯加严）**：**cml submit 成功判据=以 list 按 jobid 正查为准，submit 回显的 grep 模式一律不许作判据**——"回显无匹配"必须先 list 复核再决定是否补发；同名 DUP 车同 campaign 会互踩产物，补发前必须先证伪在轨。
- **队列背景**：另一会话的 finaltest-align 三车 09:38-09:42 快速停发循环（非本线）；配额上限 96 卡是三车并行 + 其他线共存时的硬约束，本轮 40→56 卡峰值在门内。

### 迭代 44-补（12-08 午后，三车运行期核查：TAG 回落修正 + attempt-1 死因闭环 + 实际落盘路径勘误）

- **实际落盘路径勘误（迭代 44 正文写错）**：三车 OUT_DIR 是 **runs/round_b1_baselines_finaltest_webshop27b_formal_r1_m-0_s{seed}/**（TAG 回落 r1），非正文所写 r2——finaltest submit 脚本从未加过 `--env BASELINE_TAG`（昨日只给 b2adapteval 加了），job 名取自提交侧 env（r2）而 pod 内回落 r1。**campaign 名不受影响**（来自 FBASE_CELLS/FBASE_SEEDS，透传正确：driver 端 banner `seeds=[42]` 实证过滤生效）。在轨车不为此重启（目录名 cosmetic、campaign 隔离完好）；submit 脚本已补 `--env BASELINE_TAG` 修复。**军规㊼同族三犯——submit --env 块每次改动后逐行核对，新 tag 参数必须同步加透传**。
- **attempt-1 死因闭环（5sgom 等 pod -1 于 10:32 ExitedWithCode 1）**：dep 链大依赖批 pip install 触发 900s TimeoutExpired（镜像慢，瞬时性）→ 平台自动重试（policySets JobFailed）→ attempt-2 完整重跑 dep 链成功（11:00 BASELINE27B_DEPS_OK）。**非代码问题，重试机制按设计工作**；与"失败多次=深层代码问题"军规不冲突（仅一次重试且死因明确）。
- **13:37 进度实测**：三车 driver console 持续写入（s42 136KB），panel_worker gpu=0..7 全 8 卡在跑，每 shard ~40/62 任务（≈70%），面板 ETA ~14:30-15:00。早前"OUT_DIR 未建"警报=我方检查 glob/路径错误（查了不存在的 r2 路径），非车异常——**监控查询先 ls 实际落盘名再下结论**。

### 迭代 45（2026-12-08 下午，用户指令"student after training在final test上的3seed测评也分别发起三个任务并行"——T_R final_test 三车开跑）

- **格身份（全部离线逐位验证后才发车）**：T_R = **B2 export d257b2fd384db80e（adapter content b430acb7…，父 944c658d）+ residual bank eba4106e = 训后剪除部署**；eval-worker digest = sha256(base|adapter_content) = **d45e1e26ac52faf6…**——从盘上真 policy_artifact.json 复算逐位吻合（公式此前已在 B1/B2 双验证），与 yvjzz 验收同身份。产物名 eval_final_test_bank_eba4106e_{seed}_d45e1e26ac52faf6.json。
- **栈改动（proven 栈 + 第三格，全部离线验证）**：driver BANKS 加 T_R 格（adapter 路径 + worker pin；CELL_ORDER 尾接 T_R；PAIRS 加 T_R−M_0 供未来全格跑），FBASE_CELLS=T_R 过滤功能测试 3 车+默认+BOGUS 拒绝全过；entry STAGE 0 加 T_R 条件预检（adapter.pt 存在 + policy_artifact 三钉 + worker sha256 重算，dry-run 真产物过）；desc 改格通用（486≤500）。submit 无需改（FBASE_CELLS 透传既有，BASELINE_TAG 已修）。
- **三车落地（14:31:53-55，list 正查核实）**：s42=t-…143153-y8ws2 / s123=t-…143154-z6w6q / s2024=t-…143155-lskbz；campaign 各自隔离 eval_round_b1_ftbase_27b_webshop_formal_t-r-s{seed}；OUT_DIR …_formal_r1_t-r-s{seed}（TAG=r1 经修复的透传到达 pod）。每车 8 卡单面板，配额峰值 48/96。监视器已挂（终态白名单法）。
- **用途**：这是 pre-registered 训后 final gate 的 T_R 侧（plan v2：post-B2 final gate）。落齐后与训前格合并成 final_test 完整对照：M_0（训前，在跑）→ T_R（训后剪除部署）配对增益，及与 E_full（教师训前 0.3679±0.0134）的水平对照；部署决策依据补全。
- **并行态**：M_0 三车 s123 已 succeed（0.3372 CE=0）、s42/s2024 尾段（~93%）；两套三车错峰，队列无冲突。

- **监视器缺陷修正（同日 14:50）**：list 型监视器踩新坑——**cml list 只回最近 ~10 条**，T_R 三车 14:31 落地后把 M_0 老车（09:54）挤出分页 → s42=NOTFOUND；终态白名单法保证不误判（NOTFOUND 非终态继续等），但永远等不到=挂死。**修复=改产物文件型监视器**（6 个 eval 产物存在即真值，与 API 分页/状态解耦；产物含 score/n/CE 即时读出），两个 list 监视器停用。军规㊷补条：**终态白名单 + 分页逃逸双双要求时，改盯产物/落盘文件，不要盯 list**。

### 迭代 46（2026-12-08 下午 15:30，M_0 final_test 三车全落 → 训前 final_test 基线正式收口）

- **三车终态**：s123 succeed（14:37 落盘）、s2024（14:47）、s42（15:17，"ftbaselines OK" 14:44/15:15）——**六产物全过身份门（n=500、CE=0、零 infra/model 失败）**。
- **final_test 训前两格表（用户 12-07 两连问的最终交付）**：
  - **M_0（学生训前）**：s42=0.3353 / s123=0.3372 / s2024=0.3492 → **0.3406±0.0075**
  - **E_full（教师训前，完整运行时 harness E=R+q）**：0.3624 / 0.3581 / 0.3831 → **0.3679±0.0133**
  - **配对 E_full−M_0 = +2.73pp CI95[+0.52,+4.96]**（n=1500 合并 3 seed×500，bootstrap 10k seed 20261206；319↑/258↓/923=）；per-seed +2.71/+2.09/+3.39 三 seed 全正。
- **判读**：①final_test 上运行时 harness 对训前学生增益**小但显著**（CI 下界>0）——与 decision_dev 同对读数（+3.92pp CI 跨 0）方向一致、显著性更实（500 题×3 的功效）；②脏 s42 格（u3ted，2 task_error）0.3333 vs 干净重测 0.3353——格侧环境抖动影响 ~0.2pp 量级，结论不受影响；③教师训前在 final_test 上仍高于学生训前（与 decision_dev 同向），但训后学生（decision_dev 0.6800-0.7020）远超教师训前——"内化>运行时"图景的 final_test 版待 T_R 三格落盘后闭环（在轨）。
- **监视器换装生效**：产物型监视器全程零误报，M_0 三格落盘即时报分数（14:37/14:47/15:17）。
- **同型路径错第三次（16:35）**：T_R 落盘目录实为 `..._r1_t-r_s{seed}`（NS_TAG 与 S_TAG 之间是 `_`），我手敲成 `-` → 监视器路径全错。**军规㊷补条2：拼接名路径禁止手敲分隔符，必须机械复演 entry 的 tr 推导链**（今日三犯：r2/r1 查错、t-r-s/t-r_s）。监视器已修正重启（bf8qdygzy）。

### 迭代 47（2026-12-08 傍晚 17:30-17:45，T_R final_test 三格首落：s2024 干净 + 两格脏 → driver 门缺口修复 + 两修复车在轨）

- **首落读数（17:31/17:36）**：T_R s2024=**0.6682**（CE=0 干净）；s42=0.6519（**CE=2**）、s123=0.6521（**CE=3**）。脏任务=task_error@0 起跑即死（s42: g00066/g00480；s123: g00058/g00300/g00486——每次不同 id，与 M_0 s42 那次也不同）=**环境侧瞬态抖动同类**（频率 ~2-3/500）。
- **门缺口（driver bug，本轮暴露）**：三车均 succeed——finaltest driver 的**新跑 sanity 块漏查 per-task component_errors**（CE=0 门只存在于 adopt 路径 re_gate），脏产物溜过整链到 succeed。已修：sanity 块加 CE 检查（problems → rc=1 → job failed）。**回溯审计**：本 driver 跑过的全部正式产物（E_full ×3、M_0 ×3、T_R s2024）已逐一人工核验 CE=0——无脏数进入任何已交付汇总；缺口只影响"车终态"真伪，不影响已交付数字。
- **修复车**：s42=t-…173814-2vqc0 / s123=t-…173815-8j3vz（r2，修复后 driver，脏则 fail-loud）；fresh-namespace 守卫将归档 r1 脏 campaign（provenance 保留）重跑；s2024 干净格保留不重跑。监视器盯两格产物重现（落盘报 score/CE）。
- **过程教训（军规㊷补条3）**：**新跑 sanity 门与 adopt re-gate 必须同一判据集**——"只读路径有门、写入路径没门"是结构性漏洞；本次靠手工读产物兜住（CE 逐格核验的习惯），但链路自洽必须靠 driver 自身。
