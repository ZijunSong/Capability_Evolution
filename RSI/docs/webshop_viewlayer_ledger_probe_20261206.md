# WebShop 9B 视图层账本探针(round_b0_ledger)实验记录

**开线日期:2026-12-06。依据:《HarnessOPD_RSI_Code_and_Experiment_Plan_v2.md》§1 第三类证据(同 checkpoint 开关组件定部署去留)、§"B1 已接受能力之后的能力预算"(选 1 项可投影职责、完整回合量收益);用户指令"继续测试 harness 其他层"。前置:B0 三臂探针判死提示通道(迭代 29)、W1 部署留置配对 GREEN(迭代 31)。**

**线终态(迭代 7):视图层三形态(加法注入/减法剪枝/预算加倍)全部测毕,加法 RED −7.29pp、减法设计否决、预算 RED −8.85pp——统一结论:信息丢失不是改进杠杆,8000 字符 newest-first 窗口是承重的聚焦机制,视图层改造在 WebShop 9B 上整体关闭;champion 部署不得提窗口、不得注入持续文本。**

---

## 一、这条线测什么、为什么

### 1.1 层清点(全部核实过源码)

Harness 组件协议有四个钩子(`src/rsi/harness/component.py`),到今天为止的占用情况:

| 钩子 | 通道 | 在 WebShop 9B 上的测量状态 |
|---|---|---|
| `before_finish` → FinishEffect.block | W1 拦截 | 部署 +17.71pp GREEN;内化 RED(v3) |
| `before_model` → ViewPatch.append_instructions | W2 提示 | 三条探针全 RED(净负/净零) |
| `before_model` → ViewPatch.history_filter / 计算型上下文 | **视图重构层** | 加法注入(账本)RED −7.29pp(迭代 3);减法剪枝设计阶段否决(迭代 4);**视图预算加倍(16000)RED −8.85pp(迭代 7)——三形态全闭合,8000 窗口=承重聚焦机制,视图层改造整体关闭** |
| `after_proposal` → ProposalEffect.action/veto | **提案改写层** | **从未测过**(现有 5 组件恒 no-op) |

### 1.2 离线诊断(先于设计,产物 runs/webshop_b0_round_probe_20261205/b0/view_budget_diag.json,脚本 scripts/analysis/webshop_view_budget_diag_20261206.py)

用 B0 formal R 臂的 24 局完整事件流(431 决策)量化了两件事:

**视野丢失是结构性的**(渲染器 8000 字符预算、旧历史先丢、`runtime/context.py:render_view`):

- 每回合观测总量均值 ~22,600 字符(R 臂),渲染预算 8,000——**平均约七成看过的信息在回合后半段掉出模型视野**;
- 431 个决策里 352 个(82%)存在丢历史,**20 局里 19 局从第 2-5 个决策就开始丢**;
- 视野可见比例(历史≥5 事件时)仅 **31%**,平均只剩 **3.57 个事件**(约 3-4 步记忆);
- header(任务+工具表+协议+bank 提示)固定占 **3,082 字符 = 38.5% 预算**。

**信息丢失有直接行为签名**:

- 51 次搜索中 11 次(22%)是同一查询的**重复搜索,其中 8 次发生在首次结果已掉出视野时**——模型在重新搜它看不见的东西;
- 24 个商品被重复点击;79 例相邻重复动作但仅 1 例发生在失败观测后(多为翻页等正常操作)。

**计划文书点名的"紧邻重复失败命令"候选(§能力预算)在 9B 上几乎没有靶子**:431 决策仅 1 例 → **提案改写层(retry-guard)不在 WebShop 9B 建臂**,如实记录。

### 1.3 设计:视图层"候选账本"组件(round_b0_ledger,单变量 off R)

`CandidateLedger`(`banks/webshop_round_20261203/round_b0_ledger/components/candidate_ledger.py`):

- **吸收**(`after_observation`):解析模型自己看过的页面——搜索页(query + Total results)、商品页(ASIN + 标题 + 价格 + 评分)、非 ASIN 点击序列(选项/翻页/购买按钮);
- **注入**(`before_model` → append_instructions):紧凑的**纯事实账本**,≤900 字符封顶,无任何祈使句/建议句(W2 的教训:害处在建议文本里)——"searched: q (50 results)"、"item viewed: B09… "标题" Price: $… Rating: …"、"clicks: x-large, Buy Now";
- **零额外调用**:纯解析,无 LLM/工具调用,确定性;
- **不碰 W1 范围**:before_finish/after_proposal 恒中立;
- **bank 构造**:round_b0_ledger = round_b0_w1_only(5 组件逐字节不动)+ candidate_ledger,单变量审计入 build 脚本,digest **7e6d4c384971d166**。

**机制假设**:账本把掉出视野的候选信息放回视野 → 减少重复搜索/重复点击、购买决策有据 → 回合成功率上升、磨预算下降。**这一层和三条判死的提示通道的本质区别:注入的是模型自己看过但掉出去的动态事实,不是任何静态建议。**

## 二、固定身份

- 模型/面板/种子/评分:与 B0 完全一致(Qwen3.5-9B、decision_dev 96 题 × seeds 42/123、官方 harsh_success)。
- **R 臂直接复用 B0 formal 冻结产物**(runs/webshop_b0_round_probe_20261205/eval,bank 23e1b316)——复用合法性核过:评测链路模块自 14dc1ee 零字节 diff;配对工具断言 policy digest 全臂一致。
- **R_ledger 臂新跑**:banks/webshop_round_20261203/round_b0_ledger(7e6d4c384971d166)× 2 seeds。
- 本地回归(先于发车):组件单测 15/15 绿;431 条真实决策事件流全量重放——0 异常、93.7% 决策账本非空、账本均长 539 字符(≈11% 历史预算)、封顶触发 16%。

## 三、判定规则(预登记,先于任何运行)

- **主判定**:`R_ledger − R` 任务级配对 10k bootstrap 点估计 **≥ +2.0pp 且双 seed 正向** → GREEN:账本作为**运行时部署候选**留置(接 W1 留置结论),并按计划 §"选中提示可以公开投影"启动内化调查(账本文本可从公开视图计算,投影通道天然可验证)。
- 不达标 → RED,按军规⑲写形态刻画(净负/净零/欠裕度),账本处置:部署不留(成本轴只作参考)。
- **机制读数(无论 GREEN/RED 都报)**:决策数、购买率、每任务 actor 输出 token/墙钟(eval 产物可算的轴;eval 产物步记录无动作文本,重复搜索普查改为 **GREEN 后置**——对 R_ledger 臂跑 12 题收集器小样,与诊断基线 11/51 对照)。
- **成本上限**:账本注入导致 prompt 变长是预期内成本,无成本帽门(与提示臂不同:账本的 token 开销小且有界,先测效应)。
- 面板 96 题 × 2 seeds 是初值,烟测先验栈;失败产物先归档再重跑(assert_fresh_eval_dir 教训)。

## 四、实现落点

| 文件 | 作用 |
|---|---|
| `banks/webshop_round_20261203/round_b0_ledger/components/candidate_ledger.py` | 账本组件(源真值) |
| `scripts/build_webshop_ledger_bank.py` | bank 构造 + 单变量字节审计 + 新进程 digest 校验 |
| `tests/unit/test_webshop_b0_ledger.py` | 组件单测 15 条(解析器/去重/封顶/确定性/纯事实断言/bank 加载) |
| `scripts/webshop_ledger_pair.py` | 两臂配对报告(复用冻结 P2 机器,R_ledger − R,机制读数含重复搜索率) |
| `scripts/entry_webshop_ledger_probe_9B_8gpu_20261206_r1.sh` | 8 卡入口(LEDGER_MODE=smoke/formal,单臂评测 + ref 门 + 报告) |
| `scripts/submit_webshop_ledger_probe_8gpu_20261206_r1.sh` | 提交包装 |
| `scripts/analysis/webshop_view_budget_diag_20261206.py` | 离线诊断(视野丢失 + 重复命令普查) |
| `scripts/analysis/webshop_hfilter_diag_20261206.py` | 减法过滤器离线诊断(否决证据) |
| `scripts/analysis/webshop_budget_headroom_20261206.py` | 预算杠杆离线余量检查(16000 余量证据) |
| `scripts/webshop_budget_pair.py` | 预算探针两臂配对报告(digest 关系断言=different) |
| `scripts/entry_webshop_budget_probe_9B_8gpu_20261206_r1.sh` | 8 卡入口(BUDGET_MODE=smoke/formal,单臂 max_chars=16000 + 冻结 R) |
| `scripts/submit_webshop_budget_probe_8gpu_20261206_r1.sh` | 提交包装 |

## 五、迭代记录(时间线)

### 迭代 1(2026-12-06,诊断 + 设计 + 实现 + 本地验证全绿,发烟测前)

- 层清点(§1.1)、离线诊断(§1.2)、设计定稿(§1.3)、bank 构造与审计、单测 15 绿、真实记录回归绿(§二)。
- 判定规则预登记(§三),先于任何运行。
- 配对工具本地替身验证:两臂同指冻结 R 产物 → 精确 0.00(CI [0,0],384 局,0 恢复/0 退化);fail-closed 验证:错误 bank digest 正确拒绝。

### 迭代 2(2026-12-06,烟测 t-20261206161003-bpqwg succeed,机制验证全过)

- 烟测 12 题 × 2 seed 全链跑通:账本 bank(7e6d4c38)评测产物 2/2 ok、ref 门/policy 身份锁/配对报告全过,report problems=[]。
- **机制验证(component_triggers/effects)**:candidate_ledger 每题触发 16-91 次,`changed_view` 4-29 次(注入真实生效),`errored: 0`;`changed_action: 0`(改写层中立正确);W1 veto 由继承组件照常工作(g01065 changed_action=4)。注:产物不序列化渲染视图,机制验证走 component_effects 计数字段。
- 成本读数:每任务输出 token 1159.6 vs R 臂 841.2(+38%,账本注入+决策数 22.2 vs 19.2);墙钟基本持平(115s vs 118s/任务)。
- 烟测面板效应读数 −12.5pp(24 局,R_ledger 1/24 vs R 4/24)——**面板太小不作判读**,判定门在 96 题正式面板。
- formal t-20261206163619-wiiv2 随即发车(96 题 × 2 seed,预计 ~1h)。

### 迭代 3(2026-12-06,formal t-20261206163619-wiiv2 succeed → **终判 RED:净负**)

- **判定(预登记门)**:R_ledger − R = **−7.29pp,CI [−13.02, −1.56] 全在零下**,双 seed 一致负(−8.33pp / −6.25pp),8 恢复 vs 22 退化 → **RED(净负型,非欠裕度)**。成功率 21.35% vs R 28.65%;购买率 67.19% vs 72.92%。
- **形态刻画(军规⑲)**:不是"没触发"——烟测已证 changed_view 4-29/题、errored 0、覆盖满、身份锁全过;是注入真实生效后**仍净负**。决策数持平(17.66 vs 17.74),输出 token +9.9%(897.5 vs 816.6),墙钟 +5.4%。
- **机制(代码级坐实)**:`render_view`(runtime/context.py:133-140)把 `appended_instructions` 渲进 header("Additional guidance:" 块),而 `budget = max_chars − len(header) − 64`——**追加注入的每个字符都从同一 8000 字符预算里扣掉等量历史**。均值 ~539 字符的账本使每步历史预算缩 ~11%,把本就只剩 3.57 个事件的可见视野进一步收窄:组件挤占了它要保护的对象。
- **层结论(§1.1 表更新)**:视图重构层的**加法注入形态 = RED**。教训从 W2 的"建议文本有害"推广为:**在固定预算 newest-first 视图里,任何持续性追加文本(哪怕纯事实、零调用)都必然以牺牲历史窗口为代价,且在本环境代价大于信息恢复收益**。
- **遗留的未测面**:视图层的**减法形态**(history_filter 压缩旧事件腾预算)从未测过,与加法机械相反;提案改写层(after_proposal)在 9B 无靶(431 决策仅 1 例紧邻重复失败)。
- 处置:ledger 组件**不部署留置**(bank round_b0_ledger 归档保留,digest 7e6d4c38 复用需显式声明);R 臂 champion 不变(round_b0_w1_only + W1 留置)。

### 迭代 4(2026-12-06,减法形态设计阶段否决[零队列成本] + 视图预算探针预登记)

**减法形态(history_filter)离线诊断**(scripts/analysis/webshop_hfilter_diag_20261206.py,同一冻结 24 局 431 决策):

- 模拟设计(先冻结再模拟):剪掉"最新搜索页之前的更旧搜索结果页",newest-4 安全保留,零文本新增。
- **结果:否决**。可见事件均值仅 3.67→4.05(+0.38);431 决策只有 2 个新见到商品页;新进视野以垃圾事件为主(96 error/34 boundary/29 Back to Search);**10 次重复搜索与 6 次商品重击中 0 个会因过滤把相关页面收回视野**(剪的全是本就掉出窗口的旧事件,释放预算只够放 1-2 个紧邻小事件)。
- 结构结论:header 占 38.5% + 页面事件大 ⇒ 窗口物理上限 ~4-6 事件,**组件协议内加减法都只能重排"哪 4-6 个可见",改变不了"能看几个"**。
- 问题史补充:Q3 普查初版复踩了诊断 #1 修过的"按累积前缀全扫"膨胀 bug(679 vs 真值 10)——修为按 episode 合并去重流 + own_event 定位决策记录。

**视图预算探针(runtime.max_chars 8000→16000,预登记)**:

- 动机:加减法都碰不到天花板,唯一真杠杆是预算本身。离线余量(scripts/analysis/webshop_budget_headroom_20261206.py):16000 下平均可见事件 3.58→**7.67**、全历史在视野的决策 18.4%→**45.7%**、重复搜索回收 5/10、重击回收 4/6——操纵真实改变模型所见。
- **臂**:R_big = 全新评测(其余一切与 R 臂逐字段相同,**唯一 diff = runtime.max_chars 16000**;bank 恒为 round_b0_w1_only 23e1b316)vs R = 冻结 B0 formal 产物(8000)。无新组件、无新 bank。
- **身份语义变更(重要)**:max_chars 是协议身份哈希的组成部分(context.py policy_identity_digest,"changing the window changes the hash")⇒ **两臂 policy_digest 必然不同=操纵发生的标记**;配对工具断言改为:bank digest 两臂相等 + 每臂内部 digest 一致 + 两臂 digest 不同 + 模型/面板/种子相同。
- **判定规则(预登记)**:R_big − R ≥ +2.0pp 且双 seed 正向 → GREEN:**部署配置变更候选**(champion 部署提额,2× 单步;若 GREEN 可做剂量随访 24000)。不达标 → RED 带形态;**特殊形态"全轴恒等"**(R_big 与 R 决策数/veto/成功率全同) = "信息丢失非因果"的判词——同样有价值,闭合整条视图层线。
- 成本轴:prompt 随预算变长(≈+8k 字符/决策),输入 token 产物未追踪,墙钟如实报;无成本帽(先测效应,与账本探针同理)。
- 机制读数:决策数、veto 步、购买率、墙钟;eval 产物仍无重复搜索普查通道(同迭代 3 结论)。

### 迭代 5(2026-12-06,烟测 pksxj failed = 身份断言建错,修复后重发)

- 烟测 t-20261206174005-pksxj 在配对报告步 fail-closed 退出:**R_big 产物 policy_digest 与冻结 R 完全相同**(63eea503…)→ 我的门判"操纵未发生"。
- **根因(重要语义澄清)**:产物/trace 的 `policy_digest` = **模型身份**(`policy.policy_artifact.policy_id` = base_model_id,runtime/loop.py:473;providers/factory.py:108 `policy_identity_digest` 同源)——**它根本不含 max_chars**。含窗口的是 `rsi.runtime.context.policy_identity_digest`(RENDERER|ACTION|CONTEXT_POLICY_ID|**max_chars**|profile),这个哈希**不落产物**。两个同名 digest 不同物,我把它们混了。烟测门挡下的是我的错误断言,而非真回归。
- 窗口操纵的真实验证(代码链逐环核实):入口写 cfg(print 16000)→ worker `load_config(payload["config_path"])` → `build_runtime_parts(cfg.section("runtime"))`(factory.py:61 读 runtime.max_chars)→ MinimalLoop(context_policy)→ loop.py:532 `context_policy.render(view)` → `render_view(max_chars=self.max_chars)`。链路封闭,但产物侧无任何窗口字段可证。
- **修复**:①配对工具语义翻转——policy_digest(模型身份)两臂**必须相等**(这才是单变量检查);②入口新增**在舱管道断言**:用与 worker 完全相同的代码路径(load_config→build_runtime_parts)构造 ContextPolicy,断言 max_chars==16000——这是窗口操纵唯一可用的直接验证;③替身自测复验 0.00。
- 失败产物按军规⑥归档后重发烟测。

### 迭代 6(2026-12-06,烟测 r2 t-20261206181108-rjbym succeed,机制/管道全绿 → formal 发车)

- **管道门 PASS**:在舱用 worker 同路径构造 ContextPolicy,`max_chars=16000` 断言过——窗口操纵在舱坐实(此验证不依赖产物)。
- 评测 2/2 产物满覆盖;身份正确(banks 相等 23e1b316、模型 digest 相等 63eea503——修正后语义)。
- 配对报告成型;烟测面板 −4.17pp 为 24 局噪音不作判读。
- 行为佐证(仅记录):16000 窗口下决策 21.4 vs 19.2、veto 89 vs 46、tok/task 924.9 vs 841.2——窗口变大模型探索更多;墙钟持平(并行 worker 吸收)。
- formal t-20261206183635-6etea 发车(96 题 × 2 seed,预算臂 prompt ≈2×,预计 ~1.5h)。

### 迭代 7(2026-12-06,formal t-20261206183635-6etea succeed → **终判 RED 净负;视图层三形态全部闭合**)

- **判定(预登记门)**:R_big − R = **−8.85pp,CI [−14.58, −3.65] 全在零下**,双 seed 负(−7.29/−10.42pp),7 恢复 vs 24 退化 → **RED(净负型)**。未触发"全轴恒等"分支——窗口加倍剧变行为但方向为负。
- **形态刻画(军规⑲)**:决策 +14.8%(20.36 vs 17.74)、**veto +61.5%(735 vs 455)、购买率崩塌 −20.3pp(52.60% vs 72.92%)**、墙钟 +14%、token +8.3%。解读:可见历史翻倍后模型**磨得更多、成交更少**——烟测行为预览(决策 21.4/19.2、veto 89/46)与 formal 同向放大。
- **三层形态拼出的统一结论(本线最重要产出)**:
  1. 加法注入(账本,8000 窗口内塞事实):RED −7.29pp——追加文本逐字挤占历史;
  2. 减法剪枝:设计阶段否决——组件协议只能重排哪几个事件可见,窗口物理上限不变;
  3. 预算加倍(16000,纯窗口、无注入):**RED −8.85pp——给模型两倍历史主动变差**。
  **统一:迭代 1 诊断里"82% 决策丢历史、视野仅 3.57 事件"不是缺陷而是意外的聚焦机制;信息丢失不是改进杠杆,恢复/保留更多信息一致性地伤害 9B 的决策(短而聚焦的窗口 = 好的操作点)。** 这也回溯加深了账本 RED 的解释:不只是挤占,任何"看到更多旧信息"都在帮倒忙。
- **部署含义(硬约束入档)**:champion 部署的 8000 字符窗口是**承重部件**——不得提额、不得向视图注入任何持续文本。视图层组件改造线在 WebShop 9B 上整体关闭;剩余能力缺口(买错 44%、磨预算 27%)归轮次 2 训练领地(B0 已判定)。
- 处置:R champion(round_b0_w1_only + W1 留置 + 8000 窗口)不变;账本 bank(7e6d4c38)与大窗口产物归档保留;本线文档终稿。

## 六、遇到的问题与解决(随线追加)

1. **组件加载器要求四钩子齐全**(build 时 load_bank_ref 报 missing hook 'after_proposal'):组件协议是完整钩子面,中立行为也要显式实现——补 after_proposal/before_finish 中立钩子后过。
2. **提交重试环把路径 bug 当配额拒绝重试了 12 次**:后台环工作目录是仓库根而非 RSI/,相对路径 `scripts/submit_...` 不存在,循环误标"likely quota/reject"烧完全部尝试。军规:重试环必须对 "No such file or directory" 类错误立即失败退出,只对配额/限流类错误重试;提交包装一律用绝对路径。
