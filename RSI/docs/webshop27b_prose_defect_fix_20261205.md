# WebShop 27B 散文病修复线（prose defect fix line）

开线日期：2026-12-05。状态：诊断步在途（regen diagnostic 预登记后发车）。

## 一、这条线要解决什么问题（白话版）

27B 模型在 WebShop 上跑任务时，大约 **每 5 个决策就有 1 个（20.6%）输出的是"思考散文"而不是规定格式的 JSON 动作**。这些散文没有 `<think>` 标签（推理直接写成正文），一旦超过 512 token 的生成上限就会被掐断，动作解析失败，模型白白浪费一个决策回合；多个废回合累积起来还会磨光整局的动作预算。census（2181 局全量普查）证实：92.2% 的局至少有 1 个废回合，57% 的局废回合占比 ≥20%，平均每局约 4.3 个废回合。

重要背景：这个缺陷是**模型真相，不是代码栈的 bug**（模板/provider/baseline 评测全部排除过）。它是运行时可修复的候选缺陷——修好它可能比继续做能力内化（B 线已判死，见 docs/webshop_roundB_probe_partial_internalization_20261203.md）对 27B 轮次 2 的价值更大。

## 二、实现方案与预登记

### 迭代 1（2026-12-05）：census 产物离线诊断——先确定病根，再选修法

**做法**（不花 GPU）：把 census 派生的探针池（43,634 个决策，sha 15bcf2b2 钉死）全部流式解码，用与探针完全相同的严格解析器分类，并统计废决策的"生成长度"分布。

**结果**（scripts/analysis/webshop27b_prose_census_diag_20261205.py，产物 runs/round_20261203_webshop27b/prose_census_diag_20261205/，分类=diagnostic）：

- 可解析 34,223（tool_call 33,842 + finish 381）；**废决策 9,411（21.6%）**
- 废决策里 **7,885（83.8%）恰好打满 512 上限 = 截断**；1,526（16.2%）在上限前就停笔（早停，没写出 JSON）
- 截断行里 **92.8% 是纯散文（连 `{` 都没写出来）**；556 行起了 `{`、483 行写到了 `"type"` 键
- 长度直方图尾部：7,900 行停在 512（=上限），512 以下急剧衰减——截断特征干净

**结论**：病根主体是**截断**（不是模型不打算输出 JSON 的早停）。所以修法的第一个候选非常直接：**提高运行时 max_new_tokens 上限**（改一个配置键，不动模型权重、不动模板）。但"提高上限后 JSON 到底会不会来、要多少预算才来"必须实测——纯散文行连 JSON 都没开始写，多给预算后是否补得出 JSON 是经验问题。

### 迭代 2（2026-12-05）：再生诊断（regen diagnostic）预登记 + 发车

**问题**：对打满 512 上限的状态，把上限提到 768 / 1024 后，可解析动作的恢复率是多少？JSON 大约在第几个 token 才出现？

**设计**（预登记于本节，发车后不改；脚本 scripts/webshop27b_prose_regen_diag_20261205.py，入口/submit entry_round_regen_webshop27B_8gpu_20261205_r1.sh / submit_round_regen_webshop27B_8gpu_20261205_r1.sh）：

- **选样**（CPU，确定性 seed 42，池 sha 钉死断言）：从 9,410 个废决策分层抽样——纯散文 250 / 起括号 50 / **早停负对照 50**。早停层是负对照：上限提高对"上限前就停笔"的回合原理上无效，它的恢复率就是种子噪声地板，用来验证仪器本身。
- **再生**（8 卡并行，一卡一进程）：每个选中状态直接用**记录的 student prompt token ids**（运行时真值，零重建）在 caps {512, 768, 1024}（烟测 {512, 768}）各再生一次；采样身份除上限外与运行时逐字一致（温度/top_p/stop 来自配置；派生种子 sha256(task|idx|capN)，与探针种子空间不相交）。
- **判据**：rsi parse_action（与全部轮次仪器同一严格解析器）。逐行记录：解析结果、动作类型、输出 token 数、首个 `{` 位置、文本头尾。
- **判读规则（预登记）**：上限修复值得推进 ⇔ 截断两层合并的 P(parse|768) 比 P(parse|512 重绘) 高 **≥ +10 个百分点**（1024 同理单独看），且早停负对照层明显低于该差值（否则仪器可疑）。512 重绘臂同时给出"仅换种子能恢复多少"的基线——差异才是上限的真实效应。
- **结果分类**：diagnostic。通过后下一步才是预登记配对整局评测（512 真值 vs 新上限部署，decision_dev 面板 ×2 种子，官方指标）——那才是决定换不换运行时身份的正式仪器，不在本迭代范围。

**8 卡利用率**：每卡载一份 27B（bf16 ~55GB）独立进程生成，8 卡满载，符合训练队列 GPU 利用率规范。

- **烟测（t-20261205134305-iquio）succeed（13:43→14:0x）栈全绿，formal 发车**：8 分片产物齐（12 态 × 2 caps = 24 生成）、聚合落盘、判据链全通。烟测数字仅验栈（n 太小不作判读），两点观察先记档：①512 重绘臂在 12 态小样本上恢复率偏高（截断层 7/10，早停层 2/2）——正式 350 态才能给真实速率，512 臂作基线的意义正在于此；②恢复成功的生成 JSON 来得很早（纯散文层均值 ~174 token）——失败/成功可能双峰（散文马拉松 vs 短 JSON），上限的真实增益取决于 550-750 token 中间带占比，formal 数据见分晓。**formal（t-20261205141614-dlz7d）14:16 发车（350 态 × 3 caps，8 卡）**，判读规则不变（截断层 768 对 512 重绘 ≥+10pp 且早停层远低 → 推进配对整局评测预登记）。

### 迭代 3（2026-12-05 晚，formal dlz7d 判读：预登记规则达成——推进配对整局评测预登记）

- **formal（t-20261205141614-dlz7d）succeed（350 态 × 3 caps = 1050 生成，8 分片齐）判读输入**：
  - 截断层（纯散文 250 + 起括号 50 = 300 态）：512 重绘 **53.7%** → 768 **67.3%**（**+13.7pp ≥ +10pp 规则达成**）→ 1024 **74.7%**（+21.0pp）。
  - 早停负对照层（50 态）：512 重绘 82% → 768 88% → 1024 92%。
  - 成功生成的 JSON 位置：512 臂恢复成功行均值 119.6 token、768 臂 254.6、1024 臂 309.9——恢复成功所需预算随上限抬升（更多预算确实被用上）。
- **判读（诚实分解，含预登记外的两个发现）**：
  1. **预登记规则达成 → 按分支推进配对整局评测预登记**。
  2. **（预登记外发现一）散文病的大头是种子方差，不是预算不足**：54% 的截断态在**同上限（512）换种子**重绘下就恢复——生成风格双峰（短 JSON ~100-150 token vs 散文马拉松打满上限）。人口级投影：废回合率 21.6% → 768 下 ~10%（**减半**）→ 1024 下 ~7.5%；其中约 6pp（768）/10pp（1024）是重绘方差贡献，上限的净边际效应 ≈ +8pp / +11pp（早停层差值作噪声地板估计）。
  3. **（预登记外发现二）"早停"不是状态的硬性质**：早停层重绘恢复 82%+ 且随上限微升——记录的"上限前停笔"抽样本大部分也是方差产物。分层地板作用照常（它量化了噪声底），但"早停需格式侧修复"的推断被削弱。
- **工程含义**：上限修复的完整收益链 = 少浪费废回合（预算磨耗减半）+ 局变短；代价 = 仍失败回合的最坏 token 成本 512→768（+50%）。净效应由整局评测裁定。
- **下一步（预登记于本节）**：**配对整局评测**——512 minimal（既有真值身份）vs 768 minimal（唯一变化 = max_new_tokens 512→768，其余采样身份逐字不动），同面板同种子配对、官方指标判读。烟测先行，formal 面板与种子数在栈落地时预登记（判定规则另列：主指标=官方任务成功率配对差，副指标=废决策率/平均决策数/墙钟）。

### 迭代 4（2026-12-05 晚：配对整局评测预登记（面板/种子/判读规则定版）+ 栈落地发烟测）

**问题**：768 上限在整局尺度是否净有益——废回合减半能否转化为官方成功率提升，最坏 token 成本 +50% 是否被净收益覆盖。

**面板与种子（预登记，运行后不改）**：
- **面板 = 官方 final_test 500 目标面板**（rrijb 冻结 split manifest `eval_h0_webshop_qwen35_9b.json`，goal/asin 键控模型无关；11-27 baseline eval 同栈先例——27B minimal s17=0.3075 formal artifact 在档）。相对迭代 2 初拟的 decision_dev 96 面板升级：paired MDE ~1.1pp vs ~2.5pp，判定"是否换轮次 2 运行时身份"需要这个功率；成本 ~21h 单 job 可承受（11-27 baseline 八臂 ~37h 先例）。
- **种子 = {17, 42}**（11-27 先例种子前两个；per-task 种子 = seed+task index，同面板同 seed 下逐 task 配对）。
- **四臂 = minimal × {512, 768} × {17, 42}**；双臂配置唯一 diff = `runtime.max_new_tokens` 512→768（入口展平断言恰一键）；采样身份其余逐字同源（temperature 1.0/top_p 1.0/contract/profile 全不动）。
- **配对语义**：双臂必须同 driver 版本各自重跑（不引用 11-27 旧 artifact 配对——排除 11-27 以来 service 改动的混杂）；512 臂是"真值身份的重测锚"，不是复用。

**判读规则（预登记）**：
- 主指标 = 官方 score（suite domains[0].score，official scorer）配对差 delta(768−512)。
- **推进 768 为轮次 2 运行时身份 ⇔ 双 seed 方向一致 且 双 seed 均值 delta ≥ +2.0pp**。
- 副指标（机理确认，非门槛）：废决策率（从 eval JSON per_task.steps 离线计——ERROR 事件 obs 含 "invalid action format" 即解析失败决策，loop.py:268 路径核实，零 eval-service 改动）目标 ≥−5pp；平均决策数；terminated_reason 分布；墙钟。成本注记：768 最坏 token 成本 +50% 默认接受，由主指标净收益裁定。
- **RED → 512 保留，(c) 线以 census+regen+eval 三层真发现收口**（散文病机制链完整入档：20.6% 发生率 → 83.8% 截断 → 双峰种子方差 + 上限净边际 +13.7pp → 整局净效应）。

**栈**（scripts/entry_prose_eval_webshop27B_8gpu_20261205_r1.sh + submit 同名，克隆 11-27 baseline eval entry 全部 proven 块：dep 链/model 预拷贝/split manifest 绝对路径/OPENAI_API_KEY 导出/RSI_PANEL_WORKERS=8/per-arm resume/首臂 sanity 门）：
- 模式词 **WEBSHOP_PROSE_EVAL_MODE=smoke|formal**（军规⑧）；smoke 用 `--max-per-domain 8`（8 任务/臂 × 2 臂；r2 五连 failed 后从 4 扩到 8，见问题记录）+ campaign id 加 `_smoke` 后缀隔离。
- 双配置渲染自 `configs/rsi_webshop_react_27b_v3.yaml`（11-27 同源），campaign 目录隔离 `eval_prose_cap512/768_webshop_27b_20261205`；**展平单键 diff 断言**（唯一变化 max_new_tokens）。
- EVALF 定位 = campaign 目录 + config_digest 钉死匹配（比 11-27 mtime+digest 前缀更强的定位）。
- 尾部聚合块：四臂行 + 同 seed 配对 delta + 副指标 + 预登记 verdict 判词，落 `runs/eval_prose_cap_webshop_27b_20261205/aggregate_prose_eval.json`。

## 三、迭代问题记录

（随迭代追加）

- 迭代 1：诊断脚本首跑在 34.4 秒完成（43,634 行流式解码+解析）；无问题。
- 迭代 2：选择器本地干跑一次失败（PYTHONPATH 未带 → ModuleNotFoundError: rsi）——补 PYTHONPATH=src 后绿（12 态三层 8/2/2，分层可用计数 7,329/556/1,525 与迭代 1 直方图账目差 1 行：两脚本对"含 think 标签且无括号"行的归类键不同，不影响分层抽样与判读）。select 阶段在 pod 内必须排在依赖预装之后（军规⑭，入口已按此序排段）。
- 迭代 4：**烟测 r1（t-20261205225645-xwsi4，269s failed）**——配置渲染块 `import yaml` 排在 dep preflight（装 pyyaml）**之前**：`ModuleNotFoundError: No module named 'yaml'`，军规⑭第三次实锤（探针 r1 xpesl 的 transformers 版、regen select 的 rsi 版、本次的 pyyaml 版——同一类病：克隆入口时新增 python 段按"叙事上想早 fail"排段，不看依赖）。修复=渲染块移到 dep preflight 之后、52GB 模型预拷贝之前（保住 fail-fast 精神：坏配置仍在最贵的 stage 前死）。**r2（t-20261205230305-lbdkd）发车**。
- 迭代 4 续：**烟测 r2（lbdkd）五连 failed（每 attempt 各烧 12min panel 后死同一断言）双根因**：①**首跑（pod-0）在旧代码快照上跑完 4 任务 panel 写出 eval JSON（旧 schema 浮点 per_task、config_digest 48b39df8、4 题全 0）后死在 smoke sanity 门**——②**smoke sanity 门 `nonzero>=1` 是设计缺陷**：官方 final_test 首 4 题（g00000-3）历史真值 1/4 nonzero（11-27 minimal s17 artifact 逐题核对），0/4 完全在采样噪声内——环境明明健康，门却判"fake green"；pod-0 死在 write 后 mark 前 → arms_done 无记录 → 重试每次重跑 12min panel → 撞 `assert_fresh_eval_dir`（eval 文件名不携 config_digest，异版遗留产物也挡路）×5。**修复（r3）三件**：①smoke 扩到 `--max-per-domain 8`（n=8）且 sanity 换结构性 tripwire（总决策数 ≥8 + infra/model failures=0 + 无 skipped——假绿环境是"episode 没跑/基础设施坏"，不是"分数低"）；②run_arm 加**产物级幂等**：同身份（seed+harness+config_digest）eval JSON 已存在→直接采信跳 panel；同名但异 config_digest（旧驱动/异渲染遗留）→改档归档 `_stale_cfg_<dig8>_<ts>` 再跑，聚合永不混入；③formal 门（n=500/nz≥25/score≥0.05）不动（深 tripwire 合理）。**军规⑳新条：eval 类入口的 sanity 门在 n<10 时禁用分数类断言（nz≥1 在 30% 基线上 n=4 假警报率 ~24%），只允许结构性断言；eval 文件名不携 config_digest → 重试幂等必须在入口做产物级对账，不能依赖 arm_mark 单点。**
- 迭代 4 续二：**烟测 r3（imd18）五连 failed（每 attempt 各烧 12min panel）四 bug 链**（r2 修复引入了新坑，全靠 attempt-5 pod 日志 + 磁盘真值 artifact 取证闭环）：①**入口 digest 算法与服务端不一致**——run_eval 落盘的 `config_digest = cfg.digest() = digest_of(canonical_json(yaml.safe_load(文件)))`（config.py:71、contracts/common.py:42），入口 render 块算的是**文件字节 sha256**，两者永不相等 → ADOPT 永不命中、EVALF 永不找到 → 每 attempt：panel 白跑 12min → "[FATAL] no eval JSON"；修复=render 块改用 `rsi.contracts.common.digest_of(yaml.safe_load(渲染文件))`（PYTHONPATH 已带 src，与服务端**同函数同输入**，构造性一致，本地干跑 digest_of(parsed)==load_config().digest() 实证）。②**归档块对已归档文件再叠后缀**：glob `eval_final_test_*.json` 连 `_stale_cfg_*` 归档件一起抓，归档件 digest 是异值 → 每 attempt 重新归档 → 后缀链式累积，第 5 个 attempt 时文件名超 255 字节 → `OSError Errno 36 File name too long` 崩溃；修复=三个 glob（ADOPT/归档/EVALF）一律跳过含 `_stale_cfg_` 的文件（归档即出局，永不复归档、永不采信）。③**聚合/门的 per_task 读错层级**：`domains[0].per_task` 是**纯浮点**（官方逐题分），rich dict（steps/n_decisions/terminated_reason）在 `result.per_task`——wasted_rate/ndec/terminated 读 dom 层全是 0 → 门上 ndec=0 假警报、聚合副指标恒 None；修复=新增 `rich_pt()` 读 result 层（isinstance 防护让旧 float schema 仍兼容）。④干跑还抓出 shell 时序坑：`VAR=x python3 - "$VAR"` 参数展开发生在赋值生效前。**r4 干跑全绿后才发车**：ADOPT 用 pod 真实 digest 48b39df8 命中 attempt-5 写出的合法 artifact（n=8、score 0.3125、ndec=162、infra/model failures=0——**r3 的 panel 本身没病，病的只是入口记账，artifact 直接采信**）、门过、副指标 wasted=0.2099（34/162，与 census 21.6% 基线吻合=仪器活）。**军规㉑新条：入口与服务端共享同一"身份摘要"时必须 import 同一函数计算，禁止本地重造哈希公式——重造版本与原版语义差一字节就永不相等，且这类失配只在运行时显形（单测/dry-run 都测不到对方）。per_task 类字段必须以落盘真值 artifact 的实际结构为准（result 层 rich dict vs domains 层 float），写聚合前先 json 一份真 artifact 核 schema。**
- 迭代 4 续三：**烟测 r4（t-20261206110422-jevyo，23min）succeed 实质核验全绿（11:04→11:27，attempt-1 一次过）**：ADOPT 生效（min512_smoke 采信 r3 attempt-5 合法 artifact 跳 panel）、sanity 门过（n=8 score=0.3125 nz=3）、cap768 panel 773s 跑完且 EVALF 定位命中（digest 修复生效）、聚合链活（cap512 s17 score=0.3125 wasted=0.2099 ndec_mean=20.25；cap768 s17 score=0.1875 wasted=0.191 ndec_mean=22.25；烟测 n=8 仅验栈不作判读）、EXIT rc=0、零 ARCHIVE 事件（归档修复生效）。**formal 发车：t-20261206120401-10hhj（12:04，四臂 minimal×{512,768}×seed{17,42}×final_test 500，判读规则=双 seed 同向且均值 delta≥+2.0pp→768 为轮次 2 运行时身份；RED→512 保留、(c) 线三层真发现收口）**，监视器 600s 轮询。smoke 产物已归档（aggregate_prose_eval_smoke_20261206.json / arms_done_smoke_20261206.json）。

## 四、与其它线的关系

- (b) 线（overlay 校准复探）：同一篇主 B 线文档迭代 28。两线互证但相互独立——(b) 在冻结的 512 身份下测"校准提示能否赢得裕度"，(c) 测"提高上限能否修散文病"。若 (c) 成立，最终运行时形态可能是"新上限 + 校准提示"的组合，届时按预登记另立组合探针。
- 9B/27B B1 内化线：已判死收口（主文档迭代 27），本线不改变其判词。
