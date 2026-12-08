# ALFWorld 9B Round-B1/D final_test 对齐测评（2026-12-07）

状态：**链路已构建，待烟测**。前置：用户指令「训练前后都测一下 final test 上的结果以对齐 /mnt/songzijun/HarnessOPD_results.md」。

## 一、目的（白话）

`HarnessOPD_results.md` 的 ALFWorld 列口径 = **134 题 final_test × seeds 42/123/2024（3 seeds，报均值±标准差）**，行结构 = 训练前学生（min 部署）/ 训练前教师（full 部署）/ 训练后学生（min 部署）。本线的训练前教师/学生与训后学生目前只有 decision_dev 面板数字；本实验把本线（round-B1 banks + B1-D 训练 adapter）按**同一面板、同一 seeds、同一收集口径**在 final_test 上补齐，产出可与 doc 旧表并排阅读的行。

口径对齐点（逐项照抄 t3am evalonly 链）：

- 面板：final_test（provider 官方池，**134 题硬门**，t3am 收集器同款 gate）
- seeds：42/123/2024（doc 同款三 seed）
- 指标：官方 task_success，per-seed score → 3-seed 均值±样本标准差；token 列 = actor_output_tokens/n_tasks
- split manifest：`data/splits/e1_alfworld_v2_confirm.json`（t3am final_test 链原样）

## 二、五个格（cell × 134 题 × 3 seeds）

| 格 | 模型/adapter | 部署面 | 对齐 doc 行 |
|---|---|---|---|
| pre_min | M_parent 63eea503，无 adapter | minimal（无 bank） | "Student before training / min" |
| pre_R | M_parent，无 adapter | 残余 bank 60495c0c | 本线学生部署面（decision_dev 上与 min 三连逐位同分，final_test 独立复核） |
| pre_E | M_parent，无 adapter | 完整 bank a8107d83 | "Teacher before training / full" |
| d_min | **B1-D adapter d7331b95**（42 步 paired_differential） | minimal（无 bank） | "Trained student / HarnessOPD / min"（内化部署口径） |
| d_R | B1-D adapter | 残余 bank 60495c0c | 本线部署候选面 |

D+完整 bank（运行时 q 加回）暂缓：内化上界门已按预登记在 decision_dev 判读，final_test 版本视需要后补。

## 三、实现

- 入口 `scripts/entry_round_b1d_finaltest_alfworld9B_8gpu_20261207_r1.sh`：t3am evalonly 入口机制 + 探针 bank 面 + adapteval 身份纪律三合一
  - 依赖链/模型预拷/provider 预热照抄；runtime cfg = 基座 yaml + model 本地面 + campaign `eval_round_b1d_finaltest_alfworld9b_{mode}` + **e1 confirm split manifest**
  - 5 格 × 3 seed = 15 个 eval run，逐 run 幂等跳过（文件名含 harness/bank8/seed/policy16）；pre 格显式 unset adapter env，D 格设 `RSI_POLICY_ADAPTER=<D export>`
  - 身份常数：D export policy d7331b95 / parent 63eea503 / eval worker e42dfb5b（离线锁，与 adapteval 同源）；bank digest 门 60495c0c/a8107d83/1beba6d6（loader 重算比对）
  - 收集器：15 文件全量硬门（n==134、无 skipped_domains、逐文件 policy 前缀（pre=63eea503 / D=e42dfb5b）、bank 前缀、component_errors 空）→ 逐格 3-seed 均值±样本标准差 + 每任务输出 token，写 `runs/round_b1d_finaltest_alfworld9b_20261207/finaltest_report.json`
- 提交 `scripts/submit_round_b1d_finaltest_alfworld9B_8gpu_20261207_r1.sh`：队列 2334 / 优先级 5 / retry 5 / 8 卡 / songzijun-cto 镜像（与 adapteval 同链）
- 预算：pre 格无 adapter（decision_dev 实测 96 题 8-17min → 134 题 ~11-24min/seed）；D 格挂 adapter（adapteval 实测 96 题 ~1h → 134 题 ~1.4h/seed）→ formal ≈ 3×(11+11+24+84+84)min ≈ **10.5-11h**（过夜）
- smoke：seed 42 × 2 格（pre_min + d_min）× 6 题，验证 adapter 面 + final_test split + 收集器全链，~40min

## 四、判读与回填（预登记）

- formal 收车后：五格 mean±std 表回填 `HarnessOPD_results.md`（新增 round-B1 线小节，bank/adapter 血统逐项标注，不与旧表行混排）
- 关键对照读数（方向性，与 doc 核心读法同轴）：
  1. d_min vs pre_min：训练把学生推起多少（doc "+40.60pp" 同轴）
  2. d_min vs pre_E：训后学生（不挂 harness）是否追平/反超教师运行时（doc "内化>运行时" 同轴）
  3. d_R vs d_min：残余 bank 运行时对本线训后学生还有多少增量
  4. pre_R vs pre_min：残余 bank 对 M_parent 惰性在 final_test 复核
- smoke 读数不进正式结论

## 五、迭代记录

### 迭代 1（2026-12-07 晚，链路构建）

- 口径考古：doc §ALFWorld 数据口径行（134 final_test × seeds 42/123/2024、部署 min、教师=full bank）+ t3am evalonly 入口逐行读定（split manifest=e1 confirm、collector 134 硬门、RSI_POLICY_ADAPTER env 面）
- 本线与 doc 旧表的 bank 差异如实标注：doc 教师格用旧线 champion bank c31e0e88，本线教师格用本线完整 bank a8107d83（同一"full 部署"概念、不同 bank 血统——回填时单独成节不混排）
- token 列来源确认：eval JSON `result.costs.actor_output_tokens / n_tasks`
- 5 格设计理由：doc 三行必需（pre_min/pre_E/d_min）+ 本线两格（pre_R/d_R）；D+full 暂缓

### 迭代 2（2026-12-07 晚，离线电池 7/7 绿 → 烟测发车 t-20261207203951-hrm04）

- CLI 旗标逐字核对源码：`--split`、`--max-per-domain` 均真实存在；service.py:196-197 `tasks[:max_per_domain]` 逐域截断 → smoke n==6 门成立
- **schema 逐字段对照真实产物**（不凭记忆）：27B t3am final_test 文件（域键=domain 非 name；result 级 per_task 值是 dict 含 component_errors → 收集器 .get 读法成立）；**D 格 face 实证**（adapteval formal 在跑的 eval 文件：文件名+文件内 policy_digest=e42dfb5bceeb220a、bank=60495c0c/a8107d83 全长逐位）；**pre 格 face 实证**（9B 探针 minimal 文件：policy=63eea503、bank=1beba6d6）
- 收集器离线电池 7/7 GREEN（fixture 生成器 + 模板按入口同路径 bash 未引号 heredoc 代入）：formal 正路 15 文件（mean/std/tok 与 fixture 公式手算逐位吻合）、smoke 正路 2 格、pool-size/缺文件/policy 面漂移/skipped_domains/component_errors 五炸点全按预期 FATAL 且报文正确；bash -n 入口+提交双过
- 电池抓出并修掉两处**测试架自身 bug**（收集器无恙）：heredoc 抽取器抓到入口第一个 python 块（改锚点=收集器 echo 行）；fixture 文件名解析 off-by-one
- git 提交遇**跨会话锁**（另一会话 WebShop 线正在 commit）——按军规等锁勿删锁，后台重试环等待
- 烟测 t-20261207203951-hrm04 已发车（8 卡队列 2334）：seed 42 × pre_min + d_min × 6 题，预估 ~40min（依赖链 ~15min + 模型预拷 + 2 格 eval）

### 迭代 3（2026-12-08 凌晨，烟测僵尸事故链 ×2 + 自动止损重提）

**hrm04（r1）僵尸（20:39 提交，pod 21:17 起）**：状态 running 近 2h，五路观测全空（/mnt 零产物、Loki 零行、logs_files 零文件、metrics 404、活日志 404 "pod not found"）。events：pytorch 主容器 21:17:49 Started 后再无事件、pod 本体消失。官方 kill 止损。

**z8phs（r2）僵尸（23:13 提交，pod 00:37:47 起）**：同签名再现，且卡在更早相位——events 显示 init-pendant Started 后 **pytorch 主容器从未被创建**；节点 slave58（r1 是 slave114，排除单节点故障）。

**排查对照（排除我方提交内容问题）**：①另一会话的 27B smoke r2 dii54（pod 00:37:56）**同窗僵尸**、其 run dir 午夜后零文件；②同分钟起的 webshop27B baseline formal pod 正常（console log 持续增长至 01:02）；③y7sjv（00:56 起 pod）STAGE 0 正常执行。→ 结论：**偶发平台容器编排级卡死**（两车相位不同=非同因单点；跨会话命中=非我方提交内容），卡死率集中在我方 2/2 烟测与对面 1 smoke，healthy/formal 亦无免疫力，属平台态问题非代码问题。

**处置**：监视器升级带僵尸探测（pod 出现后 2 轮无产物目录报警、3 轮自动 kill）；z8phs 确认后 kill；r3 = t-20261208010323-yjtov 重提（同配置零改动——两击证据均为平台态，无变量可调）。若 r3 再僵尸 = 三击，按 CLAUDE.md 整理升级文档上报。

### 迭代 4（2026-12-08 凌晨-上午，僵尸五击 → 金丝雀二分定案 → 烟测抓到 entry 接线真 bug）

**r3 yjtov（01:03）再僵尸**（同签名、第三节点 slave124）→ 触发三击上报规则，整理 `RSI_finaltest_烟测僵尸三击_升级决策.md`（证据链/跨会话对照/16KB 假设/排查终局全在档）。

**r4 ul6ov（05:28，entry 瘦身 8276B）与 r5 fj8hi（05:51，pathref 77B 平凡命令）双双再僵尸** → 16KB 截断假设证伪；r5 证明 entry 内容根本没进 payload 仍僵尸 → entry 内容彻底无罪。`cml custom_train export` 逐字节核对：僵尸与绿车 imageCommand 均与本地一致。payload 全字段 diff（绿 9ikjr vs 僵尸 r1/r5）仅 4 个字符串字段差异，且每类字符串都被其他绿车单独证伪——自观测层排查到极限。

**绿车克隆金丝雀 p8hfb（06:13 提交）**：100% 克隆已绿 vhj2k payload 形态（adapteval 作业名/env/DESC），仅命令换成 ~300B 包装器 exec finaltest entry。**判决（07:28 观察）：pod 存活、entry 全程执行**——依赖链、身份门、两格 eval 全跑完，payload 字符串彻底无罪；克隆 envelope 发车+执行可靠实证。5 击僵尸维持平台侧未解（升级文档在案），但 workaround 成立。

**金丝雀顺带抓到 entry 真接线 bug（烟测的价值所在）**：eval 驱动产物落 `runs/eval_{campaign}/eval/`（cell-log result_path 实证），而幂等跳过 glob 与收集器扫描（FT_OUT_ROOT）都指向 OUT_ROOT——收集器空池 FATAL → rc≠0 → 平台重试 4 次全死于同一点（~20 分钟节奏：依赖链 10min+两格 7min+收集器秒炸）。离线电池拦不住它：电池测收集器对放对目录的 fixture 的行为，错的是 entry↔驱动路径接线。**产物无损**：pre_min 0.333 / d_min **1.0**（6 题，全门预检过：ok/n=6/双 face/空 bank/无 skipped/无 component_errors；多次重试重算结果一致）。

**处置**：p8hfb 07:33 官方 kill（第 4 次尝试注定 FATAL，重试额度尽）。entry v3 三处接线修复（EVAL_DIR=真实产物目录、FT_OUT_ROOT=runs/eval_{campaign}、报告 cp 回 OUT_ROOT）；跳过 glob 对真实产物逐一命中验证。**c2 = t-20261208073406-yeiuu（07:34 重提）**：既有两产物幂等跳过 → 直接收集器出报告，预计 ~15-20 分钟收口。监视器改报告制（报告出现=绿；40 分钟 running 无报告=自动 kill）。

### 迭代 5（2026-12-08 上午，用户停车让卡 → 烟测零卡实质收口 → formal 挂起待发）

**c2/c3 被用户手动停止**：用户业务部署需要卡（需 4 张），我方 8 卡节点 reservation（依赖链阶段卡全闲置也照占）把部署堵死。教训入档：**发车前须与用户协调队列占用**。c2 stopped@07:43（546s）、c3（08:07 重提）stopped@08:25。

**烟测零卡实质收口**：评测本体早已完成（p8hfb 各次尝试产出双格产物，全门预检过），残余工作（收集器出报告）为纯文件操作——收集器在**本地**对真实产物跑通全门（pool/faces/n=6/skipped/component_errors 全绿），报告落盘双路径：`runs/eval_round_b1d_finaltest_alfworld9b_smoke/finaltest_report.json` + OUT_ROOT 典范位（**provenance：本地收集器跑，非 pod 内跑，如实入档**）。烟测终读数：**pre_min 0.3333±0.0 / d_min 1.0000±0.0**（6 题，tok/ep 259/504.5）——训后学生 6 题全对 vs 训前 2/6，方向强劲（smoke 读数不进正式结论）。

**管线验证状态汇总**：依赖链 ✓（p8hfb 4 次尝试执行）、身份门 ✓（bank 前缀+D export+parent 面）、eval 驱动 ✓（双 face 产物）、v3 跳过 glob ✓、收集器 ✓（电池 7/7 + 真实产物）、报告回拷 ✓。**formal 挂起**：等用户部署完成、队列腾出后按用户指令发车（默认 8 卡 ~10.5-11h；可改 4 worker×4 卡约 2 倍墙钟，身份/口径不变——用户拍板）。

### 迭代 6（2026-12-08 08:43，发车前干跑抓到 v3 修复自身的双重 eval_ 拼接 bug）

用户拍板"部署完成后发车"后，等待期对 entry 的 **formal 分支常量做本地干跑**（sed 抽取 17-49 行真实文件内容执行，非复写）——这是唯一从未在任何路径执行过的分支（烟测只走了 SMOKE=1）。**干跑当场炸出致命 bug**：EVAL_DIR 展开成 `runs/eval_eval_round_…/eval`（双重 eval_）——CAMPAIGN 本身已带 `eval_` 前缀，v3 修复模板 `runs/eval_${CAMPAIGN}/eval` 拼错。真实驱动路径（result_path 实证）= `runs/${CAMPAIGN}/eval`。**若未干跑直接发车：15 个 cell 幂等跳过永不命中（全重算）+ 收集器在 ~11h 末扫空池 FATAL=整晚白烧。**

修复：EVAL_DIR 与 FT_OUT_ROOT/报告回拷三处模板改 `runs/${CAMPAIGN}`（去多余 eval_）；修复后 formal 侧干跑展开正确（runs/eval_round_b1d_finaltest_alfworld9b_20261207/eval，单前缀）、smoke 侧同模板对两个真实产物双命中。**军规：入口的每个分支常量在发车前必须用真实文件本地干跑展开核验（sed 抽取+执行+打印解析值），路径模板一律以 cell-log result_path 实证为锚，禁止凭"应该长这样"拼接**。

### 迭代 7（2026-12-08 08:47，回填骨架预注册——数字到达前钉死表结构）

用户拍板"部署完成后发车"期间，将 HarnessOPD_results.md 回填块**预注册**至 `docs/round_b1d_finaltest_resultsmd_draft_20261208.md` 并入 git（commit 后于 formal 收车）：五行表结构（M_0×min/residual/full + D×min/D×residual 发布面）、口径溯源段（面板/manifest/双 worker face/三 bank 血统）、三条对齐锚点（pre_min↔20.71±2.23‡、pre_E↔47.76±4.48 **bank 血统不同只作概念参照不混排**、d_min 为跨面板对照点）与禁则重申（smoke 读数不入表、缺格 N/A、不改口径）。**formal 收车后仅把 N/A 替换为 finaltest_report.json 数值，行/列/格名/口径文字一律不动**——杜绝事后挑数的任何空间。

### 迭代 8（2026-12-08 09:12，用户发车令 → formal 正式发车）

用户确认训后 final_test 未完成并下达「并行启动实验尽快推进」→ 按预制件零延迟发车 **formal = t-20261208091210-cudnj**（09:12，8 卡节点，克隆已绿 payload 形态作业名 -f1、DESC 如实 final_test formal）。选择单一 8 卡车而非拆两车并行：拆分需在刚修好的链上新增格集开关（新风险）且需双节点同时空闲（srady 占一节点），收益仅 ~3.5h。监视器 bullv8uqg：产物计数制（runs/eval_round_b1d_finaltest_alfworld9b_20261207/eval 计数 /15），10 分钟一轮 ×84，running 且计数 100 分钟零增量=楔死自动 kill（容错 bank 格 ~50 分钟/格正常节奏），succeed 或报告落盘=收车。预计 10.5-12.5h 收车后按预注册骨架回填。

### 迭代 9（2026-12-08 09:20，用户三车分片令 → 单车改三车并行 + 训前 s42 产物入账）

用户令「三个 seed 并行三个八卡、每车吃满八卡」→ cudnj（09:12 发的单车，~15 分钟无正式产物）kill 换方案：**三车 = pk4qh(s42)/swhgc(s123)/dvwat(s2024)**，entry 加 FT_SEED_ONLY 分支干跑验证（默认 3 seed 不变、指定单 seed 正确），收集器加 FT_REPORT_PATH（分片报告不互踩；在轨三车用提交时快照仍写共享路径——无碍，收车后本地按 15 份产物一次性重出 canonical）。每车 7 panel worker 吃满 8 卡，产物按 seed 文件名天然无冲突、幂等跳过共享。

**训前 s42 三格入账**：formal 产物目录发现 12-07 21:49-22:21 的 3 份 pre 格产物（来源=另一会话 9B 补测线同 campaign 复用，与其 resume 模式提交 8f68989 互证），**全门干净**（ok/n=134/面 63eea503/双 bank 60495c0c·a8107d83/零 skipped/component_errors；minimal=residual 同分 0.3134=残余 bank 惰性第 4 次复现，full 0.5075）→ 按「复用行+身份重门」既定先例入账，s42 车幂等跳过只跑 d_min/d_R。**剩余活=12 格**（s42 车 2 格 + s123/s2024 各 5 格），墙钟估 ~4h（节点就绪即刻）。收车后：本地收集器 FT_SEEDS="42 123 2024" 一次重出 canonical 报告 → 按预注册骨架回填。

### 迭代 10（2026-12-08 13:32-14:30，三车数据全落 + 收尾 cp bug 三车阵亡后本地 canonical 收口 → 回填完成）

**三车推进全程顺利**：依赖链 ~40 分钟（09:21→10:0x，日志/指标管道滞后 ~30 分钟穿透判定后确认无楔死——军规㊱ 再验证：retryTimes=0 持续 40 分钟排除 pip 900s 超时 FATAL，all_containers 视图为真相通道），10:0x 进 cell，12:02 s42 5/5、12:2x 三车 5/5 陆续齐。

**阵亡原因（纯收尾化妆品级，数据零损失）**：三车收集器**全绿跑完**、分片报告 finaltest_report_s{42,123,2024}.json 全部落盘后，entry 末行 `cp .../finaltest_report.json` 硬编码共享路径（v5 只改了收集器写路径没改 cp 行）→ cp 报 No such file → rc=1 → s42/s2024 平台重试 3 次全死同一点转 failed（重试幂等跳过全 cell，只重复炸 cp），s123 官方 kill 收车。**15/15 格产物 + 三份 in-pod 分片报告全部完好**。

**本地 canonical 收口**：收集器 FT_SEEDS="42 123 2024" 对 15 份产物全门通过（池大小/身份/面/bank/n=134/零 skipped/零 component_errors），canonical 报告落 `runs/round_b1d_finaltest_alfworld9b_20261207/finaltest_report.json`。

**终表（134 题 × 3 seed，mean±样本 std）**：
| 格 | mean±std | per-seed | tok/ep |
|---|---|---|---|
| pre_min | 0.2985±0.0197 | 0.3134/0.2761/0.3060 | 424±11 |
| pre_R | 0.2985±0.0197 | 同 pre_min 逐位 | 424±11 |
| pre_E | 0.4900±0.0188 | 0.5075/0.4925/0.4701 | 1046±22 |
| d_min | **0.6617±0.0086** | 0.6567/0.6567/0.6716 | 3706±201 |
| d_R | 0.6617±0.0086 | 同 d_min 逐位 | 3706±201 |

**四条预登记对照轴全闭合**：①训练增益 +36.32pp（同 seed 配对 3/0 全正）；②训后学生 min 部署反超教师 full-bank 运行时 **+17.16pp**（3/0 全正）——「内化>运行时」在 final_test 跨面板成立，与 1ep 三臂线 +20.65pp 同向；③d_min≡d_R 逐位（残余 bank 对训后学生惰性第 5 次复现）；④pre_min≡pre_R 逐位（第 4 次）。**回填已完成**：按预注册骨架（迭代 7，结构/口径文字未动，仅 N/A→数字）拷入 `/mnt/songzijun/HarnessOPD_results.md` 表尾新节，含跨存档锚点差值（pre_min +9.14pp 如实入档）与 token 成本如实记录（训后 3706 tok/ep = 训前 8.7 倍，verbosity 代价与成功率一并权衡）。

**entry v6 修复**：cp 行改为与收集器同源报告路径（FT_SEED_ONLY→分片报告+分片 OUT_ROOT 名），后续重跑不再阵亡。军规补条：**改报告/产物路径时必须全链 grep 引用点（写方+读方+cp 方），路径常量禁止双处硬编码**。
