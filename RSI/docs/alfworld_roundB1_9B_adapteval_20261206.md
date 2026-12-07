# ALFWorld 9B Round-B1 三臂 adapter 验收评测（plan v2 §7.1）

状态：**smoke 阶段**（2026-12-06 晚）。前置：9B 探针 formal GREEN（E−R=+15.1pp，见 `alfworld_roundB1_9B_probe_partial_internalization_20261205.md` 迭代 6）→ 9B 三臂 formal 训练收车全绿（fmdlx，迭代 11）→ 本实验为 plan §7 的验收阶段门。

## 一、目的（白话）

三个训练臂各产出了一个 adapter（A=纯 outcome、B=min 教师差、C=q 教师差，21 步）。本实验回答四个问题（plan §7.1 预登记矩阵，全部用同一批任务、同种子、官方打分器，逐题配对）：

1. **选中职责的额外教师价值**：`(C,R) − (B,R)` —— 固定部署方式，q 教师（引导视图）比 min 教师（残余视图）多带来多少？开发晋级门：≥ +2.0pp
2. **训练配方总价值**：`(C,R) − (A,R)` —— 加教师信号值不值得？门：非负
3. **剪除后能交付吗**：`(C,R) − (M_parent,E)` —— 学生只用残余 Harness（剪掉 finish_clear_pending）能不能顶住完整运行时的轮首参考？门：非劣 ≥ −2.0pp
4. **训后该职责还有多少运行收益**：`(C_E) − (C_R)` —— 同一个 C checkpoint，把运行时 q 挂回去还有没有额外收益？**这是"部分内化成功"的直接读数**：上界 < +2.0pp = 运行时职责已被搬进权重

(M_parent,E) baseline = 轮首基座 + 完整 bank，**不重烧**——复用 9B 探针 formal 产物（arm 标签 E，192 行 = 96 题 × 2 种子），复用前过身份重门（policy 63eea503 前缀 + bank a8107d83 + component_errors 空 + 面板覆盖）。

## 二、实现

- 驱动：`scripts/run_round_b1_adapteval.py`（与 27B 线共享，本线以 CLI 参数化注入 9B 事实：`--arm-dir A/B/C=...`、`--m-parent-prefix 63eea503`、`--baseline-rows <9B 探针 formal>`、`--baseline-arm E`；默认值保持 27B 原样）。四格 A_R/B_R/C_R/C_E，逐格 `run_eval` 三重硬身份门（expected policy/bank/task ids）+ 每行再查 component_errors 与 policy 前缀；配对 10k 固定种子 bootstrap（20261206）
- 入口：`scripts/entry_round_b1adapteval_alfworld9B_8gpu_20261206_r1.sh`（fork 27B adapteval entry——其评测链 custom 镜像 + tilelang-dead triton fla 已被 27B smoke qz5tb 与本日 fmdlx formal 训练 63 步 rollout 双实证）。STAGE 0 钉拷贝驱动+依赖链到 /tmp（免疫运行中 FS 编辑）→ STAGE 1 依赖链 → STAGE 2 模型预拷 → STAGE 3 运行时 cfg + 三臂 export 结构预检 + 旧评测命名空间归档（重试幂等）→ STAGE 4 四格评测 + **worker 身份 tripwire**（离线算好的 sha256(base|adapter) 前缀 A=…3d370922 B=…7f8b28f0 C=…4a6a8e64 逐字 grep 硬锁）→ STAGE 5 报告门（formal 必须带 baseline 指纹、smoke 必须不带）
- 提交：`scripts/submit_round_b1adapteval_alfworld9B_8gpu_20261206_r1.sh`（队列 2334 / 优先级 5 / 8 卡 / retry 3 / P2 告警；smoke 与 formal 同入口分 mode）
- smoke = probe_dev 截 16 题 × seed 42 × 4 格 = 64 局（不载 baseline）；formal = decision_dev 96 × seeds 42/123 × 4 格 = 768 局 + 192 行复用 baseline
- LoRA 几何：训练与 eval factory 同用 pilot 默认 r32/alpha64/Qwen3 targets，导出→加载链一致

## 三、离线预验证（全部通过后才提交，逐字重放军规执行）

1. 基座身份跨 campaign 不变（三种 campaign 同值）且 == 探针 formal 行的 policy_digest 63eea503…
2. 三臂 export→重载→worker 身份链闭合：adapter_digest(adapter.pt) 逐位 == export 记录（A 4b68d50f / B 4e7b861d / C 660f0ea1），parent 全 == pod 面 M_0
3. baseline 复用门：arm=E 96×2 全过、component_errors 空；负例（arm=full）正确 FATAL
4. bank digest 冻结（residual 60495c0c / full a8107d83，加载时口径）
5. 入口 python 块逐字重放：cfg 构建（身份断言）+ PYCK 三臂预检（对真实 export）+ STAGE 5 报告门四分支（formal 带/不带 baseline、smoke 带/不带）+ tripwire grep 双向
6. 驱动 argparse 对入口真实 arg-line 两分支（formal 20 参 / smoke 22 参含 --max-tasks）全收

## 四、迭代记录

### 迭代 1（2026-12-06 晚，链路落盘 + 本地预验证）

- 驱动参数化时踩了两个自己挖的坑并当场修掉：walrus 误写两处（编译/语法错误当场拦截）；重放 harness 的 `$MODE` 先于 `$MODEL_LOCAL` 字符串替换把 model_path 写成 `formalL_LOCAL`（bash 本身是最大匹配不受影响——修法=替换按键长降序）
- **发现并参数化一个真差异：9B 探针 formal 的臂标签是 `E` 不是 27B 的 `full`**——baseline 复用门硬编码 `arm=="full"` 会静默匹配 0 行（负例测试证实门会 FATAL 而非假绿）→ `--baseline-arm` 参数化，默认 full（27B 不受影响）
- 事实修正：`manifest_is_authoritative: true` 本就继承自 9B v3 基础 cfg（探针 formal 同值跑出 baseline），非漂移
- worker 身份 tripwire 前缀离线锁定并写死进入口（cfg/模型漂移在任何比对可信前响亮失败）
- smoke 待提交：`submit_round_b1adapteval_alfworld9B_8gpu_20261206_r1.sh`（ADAPTEVAL_MODE=smoke）

### 迭代 2（2026-12-07 凌晨，smoke eosbk 实质全绿 → formal 发车）

**t-20261206232337-eosbk（23:23 → 00:09 succeed，~46min）**。链路验证逐项过：

- worker 身份**活体**逐字命中离线锁（A=…3d370922 B=…7f8b28f0 C=…4a6a8e64）——tripwire 在 pod 上成立
- 四格全跑通 probe_dev 16 题 × s42：A_R 81.25% / B_R 68.75% / C_R 50% / C_E 50%；64/64 行、零 component_errors、bank 冻结、smoke 正确不带 baseline、报告 ok=True
- 过程小坑（不影响产物）：监视器首版把 `cml custom_train describe` 写成 `--job_id` 旗标（实为位置参数），白轮询 30min 修正——job 实际一直健康在跑
- **形态观察（smoke 读数不进正式结论）**：① C 臂 episode 显著更长（cmd 中位 44-47 vs A/B 13-15）；② **C_E−C_R 恰 0.0（16/16 逐题零差、CI[0,0]）**——运行时 q 挂回对 C 的成败集零改变，与"q 已被 C 内化"一致；③ C−B −18.75pp / C−A −31.25pp 为负，晋级门判读交 formal（16 题富集面板单 seed，样本过小）

formal = t-…（ADAPTEVAL_MODE=formal）：decision_dev 96 × s42/123 × 4 格 = 768 局 + 192 行复用 baseline，预计 4-5h。

### 预登记判读规则（发 formal 前不变）

- 开发晋级 = C−B ≥ +2.0pp **且** C−A ≥ 0 **且** (C,R)−(M_parent,E) ≥ −2.0pp（两种子、任务级区间）
- 可替代运行时 q = C_E−C_R 区间**上界** < +2.0pp → 部分内化成立，读数方向与探针 +15.1pp 呼应
- smoke 读数不进正式结论（16 题富集面板）；formal 过开发晋级后按 plan §7.1"职责剪除"段处置（(C,R) 登记候选发布对 → (C,E) 挂回检查 → 决定 (C,R) 或 (C,E) 交付）
- 开销读数（n_commands、finish_block 直方）随报告交付；成本上限按部署计划

### 迭代 3（2026-12-07 上午，formal 判读完成 = 开发晋级未过、机制读数干净；attempt-0 崩溃 salvage 闭环）

**t-20261207001219-xr5z1 attempt-0（00:17→03:40）**：8 格 768 局全部跑完、身份门全过、episode_adapteval.jsonl 已落盘，**死在纯分析段**——baseline 复用行（9B 探针 artifact schema）缺 `n_commands` 键，`paired_delta` KeyError（`finish_block_reasons` 同族缺口随后在 salvage 中补修 `.get`）。平台 03:54 起重试（attempt -1-，其 STAGE 3 把 attempt-0 完整命名空间归档 `_archived_20261207_035401`）。

**salvage 闭环（军规⑧逐字重放执行）**：`scripts/replay_b1_adapteval_from_evaljson.py` = **驱动本体 main() 照跑**，仅 episode 执行层替换为它自己落盘的 8 格归档 res dict（补丁内照断言 run_eval 的 ok/bank/policy/split/seed/覆盖硬门），campaign 重定向到 `*_salvage` 命名空间只为过新鲜度预检（身份 campaign 不变性已在迭代 1 离线证）。rc=0，正式报告落地 `runs/round_b1_adapteval_alfworld9b_formal_r1_attempt0_salvage/replay/`。判定=**formal artifact（attempt-0 数据，salvage 重放分析）**；attempt-1 数据废弃（确定性同点崩溃前无分析产物）；正在跑的 attempt -1- 收车后平台会以修好的驱动（repo 重钉）发起 attempt -2- 独立复跑，落地后与 salvage 互为复制验证。

**§7.1 预登记矩阵（decision_dev 96 × seeds 42/123，官方 scorer，逐题配对 10k bootstrap）**：

| 格 | s42 | s123 | 合格率 |
|---|---|---|---|
| A_R（纯 outcome） | 43.75% | 47.92% | 均值 45.83% |
| B_R（min 教师） | 45.83% | 44.79% | 45.31% |
| C_R（q 教师） | 44.79% | 44.79% | 44.79% |
| C_E（C+运行时 q） | 44.79% | 44.79% | 44.79% |
| M_parent_E（复用 baseline） | 34.38% | 46.88% | 40.63%（=探针 formal E 40.625% 逐位一致 ✓） |

**预登记四门判读**：
1. 教师特异增益 C−B = **−0.521pp CI[−6.25,+5.21]**（17/18 翻转对）→ **FAIL**（门 ≥+2pp）
2. 配方总价值 C−A = **−1.042pp CI[−6.77,+4.69]** → **FAIL**（门 ≥0）
3. 剪除交付 C_R−M_parentE = **+4.167pp CI[−2.08,+10.42]**（s42 +10.4 CI 正 / s123 −2.1 CI 负，种子分歧大）→ 非劣门 **PASS**（点估计正）
4. 残余运行时价值 C_E−C_R = **0.0pp，CI[0.0,0.0]，192/192 逐题零翻转** → 上界 <2pp 门 **PASS（最强形态）**

**开发晋级结论：未通过**（四门二过二败）。plan §7.1 处置：C 臂不晋级 champion；(C,R) 不登记候选发布对。

**机制结论（如实入档）**：
- **9B×21 步下教师信号没有跑赢纯 outcome**：三臂在 decision_dev 上统计不可分（全部 44-46% 区间，CI 互相覆盖零），配方层级（A/B/C）差异被种子方差淹没
- **C_E−C_R 恰 0（192/192 零翻转、CI[0,0]）= 最干净的机制读数**：训后 C 策略对运行时 q 的在场性完全不变（既无收益也无干扰）。结合 C 臂训练期确实消费了 q 教师信号（trigger 11-55 行/步、奖励上行），两种解释并存：(a) q 已内化进权重（运行时再挂回多余）；(b) C 学会无视该职责区。**因 C 未跑赢 A/B，预登记语义下不能据此宣布"部分内化成功"**——内化声明需要教师臂优于 outcome 臂这一前提，前提未成立
- **开销形态**：A/C 臂 cmd 中位 50（顶到 max_actions 帽）、B 臂 34；C_E 仅 3 次 aux 拦截（"Auxiliary verification indicates task is not complete"）——运行时 q 对训后 C 几乎不再触发有效干预，与 0.0 读数一致
- baseline 开销口径注：M_parent_E 行来自探针 schema（无 n_commands，有 budget.tool_calls_used），cmd_delta 对 baseline 恒 0（驱动 metering_notes 已注），如需对照用 probe 口径另算，不混用

**遗留**：① attempt -2-（修后驱动独立复跑）在轨，收车后比对 salvage 矩阵是否复制；② 27B 线 formal 将踩同一分析 bug——修复已在共享驱动（paired_delta/block_hist `.get` 化），其 entry 每次 STAGE 0 重钉即自动生效。

### 迭代 4（2026-12-07 中午，attempt-2 独立复跑落地 = 复制验证决定性通过，§7.1 判定双路背书收口）

**t-…-xr5z1 attempt-2（07:08→10:29 succeed）**：修后驱动（commit 84c4166）在 pod 上端到端跑通 768 局 + 分析 + 报告，产出正式命名空间 `runs/round_b1_adapteval_alfworld9b_formal_r1/`（attempt-1 的命名空间由平台归档 `_archived_20261207_072051`）。

**复制验证（预登记于迭代 3 遗留①）——逐位一致**：attempt-2（独立重烧）vs salvage（attempt-0 数据本地重放）：
- eval_table 10/10 格（5 cell × 2 seed）success_rate_pp 全同
- matrix 4 门 × 2 种子：mean_delta_pp、bootstrap CI、配对数、翻转计数（b2g/g2b）、ties 全同（含 C_E−C_R 0.0/CI[0,0]/96 ties 双种子复现）
- overhead 全同；fingerprints 正确（baseline_rows/baseline_arm=E/mpp=63eea503）

结论：**§7.1 formal 判定（开发晋级未过、C_E−C_R≡0=运行时 q 对训后 C 完全惰性）现为双路独立产物背书**（salvage 重放 + 完整重烧逐位一致）——分析段确定性闭环，同时实证 ①salvage 方法正确性（军规㊴首次全量验证）②修后驱动端到端（27B 线同 bug 修复连带被实证）。迭代 3 的全部判读数字不变，两份 artifact（formal_r1 主命名空间 + attempt0_salvage）均为 formal-grade 且互相印证。
