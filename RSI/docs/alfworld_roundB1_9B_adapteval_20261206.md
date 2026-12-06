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
