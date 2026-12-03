# 27B 前置审计 r2（干净代码重跑）实验记录（2026-11-27）

> 白话版：27B 正式短跑之前，计划 §6.3 要求先做"前置审计"——在 64 个分层任务上验证
> 老师打分信号是否真实存在、方向是否正确。今天发现正在跑的这个审计有一半用了**修复前的旧代码**，
> 数字不能作数，所以发起一个干净代码的重跑作业（r2）。本文记录来龙去脉和进度。

## 用大白话说，这个审计在干什么

27B 的学生模型训练前，要先回答两个问题：

1. **原 champion bank（带"否决"指令的老提示库）对 27B 老师还有没有用？**（veto 臂）
2. **从 9B 转换来的新提示库（alfworld_bank_adv_v1_27b，改成"决策前指导"风格）能不能让 27B 老师产生真实、方向正确的打分差？**（guid 臂）

做法：同一老师（冻结 27B 权重），对每个决策点分别用"有 bank 的前缀"和"无 bank 的前缀"给同一组
学生动作打分，差值 d_bank 就是 bank 的真本事；空 bank 对照（有 bank 外壳但内容为空）衡量数值噪声底。
三臂 = 空 bank 对照 + 原 champion + 转换 bank，即计划 §6.3 第②步。信号独立且方向正确，才放行 27B 短跑（第③步）。

## 背景：今天 27B 线已经跑到哪

正式作业 `t-20261127125014-o2cox`（12:50 提交）按顺序做了：

1. **confirm（24 组配对面板）**：13:31:30 出 verdict，ΔH=+0.125（4 胜 / 19 平 / 1 负），
   标签 GAIN_CONFIRMED_ALIGNMENT_PENDING。✅ 有效。
2. **双审计（一 bank 一进程）**：veto 臂 13:31:31 启动 → 16:12:14 完成（64 任务、scored=500、
   delta_abs_mean=0.2730、control=0.00367）；guid 臂 16:12:26 启动，模型 16:13:07 装载完成，进行中。

## 发现的问题：veto 臂用错了代码版本（本轮发起 r2 的原因）

审计子进程是作业启动后逐臂拉起的，**每次拉起时才从 JuiceFS 读当时的代码**。时间线对不上：

| 事件 | 时间 |
|---|---|
| o2cox veto 审计臂启动 | 13:31:31 |
| F11 审计修复落盘（teacher_audit.py 切到 F2 共享入口） | 15:06 |
| F2 修复落盘（decision_scoring.py，决策前边界 pre_sample_v1） | 15:30 |
| o2cox guid 审计臂启动 | 16:12:26 |

结论：

- **veto 臂（13:31 启动）用的是旧审计代码**——正是计划文档里"审计切错历史（晚切一个事件）"的
  那套。产物 `runs/teacher_audit_27b_20261127_formal/teacher_signal_audit_alfworld_veto.json` 的
  schema 是 `teacher_signal_audit_v1`（旧代码身份戳），0.2730 这个数按 §6.3 不能进门禁。
- **guid 臂（16:12 启动）在全部修复落盘之后**，用的是烟测全绿的那套 v2 配对审计代码，有效。
- 更糟的是 r1 入口的"跳过已有产物"逻辑只查 n_tasks 和 n_scored，**不查代码版本**——o2cox 重试时
  会直接跳过这个脏产物，把旧数字当结果用。这正是计划 §6.3 明文要求防住的坑
  （"跳过已有产物时同时匹配 code commit、评分版本与时间边界版本"）。

新代码自带身份戳可以严格区分：v2 审计产物写 `schema=teacher_signal_audit_v2_paired`、
`scoring_version=decision_scoring_paired_v1`、`boundary_version=pre_sample_v1`，旧 v1 产物没有这些字段。

## r2 的做法

工具链（scripts/）：

- 入口 `entry_audit27b_r2codefix_2gpu_20261127_r1.sh`，队列 yaml `audit27b_r2smoke_2gpu_20261127_r1.yaml`（烟测）/
  `audit27b_r2codefix_2gpu_20261127_r1.yaml`（正式，烟测绿后提交）。
- **重跑双臂到全新目录**（`runs/teacher_audit_27b_20261127_r2codefix`，不覆盖任何 r1 产物）；
- **双臂并行**：veto→cuda:0、guid→cuda:1，各一进程一卡（沿 r2 OOM 修复的"一 bank 一进程"模式，
  只是两进程并发；每卡 79GB 放一个 27B 绰绰有余）。2 卡 = 实际负载，符合队列用卡规范。
- **§6.3 指纹全覆盖**：作业开头算审计路径 11 个源文件的 sha256 快照（code_snapshot.json）；
  每个产物校验 schema/scoring_version/boundary_version；bank digest、policy_id、created 全部落入 verdict。
- **skip 逻辑修坑**：重试跳过已有产物的条件 = schema=v2_paired 且 boundary=pre_sample_v1 且
  scoring_version 对 且 n_tasks/scored 匹配——旧 v1 产物不再可能被当有效结果复用。
- **校验器 fail-loud**：双臂产物逐项断言（任务数、scored>0、配对决策数>0、覆盖率≥0.95、
  bank 确实改变前缀≥0.99、空 bank 对照≤0.02、两 bank digest 不同），再算 conversion verdict
  （veto_dead/guid_alive 启发式标签，照 r1 语义），写 `audit_verdict.json`；任何一项不过 exit 1。
  另记录与 o2cox guid 臂（同 v2 代码）的 delta 对照作确定性旁证（record-only）。
- **先烟测后正式**：v2 审计路径没有 pytest 覆盖，o2cox 的 guid 臂是它第一次端到端实跑，
  且 champion.json 这种 bank 引用格式在 v2 下还没被验证过——所以先跑 8 任务烟测
  （RSI_SMOKE=1），全绿再提交 64 任务正式。本地已做静态校验（bash -n、7 个内嵌 python 块
  py_compile、校验器合成夹具 21 PASS 全绿 + 坏产物 fail-loud rc=1 验证）。

## 进度

| 时间 | 事件 |
|---|---|
| 17:2x | r2 工具链写完并通过本地静态校验；发现 o2cox veto 臂代码版本混杂问题 |
| 17:24 | 烟测提交：`t-20261127172408-wydbx`（rsi-audit27b-r2smoke-2gpu-20261127-r1，2 卡，队列 2334 优先级 5） |
| 17:54 | 烟测全链跑通（快照→依赖→配置/bank→provider 预热 664 局→双臂完成），校验器 20 PASS / 1 FAIL（veto changed_view=0.5，见问题史） |
| 19:23 | 校验器修复落盘（teacher_audit.py 公式 + r2 校验器按臂区分门）；本地重算烟测 verdict **20/20 全绿** |
| 19:35 | wydbx 第 5 次重试（19:17 拷贝的仍是修复前脚本）跑旧校验器 FATAL，**重试预算耗尽，作业终态 failed**；且其 STAGE 7 把 audit_verdict.json 覆盖回 ok=false |
| 19:40 | 用修复后校验器再次重算烟测 verdict 恢复 **20/20 全绿**（产物审计 JSON 本身从未被改写；重算来源=verdict 内 changed_view_stored_vs_recomputed 字段与问题史记录） |
| 19:28 | 64 任务正式提交：`t-20261127192824-u2eqk`（rsi-audit27b-r2formal-2gpu-20261127-r1，2 卡，队列 2334 优先级 5；其 19:31+ 拷贝的入口已含修复，STAGE 7 将跑新校验器——正式作业即原生全链确认） |
| 22:3x | **正式审计 Succeeded，verdict ok=true（新校验器原生全链确认，formal artifact）**——见下节正式结果 |

## 正式结果（formal artifact，t-20261127192824-u2eqk，2026-11-27 22:3x，64 任务 seed 17）

`runs/teacher_audit_27b_20261127_r2codefix/audit_verdict.json`：**ok=true，failures 空，新校验器原生全绿**。
code_snapshot 851be351…；veto bank 7e1ee5ec…、guid bank 4e0ebdf9…；两臂同 policy_id 944c658d…（冻结 27B 老师）。

| 读数 | veto 臂（champion） | guid 臂（转换 bank） |
|---|---|---|
| delta_abs_mean | **0.0（结构性零）** | **0.022761** |
| 对照噪声 | 0.00329 | 0.00329（同一空 bank 对照） |
| changed_view（stored==recomputed） | 0.0 == 0.0 | 1.0 == 1.0 |
| §5.4-1 标签 | veto_dead=**true（真）** | guid_alive=false（0.05 绝对阈偏严，仅标签；0.0228≈6.9×对照） |

**与 o2cox guid 臂交叉核对：abs_diff = 0.0**（0.022761425056454516 两侧全精度一致）——同一冻结老师、同一转换 bank、确定性打分路径的逐位复现，r1 的 0.02276 正式有效。

**结论（27B 短跑前置①达成）**：转换 bank 对 27B 老师产生真实、方向可用的打分差（delta 0.0228 ≈ 6.9×对照噪声底）；champion bank 在 v2 决策前边界下结构性无信号（veto_dead 为真）——27B 线继续走"转换 bank + predecision_guidance"路径。剩前置②：9B E2 筛选绿（作业 t-20261127223850-4ddzx 已于 22:38 提交，λ=0.05）。

## 烟测结论（20/20 全绿，2026-11-27 18:4x 重算）

| 读数 | veto 臂（champion 7e1ee5ec） | guid 臂（转换 bank 4e0ebdf9） |
|---|---|---|
| n_tasks / n_scored | 8 / 64 | 8 / 64 |
| 覆盖率 / 对照噪声 | 1.0 / 0.00329 | 1.0 / 0.00329 |
| **guided 前缀==student prompt** | **64/64 全同（bank 不进决策前视图）** | 0/64（每个视图都被改变） |
| delta_abs_mean | **0.0（结构性零）** | 0.0205（≈6.2×对照；41% 正 / 24% 负） |
| changed_view（修复后真值） | 0.0（公式 bug 曾显示 0.5） | 1.0 |
| §5.4-1 启发式标签 | veto_dead=**true（真）** | guid_alive=false（0.05 绝对阈偏严，仅标签） |

**结论**：v1 时代"27B veto bank ALIVE"是旧边界代码的伪影；在 v2 配对打分下，champion bank 的
reactive 文本（CompletionGate before_model）根本不会渲染进决策前公开视图——它的"信号"本来就是零，
转换成 predecision_guidance 风格的 bank（guid 臂）才是让老师打分信号存在的正确路径。这正是转换线的设计依据。
o2cox guid 臂（64 任务，delta=0.02276）与本烟测（8 任务，delta=0.02046）交叉核对 abs_diff=0.0023，量级一致。

## 问题史

| 版本 | 问题 | 解决 |
|---|---|---|
| r2 准备 | o2cox veto 审计臂（13:31 启动）早于 F11/F2 落盘（15:06/15:30），用旧边界代码产出 schema v1 的 0.2730；r1 skip 逻辑不查版本，重试会复用脏产物 | r2 干净代码重跑双臂到新目录；skip 加 schema/boundary/scoring_version 指纹；产物带 code snapshot sha256 |
| r2 准备 | v2 审计路径无 pytest 覆盖、champion.json 引用在 v2 下未验证 | 先 8 任务烟测（RSI_SMOKE=1），绿后提交 64 任务正式 |
| r2 准备 | 双臂并行时 alfworld provider 载入缓存可能被两进程同时首发写（竞态） | 入口加 provider 预热阶段（单进程先把 4027 局载入缓存，双臂只读命中） |
| r2 烟测 | 校验器 FAIL"veto changed_view>=0.99 得 0.5"——teacher_audit.py 的 changed_view 公式分母（n_scored+matches）把 matched 决策重复计数；veto 臂 guided 前缀与 student prompt 64/64 全同，正确值应为 0.0（0.5 是公式伪影，非 bank 真改了一半视图） | 公式分母改 n_eligible（teacher_audit.py）；r2 校验器从产物存储的原始计数（matches/n_eligible）重算该指标，按臂区分门：guid ≥0.99（真 coverage 门）保留，veto 不设此门（其死活由 veto_dead 判）；烟测 verdict 本地重算 20/20 全绿，产物文件本身不改写（重算来源与理由记录于 verdict 的 changed_view_stored_vs_recomputed 字段） |
| r2 烟测终态 | 修复（19:23 落盘）晚于 wydbx 第 5 次重试的脚本拷贝（19:17），其仍用旧校验器 FATAL，重试预算耗尽 → 作业终态 failed；STAGE 7 还把 audit_verdict.json 覆盖回 ok=false | 用修复后校验器再次重算 verdict 恢复 20/20 绿（19:40）；烟测实质结论以 verdict 文件与本文记录为准，64 任务正式作业 u2eqk（拷贝时间晚于修复）作为原生全链确认。经验：改动队列作业引用的脚本时，若作业的重试拷贝时间可能早于落盘时间，重试可能跑旧代码——幂等守卫 + verdict 落盘语义可把此类竞态的代价压到一次重试 |
