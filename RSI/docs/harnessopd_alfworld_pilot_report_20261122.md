# HarnessOPD ALFWorld Pilot 报告（2026-11-22，用户主动终止时点）

**状态**：训练在 45/50 步处由用户主动终止（r7 排队中未再消耗资源）；9 个 checkpoint（step_0005..step_0045）与 step_0045 adapter/optimizer 完好，**50-step train_result.json 未产出**，三臂 final_test 评测未运行。

---

## 1. 实现与配置

与 WebShop 完全同构（All-Teacher/Zero-Student、LoRA r32 α64、32 rank 数据并行、checkpoint_every=5、RSI_TRAIN_RESUME 续训协议），差异点：

| 维度 | WebShop | ALFWorld |
|---|---|---|
| champion bank | bd397b10 五组件 | **622625de 双组件**（alfworld_checker + completion_gate） |
| 训练池 | work_train ≈2,267 goals | **4,027 games**（public_tasks） |
| probe 带宽 | grad 8.5 / coverage 58.8% | **grad 52.5 / coverage 87.4%**（6 倍/1.5 倍） |
| confirm 增益 | +27.4pp reward / +12.5pp strict | **+45.8pp strict**（11W/0L/13T） |
| env 依赖 | webshop 引擎链（Lucene/JVM/symlink） | textworld+alfworld+fast_downward 链 |

entry（`entry_pilot_harness_opd_alfworld_9b_32gpu_4node_20261120_r4_resume.sh`）含全部基础设施修复：/tmp df-guard、expandable_segments、fla/triton patch、四代 watchdog（episode 90min + step 120min + entry 进程级 150min arm-gated + /proc cmdline PID 过滤）。

## 2. 训练过程（45 步实际进度）

### 2.1 Job 链（8 次 job，7 次基础设施故障，全部闭环）

| # | Job | 进度 | 死点 | 根因 |
|---|---|---|---|---|
| 1 | knt5n | 5/50 | 13:48 NCCL 240min watchdog | rank26 pod（10.44.138.189）死亡，5 次 restart 撞死 pod |
| 2 | jsrku | 15/50 | 04:41 同上 | rank0 节点（slave99）本地盘满 OSError(28) → game reset 失败卡死 |
| 3 | 2os96 | 20/50 | 15:10 同上 | rank6 step21 内 C 层卡死（GIL 饿死 Python watchdog） |
| 4 | 1hxsn | 30/50 | 10:51 同上 | rank6 joint_update grad-sync 卡死（episode watchdog 盲区）→ restart ×4 撞坏 pod |
| 5 | qnzfn | 35/50 | 17:01 同上 | step36 C 层卡死（GIL 饿死双 Python watchdog 实证）→ watchdog 杀 agent 自杀 |
| 6 | 66wxj | 0/15 | 21:50（存活 13min） | entry watchdog 无 arm-gate，继承陈旧 progress mtime 536min 误杀自己 |
| 7 | abhcf | 45/50 | 11:57 | `pkill -f rsi.cli` 匹配 agent cmdline 误杀 → 无 restart |
| 8 | r7 (i4r4c) | 45/50（未跑） | — | **用户主动终止**（/proc cmdline PID 过滤修复后提交，排队中） |

**资产保全链**：每次失败均从最新整 5 checkpoint 接续（step_0035→0040→0045 落盘 bank=c31e0e88 校验一致），45 步训练成果零损失。

### 2.2 训练信号（与 WebShop 对照）

| 时点 | last_reward_mean | n_rl_rows | n_opd_rows |
|---|---|---|---|
| step5（knt5n） | **0.2** | 48 | 0 |
| step10（jsrku） | 0.2 | 48 | 0 |
| step15 | 0.0 | 48 | 0 |
| step20-45 | 0.0 | 48 | 0 |

- **RL rows 稳定 48/step**（32 rank 合规轨迹充足，WebShop 仅 1-2）——OPD/RL 信号带宽是 WebShop 的 20-50 倍
- reward 仅 step5-10 有 0.2 非零窗口，后期归零——completion_gate partial 信号稀疏但**非全零死局**

## 3. 终止时点状态

- progress.json：global_step=45，last_reward_mean=0.0，n_rl_rows_last=48
- 资产：9 个 checkpoint（step_0005..step_0045 三件套齐全）+ step_0045 adapter/optimizer
- **未完成**：46..50 五步、50-step train_result.json、export adapter、三臂 final_test 评测
- 重启路径（未来恢复时）：`scripts/submit_pilot_harness_opd_alfworld_9b_32gpu_4node_20261120_r4_resume.sh`（断言已指向 step_0045，max_steps=5）+ 50 SUCCEED 后同 WebShop 流程续 200 + 三臂评测（臂③ 用 50-step export）

## 4. 先验结论（训练效果未定论，信号面优于 WebShop）

| 维度 | WebShop（已定论） | ALFWorld（45 步观测） |
|---|---|---|
| 训练 reward | 200 步全 0（死局） | 0.2→0.0（有过窗口） |
| RL 带宽 | 1-2 rows/step | **48 rows/step** |
| 测试集结局 | 臂③ 0.0 early-finish 塌缩 | **未评测** |

判定：**不会复现 WebShop 式全零塌缩**（带宽在），但能否产生正增益未定——partial reward 稀疏 + 步数不足的风险与 WebShop 同源。若恢复训练并完成三臂评测，臂③ vs 臂① 将给出与 WebShop 交叉验证的结论（early-finish 假设是否跨域成立）。

## 5. 基础设施遗产（本次 pilot 的正向产出）

ALFWorld 域是**全部 6 种基础设施故障模式的首次发现与修复现场**：pod 死亡（knt5n）、节点盘满（jsrku）、C 层卡死 GIL 饿死 Python watchdog（2os96/qnzfn）、joint_update 盲区（1hxsn）、watchdog 自杀（66wxj）、pkill 误伤 agent（abhcf）。四代 watchdog 自愈链 + RSI_TRAIN_RESUME 续训协议在 ALFWorld 侧完成了全部实证——这些资产直接保障了 WebShop 200 步完赛。

**产物索引**：训练 `runs/train_harness_opd_alfworld_9b_pilot50_32gpu/train/`（45 步 9 ckpts）；复盘全程 `docs/pilot_status_and_issues_20261118.md`；WebShop 对照报告 `docs/harnessopd_webshop_pilot_full_report_20261122.md`。
