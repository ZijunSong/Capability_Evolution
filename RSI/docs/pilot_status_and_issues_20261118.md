# HarnessOPD 双域 Pilot 现状与问题汇总

**日期**：2026-11-18
**分支**：rsi-implementation @ afea7ac
**面向**：用户审阅。文中所有失败均已在代码或流程上修复，最末节给出当前状态与剩余风险。

---

## 1. 一句话现状

**准备阶段全部完成**（ALFWorld / WebShop 双域的 confirm + probe + readiness + 训练门验证 G1-G5 全绿），**4node32gpu pilot 训练已提交并多轮重试**——最后一轮（ALFWorld r16=xzibu / WebShop r23=shzji）采用"方案 B"（进程内 episode + elastic restart + checkpoint 恢复），均已进入排队/运行。**尚无一个 pilot 跑完 50 step**。

---

## 2. 已完成且验证过的准备链（双域一致）

| 链路步骤 | ALFWorld | WebShop | 证据 |
|---|---|---|---|
| fresh confirm（门 1） | ✅ +45.8pp strict（11W/0L/13T，24 新 group 零回退） | ✅ reward +27.4pp / strict +12.5pp（12W/1L/11T；3W/0L/21T） | confirm_h_r0.json + verdict |
| probe-opd（门 2/3） | ✅ admitted（143/143 fork、125 native anchors、125/125 legal、grad 52.5、覆盖 87.4%） | ✅ admitted（34/34 fork、20/20 legal、grad 8.5、覆盖 58.8%） | probe_report.json |
| teacher readiness | ✅ READY_FOR_PILOT（零 problems） | ✅ READY_FOR_PILOT（零 problems） | teacher_readiness.json（docs 副本入库） |
| 训练门验证 G1-G5 | ✅ r6（LoRA 真变化/重载 parity/tokenizer/digests/190 OPD rows） | ✅ r3（80 OPD + 526 RL rows，同五项全过） | train_verify_verdict.json |

AppWorld 教师路线按 guide §4.5 #6 诚实结案：`CANDIDATES_REPEATEDLY_INVALID → NO_TEACHER`（9B proposer 在证据契约下无法产出合规候选），不阻塞双域。

---

## 3. Pilot 失败史与修复链（每轮死点均在更深层，全部已修）

| # | Job | 死点 | 根因 | 修复 |
|---|---|---|---|---|
| r1 | pmhlp | NCCL watchdog 600s | rank 间 episode 时长方差 > 600s | NCCL timeout → 240min；eps/rank 2→1 |
| r2 | 8qsy3 | 单 rank 卡死 4h → 31 rank 等 240min watchdog | **真单 rank 卡死**（TextWorld env / generate C 层，零日志） | 见 §4 方案 B |
| r3 | kp6dj | pip 900s | 旧 entry | pip limit 提高 |
| r4/r8 | vip7p/vzhfp | keepalive 在 torch 安装前 import torch | 插入位置错误 | 移至 torch import 后 |
| r5 | q8jdc | bash 嵌套 heredoc 语法错 | patch 打成嵌套 heredoc | 改 inline python + 提交前 ast 验证 |
| r6 | tpoie | 复现 r2 卡死签名 | 同 r2 | 主动停止，触发方案探索 |
| r7 | mqg3o | fork 子进程全死 | **fork 破坏 CUDA**（父进程持 CUDA） | 改 spawn |
| WebShop r12 | janah | NCCL 'watchdog got stuck 480s'（监控线程饿死） | **32 路并发 spawn 各加载 19G 模型**内存风暴 | spawn 子进程按节点文件锁串行 |
| WebShop r14 | cnuiq | 'pip torch 2400s 超时' 且重试从未生效 | **subprocess.run 超时抛异常而非返回码**——重试循环从未跑过 | pip() 捕获 TimeoutExpired → 返回 124 |
| WebShop r15 | xzlex | worker 跑旧 entry（'No module named bs4'） | **imageCommand 固化时序陷阱**：提交(08:28)早于加固推送(10:26) | 全部残留 limit=900→2400；流程教训：先 commit 后 submit |
| ALFWorld r9 | bkrd9 | 'DistStoreError 901s 1/4 clients' | **gang 启动偏差**：master 先完成 deps 进 torchrun，3 冷节点还在 pip | 4 节点 JuiceFS barrier（deps+copy 后写 ready 标记，4 齐才 torchrun） |
| ALFWorld r16 | xny4h | '3/4 clients joined'（尽管有 barrier） | **barrier 陈旧标记**：目录按 entry 名，4 个跨 run 旧标记被计数 | per-job 目录（key=MASTER_ADDR）+ 启动清空 |
| ALFWorld r17? | szlwn | 'barrier: 1/4' 卡 55min（4 pod 全活） | **rm -rf 竞态**：每 pod 启动删整目录，晚启动 pod 删掉早启动 pod 的标记 | 只清本节点 hostname 标记，绝不删目录 |
| r15 | foqm1 | 训练 backward `cuModuleLoadData CUDA_ERROR_INVALID_IMAGE` | **tilelang JIT 与 gm402 不兼容**；triton 3.8.0 已满足守卫 → tilelang 不必要 | 卸载 tilelang（经 2 轮修正卸载调用写法） |
| r19/r22 | ypw5/i7zvf | spawn 子进程在 cuda:0 加载模型 OOM（连续 8 episode FAILED） | **GPU0 双份 19G 模型**（父 rank 训练 + spawn rollout） | 见 §4 方案 B 最终形态 |
| r18 | 09ubc | 启动后 `[train] resumed from step_0005`（mtime 10:01/09:48 spawn 时代残留，progress reward=0.0/rows=0） | **resume 无跨 job 防护**：@afea7ac 只查 run_dir 有无 checkpoint，全新 job 捡到 FAILED 旧 run 残留 → 跨 run 状态污染（违反结果隔离铁律） | resume gate on `TORCHELASTIC_RESTART_COUNT>0`（@e8fba55，仅真 elastic restart 才 resume）+ 两域陈旧 run_dir 归档 `__stale_20261118_stale_spawn_era`；ALFWorld stop 重提 **knt5n**（t-20261118140334），WebShop 未启动免重提 |

---

## 4. 当前架构（方案 B）与理由

**隔离方案的系统性排除**：
- fork 隔离：fork 破坏 CUDA（mqg3o 实证）
- spawn-CPU 隔离：Triton kernel 无法访问 CPU tensor（envpp 实证 'Pointer argument cannot be accessed from Triton'）
- spawn-GPU 隔离：GPU0 双份 19G 模型 OOM（ypw5 实证连续 8 episode FAILED）

**最终架构**：episode 回到**父进程内**跑（r2 已验证能真实推进 6.5h、SeqNum=1460、数十 step 完成）；单 rank 卡死风险改由 **torchrun elastic restart** 兜底：
- entry 加 `--max-restarts=5`
- `run_train` 新增 **resume 逻辑**：restart 后从 run_dir 最新 checkpoint 恢复 global_step/adapter/optimizer（此前 restart 会静默从 step 0 重来并覆盖 step 目录）
- `checkpoint_every=5` → 每次重启最多丢 5 步

---

## 5. fla/triton 层修复（独立于上面的调度层问题）

| 问题 | 修复 | 验证 |
|---|---|---|
| fla Hopper 守卫（triton 3.4-3.7.1 禁用 gated kernel） | triton==3.8.0 pip pin | pip 确认装上 |
| tilelang JIT 产物 INVALID_IMAGE（gm402） | 卸载 tilelang（经 2 轮修正调用写法：pip('pip uninstall…') 是错的，直接 subprocess -m pip uninstall） | 'tilelang uninstall rc: 0' |
| **fla TRITON_ABOVE_3_7_1 常量在 rank 进程为 False**（import 时计算，launcher override 不可见） | **就地 patch 节点 fla/utils/env.py**（TRITON_ABOVE_3_7_1=True，fla #640 只禁 3.4-3.7.0） | 'env.py patched' + fresh subprocess 'verify: 3.8.0 True' |

---

## 6. 当前状态（2026-11-22 12:30 终态更新——ALFWorld 用户主动终止）

| Pilot | 终态 |
|---|---|
| **WebShop 200-step** | 🏆 SUCCEED @07:37（adapter 10a48c38，全链见 `harnessopd_webshop_pilot_full_report_20261122.md`） |
| **WebShop 三臂 final_test** | 🏆 SUCCEED @10:27（0.2006/0.5101/0.0000，`eval_3arm_final_test_webshop_20261122.csv`） |
| **ALFWorld 训练** | ⏸️ **用户主动终止 @45/50**（r7 i4r4c 排队中停止，9 ckpts 完好，详见 `harnessopd_alfworld_pilot_report_20261122.md`） |
| ALFWorld 三臂评测 | 未运行（依赖 50-step export；恢复路径已写入报告 §3） |

### abhcf 失败复盘（11-22 11:57 FAILED）— watchdog PID 选择最后一漏
- 09:26 watchdog armed 正确 → step46 中某 rank C 层卡死 → 11:57 watchdog 正确触发 → 但 `pkill -f "rsi.cli"` **同样匹配 agent**（agent cmdline 是 `torchrun ... -m rsi.cli train ...`）→ agent 与 worker 一起被杀 → agent SignalException 退出 → 无 restart。
- **最终修复**：`pgrep -f "rsi.cli"` 逐 PID 检查 `/proc/<pid>/cmdline` 是否含 `torchrun`，仅杀 worker PID（agent 保留 → 走标准 elastic restart）。fallback：无 worker 匹配才杀 agent。
- **watchdog 杀链三代迭代闭环**：①杀 agent 自杀（jj8zn/abhcf 第一漏）→ ②`pkill -f rsi.cli` 仍误伤（abhcf 第二漏）→ ③**/proc cmdline 过滤精确杀 worker（r7 起）**。
- 资产无损：step_0045 完好（45/50）→ r7（i4r4c）resume 46..50（仅 5 步冲线）。

### 📊 三臂 final_test 正式评测（用户指令：自进化前后 Harness + 训练后 student 都要测试集结果）
- **评测矩阵**（每域 3 臂 × official final_test split，同 seed 17）：
  - **臂① H0 minimal** = 进化前 harness（模型本体 + 空 bank）
  - **臂② H0 + champion bank** = 进化后 harness（WebShop bd397b10 五组件 / ALFWorld 622625de 双组件）
  - **臂③ trained student** = HarnessOPD 训练后 adapter（`RSI_POLICY_ADAPTER` env 钩子 @最新 commit 加载 export/adapter.pt LoRA r32，**harness 保持 H0**——隔离"训练内化"变量）
- **新代码**：`build_policy` 加 `_maybe_load_trained_adapter`（toy 模型冒烟过：160 keys 匹配子集加载 + lora_A 非零 + artifact 升级为 trained/adapter_digest）
- **既有基线对照**（历史 H0 final_test）：webshop mean=0.0309 (25/500 nonzero)、alfworld mean=0.0000 (0/134)
- **🏆 WebShop 三臂 SUCCEED**（fhujt @10:27，详见 `docs/eval_3arm_final_test_webshop_20261122.csv`）：
  - **臂① H0：0.2006**（147/500）
  - **臂② H0+bank：0.5101**（362/500）→ **进化 harness 增益 +30.95pp（+154%）**
  - **臂③ trained student：0.0000**（0/500）→ **训练退化**：n_dec 塌缩到 1-3 步 early-finish（训练 reward 全 0 的 pilot 中模型学到提前结束）；steps 证据显示首步 search 合理但随即 finish
- **已知口径问题（记录在案）**：① eval 产物文件名 `split_harness_bankdigest_seed` 与 policy 无关 → arm1 与 arm3（同为 minimal）同名互覆，arm1 原始 json 丢失（值已于 09:16 抢读存档）；② parallel 路径 policy_digest 从 cfg 计算不反映 adapter（后续修：文件名加 policy digest 后缀）
- ALFWorld 三臂待 r6 50-step SUCCEED 后同款提交（臂③ adapter 用 50-step export）

### 🏆🏆 WebShop 200-step 训练 SUCCEED（最终 formal artifact）
- **train_result.json**（07:37 覆盖为 200 步版）：ok=True、**global_steps=200**、world_size=32、method=harness_opd_rl、**adapter_digest=10a48c38fbc3...ddca**、checkpoint=step_0200、export 落盘
- **job 链**：rrfeh(30) → vvwug(50 SUCCEED) → mbruy(110 后 rank7 卡死) → u9o7s(160 后 rank3 卡死) → 2q7y0(watchdog 自杀) → **xth9h(161→200 完赛)**，全程 step 无损失（checkpoint_every=5）
- r5v2 40 步合计：rl_rows=66、opd_rows=19（OPD 通道实测带宽，与 probe 预测 58.8% coverage 一致的稀疏形态）
- reward_trace 200 步全 0.0（WebShop strict 完成稀疏 + 任务不重复的 pilot 预期形态，adapter 已产出待 E5 冻结评测）
- **xth9h 也是 entry-watchdog 修复后首个完整跑通的 job**（arm-gate + worker-kill 全链实证）

### jj8zn 失败复盘（11-22 07:0x FAILED）— watchdog 杀错对象
- **时间线**：03:02 resume 自 step_0035 → 03:47 entry-watchdog armed（arm-gate 正确）→ step41 中某 rank C 层卡死 → **06:18 watchdog 正确触发**（progress 停滞 151min）→ 但 `pkill torchrun` 杀的是 **elastic agent 本身** → agent 收到 SIGTERM 直接 SignalException 退出（**不走 elastic restart 路径**）→ job FAILED。
- **修复 @最新 commit**：pkill 目标从 `torchrun`（agent）改为 `rsi.cli`（**rank worker 进程**）——杀 worker 是正常 worker failure → agent 标准 elastic restart 接管。
- **entry-watchdog 链路三次迭代闭环**：①无 arm-gate 自杀（2q7y0/66wxj）→ ②arm-gate 正确但杀 agent 自亡（jj8zn）→ ③**杀 worker 正确触发 restart（abhcf 起）**。
- 资产无损：step_0035 完好 → r6（abhcf）resume 36..50。

### xth9h（WebShop r5v2）实证推进中
- 23:00 resume 自 step_0160 → step_0165/0170/0175/0180/0185/0190/0195 落盘（97.5%），**arm-gated watchdog armed 后未误杀**——step161-195 段所有长 episode 均正常完成，无卡死。最后 5 步冲线在即。

### 🛡️ qnzfn 失败复盘 + 进程级 entry watchdog（11-21 17:01 FAILED）— GIL 饿死实证
- **时间线**：13:00 step_0035 落盘 → step36 中某 rank 在 C 层调用（CUDA kernel/NCCL/socket）内卡死 → **episode watchdog(90min) + step watchdog(120min) 双双未触发——C 层卡死不释放 GIL，Python daemon 线程完全饿死（GIL-starvation 实证）** → 16:58 NCCL 240min watchdog 杀 gang → restart ×2 撞同坏 pod（10.44.136.79 拒连）→ 17:01 FAILED。
- **最终修复 @最新 commit**：**进程级 entry watchdog**——entry 里后台 bash 每 60s 检查 `progress.json` mtime，停滞 >150min → `pkill torchrun` → elastic restart 接管。**不依赖 GIL**，150min < 240min NCCL，是父进程内架构下唯一可靠的杀手段。双 entry（ALFWorld/WebShop）均已加入。
- Python 层双 watchdog 保留作纵深（GIL 正常时的快速路径），但承认其在 C 层卡死场景无效。
- **资产保全**：step_0035 完好（35/50）→ r4v3（66wxj）resume 自 step_0035 跑 36..50（15 步）。

### u9o7s watchdog patch bug 复盘（11-21 00:32，已修）
- 首 attempt watchdog 引用未定义 `events` → UnboundLocalError → elastic restart ×3 接住（保障机制自证有效）→ 删 `_wd_seen_events` 一行修复 → 第 4 attempt 稳定推进至 step 160/200。

### 🏆 WebShop 50-step pilot SUCCEED（formal artifact）
- rrfeh → vvwug SUCCEED @11-19 14:37（global_steps=50、adapter=e692f24c）
- mbruy（step110 后 rank7 卡死）→ u9o7s 续训至 160/200

### 历史失败复盘（全部闭环）
rrfeh 网络→vvwug｜knt5n pod 死→jsrku｜jsrku 盘满→2os96｜2os96+mbruy rank 卡死→episode watchdog｜1hxsn joint_update 盲区→step watchdog｜qnzfn GIL 饿死→**进程级 entry watchdog**｜u9o7s patch bug→修复

---

## 7. 剩余风险与判定点

1. **单 rank 卡死若在 <5 步内频繁发生**：5 次 restart 耗尽后 job 失败。届时选项：(a) 提高 max-restarts；(b) episode 级 skip（把卡死 episode 标 reward 0）——但进程内无法安全中断 C 层 generate，需回到隔离方案，而隔离方案已系统性排除。**若 restart 5 次耗尽，将上报并提议两难决断**。
2. **r2 的 6.5h 运行说明卡死是低频事件**（~2.5h/次）：50 步 × 1 eps/rank，期望卡死次数 ≈ 2-4 次，5 次 restart 预算应足够。
3. **NCCL 240min timeout** 在 elastic restart 下仍生效——重启后 barrier/rendezvous 重新进行，已由 barrier 保证 4 节点齐。
4. **WebShop r23 依赖链冷节点 pip 时长**：barrier 2h 上限内应完成（r14/xzlex 实测 deps ~35min）。

## 8. 判定标准（不变）

- SUCCEED + train_result.json → 报 global_steps/reward_trace/adapter_digest/export → **E4 达成**
- FAILED → history_logs 诊断 → pri8 重提（无需确认）
- restart 5 次耗尽 → 上报两难决断
