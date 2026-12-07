# ALFWorld 27B · B1 回合探针与部分内化（finish_clear_pending 职责）

**日期**：2026-12-05
**依据文档**：`/mnt/songzijun/HarnessOPD_RSI_Code_and_Experiment_Plan_v2.md`（下称"计划 v2"）§4.2 / §4.4 / §5 / §7
**代码库**：`/mnt/songzijun/Capability_Evolution/RSI`
**本文记录**：ALFWorld 27B 的 B1 部分（拆职责探针）实验全流程；A 路线（全量再迭代）的在轨状态只在相关处引用，A 线细节见 `RSI_round_20261202_Code_Implementation.md`。

---

## 1. 实验目的（白话）

上一轮（HarnessOPD 1ep）已经证明：把外挂 Harness 里"进化出来的本事"通过训练塞进模型权重，比运行时一直挂着外挂更好（27B：训完 72.89% vs 挂外挂 69.16% vs 纯基座挂最简 harness 61.94%）。

本轮（计划 v2）想回答的新问题是：**能不能把外挂里的职责一块一块拆出来，一次训练内化一块，内化完一块就把外挂里对应的那块删掉**，最后交付"更聪明的模型 + 更小的外挂"。

B1 这一轮只拆**一个候选职责**：外挂里的"完成闸门"（CompletionGate，防止模型任务没做完就提前说 finish）按"决策依据"拆成互斥的两块：

- **finish_clear_pending（候选职责 q）**：光看公开对话就能断定"明显没做完"还提议 finish 的情形——比如一步有效操作都没做过就要 finish，或者上一步操作被环境明确拒绝（"nothing happens"之类）且状态没变化。这块依赖的信息全是公开的，理论上可以训进权重。
- **verify_other（保留在残余外挂里）**：其余情形沿用原来的"关键词放行 + 辅助模型核验 + 超限拦截"。

**探针要回答的问题（训练排产前最后一道证据）**：把候选职责 q 从运行时外挂里拿掉（residual bank）对比保留它（full bank，行为=原 champion），在同一批任务、同一初始化环境、同预算下配对完整跑回合，q 的存在到底带来多少成功率收益、多少 verifier 开销。收益可解释、提示可公开投影、教师通道可验证 → 该职责进入三臂训练队列；否则记录负结果和逐局取证。

## 2. 固定身份（防串味清单）

| 身份 | 值 | 出处 |
|---|---|---|
| 轮首模型 M_0 | 基座 27B（**无 adapter**），policy_digest 前缀 `944c658d` | 历史 minimal eval 61.94±1.49 三种子复核一致 |
| 完整运行时 E_1 | M_0 + champion bank，bank digest `7e1ee5ec…` | `runs/e1_alfworld_27b_r5/evolve/champion.json`（指向 `candidates/83ae9fdf…/bank`），历史 formal 同源 |
| 残余外挂 R | `banks/round_20261202/round_b1_residual`，digest `60495c0c…`，OWNER_MODE=residual | 12-02 编译产物，本次本地加载复核 |
| R+q（运行时 q） | `banks/round_20261202/round_b1_full`，digest `a8107d83…`，OWNER_MODE=both（两个范围都逐字委托 champion 原逻辑） | 同上 |
| 教师提示 bank | `banks/round_20261202/round_b1_overlay`（训练阶段才用，本探针不跑） | 同上 |
| 冻结面板 | `data/splits/round_20261202_alfworld_split.json`（digest fe6d3b76…），probe_dev=32 题（smoke）、decision_dev=96 题（formal），manifest 顺序与 `runs/round_20261202/panels/round_20261202_panels.json` 逐位一致（已核对） | 12-03 冻结 |
| 评测配置 | `configs/rsi_alfworld_react_27b_v3.yaml` 派生，split_manifest 换成上者，采样 temperature=1.0 / max_actions=100 / max_extra_llm_calls=2 | 历史 27B eval 同模板 |
| 评测种子 | smoke=42；formal=42/123（计划 v2 §2.1：A 与 B 的 decision 默认 seeds 42/123） | 计划 v2 |

## 3. 预登记（发车前冻结的判定规则）

- **主指标**：官方 `task_success`，按 (task, seed) 配对，读数 = full − residual。
- **训练进入规则**：两种子配对方向一致（42 与 123 的 Δ 同号）**且**合并 Δ ≥ 0，**且**开销无病态放大（finish-block 次数、n_commands 分布无爆炸式增长）→ `finish_clear_pending` 有资格排 B1 三臂训练；否则按"负结果 + 逐局取证"记录，B1 改选其他候选或收线。
- **parity 门（仅 smoke）**：champion 臂与 full 臂必须在每个任务上**逐字节等值**（value/won/final_reward/n_commands/n_decisions/动作序列全等）且 component_errors 全空——因为 full 的委托逻辑是逐字拷贝 + 相同状态初始化 + 相同每局 RNG 流，不等=有东西被静默吞掉，烟测直接判死。
- **身份门（所有臂）**：每个任务的 policy_digest 必须等于基座（`944c658d` 前缀）；任务集合必须与冻结面板完全一致（expected_task_ids 硬门 + 面板集校验双保险）。

## 4. 计量口径（如实记录的盲区）

- gate 的辅助核验"YES 放行"路径**不产生任何事件**，所以从评测 JSON 里能看到的辅助核验次数是**下界**（"Auxiliary verification indicates task is not complete." 拦截原因可见，YES 放行不可见）。
- eval JSON 的 `extra_llm_calls` 统计的是轨迹事件级调用（shadow/teacher 类），**不含**组件 `call_model` 的计量——报告里记录但不作为 verifier 开销读数。
- 每个决策点上 `capability_applies` 的触发密度是训练侧（教师）口径的仪器，本回合探针只报局级结果；单步机制 replay 按计划 §4.4 另行安排。

## 5. 执行记录（迭代追加）

### 迭代 1（2026-12-05，探针基建落盘 + smoke 发车）

**在轨背景**：27B×ALFWorld A 线进化 formal r4（chqvl，07:29 上车）健康在跑（OOM 修复 e35be24 后重提）；B1 探针与其无信息依赖（探针用第一代 champion H_C 和轮首基座 M_0，不依赖 chqvl 产物），队列并行提交。

**新增代码**（commit 待记）：
- `scripts/run_round_b1_probe.py`：探针 driver+collector。对每个 (臂, 种子) 调 `run_eval(harness='bank')`，收集 per-task 明细，产出 `episode_probe.jsonl` + `paired_probe_report.json`（含指纹、配对统计、bad_to_good/good_to_bad、parity 判定、开销直方图、计量盲区声明）。
- `scripts/entry_round_b1_probe_27B_8gpu_20261205_r1.sh`：作业入口（依赖链→模型预拷→运行时配置→三/两臂评测→报告落盘），driver 与依赖链脚本先拷 /tmp 再跑（免疫任务中共享盘被改），sha256 记录进产物目录。
- `scripts/submit_round_b1_probe_27B_8gpu_20261205_r1.sh`：提交包装（队列 2334、优先级 5、8 卡单节点、失败 P2 告警）。

**发车前本地验证**（全部通过）：
1. 三 bank 真实加载：residual/full/champion 全过，OWNER_MODE 编译期常量正确（residual/both），`CAPABILITY_ID`/`capability_applies`/`finish_owner` 模块级在位；champion digest `7e1ee5ec…` 与 champion.json 及历史 formal 完全一致。
2. 权威 manifest 下 `probe_dev`/`decision_dev` 角色解析：TaskResolver 以 authoritative 模式构建成功；manifest 与 panels JSON 的 task_ids **逐位一致**（32/32、96/96），smoke 的 16 题截断子集与 expected_task_ids 硬门自洽。
3. collector 逻辑合成数据干跑：配对统计、parity 损坏检出（翻一个 value 即 FAIL）、block 原因直方图全部正确。
4. `champion.json` 指针核对：bank_dir=候选 83ae9fdf 的 bank 目录，digest=7e1ee5ec。

**smoke 配置**：probe_dev 前 16 题 × seed 42 × 三臂（residual/full/champion），预期 ~48 局，27B 8 卡并行。formal 配置：decision_dev 96 题 × seeds 42/123 × 两臂（parity 在 smoke 已立，formal 不再跑 champion 臂）。

**smoke 作业**：见提交记录（rsi-roundb1-probe-smoke-alfworld-27b-8gpu-20261205-r1）。

### 迭代 2（2026-12-05 中午，smoke 在轨；§5.2 sampled_teacher_gap 训练侧实现落盘）

smoke 2ohrm 在轨期间（监视器后台轮询），把计划 v2 §5.2 要求的 B/C 臂教师目标（`sampled_teacher_gap` 显式模式）实现在训练侧——这是 B1 三臂训练的公共关键路径，与探针结果无关、必须先就位。

**先核 lp_ref 语义（计划 §5.2 明确要求的核对项，结论=无需新增字段）**：rollout 行为分数 `old_logprobs` 来自 `providers/tiny_hf.py` 采样路径第 432 行——**对原始 step logits 做全词表 log_softmax**，top_p 只影响采到哪个 token、不参与打分分布；教师打分 `teacher_force_logprobs`（同文件第 463 行）用**完全相同的约定**。两者都是"采样前原始 logits 全词表 log_softmax"，不存在 top-p/top-k 重整化分布 → `lp_ref` 直接读 `row.old_logprobs`，CISPO ratio 也照旧读行为字段。已在代码注释与测试文件头记录此核对结论。

**实现落点**（§5.2 公式逐条对应）：
- `opd/advantage.py`：新增 `sampled_teacher_gap_vector`（d_j = clip(lp_Tj − lp_ref, ±2) × 共同有效 mask）与 `cispo_sampled_teacher_gap_row_loss`（L_H(j) = −(1/D_global)·g_i·Σ_{共同有效 token} w_it·d_j·new_lp / |共同有效|——**分母用共同有效 token 数，与 legacy 配对项的"全部动作 token"分母不同**，这是 §5.2"Action 内只对共同有效 token 取均值"的逐字实现）。
- `training/hf_reference.py`：后端新增 `auxiliary_mode`（`paired_differential`=legacy 默认 / `sampled_teacher_gap`）与 `train_arm`（A/B/C）；backward 的 aux 块按模式分流——**B 臂消费 plain（min 教师）侧、C 臂消费 guided（q 教师）侧**，两教师分数在同一门控集合上都已采集（collector 双前缀打分既有），B/C 共享同一共同 mask、同一 D_global；新增诊断 `q_gap_raw_mean`（lp_Tq − lp_Tmin 原始均值）与 `n_nonzero_q_gap_rows`（§5.2 要求日志化的 q 差值）。
- `training/service.py`：`_resolve_round_plan` 解析 `auxiliary_mode` + `harness_plan.train_arm` + `harness_plan.teacher_base_bank`（可选，B2 式"min 教师=空 bank"覆写；B1 不设=min=学生自身残余视图）；校验链=模式无 plan 拒 / train_arm 在 legacy 模式下拒 / A 臂 aux_weight≠0 拒 / B、C 臂 aux_weight≤0 拒 / teacher_base_bank 在 legacy 模式下拒；**harness_plan + panel_workers≥2 拒**（并行 collector 无 harness_plan 接线，池模式会静默产出无配对无门控行）。run manifest 身份锁新增 auxiliary_mode/train_arm/teacher_plain_bank_digest 三字段。
- collector：`teacher_plain_bank` 参数（仅影响配对渲染的 plain 侧）。
- 漏斗补齐：`funnel_n_decisions`（全局 all-reduce 第 13 槽）、`funnel_n_common_valid_pairs`、`optimizer_updates_with_aux`（累计"合并 backward 真带 L_H 的真实 optimizer step 数"）；§5.2 漏斗链其余环节已有——n_trigger=`funnel_n_trigger`、n_teacher_inputs_differ=`funnel_n_views_differ`、n_nonzero_q_gap_pairs=`funnel_n_nonzero_trigger_pairs`（sampled 模式下 guided 侧即 q 教师，g≠p 即 q 差非零）、n_aux_rows_used=`rl_metrics.n_aux_rows`。
- `config.py`：KNOWN_TRAINING_KEYS 注册 `auxiliary_mode`（军规②）。

**A 臂形态说明**：三臂共用同一 actor 运行时（harness_plan.student_bank=残余 R），A 臂 = 同 plan + `aux_weight: 0.0`（outcome-only，aux 块天然跳过；collector 教师打分照跑，代价可接受）。B1 的 min 教师 = 残余 R（学生自身运行时视图），q 教师 = 残余 + overlay 提示，与计划 §5.2"min 与 min+q"一致。

**回归测试**：新增 `tests/unit/test_sampled_teacher_gap.py` 18 用例（向量 clamp/mask、行损失逐字参考值、共同有效分母 vs legacy 分母的差异钉死、B/C/legacy 三侧消费钉死 via d_bank_abs_mean、q 差诊断、arm A outcome-only、构造校验、plan 校验全链）+ 相邻五套件 51 用例全绿。

### 迭代 3（2026-12-05 13:06，smoke 实质全绿终判 + formal 发车）

**smoke（2ohrm，完成，runTime 2739s ≈ 45.6min）实质核验（succeed≠有效 军规逐条过）**：

| 项 | 读数 | 判定 |
|---|---|---|
| parity 门（champion≡full 逐字节） | 16/16 对全等，mismatches 空，**verdict=PASS** | ✅ |
| 身份门 | 48 记录=3臂×16题×s42；policy_digest 全部 `944c658d`（M_0）；component_errors 零非空；覆盖=预期 16 题集 | ✅ |
| residual 臂 | 8/16 = 50.0% | — |
| full 臂 | 12/16 = 75.0% | — |
| champion 臂 | 12/16 = 75.0%（与 full 完全一致） | ✅ |
| 配对 Δ（full−residual） | **+25.0pp**，4 bad→good，**0 good→bad**，12 平 | — |
| 开销 | n_commands_mean 25.69（full）vs 20.38（residual）；median 24 vs 13——q 拦截后继续干活多花命令，无爆炸（预算 100） | 无病态 |
| 拦截证据 | full/champion `finish_block_reason_hist` = "Auxiliary verification indicates task is not complete." ×4；residual 零拦截 | 机制边界干净 |

**机制读数（白话）**：翻赢的 4 局全是"残余外挂放行了过早 finish、full 外挂把它拦下来让模型继续做"的形态——被拦原因全部走辅助核验路径（这 4 局属于 clear_pending 互斥范围之外、但被 residual 也放行的情形，方向与职责拆分假设一致）；残余臂输的 8 局里 4 局正好就是这 4 局。cmd_delta（8/18/18/1）= 被拦后多花的有效操作。

**注意**：+25.0pp 是 smoke 16 题小面板的读数，**不进入正式结论**——正式判定以 decision_dev 96 题 × 两种子（42/123）的预登记规则（两种子 Δ 同号 + 合并 Δ≥0 + 开销无病态放大）为准。

**formal 发车**：t-**20261205130638-ztaxk**（13:06 提交，队列 2334、优先级 5、8 卡，decision_dev 96t × seeds 42/123 × 两臂 = 384 局，预计 ~6h 级）。产出目录 `runs/round_b1_probe_27b_formal_r1/`。监视器盯 ztaxk + chqvl 双车。

### 迭代 2b（12-05 中午，训练侧补线：池模式守卫精确化 + B1 模板预接线，commit 4c7aeda）

- 守卫位置修正：harness_plan 禁池模式的拒绝移入 `panel_workers>=2` 分支内部——原先在 panel_workers 读取处判定会**误伤 torchrun 分布式合法运行**（1ep 27B 母配置就带 panel_workers: 8，但分布式路径根本不进池分支）。
- B1 训练模板 `configs/round_20261202/alfworld_27b_roundB1.yaml` 预接线：`auxiliary_mode: sampled_teacher_gap` + `harness_plan.train_arm: ROUND_TRAIN_ARM` 占位（模板默认 C 臂；入口派生 A=aux_weight 0.0 / B）；dump 目录迁出旧 1ep 产物目录改 `ROUND_DUMP_ROOT` 占位（否则 B1 行会追加进旧 run 的 decisions/rows——provenance 混装）。C 臂与 A 臂的 `_resolve_round_plan` 解析已用真实 B1 bank 端到端验证。

### 迭代 4（2026-12-05 15:1x，formal 终判读：GREEN——finish_clear_pending 进入三臂训练）

**formal（ztaxk，完成，runTime 7273s ≈ 2h01m，远快于 ~6h 估算——先核四格满额排除早死）**：eval_table 四 (臂,种子) 格全满，各 n=96（384 局完整），非截断运行。

**逐条实质核验（succeed≠有效 军规）**：

| 项 | 读数 | 判定 |
|---|---|---|
| residual s42 | 48/96 = 50.0% | — |
| full s42 | 51/96 = 53.12% | — |
| residual s123 | 48/96 = 50.0% | — |
| full s123 | 49/96 = 51.04% | — |
| 配对 Δ s42 | **+3.125pp**，3 bad→good，0 good→bad | 同号 ✅ |
| 配对 Δ s123 | **+1.042pp**，1 bad→good，0 good→bad | 同号 ✅ |
| 合并 | **+2.083pp**（192 对，4 胜 0 负） | ≥0 ✅ |
| 开销 | full cmd_mean 27.41 / median 20 vs residual 22.47 / 16（预算 100，无爆炸） | 无病态 ✅ |
| 拦截 | 40 次全在 full 臂（"Auxiliary verification indicates task is not complete." ×34 + "Task completion not confirmed in observations…" ×6），residual **零拦截** | 机制边界干净 ✅ |
| 身份门 | 384 记录 policy_digest 全 `944c658d`；component_errors 全空；四格任务集与冻结 decision_dev 96 题面板**逐位匹配**；bank_digest 全 192+192 无漂移（full=a8107d83、residual=60495c0c） | ✅ |
| parity | formal 不重跑（smoke 已立 champion≡full 逐字节 PASS，report 如实标 NOT_RUN） | ✅（按设计） |

**预登记规则判定**：两种子 Δ 同号 ✓ 且合并 Δ≥0 ✓ 且开销无病态放大 ✓ → **GREEN：`finish_clear_pending` 有资格进入 B1 三臂训练**。

**机制读数（白话）**：4 翻赢局（s42 三局 + s123 一局）全是"残余外挂放行了过早 finish、full 外挂的闸门把它拦下来让模型继续做"——被拦后多花 4~20 个有效命令把任务做完；0 个反例（full 从未把本来能赢的局拦输）。绝对量比 smoke 的 +25pp 小（16 题 smoke 面板偏巧富集了可翻局），但方向一致、两种子一致、零回退——与"职责拆分假设"吻合。

**下一步（按预登记进入训练排产）**：B1 三臂训练发车准备——从预接线模板 `configs/round_20261202/alfworld_27b_roundB1.yaml` 派生 A/B/C 三臂配置（A=aux_weight 0.0+train_arm A；B=train_arm B 消费 min 教师=残余视图；C=模板默认 train_arm C 消费 q 教师），smoke 先行（军规：先烟测完美再正式）。

### 迭代 5（2026-12-05 15:4x，B1 三臂训练发车链落盘：prepare-launch --arm 派生 + 三臂 train-only 入口 + submit）

探针 GREEN 后按预登记进入训练排产。三臂定义（计划 v2 §5.1，全部从残余 R 环境 rollout、同轮首、同任务/种子/预算）：**A=outcome-only**（aux_weight 0.0，aux 块整块跳过，验收项=必须零 aux 信号）、**B=min 教师差分**（消费 plain 侧=min=学生自身残余视图，B1 不设 teacher_base_bank）、**C=q 教师差分**（消费 guided 侧=残余+overlay，模板默认）。三臂共用冻结 42 批调度（B1 吃 0..20 段，16 rank×1 局=16 局/批）、seed 17、lr 2e-6、21 步。

**落点**：
- `run_round_pipeline.py prepare-launch` 扩展 `--arm A|B|C`（解析 ROUND_TRAIN_ARM、A 臂强制 aux_weight 0.0、每臂独立 campaign_id `round_b1_27b_20261202_r1_arm{a,b,c}` 产物目录互不污染）+ `--smoke`（预算缩到 --batches、cid 加 `_smoke_`）+ `ROUND_DUMP_ROOT` 占位符（前缀替换，dump 落每臂自己的 runs 目录）。identity 记 train_arm/smoke/campaign_id。
- **六个 launch 配置已派生**（runs/round_20261202/launch/alfworld_27b_roundB1_{smoke_,}arm{a,b,c}.yaml），identity：train_bank=60495c0c（residual）、overlay_bank=a99e6e7b（overlay 实测摘要，首记录）、schedule sha 1690777e。
- `scripts/entry_round_b1train_27B_16gpu_20261205_r1.sh`：从 §6.6 round-train 入口派生的**三臂 train-only 入口**（formal=每臂一个 job 传 ROUND_ARM；smoke=单 job 循环 A→B→C 各 3 批）。STAGE 4 断言三臂化（auxiliary_mode/train_arm/aux_weight 按臂/无 init_adapter/无 teacher_base_bank/dump 已解析）；STAGE 7 train-health 臂感知——**A 必须零 aux 信号**（outcome-only 路由验收，计划 §6 行 5）、**B 必须 d_bank 非零且 aux_uses_min_teacher==1**、**C 必须 q_gap 非零过消费门**、B/C 必须 optimizer_updates_with_aux≥1；pytest 门加 test_sampled_teacher_gap.py。torchrun 分布式路径原生支持 harness_plan（pool 拒卫不触发，panel_workers: 8 合法）。
- `scripts/submit_round_b1train_alfworld27B_16gpu_20261205_r1.sh`：2 节点×8 卡、队列 2334、优先级 5、retry 5（RSI_TRAIN_RESUME=1 + train_valid 幂等使重试续跑）、image=songzijun-cto:3050749（与 A 线进化/WebShop round-train 血统同镜像，军规㉓）。

**发车前本地验证（全过）**：bash -n ×2；六配置 STAGE 4 断言逐条过；`_resolve_round_plan` 正确签名下六配置全解析为 sampled_teacher_gap+正确臂+CLI bank digest 交叉校验过+teacher_plain_bank=None（残余视图）；回归 73 用例绿（sampled_teacher_gap 18+相邻 55）。验证中揪出一个测试写法错误（_resolve_round_plan 参数顺序传反导致假阴性——service 本身无错，教训=离线调用 service 内部函数先核签名）。

**smoke 判定预期**：3 批×16 局=48 局/臂；STAGE 7 需 n_trigger>0（finish_clear_pending 触发=过早 finish 决策）+B/C 真实 aux 更新。若触发稀疏→按 §5.3 从预登记 smoke 前缀补技术验证。

### 迭代 6（2026-12-05 傍晚，smoke 首车失败验尸 + 修复重提）

**smoke c2hrg = 失败（runTime 11485s ≈ 3h11m）**。死因（rc=1 崩溃形态，pod 日志完整保留）：

```
rsi.contracts.errors.ProtocolViolation: episode schedule missing: /tmp/runs/round_20261202/schedule/episode_schedule.jsonl
```

**根因**：prepare-launch 把 `--schedule` 的**相对路径**原样写进 launch 配置；训练进程在 /tmp 运行时拷贝上按 `resolve_path` 规则解析相对路径——该规则只在 config 目录名为 `configs` 时才解析到 RSI_ROOT，否则按配置文件所在目录（/tmp）拼 → /tmp/runs/... 不存在全 rank 崩溃。**与 A 线"进化配置必须放 configs/ 顶层"军规同源**（同一 resolve_path 契约的另一半）。银行路径没炸是另一条解析链（load_bank_ref 内部对相对 ref 按 RSI_ROOT 解析）——同一配置里两套路径语义不对称，正是这次事故的隐蔽处。

**耗时解释**：确定性失败 × 平台 retry 5 次（每次重跑依赖链+pytest+模型拷贝 ~40min 再死同点）≈ 3h——军规㉔"平台重试反复重跑确定性失败"再次实证。

**修复**：
1. 六个 launch 配置以**绝对路径**重派生（--bank/--overlay/--schedule 全绝对，--force 覆写，identity 重算）。
2. 入口 STAGE 4 加守卫断言：episode_schedule 必须 isabs+isfile、两个 bank ref 必须 isabs、dump/rows 目录必须 isabs——把"相对 ref 进 /tmp 拷贝"这一类错误在发车前拦死。
3. 失败尝试残留产物（smoke_arma/train/round_manifest.json）归档 `_archive_roundb1_smoke_arma_schedule_missing_20261205/`。

**重提**：t-**20261205185237-gotdd**（18:52，smoke 三臂循环，配置已重验：STAGE 4 逐字块全过 + resolver 六配置全过）。

### 迭代 7（2026-12-05 深夜，smoke r2 验尸：教师打分失败行炸行契约——修复重提 r3）

**smoke gotdd = 失败（runTime 12837s ≈ 3h34m，同为确定性失败 × retry 形态）**。死因（真实契约违例，非基建）：

```
ProtocolViolation: PolicyGradientRowV2 680274b1…: token-vector length mismatch
(action=467, {'teacher_logprobs_on_student': 0}) — min() truncation is forbidden
```

**根因链**：`score_decision_pair` 的契约是"任一前缀打分失败→返回**空向量**+失败状态，**调用方**负责把该行的 aux 贡献零化（outcome RL 行保持有效）"（docstring 明文）。但 collector 的行构建把空向量**原样嵌入**行里，而行 schema 要求 guided 向量在**每行**上都是 action 长——~700 个决策里 2 个打分失败（action=467 / 27），行校验拒绝即全 rank 崩。1ep 母运行从未触发此路径=当时零打分失败；B1 overlay bank 首次把失败路径带进 harness_plan 分布式训练。plan §5.2 明文要求"渲染/打分无效……分别计数"——此前无任何计数与可见性。

**修复**（行契约内自洽，不改 schema）：
- `collector.py`：新 `materialize_teacher_fields(score, student_lp, ok)`——非 ok（含 status ok 但长度不符）→ 零 logprob 向量 + 全零 valid mask；ok → 原样透传。失败行 validate 通过、`has_valid_pair()`（status=="ok" 门）把行挡在所有 aux 块外、outcome 项原样回放——与 docstring 契约逐字一致。每失败打一行可见性日志（含失败类型 `teacher_scoring_failed:XXX`，前 8 条），这是本次取证缺的失败形态信息。
- `RolloutBatch.teacher_score_failures` 计数 + service 分布式/遥测接线（rank_metrics.jsonl 新键）——落实 §5.2"打分无效分别计数"。
- 回归测试 `tests/unit/test_teacher_score_failure_rows.py` 6 用例（零填形态、validate 过、aux 排除、ok 透传、长度不符按失败处理、outcome 保留）；相关 46 用例全绿。

**r2 残留归档**：`_archive_roundb1_smoke_arma_r2_badteacherrows_20261205/`（含旧代码写的 dump/decisions+rows——resume 重放旧毒行会原地复死，必须归档）。

**重提**：t-**20261205224218-kgrld**（22:42，r3）。

### 迭代 8（2026-12-06 上午，smoke r3 三臂全绿终判 → 三臂 formal 发车）

**smoke r3（kgrld，完成，runTime 4478s ≈ 75min）实质核验（succeed≠有效 军规逐条过）**——r2 的修复全部按设计生效：

| 项 | 读数 | 判定 |
|---|---|---|
| 三臂 train_result | ok=True ×3，step_0003 落盘，export 齐 | ✅ |
| 身份锁 ×3 | role=B1、auxiliary_mode=sampled_teacher_gap、train_arm=A/B/C 各臂正确、round_start_snapshot=empty、teacher_mode=frozen_round_start | ✅ |
| **步 0 三臂逐位同步** | 236 决策 / 236 trigger / 178 有效对 / 58 失败 / reward 0.6875 三臂完全一致（更新前同策略同种子） | ✅ 三臂同步设计实证 |
| 漏斗全链 | n_decisions=n_trigger（100% 触发）→ views_differ=nonzero=validpairs（对内全员非零 bank 效应）→ B/C 每步 1 次 aux 更新 | ✅ |
| **A 臂 outcome-only** | optimizer_updates_with_aux 三步全 0（aux 块整块跳过） | ✅ |
| **B 臂 min 路由** | aux_entered_backward=1.0、**aux_uses_min_teacher=1.0**、d_bank_abs_mean=0.0019 非零 | ✅ |
| **C 臂 q 教师** | d_bank_abs_mean=0.019/0.038 非零、q_gap_raw_mean=−0.0078≠0 | ✅ |
| 奖励/基建 | 每步 reward_mean 0.44~0.69 无塌缩；infra episodes 全 0 | ✅ |
| 教师打分失败 | 计数入 rank_metrics（teacher_score_failures 新键）；可见性行给出失败类型 | ✅（r2 缺的形态信息到手） |

**失败形态定性（r2 验尸要的答案）**：全部失败都是 `prefix_build_failed:public_context_changed`——§5.1 preserves_public_context 契约在工作：引导侧加 hint 后若把公开历史事件挤出渲染窗，整对判废。每步失败 58~175 次（失败率 25~40%/步，随轮次上下文变长而升），**不是基建病而是契约内行为**：配对判废→aux 归零→outcome 行保留，有效对覆盖率仍 60~75%，每步真实 aux 信号入 backward。口径教训：teacher_score_failures 在 rank_metrics 是每秩每步行，此前把 3 步累计（389）对单步决策数（432）比得出 90% 的假读数——漏斗计数器（metrics_global）是**每步口径**，跨步对数必须先按步切齐。

**三臂 formal 发车**：配额 APPLIED=896 LEFT=0（满载），三车按队列调度排队起跑；retry 5 + RSI_TRAIN_RESUME=1 + train_valid 幂等使重试续跑。每臂 21 批，冻结调度 0..20 段。产物目录 `runs/round_b1_27b_20261202_r1_arm{a,b,c}/`。三个 job：**A=t-20261206083628-ilp0y、B=t-20261206083629-rfqct、C=t-20261206083631-ht2jj**（08:36 提交）。

**提交附记**：本节内容随 8dc0e86 入库（该 commit message 归属 9B 线验尸，27B 迭代 8 为并行会话捎带；正式发车 job ID 由本附记补记）。另：并行 9B 线在 hf_reference.py backward 加了 empty_cache OOM 防护（其 48 用例验证），27B formal pod 晚于该改动落盘，按当前工作树部署——对 27B 为保护性变化（27B 大模型 backward 同样有 autotune OOM 风险），接受并在 provenance 里如实记录。

### 迭代 9（2026-12-06 下午，三臂 formal 训练全绿终判读——B1 训练阶段收口）

三臂并行起跑（配额释放，非排队串行），全部 完成，STAGE 7 臂感知断言逐臂过 + 离线逐条实质核验：

| 臂 | job | runTime | 步 | aux 路由验收 | 关键读数 |
|---|---|---|---|---|---|
| **A outcome-only** | ilp0y | 5h18m | 21/21 ok | **三重全零**：aux_entered_backward ×21=0、n_aux_rows 合计 0、aux_loss 全零 | reward 0.375~0.8125（均值 0.634）；export policy `a0d3612e…` |
| **B min 教师** | rfqct | 3h19m | 21/21 ok | **21 步全 aux_uses_min_teacher=1.0**（min 路由零漂移） | d_bank 0.0019~0.0688 非零；aux_updates=21 |
| **C q 教师** | ht2jj | 2h15m | 21/21 ok | **21 步全 aux_entered_backward=1.0**，消费 guided 侧（min=0） | d_bank 0.019~0.052、q_gap −0.008~+0.018 真实变化；**n_aux_gate_blocked=0 ×21**（能力门零误拦）；export policy `02956416…` |

**三臂共同身份锁**（三份 round_manifest 逐字段核）：role=B1、batch_start=0、seed=17、teacher=frozen_round_start、round_start_snapshot=empty、无 init_adapter、student_bank=残余 60495c0c、overlay=a99e6e7b、capability=finish_clear_pending、policy_digest=944c658d（M_0）、sampled_teacher_gap、aux_capability_gated=true。

**健康共性**：三臂 infra episodes 全 0、零 skip_reason（无零信号步）、CISPO 稳定（extreme_log_ratio≈0、ratio_clip≤0.6%）、grad_norm 1.0~3.6 无爆炸、reward 无塌缩、export 全部父身份=M_0、61.8M 可训参数（LoRA r32 α64）。

**运维读数**：三车并行时资源竞争拉长尾车（A 5h18m vs C 2h15m，步速 14.8min vs 6.4min）——wall-clock 上三臂并行仍优于串行（5.3h vs 10.7h），但后续同类排产可错峰提交减小方差。formal 日志与 smoke 日志共用文件名（入口硬编码日期），smoke 日志被覆盖——产物本体在各自 train/ 目录不受影响，教训记为"入口日志名应含 mode 前缀"。

**下一步（计划 v2 §5.1 后续段）**：三臂 adapter 产物评测——设计以 1ep 三臂线先例（adapter 评测 69~73 min/seed）与冻结 decision_dev 面板为底，比较三臂对 finish_clear_pending 的内化程度与残余外挂的相性；评测链单独触发（不自动打 final），设计定稿后再发车。

### 迭代 10（2026-12-06 下午，三臂 adapter 开发评测链落盘 + smoke 发车）

计划 §7.1/§7.2 预登记的开发验收矩阵落成评测链。四格同任务/同种子/同官方 scorer：

| 格 | 部署 | 回答的问题（§7.1） | 晋级阈值 |
|---|---|---|---|
| **A_R** | A 臂 adapter + 残余 R | 训练配方总价值的基线 | — |
| **B_R** | B 臂 adapter + 残余 R | min 教师配方 | — |
| **C_R** | C 臂 adapter + 残余 R | q 教师配方 | C−B≥+2.0pp、C−A≥0 |
| **C_E** | C 臂 adapter + 完整 E_1 | 训后运行时 q 的残余价值 | 上界 < +2.0pp（可替代性） |
| (M_parent,E) | M_0 + 完整运行时（**复用探针 formal full 臂产物**，身份重门） | 剪除后能否交付 | C_R−(M_parent,E)≥−2.0pp |

**落点**：
- `scripts/run_round_b1_adapteval.py`（探针 driver 的姊妹件，探针 driver 本身语义已钉死不动）：每格经 `run_eval(expected_policy_digest=臂 eval-worker 身份（sha256(base|adapter_digest) 工厂公式面，见迭代 11 勘误）, expected_bank_digest=冻结 bank digest, expected_task_ids=面板集)` 三重硬身份门；adapter 经 `RSI_POLICY_ADAPTER` env 注入（factory 严格加载=每 wrapped 模块双键全查）；配对统计+**10k 固定种子 paired bootstrap（seed 20261206）95% 双侧区间**；身份门=逐任务 policy 前缀+component_errors 空+覆盖精确。
- `scripts/entry_round_b1_adapteval_27B_8gpu_20261206_r1.sh`：探针入口 fork（同一依赖链/模型预拷/运行时配置构造），STAGE 3 改为**三臂 adapter 身份预检**（policy_artifact parent=M_0+adapter.pt 在位，烧评测前 fail-loud）。
- `scripts/submit_round_b1_adapteval_27B_8gpu_20261206_r1.sh`：8 卡单节点、队列 2334、优先级 5、retry 3。

**身份事实**（导出实测）：A policy `a0d3612e…` / B `29402e8b…` / C `02956416…`，adapter digest e5b1f5dd/c7648503/905cf2b7，父身份全部 944c658d（M_0）；bank digest 冻结复核 residual 60495c0c / full a8107d83（经 eval 链 resolve_bank 实测，非 manifest 静态字段——digest 是加载时计算的，第一版读 manifest 键为空被离线干跑揪出）。

**离线验证全过**：bash -n ×2、driver 编译、三臂身份链+bank digest+baseline 复用门（192 行=96×2 种子，policy/bank/component_errors 重门）+配对/bootstrap 单元自检（合成 55% 胜率 → mean 57.29pp ∈ CI[47.9,66.7]；全平局退化 → CI[0,0]）。**smoke 设计**：probe_dev 16 题 × seed 42 × 4 格 = 64 局（baseline 复用只在 formal 加载——probe_dev 面板与 decision_dev 产物不匹配属预期，smoke 只验接线，跑 C−B/C−A 两对比）。

**smoke 发车**：见提交记录（rsi-b1adapteval-smoke-alfworld27b-8gpu-20261206-r1）。

### （后续迭代在此追加）

### 迭代 11（2026-12-06 傍晚，smoke r1（qz5tb）验尸：eval 侧 digest 哈希面用错——修复重提 r2）

**现象**：smoke qz5tb 运行 2h52m 后失败（retryOrder=0，平台未重试，属应用级崩溃）。driver 在 A_R 格全部 16 局跑完后，被 run_eval 内部的身份硬门引爆：

```
rsi.contracts.errors.ProtocolViolation: eval policy digest mismatch:
got c000e2e2a1cfce4c, expected a0d3612e158f163b — the eval ran a different model
```

**验尸结论（不是 adapter 没加载，是两个哈希面搞混）**：
- policy 身份存在**两个不同的合成公式**：export 侧 `PolicyArtifact.make(kind="trained")`（training/export.py）产出 `a0d3612e…`；eval worker 侧在 `_maybe_load_trained_adapter`（providers/factory.py）里把 artifact 刷新为 **`sha256(base_policy_id + "|" + adapter_digest(state))`**。run_eval 的 `expected_policy_digest` 门校验的是**后者**（worker 真实 digest，防臂覆盖事故的设计），我传的是前者 → 必然不等。
- `c000e2e2 ≠ a0d3612e 且 ≠ 944c658d（M_0）` 恰恰证明 adapter 加载成功、identity 刷新确实发生——门拦的是"契约写错了模型"，不是"模型跑错了"。
- **离线复现公式逐位命中**：pod 路径下 `sha256("944c658d…|e5b1f5dd…")` = `c000e2e2a1cfce4c`，与崩溃现场 "got" 完全一致；且 `adapter_digest(adapter.pt)` == export 记录的 adapter_digest（三臂全 True）——导出→重载→身份链本身完好。
- **关键坑**：base_policy_id 依赖 `policy.model_path` **字符串**（pod /tmp 路径=944c658d，repo 路径=6dc3f76e）——expected 必须从 runtime cfg 经 `policy_identity_digest(cfg)` 推导，不能本地硬编码。

**修复（c9a90df）**：driver 新增 `eval_worker_policy_id()`——用 factory 同源函数（`policy_identity_digest(cfg)` + `adapter_digest`）离线重算 eval worker 面，交叉校验重载 digest==export digest、且≠export 面；**在跑任何 episode 之前**执行（这次错法烧了整整一格 2.2h 才炸，修后同类漂移秒级暴露）；`expected_policy_digest` 与逐任务身份门改用 eval worker 面，export 面只进 fingerprints 作 provenance。入口注释同步改明"结构预检≠digest 面预检"。

**处置**：毒产物归档 `runs/round_b1_adapteval_27b_smoke_r1_poisoned_qz5tb_digestface*`（含 console log）；smoke r2 重提 = **t-20261206171917-onp8e**（STAGE 0 会重新 pin 修好的 driver）。

**军规（新）**：同一实体可能有**多个哈希身份面**（export 面 / eval worker 面）——给校验门传 expected 前必须先读**校验方源码**确认它算的是哪一面，不许拿"我这边产出的 digest"想当然；修复时用校验方同源函数离线重算并逐位对上事故现场，才算公式闭环。

### 迭代 12（2026-12-06 晚，smoke r2（onp8e）验尸：实质全绿、死于收尾打印；双修重提 r3）

**现象**：onp8e 运行 3h16m 失败。表面 crash 是第二次实例在 A_R 写盘步撞 `assert_fresh_eval_dir`（"eval output already exists …c000e2e2…json"）——**但这不是根因，是重试的后果**。

**真相（pod console 时间戳考古）**：pod console 里 18:21:55 一次性冲刷出全部缓冲输出（`| tail -60` 只在管道 EOF 时吐）——**driver 第一次运行其实完整跑完了四格**（17:37→18:21，287s/格，四份聚合 18:02-18:21 落盘、report ok=True、64 行 episode、身份门全过=迭代 11 修复端到端实证），**死于最后的收尾打印：`KeyError: 'pooled'`**——smoke 模式 matrix 里 `post_prune_delivery` 是 skipped 字典没有 pooled 键，`brief` 循环无防护。rc=1 → 平台重试 → 第二实例 tee 覆盖 console、重跑 A_R 两小时 → 撞第一次的产物（exclusive-create 按设计拒绝）。**两小时损失纯属重试放大，评测本体早已成功**。

**smoke r2 实质判读（probe_dev 16×s42，产物完整有效）**：A_R 75.0%（12/16）、B_R/C_E/C_R 各 62.5%；C−B=0.0pp（2进2退12平）、C−A=−12.5pp（1进3退）、C_E−C_R=0.0pp 全平局退化 CI[0,0]（离线预演过的形态）。接线全部验证：四格、逐格身份、bootstrap、报告。

**修复（bfcbf24）**：① `brief` 打印对无 pooled 项发 `{"skipped": …}`；② **新鲜度预检前置**——driver 在跑任何 episode 前按服务同款 tag 公式（`split_bank<8>_<seed>_<policy16>`）检查全部计划产物，存在即秒级 FATAL（同一 §7.5 契约从写盘步前移）；③ entry STAGE 3 新增**陈旧评测命名空间归档**（`mv` 到 `*_archived_<ts>`，不删任何产物），重试/重提从干净命名空间起步。

**处置**：r2 产物归档 `runs/round_b1_adapteval_27b_smoke_r2_substance_green_rc1_briefcrash/`（含 report+episode rows+pod console 冲刷快照）；r3 重提 = **t-20261206205112-85nf1**。r3 两重意义：拿干净 rc=0 的烟测门记录 + **确定性重放对照**（同任务同种子，r3 数字应与 r2 逐位一致——不一致即非确定性发现）。

**军规（新）**：**失败判读必先问"这是根因还是重试的后果"**——rc=1 之后的 crash 现场可能是重试实例的二次伤，真凶要看第一次运行的完整生命周期；`| tail -N` 管道会把整段输出缓冲到 EOF 才吐，pod console 时间戳是冲刷时间不是事件时间，实时信号必须走共享盘 tee 文件。

### 迭代 13（2026-12-06 深夜，smoke r3（85nf1）验尸：预检自身 UnboundLocal + entry 归档路径双重前缀——双修重提 r4）

r3 在 64 分钟处失败（零 episode 损耗）：driver 在新鲜度预检处 `UnboundLocalError: bank_ids`——预检块被插在它依赖的 bank digest 循环之前。同时发现 r3 的 entry 归档步**根本没触发**：`EVAL_NS="$RSI_ROOT/runs/eval_${CAMPAIGN}"` 多拼了一层 `eval_` 前缀（campaign 名本身以 eval_ 开头，真实目录 `runs/eval_round_b1_adapteval_27b_smoke`），`-d` 恒假——r2 的四份陈旧产物仍留在活命名空间。双修（9782dba）：预检移到 bank_ids 之后（仍在任何 episode 前）；EVAL_NS 改 `runs/${CAMPAIGN}`（路径存在性离线验证）。r4 = **t-20261206220325-j319f**（9782dba 驱动；entry 将首次实测归档路径）。注意失败链条均为本链自码 bug 逐层暴露（digest 面→brief 打印→预检依赖序→归档路径），评测本体自 r2 起已实证有效；每次失败均零 episode 浪费或已归档留证。

### 迭代 14（2026-12-06 深夜，smoke r4（j319f）干净收口=烟测门完美通过 → formal 发车）

r4 = **t-20261206220325-j319f**，完成 @ 3714s（62 分钟）零重试，entry 全 STAGE 含报告门 rc=0。**终判读**：report ok=True、64 行 episode、四格全跑、三臂 eval-worker 身份面（c000e2e2/aec52cc1/0d6e646c）+双 bank（60495c0c/a8107d83）全对；**确定性重放对照：eval_table 4/4 格与 r2 逐位一致（A_R 12/16、B_R=C_E=C_R 10/16）、matrix 3/3 项逐位一致（C−B=0.0pp、C−A=−12.5pp、C_E−C_R=0.0pp 全平局退化 CI[0,0]）——固定种子下评测链完全确定**。entry 归档路径修复首次实测生效（r2 产物 → eval_..._archived_20261206_222048）。**烟测阶段终局：四车三 bug 全修（digest 面/brief 打印+预检前置/预检依赖序+归档路径），实质自 r2 起始终绿。** formal 发车 = decision_dev 96 题 × seeds 42/123 × 4 格 = 768 局 + (M_parent,E) 基线复用 192 行重门。**启动门全过**（三臂身份预检 ✓、基线 192 行复用门 ✓、新鲜度预检 ✓）。**时长修正（12-07 02:00 实测）**：初估 4.3h 系把 smoke 格时线性外推的错误——decision_dev 单局 ~34min（难任务长视野，与 chqvl 进化面板 ~2-4h/95 题先例一致），实测 A_R s42 2h50m 完成 39/96 → **~2.2h/cell-seed × 8 ≈ 17.5h，终态预计 12-07 傍晚**；watcher 已换 23h 长程版。

### 迭代 15（2026-12-07 凌晨，formal（duohi）假饿死反转 + attempt-1 静默死亡取证——时长估算二次更正）

**假饿死反转**：凌晨巡检曾判"worker ~98% 空转"（42 done ÷ 8 worker ÷ 4.3h = 44min/任务 vs episode 均值 5min）——**T0 锚错**。pod console（平台时间戳）考古：STAGE 0 实际 03:14:54 才开始，03:30:00 driver 发车——23:10 提交后的 ~4h 是排队/调度/attempt-1 死亡期，job 的 API"运行中/runTime"从提交起算、不代表 pod 在干活。以真实 T0 重算：51 done ÷ 8 worker ÷ ~52min ≈ **8min/任务周期（episode 5.1min 主导 + 非 episode ~3min），完全健康**，与探针 formal ztaxk（384 局/2h）同量级。迭代 14 的"2h50m 完成 39/96→17.5h"估算随之作废（那 2h50m 里 driver 只活了 ~40min）。修正后全程 768 局 × 8min ÷ 8 worker ≈ **12.8h，预计 12-07 ~16:20 收官**；watcher 23h 覆盖足够。

**attempt-1 静默死亡取证**（23:15→03:14:06，driver 存活 1h47m）：events 显示 duohi-1 master pod **rc=1 退出**，平台**同秒**自动重试建 duohi-2（17s 重排，retryConfig 实证）。dead pod console 终态：最后一行是**正常的 worker done 行**（gpu=3 已 8/12），**无 traceback、无 STALL、连 entry 自己的 `driver exit rc=1`/`FATAL` echo 都没有**——bash 进程组在 driver 死亡同一瞬间已无法输出。取证结论：①**排除自码静默 exit-1**（全部兜底 watchdog 皆为 os._exit(70)，driver 无无输出的 exit(1) 路径）；②候选死因=节点级/cgroup 级瞬时灾难（容器退出码记 1、进程组全灭、无优雅退场输出）或 console 管道断裂（tee 因共享盘瞬时写错误死亡→driver print EPIPE→stderr 同管道→异常不可见）——均非评测代码问题；③attempt 2 以同配置同面板健康运行 1h+ 且已越过 attempt-1 死亡时刻的进度水平，确定性定时炸弹假说被持续削弱。attempt-1 的 tee console 文件已被 attempt-2 截断覆盖（军规㉛ 再应验），死亡现场仅存 dead pod console 尾部 120 行。**防御**：本机起实时带时间戳 tail 追加副本（`/tmp/formal_live_timestamped.log`，防未来重试截断毁取证）；entry 硬化设计（driver 日志落 pod 本地盘 + 独立泵进程转存共享盘，泵死不伤 driver）留作复发预案，本次不换车。

**军规㊱**：API 的"运行中/runTime"从提交起算是墙钟，pod 真实开工时刻必须用 pod console 的 STAGE 时间戳或 events 锚定；一切节奏/空转算术先锚真实 T0，否则必然产出假饿死（本次"98% 空转"即 T0 错 4.7h 所致）。**军规㊲**：rc=1 + 无 traceback + 无 STALL + 连 entry echo 都没有的静默死亡，优先怀疑进程组级瞬时灾难（节点/管道）而非代码——验证手段是看 dead pod console 的最后输出形态（正常业务行戛然而止=进程组全灭；有 traceback=代码异常；有 `driver exit rc=N` echo=正常失败路径）。

### 迭代 16（2026-12-07 上午，formal（duohi）三连死根因定案：stall watchdog 未拆引信——修复 1b14479 + r2 重提在轨）

**三连死统一根因（推翻迭代 15 的 tee-pipe 候选）**：抢救三个 attempt 的 dead pod console（各 400 行，`cml custom_train logs --pod_name ...-master-0`，重试覆盖 tee 文件后 pod console 是唯一幸存取证面），**每个都恰好一条 `STALL` 行**——driver 内置的 `_panel_worker` 停转看门狗（`RSI_PANEL_WORKER_STALL_MINUTES` 默认 30min，超限 `os._exit(70)`）杀死了**健康完工的 worker**：该 worker 的任务清单（round-robin 轮分）已全部处理完，坐在结果回传/收尾等待里，而更慢的 worker 还在磨自己的清单；30min 无完成事件 → 看门狗把它当停转杀了 → 进程池 BrokenProcessPool → 整个面板报废。**结构性必然而非偶发**：轮分使 gpu=6 每次都是最快 worker（唯一同时持有 A/C 臂域的），attempt-3 console 实证 gpu=6 于 06:49:22 完成 12/12，07:19:33 被杀（30min04s 尾等）；三次 attempt 全在 driver 起跑后 1h46-48m、cell 1 自然收尾点（94-96/96）死亡——同一个位置三次，因为同一个结构性窗口三次打开。迭代 15 ㊲ 的"进程组级瞬时灾难"读法部分作废：rc=1+无 traceback+无 entry echo 的形态，其中一种真身正是 `os._exit(70)` 看门狗杀（_exit 不走任何 flush/echo，随后进程池崩溃）；但㊲的**方法论保留且恰是破案工具**——看 dead pod console 终态形态定性质，这次终态形态里多了一条此前被淹没的 STALL 行（400 行全量抢救才看见，`| tail -120` 的窗口剪掉了它）。

**修复（1b14479，parallel.py）**：worker 的任务清单处理完毕即**拆引信**（`_assignments_done[0]=True`，位于 `return out` 前）——看门狗线程循环条件与超时判定都先查引信；清单内的真停转保护原样保留。旁路影响评估：修复惠及所有用 `run_panel_mp` 的评测链（全家族）；master 级 480min ALL_COMPLETED 看门狗不动（那是真兜底）。

**回归证据双通道**：① 独立烟测 `/tmp/rsi_stall_smoke.py`（toy 面板 12 任务×2 worker CPU）——`tail` 场景（只慢清单尾部的 worker，尾等 85s > 30s 限值）**存活跑完**；`wedge` 场景（清单中途真卡住）**照旧响亮失败**（保护未拆）；② pytest 回归 `tests/integration/test_stall_watchdog_tail.py` 2/2 通过（163.53s，PYTHONPATH=src 本地跑）。烟测本身迭代三次才设计对（SLOW_S=75/25 两次误触发真停转——首间隙=策略构建 5s+慢任务必须 < 限值，教训：**首间隙从线程启动起算，含构建时间**）。toy.py 加了 env 门控的慢任务钩子（`RSI_TOY_SLOW_TASK_IDS/SLEEP_S`，默认惰性不碰任何现有测试）。

**r2 重提（08:51 发车，t-20261207075106-nyh12）**：原始 submit 命令考古失败（transcript 检索全是取证命令）后改走平台侧恢复——`cml custom_train describe t-...duohi` 拿回**全部原始字段**（jobName/queue 2334/priority 5/8×GPU spec/juicefs/retry 3 次/alert FAILED P2/内联 entry 全文），再 `cml custom_train clone t-...duohi --job_name ...20261207-r2 --env ADAPTEVAL_TAG=r2 --description ...` 复制提交——clone 继承逐项核验（imageCommand **逐字节**同原始、retry/resource/juicefs/alert 全同，仅 job_name/env/描述覆盖）。磁盘 entry 与原 imageCommand 仅差末尾换行；**修复落在 parallel.py=活挂载源码树，pod import 即取**，无需改 entry。发车前：r1 取证现场归档 `runs/round_b1_adapteval_27b_formal_r1_stallkill_94of96/`（driver console 94-done 版 + sha256 + 三个 dead pod console + 实时时间戳副本）；STAGE 3 归档步将把 attempt-3 残局 `mv` 进 `_archived_<ts>`（不删）。预期时长不变 ~12.8h（修复不改变任何评测路径，只撤掉尾等误杀），预计 12-07 晚间收官。

**军规㊵（并行面板停转看门狗）**：worker 级看门狗必须在**任务清单耗尽时拆引信**——round-robin 轮分下最快 worker 的尾等窗口是结构性必然（同 batch 重复崩、同一位置三连死都是它的指纹）；死亡形态=console 一条 STALL 行 + BrokenProcessPool，抢救必须取 dead pod console 全量（`tail -120` 的窗口会剪掉 STALL 行）。**军规㊶（submit 命令丢失恢复）**：重提不必手工重建——`describe 原job` 拿全部字段 + `clone 原job --job_name X --env K=V --description D` 覆盖提交（保真度=逐字节继承）；**平台描述上限 500 字符**（超限整个 submit 拒绝，先数再发）；成功判据仍是创建成功句原文。

### 迭代 17（2026-12-07 下午，r2 半区实弹验证修复 + 训前基线第三种子（s7）补跑发车）

**r2 中程健康+修复实弹验证**：s42 半区四格全部完成落盘（A_R 10:06 / B_R 10:40 / C_E 10:57 / C_R 11:14，各 96 局满额、eval namespace 逐格落文件）——r1 三连死的死亡点（cell 1 自然收尾 ~09:52）已健康越过 90+ 分钟，**拆引信修复实弹生效**。s42 单种子早期读数（PARTIAL 非判定）：A_R 54.17% / B_R 56.25% / **C_R 57.29% / C_E 57.29%**——训后学生 C_R 已超教师训前（53.12%）+4.2pp，C_E≡C_R（运行时 q 在 s42 读数 0.0pp，与 9B 线惰性结论同型）；C−B +1.04pp（<2pp 门）、C−A +3.12pp（过）。判定仍需 s123 + 逐题配对 bootstrap + 合并。console 流滞后（批量冲刷+两次 INTERNAL_ERROR 自动重连）再次确认为非事件镜面，进度真相走三路独立巡检（job 状态+namespace 落盘文件数+GPU SM）。

**训前基线第三种子补跑（用户要求三次测评均值±标准差口径）**：训前两项（student=50.00±0.00 / teacher=52.08±1.47，n=2 种子）补第三个种子。entry 最小补丁（**4463d73**）：`PROBE_SEEDS` env 覆盖（默认惰性回退 mode 表）+ STAGE 4 `ARGS+=(--seeds $SEEDS)` 传 driver（driver 本就支持 `--seeds`，entry 此前未传）；bash -n 过、单种子报表逻辑核读安全（per_seed 循环/pooled=96 对/parity NOT_RUN）。发车=describe ztaxk+clone 覆盖（**t-20261207133917-x99y3**，13:39 提交，PROBE_MODE=formal/PROBE_TAG=r2/**PROBE_SEEDS=7**，image_command 传补丁版 entry——clone 默认继承旧 entry 故必须显式覆盖）。M_parent 双臂（R=60495c0c / E=a8107d83）× decision_dev 96 × 1 种子 = 192 局，预计车起后 ~1.2h。监视器 bkfinfmy0（动态 pod 名）在轨。

### 迭代 18（2026-12-07 14:0x，formal（nyh12/r2）✅ 干净收官 + §7.1 预登记四门判定：四过四=27B 开发晋级成立）

**收官形态**：t-20261207075106-nyh12 **succeed @14:05**（08:07 STAGE4 起跑 → 6h 全程零重试零异常，8/8 格逐格落盘、STAGE 5 报告门过）。console 流滞后形态贯穿全程（两次 INTERNAL_ERROR 自动重连），进度真相由三路独立巡检（job 状态+namespace 落盘文件数+GPU SM）给出——**修复后的正式车首次干净跑完**（r1 三连死位置全数通过）。

**§7.1 预登记四门判定（`runs/round_b1_adapteval_27b_formal_r2/adapteval_report.json`，192 配对/门，10k bootstrap task-level CI）**：

| 门 | 合并读数 | 判定 |
|---|---|---|
| C−B ≥ +2pp（教师特异增益） | **+3.125pp** CI[−2.60,+8.85]（s42 +1.04 / s123 +5.21，同号皆正，18胜12负） | **PASS**（点估计过门） |
| C−A ≥ 0（配方总价值） | **+2.604pp** CI[−3.13,+8.33]（s42 +3.13 / s123 +2.08，同号皆正，20胜15负） | **PASS** |
| C_R−(M_parent,E) ≥ −2pp（剪除交付非劣） | **+4.688pp** CI[−1.04,+10.42]（s42 +4.17 / s123 +5.21，21胜12负） | **PASS**（非劣且为正） |
| C_E−C_R 上界 < +2pp（运行时 q 可替代） | **+0.521pp CI[0.0,+1.562]**（s42 恰 0.0 CI[0,0] 全平 / s123 +1.04 仅 1 翻 0 反翻） | **PASS**（上界 1.56<2） |

**eval_table 终表（n=96/格）**：A_R 54.17/54.17，B_R 56.25/51.04，**C_R 57.29/56.25（合并 56.77%）**，C_E 57.29/57.29（合并 57.29%），M_parent,E 复用行 53.12/51.04 **与探针 formal full 臂逐位一致=身份重门实证**。

**三句话结论**：① **训后学生（C_R 剪除部署 56.77%）反超训前教师（M_parent,E 52.08%）+4.69pp**——q 教师信号在 27B 上完成部分内化，§7.1 开发晋级四门全过（与 9B 线"晋级未过"形成模型规模对照）；② 运行时 q 对训后 C 近惰性（合并 +0.52pp、上界 1.56pp<2pp 门，192 局仅 1 题翻转零反翻）——**部署可以剪掉运行时 q，内化交付成立**；③ B 臂两种子分歧大（56.25 vs 51.04，Δ−5.2pp）但 C 两种子皆稳定压 B——教师特异增益方向一致。开销面：C_R cmd_mean 24.2 vs A_R 16.9（预算 100 无病态），C_E 拦截 19 次全在 full 臂=机制边界干净。

**与 9B 线对照（同型实验双模型）**：9B 晋级未过（C−B −0.52 / C−A −1.04 FAIL）但 C_E−C_R≡0；27B 四门全过且 q 同样近惰性——**教师信号价值随模型规模放大，"内化替代运行时"结论跨模型复制**。

**遗留**：s7 第三种子训前基线（x99y3）在轨（13:39 pod 即起未排队，192 局 ~1.2h）——到手后训前两项升三次均值±std 口径；本轮 formal 判定为 artifact `runs/round_b1_adapteval_27b_formal_r2/`（report+episode jsonl），iter1 产物链齐整。

### 迭代 19（2026-12-07 15:1x，s7 第三种子干净收官——训前基线升三次均值±标准差口径）

t-20261207133917-x99y3 **succeed @15:06:58**（13:39 pod 即起未排队、15:07 收官，~1.5h 全程零重试；双臂落盘、policy 944c658d 身份实证、parity NOT_RUN 如设计）。s7 读数：**residual（student 训前）47.92%（46/96）、full（teacher 训前）53.12%（51/96）、配对 +5.208pp（5 胜 0 负）**——第三个种子、第三次零回退（288 配对累计 9 胜 0 负，full 从未把赢局拦输）。

**训前基线三次口径（decision_dev 96 × seeds 42/123/7，formal artifact=ztaxk + x99y3）**：

| 项 | s42 | s123 | s7 | **均值±样本std(n−1)** | 总体std(n) |
|---|---|---|---|---|---|
| student 训前（M_parent+R） | 50.00 | 50.00 | 47.92 | **49.31 ± 1.20pp** | ±0.98 |
| teacher 训前（M_parent+E） | 53.12 | 51.04 | 53.12 | **52.43 ± 1.20pp** | ±0.98 |
| 配对增益（E−R） | +3.125 | +1.042 | +5.208 | **+3.125 ± 2.08pp** | ±1.70 |

口径说明：①预登记晋级门仍按冻结 2-seed 协议（42/123）判定，s7 是基线稳健性第三点不入门；②三种子下教师增益全为正且零回退——探针 GREEN 结论在第三种子下复现；③学生训后（C_R 合并 56.77%，迭代 18）对三次口径的教师均值 52.43% 反超 +4.34pp、对三次口径的学生均值 49.31% 提升 +7.46pp——三口径下"内化>运行时"读数全部成立。artifact：`runs/round_b1_probe_27b_formal_r2/`（report+episode jsonl）。

### 迭代 20（2026-12-07 16:12，训后结果第三种子补跑发车（C_R+C_E @ s7，jsee1））

用户要求"部分内化训练得到的结果"也升三次口径——训后 C_R/C_E 现仅 2 种子（42/123，frozen 协议），补 s7。entry 二次补丁（**6d74d82**）：`ADAPTEVAL_SEEDS`/`ADAPTEVAL_CELLS`/`ADAPTEVAL_BASELINE_ROWS` 三个 env 覆盖（默认惰性；driver 原生支持 `--seeds`/`--cells`/`--baseline-rows`，entry 此前未传）。**基线复用路径覆盖是必需项**：driver 默认指向探针 r1 artifact（仅 42/123 行），s7 行在探针 r2 artifact（x99y3 产物 `runs/round_b1_probe_27b_formal_r2/episode_probe.jsonl`，含 96 行 full 臂 s7），load_baseline_rows 的逐行身份重门+96/96 覆盖门照断。范围取 **C_R+C_E 两格**（=内化结果的双面：剪除交付 + 运行时 q 加回；A/B 是臂间对照不属"内化训练结果"），192 局预计 ~1.5h。发车=clone nyh12 覆盖（**t-20261207161222-jsee1**，16:12 提交，image_command 显式传补丁版 entry），spec 逐项核过（含 "C_R C_E" 空格值在 stringToString 下保真）。监视器 bj5unazr7 在轨。s7 到手后：student-after 三次均值±std 与训前三次口径、9B/27B 对照表同节呈现。

### 迭代 21（2026-12-07 17:16，r3（jsee1）63 分钟干净收官——部分内化训练结果升三次均值±标准差口径终表）

t-20261207161222-jsee1 **succeed @17:15:45**（16:13 pod 起，63 分钟跑完 C_R+C_E 两格 192 局，零重试；基线复用门全过）。s7 读数：**C_R 56.25%（54/96）、C_E 57.29%（55/96）**；M_parent,E 复用行 53.12% 与探针 r2 full 臂逐位一致=跨 artifact 身份重门三度实证；C_R−M_E +3.125pp（7胜4负）、C_E−C_R +1.04pp（1 翻 0 反翻）——剪除交付为正、运行时 q 近惰性在第三种子复现。

**部分内化训练结果·三次口径终表（decision_dev 96 × seeds 42/123/7，全部 formal artifact）**：

| 项 | s42 | s123 | s7 | **均值±样本std(n−1)** |
|---|---|---|---|---|
| **student after（训后 C_R 剪除部署）** | 57.29 | 56.25 | 56.25 | **56.60 ± 0.60pp** |
| **训后 C_E（运行时 q 加回）** | 57.29 | 57.29 | 57.29 | **57.29 ± 0.00pp** |
| C_R−(M_parent,E) 配对 | +4.17 | +5.21 | +3.13 | **+4.17 ± 1.04pp** |
| C_E−C_R 配对 | 0.00 | 1.04 | 1.04 | **+0.69 ± 0.60pp** |
| （对照）student 训前 | 50.00 | 50.00 | 47.92 | 49.31 ± 1.20 |
| （对照）teacher 训前 | 53.12 | 51.04 | 53.12 | 52.43 ± 1.20 |

**终判读**：① 学生训后 56.60±0.60 对学生训前 49.31±1.20 **+7.29pp**、对教师训前 52.43±1.20 **+4.17pp**——三种子全同向；② C_E 三种子逐位相同（57.29 ×3）且 C_E−C_R 三种子均值 +0.69pp（上界<2pp 门语义稳健）——**运行时 q 对训后模型近乎完全惰性，剪除部署成立**；③ 预登记四门判定仍按冻结 2-seed 协议（已四过四），三口径为稳健性呈现。artifact：`runs/round_b1_adapteval_27b_formal_r3/`。

---

## 6. 与计划 v2 的对应关系

| 计划条目 | 本实验落点 |
|---|---|
| §4.2 职责表 | finish_owner 三产物（full/residual/overlay）= 12-02 编译，本次复核加载 |
| §4.2 回合探针 | 本探针主链路（R vs R+q 配对） |
| §4.2 "两项全启用时逐项校验" | smoke 的 champion≡full 逐字节 parity 门 |
| §4.4 单步 replay | 未在本轮（机制面板另行安排；回合收益由真实完整 rollout 给出——本探针即该 rollout） |
| §2.1 冻结面板/种子 | decision_dev 96 × 42/123；probe_dev 仅作 smoke |
| §7.3 发布清单 | episode_probe.jsonl / paired_probe_report.json（capability_manifest 以 bank manifest + 本文档承载） |
