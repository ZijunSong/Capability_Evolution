# HarnessOPD P0–P2 代码修复与 E1–E3 实验记录（2026-11-27 启动）

> 白话版：上一轮消融发现"双信号（T3am）反而不如只有环境成败信号（Only-RL）"，差距 13.18pp。
> 审计（`HarnessOPD_ALFWorld_Code_and_Experiment_Plan.md`）找到了两条数据链路问题。本文记录修复过程
> 和按计划文档 E1–E3 推进的实验。计划文档是"怎么修"的总纲，本文是"修了什么、跑到哪"的流水账。

## 用大白话说，这轮在干什么

学生训练时有两种信号：①这局最后赢了没（成败信号）；②老师对学生每步动作的打分差（打分信号）。
设计初衷是打分信号把"老师提示库（bank）的纠错能力"蒸馏进学生权重。但实测：

| 训练臂 | eval 成绩（134 题 3 seed） |
|---|---|
| Only-RL（只用成败） | **66.67 ± 1.14** |
| T3am 双信号 | 53.49 ± 0.86 |
| Only-OPD（只打分） | 28.85 ± 3.11 |
| 训练前裸模型 | 20.71 ± 2.23 |

打分通道不但没帮忙反而拖后腿。原因（审计已定位，本文修复）：

1. **老师走错了前缀**：8 卡训练里，老师打分时拿到的输入前缀和学生一模一样（没有把 bank 的
   文本指导加进去），而且老师用的是"当时的学生权重"而不是冻结的初始权重。所以"打分差"
   全是数值噪声，不是 bank 的真本事。噪声稠密且方向稳定，42 步训练里持续拽偏策略。
2. **审计切错了历史**：审计重放老师视角时，把"正在打分的这个动作及其观测"也切进了历史
   （晚了一个事件），老师看到了本不该看的反馈。旧审计数字（9B delta 0.151 / 27B 0.2364）
   需要用修好的边界重算。

修复目标：让训练和审计共用同一套"决策前历史 + 冻结老师 + 双前缀（有 bank / 无 bank）配对打分"，
打分信号变成真正的 bank 效应（d_bank = 老师在有 bank 前缀下的打分 − 同一老师在同一历史无 bank
前缀下的打分），再单独控制这项信号的归一化和强度，争取超过 Only-RL。

## 修复清单（对应计划文档 §3/§4/§5）

| # | 文件 | 改动 | 状态 |
|---|---|---|---|
| F1 | `runtime/loop.py` | 决策前边界：采样前缓存 `pre_sample_event_end`，五处决策记录全部传这个值；`extra` 写 `public_prefix_boundary_version=pre_sample_v1` 和决策时剩余动作数 | ✅ |
| F2 | `opd/decision_scoring.py`（新） | 共享评分入口：从 trace 重建决策前公开视图 → 同一视图构造无 bank（plain）与有 bank（guided）两条前缀（bank 组件隔离实例）→ 冻结老师 teacher-force 同一组采样动作 token → 返回配对 logprobs + 前缀 hash + 失败原因 | ✅ |
| F3 | `training/lora.py` | LoRA residual 开关：`set_lora_residual_enabled`，老师打分期间临时关掉（老师=冻结 base），finally 恢复 | ✅ |
| F4 | `training/collector.py` | 接 F2：每个 episode 顺序重放各决策（组件内部状态随决策推进），配对打分写进 v2 行新字段；`alpha=0` 且不开审计时跳过老师打分 | ✅ |
| F5 | `opd/records.py` | v2 行新字段：`teacher_plain_logprobs`、`teacher_plain_valid_mask`、`plain_prefix_hash`、`guided_prefix_hash`、`teacher_snapshot_digest`、`teacher_status`；旧行缺字段默认安全（辅助项为零，环境优势可回放） | ✅ |
| F6 | `opd/advantage.py` + `training/hf_reference.py` | 两项损失 L = L_R + λ·L_H：L_R 纯成败 CISPO（与 Only-RL 同数学）；L_H 用 d_bank（guided−plain），逐决策归一（1/\|M_i\|），全局分母 = 有效配对决策数（跨卡 all-reduce）；旧 v2 行无配对 → 辅助自动为零 | ✅ |
| F7 | `training/backend.py` + `service.py` | GlobalNormalizers 加 `global_aux_decisions`；8 卡入口 all-reduce 该数；λ（`training.aux_weight`）配置接线；成败全零批次可预注册屏蔽辅助更新（`training.aux_skip_zero_outcome_batches`） | ✅ |
| F8 | `runtime/loop.py` | actor seed 命名空间独立于 campaign/bank：`seed_namespace + task_id + env_seed + batch_index + decision_index + attempt` 派生，改 campaign、输出目录、bank digest 不改变配对 actor seed | ✅ |
| F9 | `training/service.py` + `training/lora.py` | LoRA 初始化显式播种（`cfg.seed` 派生）后广播，记录 `init_adapter_digest`；episode plan digest 落盘 `episode_plan.json` | ✅ |
| F10 | `config.py` | 新键：`training.aux_weight`、`training.aux_skip_zero_outcome_batches`、`training.actor_seed_namespace`，以及 E1 回放用的 `training.dump_rows_dir`、`training.replay_rows_glob`、`training.replay_zero_guided` | ✅ |
| F11 | `opd/teacher_audit.py` | 评分型审计切换到 F2 共享入口（重建前缀，不再为打分跑完整 teacher fork）；空 bank 对照走同一入口 | ✅ |

## 迭代版本问题史

| 版本 | 问题 | 解决 |
|---|---|---|
| r1 回归测试 | `decision_scoring.py` 的 `_apply_bank_to_view` 引用了不在作用域的 `decision` 变量（重建前缀必抛 NameError，被 try/except 吞成 plain_render_failed）——本地新写的边界单测第一个就抓出来了 | 给函数加 `episode_id` 参数，两处调用点显式传入 |
| r1 回归测试 | `rsi/opd/__init__.py` 顶层 import `losses`（torch）导致整个 opd 包在无 torch 环境无法 import，torch-free 契约模块（records/decision_scoring）的单测没法在调试机跑 | losses 三个符号改成 PEP 562 惰性导出，包内其余模块保持 torch-free |
| r1 烟测准备 | E1 需要固定 batch 回放，但训练行（v2 rows）从不落盘，回放无从谈起 | service.py 新增 `dump_rows_dir`（逐 rank 每批写 raw 行+局奖励）与 `replay_rows_glob`（回放固定批，走完全相同的 all-reduce/中心化/更新路径）；A1 臂用 `replay_zero_guided` 把行内 guided 分数替换为 plain 分数 |
| r1 E1 准备 | 回放分片最初用 `rows[rank::world_size]` 跨 rank 重分组——浮点求和不满足结合律，各 rank 局部部分和与在线运行不同，all-reduce 后 normalizer 会差最后几个 ulp，adapter digest 无法逐位对齐 | world_size 与 dump 一致时改 rank 对齐分片（rank r 直接取自己 dump 文件的行与奖励），每个部分和与在线逐位一致；步长分片保留为 world size 不匹配时的兜底 |
| r1 E1 准备 | λ 探针脚本 LoRA 配置读取写法与 service 不一致（service 用 `training.lora` dict、rank 默认 32/alpha 默认 64、播种在 build_policy 之后 apply_lora 之前） | 探针改为完全镜像 `service._apply_lora_if_configured`：同样的 dict 读取 + `seed*7919+13` 播种时机 + `freeze_non_lora_`，保证探针起点与训练 run 的 adapter 坐标一致 |
| r1 烟测 pytest 门禁（**拦下 1 个生产 bug + 3 个测试假设错误**） | ① `backward_token_adv` 同一行的 L_R 与 L_H 共享 `new_lp` 激活图，先 `loss_tok.backward()` 再 `loss_aux.backward()` 触发"backward through the graph a second time"——训练时首个带辅助行批次必崩；② clip 断言期望值算错（token 1 ratio 是 exp(−0.2)≈0.819 带内值，测试误设 1.0，实现返回 1.6912 是对的）；③ nested toggle 测试没先扰动 lora_B——标准 LoRA 初始化 B=0，残差开关无差异；④ init digest 测试用外部播种造"不同坐标"——`build_tiny_model` 内部固定 seed，外部播种无效 | ① 改为每行**单次合并 backward**（L = L_R + λ·L_H 一次反传；梯度可加，数学等价两遍求和）——这正是探针假设的"merged single-backward"，顺带保证 λg_H = g_S − g_R 的线性关系成立；② 测试改 3 token 覆盖低截断 0.8 / 带内精确 / 高截断 1.2 三区域；③ 测试先扰动 lora_B 再比开关；④ 测试改用扰动 lora_A 造不同坐标（digest 覆盖 A+B） |
| r1 E1 verdict（17:34） | A0/A1 digest 不一致 + A2 回放≠在线。诊断：metrics_global.jsonl 无 rank 字段，按 (行数) 签名对齐会在两个 rank 行数相同时碰撞（一度误读成"446 vs 404 token""11%/41% 差异"的假线索）；求和口径复核证明三臂消耗行数/token 与 dump 完全一致、无丢行；step 0 逐位全同、step 1 起全部分叉（含梯度严格相等的 A0/A1）→ 分叉在 step 0 更新内，指向反传内核非确定性被 AdamW 放大 | 盘上证据链判别 + 确定性探针作业（4 次独立重跑，普通×2 / RSI_DETERMINISTIC+eager×2）；若探针确认非确定性，E1 重跑改用 F12 确定性捆绑恢复逐位门禁，预注册断言不放松 |
| r1 detprobe 校验器（18:26） | 探针首跑 verdict 报"step-0 向量不一致→FATAL"——是校验器自己的 bug：按 sorted 向量 zip 对齐，但各 run 每 step 的 metrics 行数不同（在线 8 行/回放 24 行/探针 16 行，all-gather 完成序与刷写次数不同），zip 错位产生假差异。盘上逐值比对证明 plain 模式 step-0 前向跨作业逐位一致（8 个 per-rank 值 verbatim 全同） | 校验器改为按 rank 稳定 token 数键控的 per-rank 映射比较（顺序无关），本地重算 verdict：step0_forward_deterministic=True；作业退出语义改为"结论落盘即成功"（诊断结论非作业失败） |
| r1 E1 作业重试 | verdict 失败后 retryConfig 反复重跑三臂——plain 模式下 A0/A1 永远无法逐位一致（这正是已证实的结论），重试只会空耗 8 卡且每次覆盖 a0/a1/a2 的 train 产物（rows 输入目录不受影响） | 入口加幂等守卫：e1_verdict.json 已落盘即跳过退出（诊断结论保持 ok=false 诚实记录）；E1-r2 用 F12 确定性捆绑重跑 |
| r2 veto changed_view=0.5 | r2 烟测校验器 FAIL"veto changed_view>=0.99 得 0.5"——是审计指标公式 bug：分母 n_scored+matches 把 matched 决策重复计数。veto 臂真值：guided 前缀与 student prompt 64/64 全同（champion bank 文本不进决策前视图）→ gap≡0 结构性、veto_dead 为真；正确 changed_view 应为 0.0。v1 时代"veto bank ALIVE"是旧边界代码的伪影 | teacher_audit.py 公式分母改 n_eligible；r2 校验器从存储原始计数重算并按臂区分门（guid ≥0.99 是真 coverage 门，veto 不设此门）；烟测 verdict 本地重算 20/20 全绿 |
| r2 STAGE 3 rows 键错配 + r1 产物目录污染（21:09 修复） | E1-r2 入口误以为 rows 落在 `decisions/` 下——实际 rows 的落盘键是 `training.dump_rows_dir`（service.py:436，文件名 `batch_{step}_rank_{rank}.json`，写入该键指向的目录）；`decision_dump_dir` 是另一个 per-rank jsonl 决策转储，两者无关。attempt 1 训练本身成功（3 步、aux/d_bank 正常），但 `ls decisions/batch_*.json` 无匹配返回 rc=2，`set -e`+pipefail 下静默退出（连 FATAL 行都没有）。更糟：从 smoke3 基配置派生时**继承了它的 `dump_rows_dir` → 指向 r1 烟测运行的 rows 目录**，attempt 1/2 的在线 det 重跑把 batch rows 覆盖写进了 `runs/harnessopd_adv_alfworld_paired_smoke_a2_r1/rows/`（污染 r1 产物目录） | 入口三处修复（21:09 落盘，抢在 attempt 3 的脚本拷贝之前——attempt 3 起跑修复后代码）：①STAGE 3 显式覆盖 `dump_rows_dir` 到本运行自己的 `rows_det/` 并断言不指向任何 r1 目录；②检查/暂存改到 `$ONLINE_RUN/rows_det`（先验 24 文件再逐文件 cmp）；③STAGE 4 三个回放臂同样显式覆盖到各自 `rows_replay/` 并断言。r1 烟测 rows 从 E1-r1 的 cmp 校验暂存副本（`runs/harnessopd_adv_alfworld_e1replay_a2_r1/replay_source_rows/`，mtime 19:12 早于污染开始）恢复：21:20 attempt 2 退出后执行，24 文件逐文件 cmp + 双侧逐文件 sha256 清单比对全部一致（恢复前污染态聚合 sha 15eb331f… 与副本不同，正是污染的量化证据）。r1 烟测 verdict 结论不受影响（出自 smoke verdict/train_result；E1-r1 回放用的是自己的暂存副本）。经验：从旧配置派生新配置时逐键核对继承值（尤其路径类键）；脚本里凡 `ls glob` 后跟 `set -e` 必须包一层容错，失败模式是静默 rc=2 |
| E2 五连崩（01:17，诊断中） | E2 作业 `t-20261127223850-4ddzx` attempt 1-5 全部在同一确定性位置崩溃：STAGE 6 开始后 ~12-14 分钟（batch-0 rows 已落盘、metrics_global.jsonl 零行 = step-0 未完成）、无任何 FATAL/traceback 可见——`set -e`+pipefail 下 torchrun 失败直接杀脚本绕过 FATAL 行，且 `tail -40` 窗口被 torchrun elastic 汇总块（~44 行）挤占，真正的 Python traceback 只落在 pod 本地 /tmp（随 pod 回收丢失）。排除法已定案：①崩溃点在 dump 后 ~25 秒 = 第一行 forward/backward 内（torch 域）；②dump 的 265 行通过 validate() 全部不变量（本地 torch-free 复核）；③mock backend 用真实行重放 centering→joint_update 全流程 OK（纯 Python 路径无罪）；④batch-0 的 per-rank token 分布与烟测 A2 完全相同（3075/404/1950/…）——**烟测 A2 在同样这些行上成功跑过 step 0（aux=0.05）**，唯一差异 aux_weight=0.0；⑤行带完整 teacher 字段（老师打分在 A0 也跑，score_student_actions 不看 aux）；⑥collector 无 alpha 分支、无 fork 释放分支；optimizer_step/zero_grad/前向均无 aux 特有路径 | 入口已修（01:15，赶在 attempt-6 拷贝前）：torchrun/eval 管道改 `set +e … RC=${PIPESTATUS[0]} … set -e`（失败能走到 FATAL 行）+ 完整日志 tee 到 JuiceFS（`runs/e2_a0_train_full.log`，pod 回收不丢）。attempt-6（最后一次重试）作为**诊断运行**故意放行：其崩溃 traceback 将落在 JuiceFS，据此定案根因后修代码、重新提交干净作业 |
| E2 根因定案 + 共享依赖链修复（01:5x，E2-r2 重发 yphbb） | attempt-6 traceback（JuiceFS 完整日志）定案：`RuntimeError: cuModuleLoadData failed: CUDA_ERROR_INVALID_IMAGE` @ fla gated_delta_rule BACKWARD（`chunk_bwd_dqkwg`，经 `fla/ops/common/backends/tilelang/` + TileLang/TVM）——**tilelang 后端 JIT"编译成功"但产出的内核模块无效**，8 rank 全崩。三层因果：①共享依赖链 `scripts/_deps_alfworld_chain.sh` 今晚被**并行会话**（27B T3am smoke 线，作业 legh5/vn40i）持续改写，期间把 bash `rm -rf` 写进了 python heredoc（NameError，01:36 起所有新 attempt 死于 STAGE 1）；②该会话的 cuda-bindings 修复**意外复活了 tilelang**——E1-r2 绿恰恰依赖 cuda-bindings 坏 → `import tilelang` 失败 → fla backends dispatcher 容错落到 triton 后端；tilelang 复活后被 dispatcher 选中 → INVALID_IMAGE（9B/27B、0.1.11/0.1.15/0.1.16、两个节点全 reproduces）；③该会话注释里的"triton --target + PYTHONPATH"方案从未接线（heredoc 无法向父 shell 导出 PYTHONPATH）。另证实 mirror 的 fla "0.6.0" wheel 是无 ops/ 的 stub——pods 实际运行镜像预烤 fla，pip stub 只是无害覆盖 | 依赖链修复（bash -n + py_compile + 沙箱演练全过）：确定性中和 tilelang（全 site-dir `triton*/tilelang*` rename `.rsi_disabled` + fresh-subproc 硬断言 `import tilelang` 必须失败）+ 重装 triton==3.8.0（SearchAgent r10 known-good，fla Hopper guard 放行 ≥3.7.1）+ fla 探针断言 triton 3.8.0 + 删除 ffi-trio 安装（yxe6w SIGABRT 风险）+ 更新末端探针。=**把 E1-r2 的已验证绿状态（tilelang 死、triton 赢）从偶然变成确定性** |
| E2-r2 yphbb 六 attempt 两连依赖 bug（02:0x-02:3x，早检拦截） | ①EXDEV：attempt-1 早检抓到 `os.rename` 对 overlayfs **镜像底层目录**抛 Invalid cross-device link（triton 目录能 rename 是因为 pip 刚 copy-up 过；没人碰过的 tilelang 必败）——守卫在训练前 FATAL，只烧 ~3 分钟/attempt；②resolver 回滚：attempt-6（EXDEV 修复后）死于 fla 探针 `AssertionError: triton=3.6.0`——**`pip accelerate`（链中原有、位于 removal 之后的调用）的 resolver 把 torch 的 pin 真的重装了**（triton 3.6.0 + cuda-bindings 12.9.4），撤销 shadow-removal 全部成果。推翻了链注释"后续 pip 只警告不重装"的旧结论：凡把 torch 拉进解析图的 pip 调用都会修复其 pin | ①rename 失败即 rmtree 兜底（pod 每 attempt 全新，镜像自动复原，无保留价值）+ site-dir 去重；②accelerate 移到 removal 块**之前** + `--no-deps`（其依赖 numpy/packaging/torch 链前段已钉、psutil 镜像自带）——resolver 从此碰不到我们的 pin。yphbb 重试耗尽终态 failed（12 attempt 全在 STAGE 1，零 GPU 时浪费），E2-r3 重发 `t-20261128023213-hkoeq`（02:32） |
| 救援评测 r1 yaml 键层级 bug（16:1x，早检抓出） | 生成器把 imageCommand 写到**顶层**键，但 CloudML yaml 模板里它在 **`imageConfig.imageCommand` 嵌套**——文件里两者并存、队列执行嵌套的旧入口（旧 E2 全量入口 = 重训双臂 + STAGE 4 quarantine train 目录）；round-trip 校验查的是顶层错键 = 验证了不存在的字段。c3ktg/r5jkg 跑错 ~30min：a2 已 torchrun 重训 a0 臂 9min、train 产物被移入 `.prev_20261128_154817` | 早检 pod 日志（grep STAGE 行数结构）抓出 → kill 双作业；指纹核验确认原始产物无损于 quarantine → 复位；垃圾入 `.prev_*_aborted_retrain_partial`；生成器修复（写嵌套键+硬断言无顶层键+校验查嵌套键+断言无旧入口引用）；**新增队列侧验证**：resubmit 后用 describe 读队列实际收到的 imageConfig.imageCommand 确认引用正确入口。r2 重发 cgj6l/zyyfr |

## 实验进度

- **回归测试（§7.1）**：5 个新测试文件 20 个用例已写完，其中 18 个不依赖 torch 的用例本地全绿（含既有 parity 测试无回归）；torch 用例（冻结 teacher、两项损失）进入烟测作业的 pytest 门禁。
- **烟测作业**：`t-20261127155127-lpddk` 已提交并运行中（16:06 依赖链完成，16:07 进入 pytest 门禁）——pytest 门禁 → A2 臂（真 bank，3 batch）→ A1 臂（空 bank，3 batch）→ 自动验收器写 `smoke_verdict.json`。
- **E1（固定 batch 回放一致性）**：烟测已全绿，作业 `t-20261127165301-hsf2o` 已提交（2026-11-27 16:53）——
  - 三臂配置 `configs/adv_pilot_20261122/alfworld_e1replay_{a0,a1,a2}_r1.yaml`：全部回放 A2 烟测落盘 rows（同一行集，只差辅助配置）。A0 = aux_weight 0（纯成败）；A1 = aux_weight 0.05 + zero_guided（辅助机制运行但 d_bank≡0，结构性零）；A2 = aux_weight 0.05 原始行（真 bank）。
  - 入口 `scripts/entry_e1_replay_8gpu_20261127_r1.sh`：依赖链 → 编译门 → 模型预拷 → 24 个 rows 文件 cmp 校验暂存 → 三臂 torchrun（rank 对齐分片）→ λ 探针（§5.2，4 个 λ 并行 cuda:0-3）→ 验收器写 `e1_verdict.json`。
  - 放行断言：A0/A1 adapter digest 逐位一致（空 bank = 结构性零，§7.1 多 rank 用例的 8 卡版）；A2 digest 不同且**与在线 A2 烟测 digest 逐位一致**（回放 = 在线的最强证据）；A2 有真实 bank 信号（d_bank>0）；A1 aux 计数>0 但 aux_loss≡0；三臂 episode plan digest 一致、namespace=pair-seed-17。
  - λ 探针输出 `lambda_probe_summary.json`（各 λ 的 ‖λg_H‖/‖g_R‖ 与 cosine），按 5–10% band 定 E2 辅助权重。
- **E2（9B 10 步筛选）**：工具链已备齐，待 E1 verdict + λ 定值即提交——
  - 训练配置 `alfworld_e2_{a0,a2}_r1.yaml`（10 batch，A0 aux=0 / A2 aux=λ 占位 0.05，入口按 E2_LAMBDA 环境变量改写）；评测配置 `eval_e2_dev_{a0,a2}_r1.yaml`（96 题面板，max_actions=48 与训练一致，workers=8，adapter 经 `RSI_POLICY_ADAPTER` 注入）。
  - dev 面板已冻结：`scripts/make_e2_dev_panel.py` 从冻结 weight_dev（788 题）按 6 个任务家族比例分层抽 96 题（seed 17），面板 digest `47de1bc1…`，独立 eval manifest `data/splits/e2_dev_panel_96_manifest.json`（digest `b188a57f…` 与加载器重算一致，group 不相交校验通过）。
  - 入口 `scripts/entry_e2_screen_8gpu_20261127_r1.sh`：依赖链 → pytest 门禁 → 模型预拷 → 配置改写 + 旧产物挪 `_prev_<ts>`（不覆盖）→ 双 manifest prepare/validate → 两臂训练 → 两臂 seed 42 面板评测 → 验收器写 `e2_screen_verdict.json`。
  - 放行断言（预注册 §6.1）：A2−A0 配对成功率 ≥ +3pp；≥1 任务家族失败率严格下降；A2 截断率（`terminated_reason=max_actions`）上升 ≤ 2pp；A2 d_bank>0；两臂 init adapter digest 一致；A2 adapter ≠ A0。
- E3（9B 完整 42 batch 三臂对照）：待 E2。
- **E2 发车前预检（2026-11-27 21:5x，把当晚三个工具链 bug 的教训反向应用到 E2 入口）**：①E2 两臂配置的 `dump_rows_dir` 同样继承自 smoke3 基配置指向 r1 烟测 rows 目录（**同款污染 bug 已埋下**）——已改写为各自 campaign 自己的 rows 目录并断言；②E2 入口补幂等守卫（`runs/e2_screen_verdict.json` 已存在即跳过——§6.1 阈值预注册，plain 模式重跑到边缘 verdict 翻转属结果购物）；③校验器 `per_task` 路径修正（真实 schema 在 `result.per_task`，顶层无此键；对照 e1_alfworld_*_pair 真实产物核实，同时补 eval 产物 ok=true 检查）；④`fam()` 家族切分对 alfworld 冒号格式 task_id 验证本来就正确、adapter.pt / lora.init_adapter_digest / eval CLI 参数逐一对照代码核实无误；⑤校验器用真实 schema 合成夹具双向验证：正例 15 项全 PASS rc=0，负例（Δ+2.08pp<3pp）正确 FAIL rc=1。
- 27B 线：formal 作业 `t-20261127125014-o2cox` **Succeeded**（confirm 24 组 +0.125；其 veto 审计臂被证实用了 F11 前旧代码 schema v1 作废，guid 臂 v2 干净 delta=0.02276 已被 r2 烟测交叉核对 abs_diff 0.0023）。r2 干净重跑：烟测 `t-20261127172408-wydbx` 全链跑通，校验器修复（changed_view 公式）后本地重算 **20/20 全绿**——**关键结论：champion bank（7e1ee5ec）在全部 64 个烟测决策上不进决策前视图（guided 前缀==student prompt），gap≡0 结构性，veto_dead 为真；转换 bank 每个视图必变、delta 0.0205≈6.2×对照**。64 任务正式审计 `t-20261127192824-u2eqk` 已提交（Succeeded，formal artifact：guid delta 0.022761、ok=true）。见 `docs/alfworld_27b_prerequisite_audit_r2_20261127.md`。
- **27B 短跑（§6.3.4）材料备齐（11-28）**：见新文档 `docs/alfworld_27b_shortrun_20261128.md`——入口 `entry_e2_shortrun_8gpu_27B_20261128_r1.sh`（9B E2 设计在 27B 尺度：A0/A2 配对 42 batch + 96 题面板 4 臂评测含 base/champion 记录臂，verifier 预注册门同 9B E2）+ 12 个派生配置 + 12 题烟测面板 + 烟测/正式双队列 yaml；静态校验 + verifier 合成夹具双向验证全过。发车门：27B 烟测（SMOKE 模式 2 batch/12 题）绿 + 9B E2 verdict 绿（成本门，非证据替代）。27B 10-step 烟测 vcqij（r4）已 Succeed，decision dump 证实 F2 配对打分在 27B 跑通（550 决策/rank 全 teacher_status=ok）。

## 正式结果

（formal artifact 待补；smoke/diagnostic 单独标注如下。）

### formal artifact（RED）：E2 修复版信号 10-batch 配对筛选（2026-11-28，救援并行评测）— **verdict ok=false，§6.1 三门全败**

- **verdict**：`runs/e2_screen_verdict.json`（本地 verifier `scripts/verify_e2_screen_20261128.py` v2，torch-free 复算于 22:22 双臂产物落盘后；provenance 记录救援上下文 + manifest-authoritative 缺口 + 门禁施加于预注册 96 题子集）。
- **产物**：a0=`eval_e2_dev_a0_r1/eval/eval_weight_dev_minimal_1beba6d6_42_fd335f93*.json`（job t-20261128160844-cgj6l，Succeed）；a2=`eval_e2_dev_a2_r1/eval/eval_weight_dev_minimal_1beba6d6_42_c644f507*.json`（job t-20261128160845-zyyfr，Succeed）。均 788 题（全量池回落，见缺口段）、ok=true；配对链经日志核验（a0 作业 8 worker 全载 a0 adapter、a2 全载 a2 adapter，strict=True，无装反）。
- **预注册门（96 题面板子集，digest b188a57f）**：
  | 门 | 阈值 | 实测 | 判定 |
  |---|---|---|---|
  | A2−A0 配对成功率 | ≥ +3pp | **−5.21pp**（A0 39.58% vs A2 34.38%） | ❌ |
  | ≥1 家族失败率严格下降 | ≥1 | **0/6**（全升或持平） | ❌ |
  | A2 截断率上升 | ≤ +2pp | **+13.5pp**（47/96 → 60/96） | ❌ |
- **训练侧检查全 PASS**：两臂 train_result ok=true、10 batches、init adapter digest 一致（e4ae23f5）、A2≠A0（66d0fc86 vs 11350e6b）、A2 有真实 bank 信号（d_bank_abs_mean ~0.005-0.025，非零非噪声）。
- **record-only 全量池（788 题，高功率 secondary）**：A0 37.94% vs A2 36.68%，Δ=−1.27pp（方向一致）；家族明细仅 pick_two_obj_and_place 改善（−6/177），其余 5 族全差（+1~+7），总失败 +10/788。
- **解读（白话）**：P0-P2 修复后的老师打分信号是**真实的**（d_bank 非零、真 bank 效应），但它在 10 batch 配对训练里**没有转化为成功率收益，反而有害**——最醒目的机制线索是截断率 +13.5pp：带辅助信号的策略明显更"拖沓"（更多 episode 走满 48 步上限），家族面全线小幅变差。修复解决了"信号是噪声"的问题，但没解决"信号是否有用"的问题。
- **后果**：按预注册发车门（27B 烟测绿 + **9B E2 verdict 绿**），**27B 短跑被本门禁阻断**——E2 筛选正是为"要不要花 27B 的钱"设计的 GO/NO-GO，它完成了自己的职责（省下 27B ~16-20h×8 卡的无效支出）。E3（同信号 42 batch×3 seeds）同理不具发车条件。不重跑翻门（plain 模式跑到边缘翻转=结果购物）。
- **下一步是研究决策不是工程决策**（选项见主线对话/问题史）：λ 敏感性（9B 重筛 λ=0.01，新预注册）、截断机制离线分析（现有 rows/decisions 免 GPU）、或接受 Only-RL 为本周期冠军。待用户定夺。

### smoke：P0/P2 配对修复链烟测（2026-11-27 16:51，t-20261127155127-lpddk，attempt 2）— **全绿**

作业链路：pytest 门禁 58 用例全绿（首次 attempt 门禁拦下 1 个生产 bug + 3 个测试假设错误，见问题史）→ A2 臂（真 bank，3 批）→ A1 臂（空 bank，3 批）→ 21 项验收全 PASS。关键读数：

| 检查 | 结果 |
|---|---|
| A2 行质量 | 950 行全部 `teacher_status=ok`，真 bank 改变全部 950 个前缀（`d_bank_abs_mean`≈0.007–0.027） |
| A2 辅助项 | aux 机制运行（24 个批次行 aux_decisions>0）、aux_loss 非零（~1e-4 量级，逐批有正有负） |
| A1 空 bank | guided==plain 全行成立（changed=0）、aux_loss≡0、d_bank≡0（结构性零成立） |
| 配对同一性 | 两臂 episode plan digest 一致（6fa8abf7…）、namespace=pair-seed-17 |
| 训练有效性 | 两臂奖励非退化（A2 trace mean=0.500）、各 3 次有效 optimizer step、3 批 rows 落盘（24 文件） |

verdict：`runs/harnessopd_adv_alfworld_paired_smoke_a2_r1/smoke_verdict.json`，ok=true。**P0/P1/P2 修复链在此 9B×8 卡端到端路径上成立，进入 E1。**

### diagnostic：E1 固定 batch 回放一致性（2026-11-27 16:53 提交，t-20261127165301-hsf2o）— **失败，诊断中**

17:34 verdict ok=**false**，18 项 PASS、2 项 FAIL：

- ❌ A0/A1 adapter digest 不一致（`15bb4102…` vs `428f8829…`）——A1 的 aux_loss 全批 ≡0.0、d_bank ≡0，数学上梯度严格相等，digest 本应逐位一致
- ❌ A2 回放 digest ≠ 在线 A2 烟测 digest（`10c2faa5…` vs `ca6c1de3…`）
- ✅ 其余全过：三臂行数/token 总量与 dump 完全一致（265/304/381 行、9369/11412/14191 token）、A1 空 bank 结构性零成立、A2 有真实 bank 信号、plan digest 一致、namespace=pair-seed-17
- λ 探针：5–10% band 为空（λ=0.01→2.91%、0.05→11.62%、0.1→22.97%、0.5→114.93%，接近线性 ratio≈291%·λ）。按预注册回退取带外最近值 → **λ=0.05**（距带上沿 1.6pp，比 λ=0.01 距带下沿 2.1pp 更近）

诊断结论（确定性探针 `t-20261127175339-dgde5`，18:26 verdict，经校验器修复后本地重算确认）：

- **plain 模式 step-0 前向逐位确定且跨作业复现**：在线 A2 / E1 三臂 / 探针 run1/2 的 per-rank token_adv_loss 值 verbatim 全同——回放管线对在线在 step-0 忠实，"A2 回放≠在线"不是数据/切分问题
- **plain 模式 run-to-run digest 发散（d1≠d2）**：分歧严格发生在 step-0 的**更新**（反传/优化器），与前向无关；与"SDPA flash 反传原子累加被 AdamW 放大"假设一致
- **F12 确定性捆绑（RSI_DETERMINISTIC=1 + RSI_ATTN_IMPL=eager + CUBLAS_WORKSPACE_CONFIG=:4096:8）完整恢复逐位复现**：d3==d4，且跨队列 attempt 三次复现同一 digest（7b800870…）；eager 前向数值与 sdpa 不同属预期（换实现）
- 附注：探针首跑 verdict 曾报"step-0 不一致→FATAL"，系校验器 zip 行数错位 bug（见问题史），修复后重算 step0_forward_deterministic=True；E1 作业重试会覆盖 a0/a1/a2 的 train 产物（rows 输入目录不受影响），本文引用的 E1 digest 为 attempt-1 产物

→ **E1-r2 方案已定并已提交**（`t-20261127193446-tve6l`，8 卡，19:34）：在线 A2 烟测重跑（det 捆绑，3 批，真 bank）落盘新 rows → 三臂回放（det 捆绑）→ 门禁不变（A0/A1 逐位一致、A2 回放==在线逐位一致），全部在确定性数值域内判定。E2 等 E1-r2 绿后提交（λ=0.05 已是 E2 入口默认值）。
  - 运行注记：attempt 1/2 因入口 STAGE 3 的 rows 键错配静默失败（训练本身成功、`ls` 检查目录错位 rc=2，见问题史"r2 STAGE 3 rows 键错配"行）；21:09 入口修复落盘，attempt 3 起跑修复后代码（本次修复正好赶在 attempt 3 的脚本拷贝之前，无需人工停作业）。attempt 1/2 曾把 det rows 误写进 r1 烟测 rows 目录，已从暂存副本恢复并哈希校验（同问题史行）。

### diagnostic：E1-r2 固定批回放一致性（F12 确定性域，t-20261127193446-tve6l attempt 3，22:3x verdict）— **全绿，E1 门禁通过**

23/23 检查全 PASS。关键读数：

| 检查 | 结果 |
|---|---|
| **A0 == A1 adapter digest 逐位一致** | c0af5a0e… == c0af5a0e…（空 bank 结构性零在确定性数值域内成立） |
| **A2 回放 == A2 在线 det 逐位一致** | 9a69bff3… == 9a69bff3…（回放管线忠实于在线的最强证据） |
| A1 辅助机制运行但恒零 | aux 计数 238/步、aux_loss≡0.0 全步、d_bank≡0 |
| A2 真实 bank 信号 | d_bank>0、aux_loss>0 |
| 配对同一性 | 4 路 episode plan digest 一致（6fa8abf7…）、namespace=pair-seed-17 |
| 输入完整性 | 24 个 rows 文件逐字节 cmp 暂存 |

verdict：`runs/harnessopd_e1_det_r2/e1_det_verdict.json`，ok=true。**E1 门禁（A0/A1 逐位一致 + A2 回放==在线）在 F12 确定性捆绑下完整通过，进入 E2。**

- **E2（9B 10 步筛选）**：E1-r2 绿后立即提交，作业 `t-20261127223850-4ddzx`（22:38，8 卡，队列 2334 优先级 5，λ=0.05）。发车前完成了预检审计（问题史"E2 发车前预检"行：修掉配置继承的 dump_rows_dir 污染、补幂等守卫、校验器 per_task schema 修正+正负夹具双向验证）。**r1 六次 attempt 全崩**（依赖链问题，见问题史"E2 根因定案+共享依赖链修复"行），4ddzx 已终态 failed。r2（`t-20261128020344-yphbb`，02:03）又死于依赖链两连 bug（EXDEV rename、pip accelerate resolver 回滚 triton pin，12 attempt 全在 STAGE 1 即 FATAL、零 GPU 时浪费，守卫拦截）。终版依赖链（tilelang rmtree 中和 + accelerate 提前 --no-deps + triton 3.8.0 获胜）随 **r3 `t-20261128023213-hkoeq`（02:32）** 发车：同配置同 λ=0.05。预计 8-12 小时：pytest 门禁 → A0（aux=0 空 bank）10 批 → A2（aux=0.05 真 bank）10 批 → 双臂 96 题冻结 dev 面板 seed 42 评测 → 验收器。放行标准（预注册 §6.1）：A2−A0 ≥ +3pp、≥1 家族失败率降、截断率升 ≤2pp、A2 有 bank 信号。
  - **hkoeq 实际运行时间线（11-28）**：attempt 1（02:45 entry run）训完双臂后 04:23 死于 eval 配置 `ProtocolViolation: runtime.profile is REQUIRED`（=07:52 已修复的协议键缺失 bug，死因从 pod 日志定案）；attempt 2（04:37）同因再死；**attempt 3（06:15 entry run，当前 pod hkoeq-2）**训练阶段 06:20-08:05 完成（A0 10 步 + A2 10 步，末步 reward 0.4375-0.5 健康、d_bank_abs_mean ~0.025、grad_norm ~1.25），08:05 起进 STAGE 7 评测——已吃到 07:52 修复的配置，评测无 violation。quarantine 目录三批（02:45/04:37/06:15）为三次 entry run 的证据；浪费 2×~1.7h 9B GPU 时，retryConfig 自动恢复。
  - **评测串行发现（09:5x）**：E2 入口漏导出 `RSI_PANEL_WORKERS`，96 题评测落到 workers=1 串行路径（8 卡只有 1 卡算，e2_a0_eval_full.log 静默为正常——run_panel 本就不打逐题日志）。已在 9B E2 入口补 `RSI_PANEL_WORKERS=8` + provider 缓存预热（bwozi r7-proven 模式；运行中 attempt 用 pod 本地副本，改 JuiceFS 源安全，重试受益）→ 27B 短跑入口从第一天就带该修复。评测串行不致命，只拖 verdict 时点（预计当日午后）。
  - **19:0x 追加发现——"96 题面板"从未被真正执行（manifest-authoritative 缺口）**：r2 并行评测的逐题日志计数（a2 至 787、a0 至 ~473）远超 96。代码取证：`suite.split_manifest` 只在 `suite.manifest_is_authoritative: true` 时才收窄任务集（task_resolver.py:36、service.py:132、parallel.py:109），而 **eval 配置（eval_e2_dev_{a0,a2}_r1.yaml）没有这个键** → 双路径都回落到 `provider.public_tasks("weight_dev")` = **788 全量**。影响回溯：hkoeq attempt 3 的串行评测也在评 788 题（788×~33s≈7.2h+，这正是"串行 7h24m 无产物"的真实原因——此前"预计 3.2-6.4h"的预估基于 96 题是错的，串行根因仍未错：workers=1 只有 1 卡在算）。train 配置都有该键（line 48），唯 eval 配置缺。
  - **处置（19:1x-19:2x）**：①**不停跑**——双臂跑同一 788 题枚举、同配置同 seed，配对纪律完好；96 题面板 manifest（digest b188a57f，评测开跑前冻结）的 task_ids 是 788 的精确子集 → **预注册 §6.1 门禁施加在 96 题子集上**（事后按预注册 id 清单过滤≠结果购物），788 全量作高功率 secondary 记录；②verifier 升级 v2：门禁查"面板子集 96 id 全覆盖"+ 原四门于子集、全量池入 `full_pool_record_only`、provenance 记录缺口与门禁映射；夹具升级（真格式 task id + 20 非面板题模拟全量 + fixture manifest）——POS 全过 rc=0 / NEG 恰好 +3pp 门拒绝；③27B 全部 8 个 eval 配置补 `manifest_is_authoritative: true`（否则 27B 短跑 4 臂会各评 788 题）；④**9B eval 配置不动**（a0 作业 retry 5 会重读配置——中途改会造成 a0 重试 96 题 vs a2 已跑 788 题的配对不对称），保持原样作为运行记录。
  - **11-29 01:4x 追加——缺口下面的第二层地雷（resolve_path 相对路径陷阱，λ=0.01 烟测踩中后挖出）**：上面 ③ 给 27B 配置补 authoritative 键时，其 `suite.split_manifest` 仍是相对路径（`data/splits/...`）——而 `CampaignConfig.resolve_path` 对相对路径按**配置文件所在目录**（configs/adv_pilot_20261122/）解析，不是仓库根；且 `rsi.cli data prepare` 在解析路径缺文件时会**静默生成一份全量池 manifest**（788 题 weight_dev + 全套 role，digest 自洽、校验全过）。昨天 r2 救援（16:26）与 λ=0.01 烟测 gtcpz STAGE 5（00:12）的 data prepare 各在 configs/adv_pilot_20261122/data/splits/ 下生成了一个同名毒文件——**若给带相对路径的 eval 配置补上 authoritative 键，收窄会"成功"地加载毒文件→照评 788**（λ 烟测 fjibi 实证：worker 分片 98/99=788 题）。处置：毒文件检疫至 `configs/adv_pilot_20261122/data/splits.prev_20261129_014832_generated_fullpool/`；λ=0.01 的 3 个 eval 配置与 27B 全部 8 个 eval 配置 split_manifest 改**绝对路径**（train 配置本就是绝对路径故免疫）；真 loader+`_build_assignments` 复验收窄=12 题。**军规：eval 配置的 suite.split_manifest 一律写绝对路径；给配置补 authoritative 键前先确认 resolve_path 落点与 digest。**
  - **11-29 剂量收线与 M2 材料（λ 旋钮在筛选尺度关闭）**：λ=0.01 正式 RED（2/3 门 PASS、截断 +4.17pp FAIL；事故 4「data prepare 覆写预注册面板 manifest」完整记录与修复链见 docs/e2_lambda01_rescreen_and_truncation_analysis_20261128.md 第三部分）→ λ=0.005 收尾剂量点正式 RED（门 1 −1.04pp；docs/e2_lambda005_dose_ladder_20261129.md，剂量响应曲线三点闭合：0.05 有害/0.01 唯一疗效点/0.005 收益坍塌，拖拽地板 ~+3pp）→ 按 CLAUDE.md 三次未解决军规上报 docs/harnessopd_9b_alfworld_three_dose_report_20261129.md（方向 A 收线 / B M2 家族条件化 λ / C 质疑筛选尺度直接发 E3，交用户定夺）→ **方向 B 全套材料已备齐并静态验证、未发车**（预注册 docs/e2_m2_family_conditional_lambda_20261129.md：分支预注册=任一门 FAIL 即双信号方向收线、无 M3；代码三文件最小面改动、默认行为不变、torch-free 单测 6/6 + 真数据回放 1074/3103 精确一致；5 配置逐键 diff；入口含机制点火检查三向夹具；双队列 yaml；关键语义=|D_H| 归一化不变、two_obj 行保留 uniform λ=0.01 精确权重）。E3/27B 发车门维持阻断。
  - **11-29 M2 执行与正式 RED（双信号方向在筛选尺度正式收线）**：用户经结构化提问选择"发 M2 烟测（方向 B）"→ 烟测 t-20261129101634-kgnfx attempt-0 死于 config 已知键遗漏（**军规：新增配置键必须同步注册 src/rsi/config.py 对应节已知键集合，否则 load_config ProtocolViolation；表象=管道空输入 JSONDecodeError 掩盖真因**）→ attempt-1 烟测通过（机制点火 PASS：550 行全带 aux_family_allowed、152 two_obj 行点火、0 越家族违规）→ 正式 t-20261129115546-tau5u attempt-0 死于 STAGE 1 pip torch 30min 超时（**共享链 _deps_alfworld_chain.sh 四处 limit 1800→3600 加固，军规流程改共享文件**；watcher 两条新军规：pod 名每拍动态解析、cml logs 必须 timeout 45 包裹）→ attempt-1 17:28:44 Succeed（训练 50min+评测 3.2h+verifier）。**正式判定 runs/e2_m2_verdict.json ok=false：门 1 FAIL Δ=+1.04pp（39.58→40.62%，< +3pp）、门 2 PASS（two_obj 15→11、simple 4→3）、门 3 PASS（截断 47→48/96）**；机制点火正式版 PASS（4063 行、1049 two_obj 行点火=25.8% 与预测 26% 吻合、0 违规）；788 全池 record-only Δ=+0.38pp 噪声带内；事故 4 防御第 3 次实证（冻结副本读+跑后 live 双面板恢复）。**机制归因收口**：门控精确生效但 5 家族移除 aux 后未回 A0 基线（净 −3 局，被移除梯度本身扰动）、two_obj 收益缩水（15→11 弱于 λ=0.01 的 15→9）——剂量维度（3 点）与空间维度（全家 vs 仅 two_obj）均已正式探索且全部不过门，双信号方向按冻结预注册收线（无 M3、不改门、不重跑）。E3/27B 发车门维持阻断；剩余决策（A 收线入档 / C 质疑筛选尺度）交用户。
  - **11-30 终局：用户定夺方向 A——收线入档**。HarnessOPD 双信号 ALFWorld 线
    在 9B/10 batch 筛选尺度的全部正式探索结束：E1 全绿（23/23 逐位复现）、
    E2 四次正式判定全 RED（λ=0.05 −5.21pp / λ=0.01 +6.25pp 但截断 +4.17pp /
    λ=0.005 −1.04pp / M2 家族条件化 +1.04pp）、E3/27B 发车门**永久阻断**、
    无 M3。结论文档=docs/harnessopd_9b_alfworld_three_dose_report_20261129.md
    （11-30 终记）。后续资源按用户选择转投其他方向（27B WebShop 训练内化线
    独立推进，不受本线影响）。
  - **a2 产物验收（19:2x）**：`eval_e2_dev_a2_r1/eval/eval_weight_dev_minimal_1beba6d6_42_c644f50741320635.json` ok=true、788 题、96 面板 id 全覆盖；面板子集成功率 **34.38%**（33/96）、全量池 36.68%（289/788）；作业终态 **Succeed**。A2 门禁需 A0 面板子集 ≤31.38%（Δ≥+3pp）。a0 进度 473/788（19:26），速率 ~2 题/min，预计 ~22:00 完成。
  - **14:14 现况与用户决策**：A0 串行评测已 6h09m（超悲观上沿 3h38m），训练双臂产物完好（train_result ok=true、10 batches、init adapter digest 一致 e4ae23f5、A2≠A0）。用户条件授权："15:30 如果仍未收尾你就终止该任务然后调整下重新提交，测评可以多提交几个实验并行进行"。**救援方案已备齐并静态校验**（15:00 前）：
    - ①复用已训 adapter（`runs/harnessopd_adv_alfworld_e2_{a0,a2}_r1/train/export/adapter.pt` 完好），**不重训**；
    - ②单臂 eval-only 并行入口 `scripts/entry_e2_eval_parallel_8gpu_20261128_r1.sh`（`E2_EVAL_ARM=a0|a2`：幂等守卫【本臂 eval 产物已存在即跳过】→ 依赖链 staging（cmp+哨兵 5 重试）→ pytest 8 文件门禁 → 9B 模型预拷 → 只 quarantine 本臂 `eval_e2_dev_${ARM}_r1`（**绝不碰 train 目录**）→ panel prepare/validate → 缓存预热 + `RSI_PANEL_WORKERS=8` + `RSI_POLICY_ADAPTER` 注入 rank32/alpha64 → eval；bash -n/哨兵/heredoc 编译全过，env 导出与原 E2 入口逐行一致（OPENAI_API_KEY 行经原始字节核验为纯占位符回退）；
    - ③双队列 yaml `scripts/e2_eval_par_{a0,a2}_8gpu_20261128_r1.yaml`（照抄 e2_screen r2 模板的资源/队列 2334/优先级 5/retry 5/alert 块；desc 422 字符 ≤500；imageCommand staging 哨兵硬失败模拟通过）；
    - ④本地 verifier `scripts/verify_e2_screen_20261128.py`（torch-free，镜像 E2 入口 STAGE 8 PYVERIFY 的全部 16 项预注册检查，同名同阈值；双产物齐后本地跑，写同一路径 `runs/e2_screen_verdict.json` 保持下游门逻辑不变 + 救援 provenance 块）；夹具正负双向验证：POS 16 项全 PASS rc=0，NEG 恰好一项门（+3pp，+2.08pp）拒绝——夹具自纠两处（task_id 家族段被前缀遮蔽致 96 题塌缩 1 家族；delta 期望改按构造精确计算）；
    - ⑤15:30 决策规则（预注册）：verdict 已在→无事；A2 eval 产物已在→停 hkoeq 只提交 A2 并行评测；否则→停 hkoeq（`cml custom_train kill t-20261128023213-hkoeq`，官方命令）提交 a0/a2 双作业并行评测。停止必要性：hkoeq 的串行 A2 评测若继续跑会与并行 A2 的 quarantine 冲突。
  - **15:30 checkpoint 执行（15:30:00 触发）**：探测结果=verdict 无、双臂 eval 产物目录均不存在、A0 串行评测日志 08:06 后零增长（**串行 7h24m 无产物**）、hkoeq running → 触发第三分支：15:31 `kill` hkoeq（终态 **stopped**，官方 stop 流程）；15:31:17/15:31:18 提交双并行评测作业 **a0=`t-20261128153117-c3ktg`、a2=`t-20261128153118-r5jkg`**（均 8 卡，队列 2334 优先级 5，retry 5）。作业描述即规范条目（场景标签/目的/门禁/预估，422 字符）。后续：双臂 eval 产物齐后本地跑 `verify_e2_screen_20261128.py` 写 `runs/e2_screen_verdict.json`（含救援 provenance：rescue-eval-parallel 模式、复用 adapter、双作业 id）。
  - **r1 事故与修复（15:48-16:10，早检日志抓出）**：c3ktg/r5jkg 的 pod 日志显示 `STAGE x/9`——**队列实际执行的是旧 E2 全量入口（重训双臂）而非 6-stage 救援入口**，且其 STAGE 4 把 train 目录一并 quarantine（15:48 a2 作业移走原始产物）。根因：yaml 生成器把 imageCommand 写到**顶层** `imageCommand` 键，而模板结构是 **`imageConfig.imageCommand` 嵌套键**——safe_dump 后两者并存，队列读嵌套的旧版；而我的 round-trip 校验检查的是顶层错键，**等于验了不存在的键**。处置（16:10）：①kill 两作业（终态 stopped，各烧 ~30min staging/重训 GPU 时）；②damage 盘点——原始 train 产物完好于 `.prev_20261128_154817`（指纹逐位匹配提交前核验：a0 66d0fc86 / a2 11350e6b / init e4ae23f5 / 10 batches / adapter.pt 在）；③~9min 部分重训垃圾移入 `.prev_20261128_160805_aborted_retrain_partial`；④原始产物复位 `harnessopd_adv_alfworld_e2_{a0,a2}_r1` 并复验指纹；⑤r1 yaml 改名 `*_r1_BROKEN.yaml` 防误提；⑥生成器修复（写嵌套键 + 硬断言无顶层键 + 校验改查嵌套键 + 断言无旧入口引用），r2 yaml desc 429 字符。**16:08 重发 r2：a0=`t-20261128160844-cgj6l`、a2=`t-20261128160845-zyyfr`**，并新增此前漏掉的关键验证：用 `describe` 读**队列实际收到的** `imageConfig.imageCommand`（两作业均确认引用救援入口+ARM 注入+无旧入口引用+无顶层残键）——r1 的教训：**校验必须对齐队列实际消费的字段路径，而不是自己写入的键名**。
