# 第二轮自进化：Harness 自进化（ALFWorld 27B）——E_2 进化 + iter2 训前终考 + §8 可视化（2026-12-08 开线）

**定位**：第一轮自进化（round B1，见《第一轮自进化_ALFWorld_27B.md》）把教师运行时里的"完成闸门-明显未完成"职责（q）练进了学生权重，交付了训后学生 M_1（C adapter 905cf2b7，final_test 77.86±1.88）和发布残余 bank H_1（60495c0c）。本轮按计划文档（《HarnessOPD_RSI_Code_and_Experiment_Plan.md》）**§4.3 第二轮从实际部署对出发**执行 **Harness 自进化**：让外挂 Harness 自己再进化一代，产出 E_2；并在 iter2 训练开始前给出 student/teacher 两个角色的 final_test 体检报告；同时按 **§8** 用 shadow replay 触发率热图 + UMAP 可视化展示 Harness 各代之间的不同与趋势。

所有数字 formal 口径（smoke/diagnostic 不入档），平台栈与第一轮 final_test 对齐线相同（`songzijun-cto:3050749`），保证同栈可比。

---

## 一、本轮与第一轮的三点不同（白话）

1. **进化对象不同**：第一轮复用第一代冠军 bank（E_1）并把它的一部分练进权重（学生进化）；本轮从**实际部署对 (M_1, H_1) 出发让 Harness 自己长出新职责**（Harness 进化）——提议者读 M_1 在冻结 search_dev 面板上的真实失败片段，产出新组件挂到残余 bank 上。
2. **可视化不同**：第一轮没有 Harness 层面的画像。本轮按计划 §8 冻结一批非 final 决策前缀，让四代 bank（min → E_1 → H_1 → E_2）在**同一批前缀**上做 shadow replay（不跑模型、不跑环境，只驱动 harness 钩子），生成"触发率热图"+"UMAP 版本轨迹图"——一眼看出本轮新 Harness 把行为重心从哪里挪到了哪里。
3. **选择判据不同**：A 线（chqvl）的选择判据是"聚合分超过父 ±1%"（结果 PLATEAU 无冠军）；本轮按 §4.3.3 改为"聚合分允许持平，入选编辑必须对至少一类当前失败产生可观察作用"——因为 M_1 已经很强（77.86%），聚合分提升是高门槛，逐类失败的作用才是本轮要的东西。

## 二、三个工作流（设计）

### 工作流 A：Harness 自进化（产出 E_2）

- **起点**：策略 = M_1（C adapter，`runs/round_b1_27b_20261202_r1_armc/train/export`）；父 bank = H_1 残余（`banks/round_20261202/round_b1_residual`，60495c0c）。
- **协议**：E1-way 机器（已验证）+ §4.3 预算映射——
  - `selection_role: search_dev`（冻结 48 题，seed 42）；
  - **1 代 × 4 候选**（§3.1"筛选上限 4 个候选"预算的精确映射；A 线迭代 3 已记录无 rollout 复用层，预算=父 48 + 4×48 + analysis 64 ≈ 304 episode）；
  - `seed_mode: warm_archive` + `parent_bank` 指向残余——候选从**部署面**长出来（这是与 chqvl 父=empty 的关键差异）；
  - `proposer_policy: base`（M 口径提议者 3 连裸信封的教训，E1-way 已固化为默认）；
  - `evidence_contract: e1_salvage`（E1 实际协议：裸信封打捞+盖章，面板评测是唯一质量过滤）；
  - analysis ON（`evolution_role: work_train` 上限 RSI_ANALYSIS_MAX_TASKS=64）。
- **§4.3.1 候选约束**（本轮新实现 `evolution.proposer_constraints`）：B1 已内化的 finish_clear_pending 职责不得被新组件重新承担（模型权重已接管，重挂=职责打架）；§4.3.2 优先主题"同一状态下失败命令的重复尝试"作为提议方向的提示写入约束块。约束同时记录进 evolve_result 与候选 manifest（可审计）。软化点如实声明：约束是提示层注入 + §8 触发面审计兜底，不是硬拒绝器。
- **产物**：`E_2` = 进化后 runtime bank（champion 或按 §4.3.3 判据采用的最优候选），连同 evolve_result/archive 全谱系。

### 工作流 B：iter2 训前 final_test 体检（134 题 × seeds 42/123/2024）

| 角色 | 部署 | 来源 |
|---|---|---|
| **S2_MIN**（iter2 学生训前 = iter1 训后学生 M_1 + min） | minimal | **复用 12-08 formal C_MIN 产物**（同栈同种子，报告期身份重门：worker 面 0d6e646c / bank 面 1beba6d6 / n=134） |
| **T2_E2**（iter2 教师训前 = M_1 + E_2） | E_2 bank | 新测（驱动 fork 自 run_b1_finaltest_align.py） |

配对读数 T2_E2 − S2_MIN（同 seed 配对，10k task 级 bootstrap）。残余 bank 对 M_1 已证惰性（0/134×3seed 逐位同分），故 S2_MIN 不再重测 residual 面。

### 工作流 C：§8 可视化（触发率热图 + UMAP）

1. **冻结前缀池**：M_1 + minimal 在 probe_dev（32 题，seed 42）跑真实轨迹，dump **每个决策点的决策前公共视图**（PublicView JSON + 冻结提议 + finish 意图），落 prefixes JSONL；按预登记分层抽样 ~64 条（finish 前缀全收 + 失败/重复动作邻接 + 中段对照）。
2. **Shadow replay**（`src/rsi/rounds/shadow.py`，已验证基建）：四代 bank {min 1beba6d6, E_1 full a8107d83, H_1 residual 60495c0c, E_2} × 同一批前缀 → 6 特征矩阵（guidance_injection / observation_rewrite / premature_finish_block / aux_verifier_request / repeated_failed_block / trigger）。
3. **可视化**：①文本热图（`capability_heatmap_20261202.py`，版本 × 特征 + 每步最大变动三项）；②UMAP 2D——(bank, prefix) 同列特征一次拟合同一投影（固定 random_state、同一预处理），按 bank 着色、连版本中心箭头；图 + 报告 JSON 落盘。

## 三、交付判据（本轮收口条件）

1. E_2 落盘（champion 或 §4.3.3 采用记录 + 停止原因），全谱系可审计；
2. T2_E2 formal 三种子全绿（n=134、身份门全过）+ 与 S2_MIN 的配对差值与 CI；
3. §8 三个可视化产物（前缀池 JSONL、shadow 矩阵 JSON、热图 + UMAP 图）；
4. 本文档迭代记录完整，结果回填《第一轮自进化_ALFWorld_27B.md》的续节或 HarnessOPD_results.md。

## 四、边界与不做的事

- **不做 iter2 训练**：本轮到"训前体检 + 可视化"收口；训练（21 步 B2 内化）是下一里程碑，由用户拍板后开线。
- **不改判据、不改 scorer**：评测遵循官方定义；若 E_2 无候选过判据，如实记录"本轮进化无采用项"，教师格按 §4.3.3 语义如实呈现。
- **面板不互推**：search_dev（进化选择）与 final_test（体检）不互推；本轮所有跨面板数字只并排呈现。
- **预算上限**：进化 1 代 × 4 候选 + 前缀采集 1 车 + 终考教师格 1 车（3 卡时拆分可选）；超出即停下汇报。

---

## 五、迭代记录（问题与解决，按时间追加）

### 迭代 1（2026-12-08 14:40，开线 + 设计定型 + 基建盘点）

- 盘点结论：shadow replay（`src/rsi/rounds/shadow.py` + `scripts/shadow_replay_banks.py`）与热图脚本（`capability_heatmap_20261202.py`）为 §8 已备；进化层 E1-way 全套入口/提交脚本可派生；`seed_mode` 当前唯一分支是 `empty_each_round`，`warm_archive` 路径代码已在（`search.py:182` 非 empty 且给了 parent_bank_root 就加载父 bank），但需确认无别处校验拦截；
- 缺口清单：①`proposer_constraints` 约束注入（§4.3.1）未实现；②ALFWorld 版前缀采集器（WebShop 版 `collect_round_probe_prefixes.py` 是 WebShop 语义）未实现；③round-2 终考驱动（复用行 + T2_E2 新测）未实现；④UMAP 渲染脚本未实现；⑤本机无 `umap-learn`。
- 设计决定：进化预算取 1 代 × 4 候选（偏离 E1-way 8 代 × 2 候选的形状，忠实 §3.1/§4.3 预算；A 线迭代 3 的"预算精确映射"先例沿用，偏离已在本文档 §二记录）；教师格评测栈锁定 `songzijun-cto:3050749` 与第一轮 final_test 对齐线同栈。

### 迭代 2（2026-12-08 15:30，基建全量落地 + 两车入队）

- **§4.3.1 约束注入实现并锁死**：`proposer_constraints`（config → SelfProposer → 每次 propose 的提示词，位于 OUTPUT ENVELOPE 之前、不挤掉"Respond now"骨架位）+ service payload 回显；7 个单测（tests/unit/test_evolve_round_b2_constraints.py），全量单测门 377 passed。
- **进化双配置 + 入口 + 提交脚本**：formal（1 代 × 4 候选、caps 8/12、search_dev 48、M_1 adapter、残余父 bank）与 smoke（search_dev_smoke、1 候选、caps 1/1）；入口含 B2 身份门（adapter 905cf2b7 / 父 bank 真加载 digest 60495c0c / 约束两条 verbatim / payload 回显核）与幂等跳过。干跑通过（parent_digest=60495c0c5ee9…）。**提交遇军规㊶再现：描述超 500 字被拒，压缩到 361 字后成功。烟测车 t-20261208145438-jg2eo（14:54 排队）。**
- **§8 前缀采集器**（`collect_round2_prefixes_alfworld.py`）：M_1 + minimal 在 probe_dev 32 题 seed 42 上跑真轨迹，dump 每个决策点的决策前公共视图。设计决定：**重建式而非旁路组件**——minimal 下 loop 在 apply_before_model 前确定性构建视图（loop.py 247-253 行为证），重建视图在采集期逐位校验 `view_digest == 决策记录的 public_view_digest`，不匹配即跳过计数（fail-closed）；无解析动作的决策（veto/parse-fail）照发但 proposal=null（重放驱动按 before_model-only 语义打分，不静默丢弃）。Event JSON→对象重建往返逐位测试通过。
- **分层抽样器**（`select_round2_prefix_sample.py`）：finish 全收（帽 24）+ 重复命令邻接（帽 20）+ 中段对照（帽 20），无 RNG、稳定序，合成池 100 条验证过。
- **§8 重放驱动**（`shadow_replay_round2_alfworld.py`）：真对象重建（组件读 `ev.observation.content` 需要真 Event/Observation；重放视角损失 provenance/cost 字段，已如实注明——§8 特征路径不读它们）；null-proposal 行**预拆分**走 before_model-only 路径（组件会直接解引用 proposal 字段，None 会崩）；版本级矩阵从合并后行重算，保证 JSON/热图/UMAP 同数。
- **UMAP 渲染器**（`render_round2_harness_umap.py`）：10 维行为向量（6 规范特征 + aux_calls + guidance 长度 log1p + 活跃组件数 + 组件错误数；前缀位置特征排除以免按剧情位置而非 Harness 行为聚类）；单次拟合同一投影（random_state=42）、版本着色、版本中心演化箭头、成对中心距入报告 JSON。本机 umap-learn 实测可用（此前盘点有误已修正）；PCA 降级路径保留且在报告 method 字段如实标注。合成四版本矩阵端到端验证：h1_res 与 min 中心距 0.15（惰性残余在合成数据上亦复现）。
- **iter2 训前终考驱动**（`run_round2_pretrain_finaltest.py`）：S2_MIN 复用 12-08 formal C_MIN 工件（载入时身份重门 0d6e646c/1beba6d6/n=134/逐任务行齐，三种子 macro 79.85/77.61/76.12=77.86±1.88 逐位对上），T2_E2 新测（E_2 digest 载入时发现并记录，无冻结前缀）；配对差 + 10k bootstrap（seed 20261207 口径）。面板可比性锁定 `e1_alfworld_v2_confirm.json`（对齐线同款 manifest）。**关键事实：base 面 944c658d 绑定路径串 /tmp/rsi_models/Qwen3.5-27B（policy_identity_digest 含 resolve 后路径）——本地干跑必须用同款路径串才复现该面**。formal/smoke 双干跑全过（身份链 944c658d/0d6e646c/905cf2b7 逐位恢复）。
- **采集车提交**：t-20261208150638-wnt6k（15:06 排队，8 分片 × 1 GPU，采集+冻结抽样一体；入口含 probe_dev=32 断言与幂等跳过）。队列表条目随任务标签走（统一清单在飞书侧）。
- 在轨：evolve smoke（jg2eo）+ 前缀采集（wnt6k）两车排队中；待绿后依序推 evolve formal → T2_E2 formal 三车 → shadow replay + 热图 + UMAP。

（后续迭代按时间追加）
