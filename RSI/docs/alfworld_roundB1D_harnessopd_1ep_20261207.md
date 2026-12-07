# ALFWorld 9B Round-B1-D：legacy-HarnessOPD 信号臂一个 epoch（2026-12-07）

状态：**链路已构建 + 离线预验证全绿，待烟测**。前置：§7.1 三臂验收 formal 判读完成（晋级门未过，见 `alfworld_roundB1_9B_adapteval_20261206.md` 迭代 3）→ 用户指示「直接用 HarnessOPD 训一个 epoch」→ 本实验。

## 一、目的（白话）

三臂验收的失败点在**教师信号形态**：fmdlx 的 B/C 臂用的是"教师分 − 学生自己分"（sampled_teacher_gap），这个信号混入了"教师策略 vs 学生策略"的漂移差，不纯是 harness 带来的能力差。而 12-02 t3am 线赢的那套 HarnessOPD（训后反超教师 9B +20.65pp）用的是**同一位冻结教师在同一动作上的两种视角之差**——"教师带 q 指引看 − 教师不带看"，信号隔离了策略漂移，纯测 harness（q）效应，正是探针测出的 +15.1pp 那个缺口。

本实验把学生（9B 基座 + 残余 bank）用这个 legacy 信号形态训**一个完整 epoch = 42 步**（batches 0-41，约等于 work_train 664 题过一遍），然后按统一四格验收看它能不能把 q 真正压进权重。

训练前的教师和学生**已有 formal 实测**（探针 formal 就是这个测评，decision_dev 96 题 × seeds 42/123，按 §7.2 缓存复用规则不重烧；12-07 又补测第三组 seed 7——见 `alfworld_roundB1_probe_s7_supplement_20261207.md`，n=3 均值±标准差为补充读数，**四格验收门仍按冻结 2-seed 协议判读**）：

| 训练前 | 格 | s42 | s123 | s7（补测） | n=3 均值±标准差 | 冻结门用值（2-seed） |
|---|---|---|---|---|---|---|
| **教师** old_full | (M_parent, 完整 bank a8107d83) | 34.375% | 46.875% | 44.792% | 42.014 ± 6.70 pp | **40.625%** |
| **学生** old_min | (M_parent, 残余 bank 60495c0c) | 23.958% | 27.083% | 28.125% | 26.389 ± 2.17 pp | **25.521%** |
| 缺口 | E−R | +10.417pp | +19.792pp | +16.667pp | +15.625 ± 4.77 pp（3/3 同向） | **+15.1pp**（要内化的目标能力） |

## 二、实现

- **信号**：`training.auxiliary_mode: paired_differential`——现行 v2 机制里本来就有这条分支（`hf_reference.py` 的 else 分支）：d_bank = `paired_d_bank_vector(guided, plain)` = 冻结轮首教师在**同一学生采样动作**上"残差+q overlay 视角 − 纯残差视角"的逐 token 差，经 `cispo_paired_aux_row_loss` 进 CISPO。capability 门（finish_clear_pending 触发）+ `aux_weight 0.01` + `gap_clip 2.0`（opd.gap_clip）。**不是**复活 legacy aligned-target CE 路径：`opd.lambda` 与 `legacy_projected_gap_weight` 保持 0（service.py:594 在 opd_as_advantage 方法下禁非零，guide §9.2 防双计）——"legacy"指的是**信号形态**（纯 bank 效应差），不是旧损失代码
- **服务契约**（service.py:343）：paired_differential + harness_plan ON 合法的条件是 `harness_plan.train_arm` / `teacher_base_bank` **不设**——D 配置删掉模板里的 train_arm、不设 base bank（plain = 学生自己的残差视角）
- **共享与对照**：42 步 schedule 由同一确定性导出器生成，**batches 0-20 与 fmdlx 三臂冻结调度逐位一致**（已断言），batches 21-41 补全 epoch——D 与三臂在前半 epoch 上同任务同种子，可直接对照
- 其余全部沿用 fmdlx 已证形态：学生=基座（无 init_adapter）、教师=冻结轮首基座（snapshot empty）、lr 5e-6、eprps 2（8 rank × 2 = 16 局/步）、seed 17 / pair-seed-17、dep 链+镜像（songzijun-cto:3050749）+ pytest 门 + 模型预拷 + 后端探针（triton 3.8.0 钉、tilelang 必须 dead）
- 入口 `scripts/entry_round_b1dtrain_alfworld9B_8gpu_20261207_r1.sh`（fork fmdlx 入口，单臂化 + D 专属断言）；提交 `scripts/submit_round_b1dtrain_alfworld9B_8gpu_20261207_r1.sh`（formal 有探针 GREEN 预登记门——探针已 GREEN）
- 离线预验证电池 `scripts/_offline_battery_b1d_20261207.py`：从入口文件**逐字抽取** python 块执行（不重打）

## 三、离线预验证（全部通过后才能提交）

1. 42 步 schedule 导出（seed 17 同模板）：42 × 16 局，**前 21 步与 fmdlx 冻结调度逐位一致**（入口自己的断言块跑过：`schedule prefix 0-20 byte-identical to fmdlx frozen schedule: OK`），seeds 跨 17..41032
2. bank 钉死：residual 60495c0c… / overlay a99e6e7b…（逐字重放 STAGE 4 块）
3. D-source 替换块逐字重放：auxiliary_mode→paired_differential、train_arm 删除、base bank 不设、aux 0.01、bank/schedule 实值代入、七个 ROUND_* 占位符清零断言
4. service `_resolve_round_plan` 对 D cfg 逐字重放：harness_plan ON + paired_differential + no train_arm + frozen_round_start + teacher_plain_bank None —— **这一步抓出一个真 bug**：初版把校验放在 prepare-launch 之前而 student_bank 还是占位符（load_bank_ref 必炸）→ 修为替换块直接代入 bank/schedule 实值
5. prepare-launch（scratch 目录，--batches 42）：identity 打印 bank/schedule digest、optimizer_budget=42；随后 D 专属身份断言块逐字重放全过（lr/eprps/预算/batch_start/method=harness_opd_adv_rl/paired_differential/无 train_arm/opd.lambda=0/legacy=0/harness_plan 三键/manifest/seed namespace/reward official）
6. schedule 前缀断言块与 train-health 块 py_compile（后者需训练产物，pod 上跑）

## 四、预登记判读规则（发 formal 前冻结）

验收评测复用 §7.1 的 adapteval 链（decision_dev 96 × seeds 42/123，官方 scorer，逐题配对 10k bootstrap，CI 95%）：

- **①配方总价值** `new_min − old_min` ≥ 0（训练把学生推起来了；点估计+CI，方向性）
- **②教师追平** `new_min − old_full`：方向性读数（≥0 = 训后学生在残余 harness 上追平/反超轮首教师在完整 harness 的成绩，即 +15.1pp 缺口被权重吃掉）
- **③内化读数** `new_full − new_min` 区间**上界 < +2.0pp** = q 已进权重（挂回运行时 q 无增益）
- **④对三臂** `new_min − A_R`（batches 0-20 同任务子集可做任务级配对）：D 信号 vs 纯 outcome，验收"legacy 信号形态是否优于无教师"
- 开发晋级（若①②过且③过）：D 登记候选发布对 (D, R)
- smoke 读数不进正式结论

## 五、迭代记录

### 迭代 1（2026-12-07 上午，链路构建 + 离线预验证）

- 方案考古结论：plan §5.2 三臂（fmdlx）把 legacy 目标关零（opd.lambda=0，"避免附加第二套旧目标"）；t3am 赢线（42 步=1ep，alpha_adv 0.05）的信号形态在现行代码里以 `paired_differential` 分支存活（collector 本就同时算 guided/plain 两种教师分，plan line 141 明说 d_bank = guided − plain 可日志化）——**零代码修改**实现"直接用 HarnessOPD"
- 代码事实：`harness_plan ON` 强制 opd_as_advantage 方法、后者禁 legacy 权重（service.py:594/602）→ 复活旧路径不可行；paired_differential + harness_plan 合法但要求 train_arm/teacher_base_bank 不设（service.py:343）→ D 配置成立
- 预验证抓出并修掉：①入口校验序 bug（service 校验先于 prepare-launch 跑，占位符未解必炸 → 替换块直接代入 bank/schedule 实值）；②电池抽取器两处（heredoc 引号形式、scratch 目录未建）
- 42 步 schedule 与 fmdlx 前缀逐位一致——确定性导出器实证，跨臂对照成立
- 预算估算：fmdlx 63 步 5.25h → D 42 步 ≈ 3.5-4h + 依赖链/预热 ≈ **5-8h**（8 卡）

### 迭代 2（2026-12-07 上午，smoke 实质全绿 → formal 发车）

**烟测 t-20261207081803-vhj2k（08:18→08:48 succeed，~30min）**——实质判读（非仅看终态）：

- **D 臂专属关键检查过**：`d_bank_abs_mean` = 0.013 / 0.02726（step0/1）**非零**——guided−plain 纯 bank 效应差真实流入 aux 梯度，legacy 信号形态在现行 v2 机制上活体确认
- trigger 漏斗 12/25 每步（capability 门在咬，量级与 fmdlx C 臂 11-55 一致）；paired 模式漏斗键名 = `n_aux_rows_trigger`（fmdlx sampled 模式是 n_aux_rows_used——键名差异，train-health 断言回退分支已覆盖）
- 2/2 批无跳批、mean_r 0.375→0.1875（2 步无结论）；round_manifest：role=B1、teacher_mode=frozen_round_start、snapshot=empty、aux_mode=paired_differential、aux_w=0.01、plain_bank/train_arm 均 ''（契约实证）
- 训练服务自动产 export/ + step_0002（与 fmdlx 布局一致，验收链直接复用 `runs/round_b1d_alfworld9b_20261207_r1/train/export`）

**formal t-20261207084926-xcxui（08:49 发车）**：42 步 × 16 局 = 672 局，预估 5-8h，watcher 在轨；收车后按预登记四判读跑 adapteval 验收（复用 §7.1 链，--arm-dir D=<train/export>，baseline 复用探针 formal）。

备注：烟测发车时踩了任务描述 464>450 字符平台门，压缩后过；formal 提交沿用压缩版描述。

### 迭代 3（2026-12-07 午后，formal 训练收车 + 验收链构建）

**formal 训练 t-20261207084926-xcxui（08:49→15:40 succeed，~6.85h，42 步 42/42）**——实质判读：

- 零跳批；aux 每步咬入（`optimizer_updates_with_aux=42/42`）；paired 触发漏斗全程活跃（每步 trigger 200-615、非零 trigger 对 142-355）
- 产物：export/adapter.pt（**policy d7331b95、parent 63eea503=纯 M_0 血统、adig 1dc08a8a**）+ step_0005..0042 检查点
- round_manifest 身份全对：auxiliary_mode=paired_differential、aux_w=0.01、capability 门开、plain bank 空（军规㊵契约实证）、overlay a99e6e7b、student bank 60495c0c
- 奖励带：first10 0.450 → last10 0.512（+6.2pp，单 epoch 温和上行、无崩塌）
- eval worker 身份离线锁定：sha256(63eea503…|1dc08a8a…) = **e42dfb5b…**（factory 公式，入口 tripwire 用）

**验收链构建（fork §7.1 已证链，零修改原 driver）**：

- driver fork `scripts/run_round_b1_adapteval_d.py`：格 D_R（残余 bank=部署面）/ D_E（完整 bank）；三份 baseline 复用加载器（探针 E=old_full / 探针 R=old_min / §7.1 A_R=outcome-only，全部身份重门）；四预登记门矩阵
- 入口/提交 fork（worker tripwire e42dfb5b；D export 结构预检锁 d7331b95）
- 离线电池全绿：三份加载器对真实产物 192×3 行全过（逐 seed 成功数与已知数字逐位吻合：E 33/45、R 23/26、A_R 42/46）
- 烟测发车（probe_dev 16 题 × seed 42 × 2 格），全绿后 formal（96×2 seed×2 格 + 复用基线，预估 2-2.5h）

### 迭代 4（2026-12-07 晚，formal 验收收车 → **四门全过 = B1-D 开发晋级成立**）

**formal 验收 t-20261207164147-9ikjr（16:41→21:09 succeed，~4.5h）**——实质判读（report ok、960 行 episode、worker tripwire `D=…e42dfb5b` 过、三份基线复用指纹在案、bootstrap 10k/seed 20261206）：

| 格 | s42 | s123 | 池化 |
|---|---|---|---|
| old_min（M_parent+残余，训前学生） | 23/96 | 26/96 | 49/192 = 25.521% |
| old_full（M_parent+完整，训前教师） | 33/96 | 45/96 | 78/192 = 40.625% |
| A_R（纯 outcome 训后，§7.1 复用） | 42/96 | 46/96 | 88/192 = 45.833% |
| **D_R（D adapter+残余=部署面）** | 46/96 | 44/96 | **90/192 = 46.875%** |
| **D_E（D adapter+完整）** | 46/96 | 44/96 | **90/192 = 46.875%**（与 D_R **192 局逐局零分歧**） |

**预登记四门判读**：

- **①配方总价值 D_R−old_min = +21.354pp CI[15.104, 27.604]**（45/4 翻转）→ **PASS 决定性**
- **②教师追平 D_R−old_full = +6.25pp CI[1.042, 11.458]**（20/8）→ **PASS**（不止追平——CI 下界>0 的显著反超：+15.1pp 缺口被权重吃掉后还高出教师起点 6.25pp）
- **③内化读数 D_E−D_R = 0.0pp CI[0.0, 0.0]**（0/0 翻转）→ **PASS 决定性**（上界 0.0 < 2.0 门；挂回完整 bank 增益恰为零，q 完全进权重）
- ④对三臂 D_R−A_R = +1.042pp CI[−3.125, 5.208]（10/8）→ 方向正、CI 跨 0 不显著（legacy 信号形态未显著优于纯 outcome，亦未伤；D 与 A_R 都把学生推到 ~46%）

**按预登记晋级规则（①②过且③过）：B1-D 开发晋级成立，D 登记候选发布对 (D, R)——部署面 = D adapter + 残余 bank 60495c0c（与 D adapter 单独用等价，运行时 bank 对训后策略完全惰性）。**

与 §7.1 三臂（fmdlx sampled_teacher_gap 信号，晋级未过）对照：同样 42 步、同样学生/教师/调度前缀，只换信号形态（教师同动作双视角差 vs 混入策略漂移差）→ 四门从 3 败到全过——**教师信号形态是 HarnessOPD 内化的决定变量**这一论断在 9B ALFWorld 上获得直接因果证据。
