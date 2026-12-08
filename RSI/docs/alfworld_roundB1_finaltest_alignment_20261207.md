# ALFWorld 27B round-B1 final_test 对齐评测(2026-12-07)

## 目的(用户指令)

用户原话:"都测一下final test上的结果,以对齐/mnt/songzijun/HarnessOPD_results.md当中的结果呀"。

背景:B1 部分内化线此前所有数字(student-before 49.31±1.20 / teacher-before 52.43±1.20 /
训后 C_R 56.60±0.60 / C_E 57.29±0.00)都是在 **decision_dev 96 题** 面板上测的;而旧表
HarnessOPD_results.md 的 27B 行(student-before 61.94±1.49 / teacher-before 69.15±0.86 /
训后 72.89±1.55)是在 **final_test 134 题** 面板上测的。两套数字面板不同,不能并排比较——
这正是用户之前问"改变 harness 后性能大幅下降了吗"的根源(面板难度差 ~17pp,教师行
69.16→52.08 跨面板掉落证明了这一点)。

本实验把 B1 线的工件放到**与旧表完全同款的面板+协议**上重测一遍,让数字可以直接并排对齐。

## 协议(与旧表逐项对齐)

- **面板**:final_test 134 题,split manifest = `data/splits/e1_alfworld_v2_confirm.json`
  (1ep-threearm 表格用的同一份文件,sha256 前缀 a292d6d16d349500)。
- **seeds**:42 / 123 / 2024(旧表同款三 seed)。
- **harness**:minimal 与 bank 两种(与旧表 student/teacher 行同款)。
- **模型**:Qwen3.5-27B 基座(/tmp/rsi_models/Qwen3.5-27B,与旧表评测同一路径约定),
  C 行挂 B1 线训出的 arm C LoRA(r32/α64,export 目录 runs/round_b1_27b_20261202_r1_armc/train/export)。
- ** scorer**:官方 scorer,不改。
- **runtime cfg**:configs/rsi_alfworld_react_27b_v3.yaml + evalfill 同款四处覆盖
  (model_path / campaign_id / runs_root / split_manifest),不加 manifest_is_authoritative
  (与 evalfill/evalonly 字节形态一致)。

## 五格设计

| 格 | 内容 | 对齐意义 |
|---|---|---|
| BASE_MIN | 基座 M_0 + minimal | 复测旧表 student-before 行(61.94±1.49)——同协议确定性锚点 |
| C_MIN | arm C adapter + minimal | B1 训后学生——对齐旧表 trained HarnessOPD 行(72.89±1.55) |
| BASE_E | 基座 M_0 + full bank E_1 | B1 teacher-before——对齐旧表 teacher-before 行(注意 bank 谱系不同:旧表用 1ep champion 7e1ee5ec,本行用 B1 full E_1 a8107d83,如实入档) |
| C_R | arm C adapter + residual bank | B1 部署面(pruned) |
| BASE_R | 基座 M_0 + residual bank | harness 效应隔离:同面板同基座,minimal vs bank——直接回答用户"改 harness 是否掉点"的问题 |

跑序:cells-outer(BASE_MIN → C_MIN → BASE_E → C_R → BASE_R),每格跑完 3 个 seed 再进下一格;
即使中途死掉,已完成的格仍是完整的 3-seed 数据。

## 身份冻结(离线预检,2026-12-07 逐位验证通过)

- base 策略面 944c658d…(= M_0;与 evalfill 27b 正式工件同面 → 跨线可比性被身份级钉死)
- C worker 面 0d6e646c…(= sha256(base|adapter_digest),adapter 905cf2b7…,reload 交叉验证)
- bank:minimal 1beba6d6 / residual 60495c0c / full a8107d83
- 所有身份门在跑任何 episode 之前硬失败(adapteval 同款机器)

## 与旧表数字的关系(如实声明)

旧表三行从正式工件现算(不手抄),作为 **非配对参考** 写进报告:
- student_before_min = 61.94±1.49(63.43/60.45/61.94,runs/eval_evalfill_alfworld_27b_minimal)
- teacher_before_bank_7e1ee5ec = 69.15±0.86(68.66/70.15/68.66,runs/eval_evalfill_alfworld_27b_bank)
- trained_harnessopd_min_1ep = 72.89±1.55(runs/1ep_threearm_27b_harnessopd_report.json)

配对比较(同任务同 seed)在本实验内部做:C_MIN−BASE_MIN、C_R−BASE_R、C_MIN−BASE_E,
task 级 10k bootstrap CI(预注册 RNG 20261207)。

BASE_MIN 还自带**确定性锚点复检**:与 evalfill 正式工件逐 seed 对 macro,若逐位一致,
则证明整条链与旧表字节级可比;若有漂移,如实入档(可能来自引擎版本变化)。

## 机器与成本

- 入口:scripts/entry_round_b1_finaltest_align_27B_8gpu_20261207_r1.sh
- 驱动:scripts/run_b1_finaltest_align.py(复用 run_round_b1_adapteval.py 的
  run_eval 严格身份门/per-task 行/配对 bootstrap 机器)
- 规模:5 格 × 3 seed = 15 个 134-题 cell;按 adapteval 实测 ~28s/episode 估算约 15.6h,
  加准备阶段约 16.5h,优先级 5 队列 2334 过夜跑。
- 烟测:同链 cap=3 题/域 × seed 42,先验证 wiring(身份门、bank 加载、adapter 加载、
  工件落盘、报告聚合),再发正式。

## 迭代记录

### 迭代 1(2026-12-07):链路搭建 + 离线预检全绿

- 核对两条线的面板差异(decision_dev 96 vs final_test 134)与旧表协议四要素。
- 发现 evalfill 27b minimal/bank 正式工件仍在(runs/eval_evalfill_alfworld_27b_{minimal,bank}),
  其 base 策略面 = 944c658d…(与 B1 线 M_0 同面)——policy digest 不含 campaign_id,
  因此新 campaign 的身份面可逐位复用冻结值,离线预检可行。
- 离线预检:base 面 944c658d ✓ / C worker 面 0d6e646c ✓ / adapter 905cf2b7 ✓ /
  三 bank digest ✓(本地无 GPU 也能算,policy_identity_digest 不加载权重,
  resolve_path 对绝对路径原样返回)。
- driver+entry 写完,bash -n / py_compile / --dry-run 全部通过。

### 迭代 2(2026-12-07 20:32):烟测 r1 发车

- clone 自 x99y3(8×GPU、队列 2334、优先级 5、JuiceFS rw 挂载继承),job =
  **t-20261207203252-xp8oj**(rsi-roundb1-finaltest-align-27b-8gpu-20261207-smoke-r1)。
- 烟测配置:PANEL=final_test、cap=3 题/域、seed 42、五格全跑(验证身份门/bank 加载/
  adapter 加载/工件落盘/报告聚合/锚点复检)。
- imageCommand 三件套(entry+deps+driver)cmp 逐字节+哨兵+py_compile 五重校验。
- 监视器:120s 快照轮询(describe→podInfos[0].podName→logs 快照),终态匹配
  "succeed"(平台返回值就是 succeed,不是 succeeded)。

### 迭代 3(2026-12-07 23:01-23:10):烟测 r1 实质全绿但收尾崩 → 修复 → r2 重发

- **r1(xp8oj)实质全绿**:五格全部跑完且全 success(每格 n=3、macro=1.0;
  首 cell 169s 含 worker 冷启,后续 ~85-120s/格),5 个 eval 工件全落盘、
  身份门全过、episode jsonl 15 行写完——崩在**聚合段**:
  `KeyError: 'per_task'`。根因:我精简 `comparison()` 时删掉了 per_seed 行里的
  `"per_task"` 键,而 `pooled_pt` 读 `s["per_task"]`(adapteval 原版带这个键)。
- 修复(b3b84d8):恢复该键;另把锚点复检限定 formal 模式(烟测 cap 后 n=3 与
  evalfill n=134 比对无意义)。
- 聚合段用 **r1 真实工件**本地全验:comparison×3、锚点复检、参考值现算
  (61.94±1.49 / 69.15±0.86 / 72.89±1.56,与 HarnessOPD_results.md 行吻合)、
  报告落盘——全部通过。
- **r2 发车**:t-20261207230712-dii54(clone 自 xp8oj,ALIGN_TAG=r2,
  staging 脚本 py_compile 校验驱动),监视器 b27t0xq8d。
- 附注:烟测时另一并行会话在同一仓库提交了 9B/webshop final-test 补测线
  (b5bf49d,campaign 隔离),与本线(27B ALFWorld)无冲突,仅共享队列。

### 迭代 4(2026-12-08 01:05-01:17):烟测 r2 完美收官 → formal 发车

- **r2(dii54)succeed**:五格全跑、ok=True、零 problems、锚点复检正确限定 formal、
  三个配对比较键全部产出。烟测通关。
- **formal 发车**:**t-20261208011710-an2kz**(clone 自 dii54,ALIGN_MODE=formal /
  ALIGN_TAG=r1,425 字符描述),5 格 × 3 seed = 15 个 134-题 cell,预计 16-20h。
- formal 监视器 b43o8gklv:300s 轮询(state / podInfos / eval 工件计数 x/15 /
  关键 console 行 / 报告在场),终态匹配 succeed|failed|killed。

### 迭代 5(2026-12-08 早晨):formal 前 6 格出数 + 锚点漂移根因闭环

- 进度:05:25 STAGE 4 开跑,~20-22min/seed-cell(比预估 63min 快 3 倍),
  07:28 已 6/15(BASE_MIN、C_MIN 两格完整)。
- **早期读数**:BASE_MIN(基座+minimal)67.16/70.15/62.69 → 66.67±3.74;
  **C_MIN(训后学生+minimal)79.85/77.61/76.12 → 77.86±1.88**——同面板配对
  净增益 C_MIN−BASE_MIN = +11.19pp。
- **锚点复检 DRIFT**(设计预期内的信息产出,非事故):BASE_MIN 与 evalfill
  工件逐位不一致(单 seed 差最大 +9.7pp,均值差 +4.7pp,actor 输出 token
  −12.5%)。根因已闭环:**镜像不同**——evalfill 与 1ep 训练车(旧表全部三行)
  用 `cloudml-preset/vllm:0.29.0-cu13.0.2` preset 镜像;本链(clone 自 x99y3)
  用 `songzijun-cto:3050749` 自定义镜像。vllm/torch 版本差 → 采样数值学差 →
  长 episode 轨迹翻转。权重(09-14 未动)、v3 yaml(11-30 未动)、ALFWorld
  相关代码(12-01 后仅 watchdog/WebShop 无关改动)均排除。
- **判读框架(如实入档)**:(a) 旧表三行同一 preset 栈内一致;本表五格同一
  cto 栈内一致;**跨栈绝对值比对带 ~+4.7pp 栈偏置**(BASE_MIN 即栈偏置的
  现测锚)。(b) 栈内干净结论:训后学生在同面板同 harness 配对净增益
  +11.19pp,与旧表栈内 trained−base(+10.95pp)几乎一致=**训练效果跨栈
  复现**;C_MIN 77.86 扣栈偏置 ≈73.2 ≈ 旧表 72.89=绝对水平也栈等价。

### 迭代 6(2026-12-08 07:5x-09:18):formal 被外部停止 → 断点续跑机制 → 9xuev 发车

- an2kz 于 ~07:53 被**外部停止**(state=stopped/已停止,pod Terminated,
  非 failed——retryConfig 只对 FAILED 生效所以无自动重试;停止者不明,
  平台侧无预占记录 preemptible=False)。死点:BASE_E seed42 跑到一半,
  磁盘留下 6 个完整 seed-cell(BASE_MIN×3、C_MIN×3)。
- 教训:监视器终态匹配必须含 **stopped**(此前只匹配 succeed|failed|killed,
  导致停止后轮询空转 1.3h 才发现;且 pod 删除后 console 404,最后快照被
  错误输出覆盖——快照文件是单槽位,终态后不要再覆盖)。
- **resume 机制**(8f68989):driver `--resume` 从盘上工件恢复已完成
  (cell,seed) 对(加载时重过身份面门:policy/bank digest、seed、split),
  cell_stats/rows_by_key/配对比较/报告全部无缝衔接;entry ALIGN_RESUME=1
  跳过命名空间归档(工件即续跑源)。dry-run 预检:6/15 对识别+面校验通过。
- **续跑车 9xuev**(t-20261208091809-9xuev,clone 自 an2kz,ALIGN_RESUME=1,
  监视器 b35tpj74z,终态匹配含 stopped):复用 6 格 + 跑剩余 9 个 seed-cell
  (BASE_E×3、C_R×3、BASE_R×3),估 ~3.5h。

### 迭代 7(2026-12-08 09:xx):用户拍板三 seed 并行 → 分车 + 两次拦截提交事故

- **用户指令**:"可以,如果烟测通过已是formal,就把三seed发起三个实验并充分利用
  各自的八卡来并行加速实验吧"——放弃串行续跑,改为 **每个 seed 一台 8 卡车并行**。
- **入口扩展**(6d07f80):entry 新增 ALIGN_SEEDS / ALIGN_CELLS / ALIGN_CAMPAIGN
  三个覆盖变量;分车 **必须隔离 campaign**(否则本入口的 fresh-namespace 归档守卫
  会把兄弟车的在途工件吃掉——b5bf49d 教训);新增 merge 脚本
  scripts/merge_b1_finaltest_align.py(跨 campaign 合并 + 重跑身份门 + 重复/缺失
  (cell,seed) 对硬失败),已在 6 个真实工件上验证(+11.19pp CI[6.7,15.9] 逐位复现)。
- **事故一(TAG 残留,发车前拦截)**:staging 脚本用 sed 只替换了 ALIGN_MODE,
  `ALIGN_TAG=r2` 残留 → 三车会共用 OUT_DIR(报告/console 互相覆盖)。9xuev 停车
  (尚在 STAGE 1 零浪费),r1 三车(bg3qm/butxa/ea5zz)提交后立即发现、全部停车
  (STAGE 0-1 阶段,零 GPU 浪费),按 seed 重建 staging(r1s42/r1s123/r1s2024)重提。
  军规:**staging 脚本 sed 替换必须逐一核对全部 export 行**,imageCommand 内的
  export 会覆盖 clone --env。
- **事故二(重复提交,发车后 5 分钟内拦截)**:第一次 r2 提交循环实际成功
  (f9cs9/tualc/6hwa8),但 grep 模式位数写错({12} 应为 {14})没打印 job ID,
  误判失败又补发了一套(fqjmf/6dupe/icnie)——平台允许同名 job 共存。同 seed
  两车并发会互踩 campaign 命名空间(归档守卫吃掉对方在途工件)。立即停车后发
  一套,只留先发三车。军规:**clone 成功判定不能依赖 grep 打印;重提前先
  list 核对同名 job 是否已存在**。
- **最终三车(全部 describe 穿透验证 payload)**:
  - s42 = t-20261208094141-f9cs9(TAG r1s42,campaign …_s42)
  - s123 = t-20261208094142-tualc(TAG r1s123,campaign …_s123)
  - s2024 = t-20261208094144-6hwa8(TAG r1s2024,campaign …_s2024)
  每车跑 BASE_E / C_R / BASE_R × 本 seed(3 个 134-题 cell),BASE_MIN/C_MIN
  6 格已在父 campaign formal 落盘。监视器 bz0whbi8b(300s 轮询,终态匹配
  succeed|failed|killed|stopped)。
- 预计每车 prep ~15-25min + 3 cell × ~20-22min ≈ 1.5h 全部收口;之后
  merge 四个 campaign 出全表(5 格 × 3 seed)。

### 迭代 8(2026-12-08 11:17-11:45):三车全部 succeed → 合并出全表 → 正式收口

- 三车先后 succeed 并打哨兵行:s123 11:17:15 / s2024 11:21:53 / s42 11:28:30,
  每车 3/3 工件落盘;9 个分车工件 + 父 campaign 6 个 = 15/15。
- **merge(merge_b1_finaltest_align.py)ok=True**:15 对全载入、身份门全过
  (n=134、policy 面前缀、component_errors 空、跨格任务集相等)、重复/缺失为零。
  报告:runs/round_b1_finaltest_align_27b_formal_r1_merged/finaltest_align_report_merged.json。

#### 正式全表(final_test 134 × seeds 42/123/2024,cto 栈内自洽)

| 格 | 本表 mean±std | 逐 seed | 旧表参考行( preset 栈) | 差 |
|---|---|---|---|---|
| BASE_MIN(基座+minimal) | **66.67±3.76** | 67.16/70.15/62.69 | student-before 61.94±1.49 | +4.73(栈偏置) |
| C_MIN(C+minimal=训后学生) | **77.86±1.88** | 79.85/77.61/76.12 | trained 72.89±1.55 | +4.97(栈偏置) |
| BASE_E(基座+full bank=teacher face) | **73.88±2.59** | 72.39/76.87/72.39 | teacher-before 69.15±0.86(bank 谱系不同,脚注) | +4.73(栈偏置) |
| C_R(C+residual bank=部署面) | **77.86±1.88** | 与 C_MIN 逐位同 | — | — |
| BASE_R(基座+residual bank) | **66.67±3.76** | 与 BASE_MIN 逐位同 | — | — |

#### 配对比较(task 级 10k bootstrap,RNG 20261207,各 402 对)

- **trained_student_vs_base_min(C_MIN−BASE_MIN)= +11.19pp CI[+6.72,+15.92]**
  68 胜 23 负——训练效果决定性;旧表栈内 delta +10.95pp,**跨栈复现**。
- trained_student_vs_b1_teacher(C_MIN−BASE_E)= +3.98pp CI[−0.25,+8.21]
  46 胜 30 负——方向与 dev 面板(+4.17pp 三 seed 同向)一致,但在 134 题面板
  CI 跨 0,不显著(如实入档)。

#### 逐 task 位级核验(支撑读数,全部 3 seed)

- **C_R ≡ C_MIN:success 级 0/134 翻转**——训后学生挂 residual bank 与裸 adapter
  完全等价(部署可甩 bank 的结论在 final_test 复现;dev 面板为 C_E−C_R≈0 零翻转)。
- **BASE_R ≡ BASE_MIN:0/134 翻转**——residual bank 对基座零效应
  (B1 探针"residual 零拦截"在更大面板复现)。
- **BASE_E−BASE_MIN = 7/9/13 个 task 翻转**——full bank 真实改变基座行为
  (触发普查:finish_owner_gate 全 134 触发,s2024 有效改写 30 处);
  teacher face 的 +7.21pp harness 效应是真实的 bank 机制贡献。
  值得注意:旧表 teacher−student = 69.15−61.94 = **+7.21pp,与本次逐位同值**。

#### 跨栈判读(与迭代 5 框架一致)

三行对齐差 +4.73/+4.97/+4.73——**均匀栈偏置**,与"镜像数值学差"根因自洽;
栈内结论(训练 delta、harness 效应、内化等价)全部干净,不受偏置影响。
harness 效应复检:BASE_E−BASE_MIN=+7.21pp,而 BASE_R−BASE_MIN=0——
**full bank 有真实效应、residual bank 无效应**,两者差即 bank 内容构成差异
(residual=仅 finish 门控骨架无条目触发,full=带真实条目)。

#### 线收口结论

1. B1 训后学生在旧表同款面板上以同协议复测:**+11.19pp 决定性训练增益,跨栈复现**;
   绝对水平 77.86 − ~4.7pp 栈偏置 ≈ 73.1 ≈ 旧表 72.89,栈等价。
2. teacher face(harness 效应)+7.21pp 与旧表逐位同值——面板对齐成功。
3. **部署结论:可甩 bank**——C_R 与 C_MIN 逐位等价,裸 adapter 即完整部署面。
4. 学生 vs 教师 +3.98pp 方向正但本面板不显著;结合 dev 面板 +4.17pp 三 seed
   同向,整体方向证据一致。
