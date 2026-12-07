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
