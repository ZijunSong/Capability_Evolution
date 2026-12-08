# HarnessOPD_results.md 回填骨架——round B1-D final_test 对齐（2026-12-08 预注册）

**预注册性质**：本骨架在 formal 数据到达**之前**写定表结构与口径说明并提交 git；formal 收车后仅将 `N/A` 替换为收集器 `finaltest_report.json` 中的数值（mean±sample-std，tok/ep 同源），**不得改动行序、列序、格名与口径文字**。数字唯一来源：`runs/round_b1d_finaltest_alfworld9b_20261207/finaltest_report.json`（收集器全门通过后落盘）。

## 回填块（formal 收车后原样拷入 HarnessOPD_results.md 表尾，标注日期与本行）

| 配置 | 训练 | 部署 | ALFWorld 任务成功率 | 平均每任务输出 token |
| ---- | ---- | ---- | ---- | ---- |
| Qwen3.5-9B  M_0（B1-D 链复测） | -- | min | N/A±N/A | N/A±N/A |
| Qwen3.5-9B  M_0（B1-D 链复测） | -- | residual bank | N/A±N/A | N/A±N/A |
| Qwen3.5-9B  M_0（B1-D 链复测） | -- | full bank | N/A±N/A | N/A±N/A |
| Qwen3.5-9B  B1-D 训后学生 D | HarnessOPD-legacy 1ep (paired_differential, 42步, export d7331b95) | min | N/A±N/A | N/A±N/A |
| Qwen3.5-9B  B1-D 训后学生 D（候选发布面） | 同上 | residual bank | N/A±N/A | N/A±N/A |

**口径与溯源（回填时随块入档）**：134 题 final_test × seeds 42/123/2024，split manifest `data/splits/e1_alfworld_v2_confirm.json`，LoRA r32/α64（D 格），训练/评测 worker 身份：pre 面 63eea503、D 面 e42dfb5b（base 63eea503 + adapter 1dc08a8a）。bank 血统：residual 60495c0c / full a8107d83（loader 重算）。formal 报告 `runs/round_b1d_finaltest_alfworld9b_20261207/finaltest_report.json`；全程记录 `docs/alfworld_roundB1D_finaltest_alignment_20261207.md`。

**与旧表对齐锚点（读数到达后如实填差值，不修饰）**：
- pre_min ↔ 旧表 Student before（min）20.71±2.23（2026-11-26 旧存档 formal 基线，4 seed）——跨存档复测差值如实记录
- pre_E ↔ 旧表 Teacher before（full）47.76±4.48——**bank 血统不同**（旧表 champion bank c31e0e88 vs 本线 a8107d83），只作同"full 部署"概念参照，不混排同列
- d_min/d_R 为全新格，无旧表锚点；d_min 同时是 B1-D 四门验收（decision_dev 96 题）与 final_test（134 题）跨面板读数对照点
- pp 列一律以同 seed 配对、同面板、同口径计算；不可配对处保持 N/A

**禁则重申**：smoke 读数（pre_min 0.3333 / d_min 1.0，6 题）不进本表；缺格保持 N/A 不臆造；正式判定前不改 scorer/口径。
