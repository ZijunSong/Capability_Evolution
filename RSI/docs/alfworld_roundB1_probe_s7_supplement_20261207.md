# ALFWorld 9B Round-B1 探针补测：第三组 seed 7（2026-12-07）

状态：**链路已构建 + n=3 聚合块本地逐字重放通过，待烟测**。前置：用户要求「补测一组」——给训练前教师/学生成绩凑 n=3 的均值±标准差。

## 一、目的（白话）

B1-D（legacy-HarnessOPD 一个 epoch）的验收要用「训练前的教师和学生」做基线，而这两个数字目前的正式实测来自 12-05 探针 formal，协议是 decision_dev 96 题 × **2 个 seed（42/123）**——每格 2 次测评。用户要三次测评的均值±标准差，所以补烧**第三组：seed 7**，协议与 12-05 formal 完全一致（同冻结面板、同 split、同 bank、同基座、官方 scorer），跑完产出 n=3 的「均值 ± 样本标准差」。

两条边界（预登记）：

1. **不改判读门**：B1-D 的四格验收门（①②③④，见 `alfworld_roundB1D_harnessopd_1ep_20261207.md` §四）仍按冻结的 2-seed 协议判读；seed 7 是**补充测量**，不是门的重登记。
2. seed 7 的 E−R 配对差是**独立复测读数**（第三个 seed 上 +15.1pp 缺口是否复现），只报告、不设门。

训练前两格的 n=2 已有数字（12-05 formal）：教师 old_full 40.625%（s42 34.375 / s123 46.875），学生 old_min 25.521%（s42 23.958 / s123 27.083），缺口 +15.104pp。

## 二、实现

- **入口** `scripts/entry_round_b1probe_s7_alfworld9B_8gpu_20261207_r1.sh`：12-05 formal 探针入口**逐字 fork**，只改四处：seed 换 7、campaign/runs 根换新（`runs/round_b1_probe_alfworld9b_s7_20261207`，无产物碰撞）、/tmp 配置文件名换新、末尾新增 n=3 聚合块
- **三臂保留 min/R/E**：R=残余 bank 60495c0c（学生格）、E=完整 bank a8107d83（教师格）、min=空 bank 1beba6d6（地板参照，免费拿到第三格，且复测 R−min≡0）；bank digest 硬门逐字保留（漂移即 FATAL）
- **身份不变**：M_0 纯基座（无 adapter）、冻结 decision_dev 96 题（面板 digest 62f9b00cfd142c27）、round split manifest（fe6d3b76）、官方 scorer、RSI_PANEL_WORKERS=7、同依赖链（torch 2.10 钉 + tilelang 0.1.15 钉 + 后端探针）
- **n=3 聚合块**（仅 formal 跑）：读 12-05 formal 的 eval JSON（**frozen 计数硬断言**：R 23/26、E 33/45、min 23/26——12-05 产物若漂移则拒绝出数）+ 本轮 seed 7 eval JSON，逐格算 3-seed 均值±样本标准差（ddof=1），写 `probe/n3_summary.json`；只读原始产物、不改写
- **提交** `scripts/submit_round_b1probe_s7_alfworld9B_8gpu_20261207_r1.sh`：拓扑逐字照抄 12-05 探针提交（队列 2334、优先级 5、retry 5、8 卡节点、vllm preset 镜像），`ROUND_B1PROBES7_MODE=smoke|formal`，描述 ≤450 字符断言
- 耗时预算：12-05 formal 实测 bank 臂单 seed R≈8min / E≈17min → formal 3 臂×96 局 ≈ 33min 评测 + 依赖链/引擎启动 ≈ **1.5h**

## 三、本地预验证（发烟测前）

1. `bash -n` 两个脚本通过
2. n=3 聚合块从入口**逐字抽出重放**：真实 12-05 eval 目录（frozen 计数断言咬住）+ scratch fixture（s42 产物改名成 seed 7）——块跑通、n3_summary.json 结构正确、数学正确（fixture 的 "7" 列镜像 s42 属预期，真实数字待跑）
3. 描述长度断言通过

## 四、预登记判读（发 formal 前冻结）

- 产出 `runs/round_b1_probe_alfworld9b_s7_20261207/probe/paired_probe_report.json`（seed 7 单 seed 配对报告）+ `probe/n3_summary.json`（n=3 汇总）
- 报告内容：三格 n=3 均值±样本标准差、E−R 缺口 n=3 均值±标准差、seed 7 上 E−R 点估计与方向
- n=3 数字回填 B1-D 文档的训练前表格；smoke 读数不进正式结论

## 五、迭代记录

### 迭代 1（2026-12-07 中午，链路构建 + 本地预验证）

- 查 12-05 formal eval 产物 mtime 得单臂耗时基线（R≈8min、E≈17min），确定 formal 预算 1.5h
- 分析脚本 `analyze_round_b1_probe_alfworld9b.py` 核对：`--seeds` 是列表、arms×seeds 完备性检查、`seeds_agree` 逻辑对单 seed 成立，12-05 smoke 已证单 seed 路径 → formal 单 seed 96 题可行
- n=3 块设计了一个防漂移细节：对 12-05 产物做 frozen 任务成功数硬断言（R 23/26、E 33/45、min 23/26），任何一数对不上就拒绝出汇总——保证 n3_summary 不可能在源产物被动过的情况下悄悄出数
- 本地逐字重放通过（见上）

### 迭代 2（2026-12-07 中午，smoke 实质全绿 → formal 发车）

**烟测 t-20261207113558-k3gr7（11:35→12:06 succeed，~31min）**——实质判读：

- 3 个 eval 文件 seed 7 正确落位（bank_60495c0c / bank_a8107d83 / minimal_1beba6d6，各 6 题）
- 报告 ok=True、identity 门全过（seeds=[7]、n_tasks=6）；6 题面板上 verdict=RED 属预期噪声，不进结论
- seed-7 路径（分析脚本单 seed + 遥测门 3 文件）端到端走通

**formal t-20261207120646-zrory（12:06 发车）**：3 臂 × 96 局，预估 ~1.5h（队列若被 D formal 训练占用则顺延），watcher 在轨。收车后：n3_summary.json 出数 → 回填 B1-D 文档训练前表格 → 报告用户。

### 迭代 3（2026-12-07 午后，formal 收车 + n=3 出数）

**formal t-20261207120646-zrory（12:06→13:02 succeed，~56min）**——实质判读：

- 3 臂 × 96 局全落位，报告 ok=True（seeds=[7]、n_tasks=96、identity 门全过）
- seed 7 成绩：教师 E **43/96 = 44.792%**，学生 R **27/96 = 28.125%**，min 27/96 = 28.125%——**R−min≡0 在第三个 seed 复现**（残余 bank 对 M_parent 惰性，第三组旁证）
- E−R seed 7 = **+16.667pp**，16/0 单向翻转——缺口在第三组 seed 独立复现且同向（三组 seed 全正）

**n=3 汇总（probe/n3_summary.json，frozen 计数断言通过）**：

| 格 | s42 | s123 | s7 | n=3 均值 ± 样本标准差 |
|---|---|---|---|---|
| 教师 old_full（完整 bank a8107d83） | 34.375% | 46.875% | 44.792% | **42.014 ± 6.70 pp** |
| 学生 old_min（残余 bank 60495c0c） | 23.958% | 27.083% | 28.125% | **26.389 ± 2.17 pp** |
| min（空 bank 1beba6d6） | 23.958% | 27.083% | 28.125% | 26.389 ± 2.17 pp |
| **缺口 E−R** | +10.417pp | +19.792pp | +16.667pp | **+15.625 ± 4.77 pp**（3/3 seed 同向） |

- 已回填 B1-D 文档（`alfworld_roundB1D_harnessopd_1ep_20261207.md`）训练前表格
- **四格验收门仍按冻结 2-seed 协议判读**（教师 40.625 / 学生 25.521），seed 7 只作补充测量与缺口复测读数
