# WebShop 9B final_test 训前基线补测（2026-12-07）

**开线日期:2026-12-07。起因:用户问"训练前的 student/teacher 在 final test 上的结果有吗?"——查证:没有。用户拍板:"补测一下"。**

## 一、这条线是什么(白话)

今天收口的五格面板(B1 剪除部署验收,uaya5)给了训前学生/教师的 **decision_dev 口径**(96 题)三次测评均值±std:学生训前 M_0 = 26.74%±3.35、教师训前 E_full = 14.58%±7.30。但 **final_test(500 题)口径一个都没有**——本线(轮次 2/3/五格面板)所有格都只在 decision_dev 上测过。

final_test 是什么:split manifest `data/splits/e1_webshop_v2_confirm.json`(digest `f9f08bad`)里的最终评测面板,任务 = goals[0:500](task id `webshop:g00000..g00499`),按预登记保留给最终产物评测,开发角色(decision_dev 等)与它做过 asin 家族去重防泄漏。历史上唯一在它上面跑过的是**旧 1ep 三臂线(12-02)的遗产**:基座+full bank a691cf12 = 51.01%(单 seed 17)、基座+空 bank = 0.0%(单 seed 17;没有 W1 veto 基座一单都成不了)、旧线训后三臂(HarnessOPD 63.25 / Only-RL 52.76 / Only-OPD 24.81)。**这些都不是今天 M_0/E_full 的身份**(full bank ≠ champion 23e1b316,更 ≠ q-overlay e5caf6bb),且单 seed。

两个口径不可互推:同一配置(基座+full bank)decision_dev = 28.65% vs final_test = 51.01%——decision_dev 是刻意冻结的更难子集。

**本实验补什么**:训前学生与教师在 final_test 口径的三次测评 mean±std——将来轮次产物做 final 评测时,这就是最干净的训前对照;同时给教师视图净效应读数(Efull−M_0),与五格面板刚测出的 decision_dev 口径 −17.71pp 做跨 split 对照(教师视图在最终面板上对基座有多伤)。

## 二、面板(预登记,运行后不改)

| 格 | 身份 | seeds | 说明 |
|---|---|---|---|
| **M0_final 学生训前** | base 63eea503 + champion 23e1b316(w1 veto) | 42/123/2024 全 fresh | final_test 口径的学生训前 |
| **Efull_final 教师训前** | base 63eea503 + e5caf6bb(q-overlay GUIDED,1 组件) | 42/123/2024 全 fresh | final_test 口径的教师训前 |

面板 = final_test 500 题 × 3 seeds;官方 scorer;全 fresh(无 adopt——final_test 上没有可复用的同身份产物,这正是补测的原因)。

## 三、判定规则(预登记,先于任何运行)

- **无统计门**:本实验是纯基线补测,verdict = `BASELINE_READOUT_ONLY`,不设任何 PASS/FAIL 门。
- **读数**:每格 per-seed 成功率 + 3-seed 均值±样本标准差(ddof=1);能力轴(购买率、买错率、未购率、决策数、veto 步数、token/题、wall/题)。
- **读数对照**:TEACHER_VIEW_final = Efull_final − M0_final,任务级配对 10k bootstrap(**种子 20261205 = 冻结 P2 仪器**),seeds 42/123 与 3-seed 两口径——与五格面板 TEACHER_VIEW(decision_dev 口径 −17.71pp CI[−24.48,−11.46])跨 split 对照。
- **硬门(身份/完整性,非统计门)**:formal 每面板 n==500;policy 前缀 63eea503;bank digest 23e1b316 / e5caf6bb;component_errors=0;汇总 problems=[];任何失配 FATAL 不出数。
- smoke(n=12×seed 42,final_test 分片裁剪)仅验栈,判定字段不进门。

## 四、身份门(全部硬断言)

- 基座格:产物 policy_digest 前缀 63eea503 断言(expected_policy_digest 运行时硬拒失配);bank digest 运行时 load_bank_ref 计算,expected_bank_digest 硬拒。
- 无 adapter 格(本实验两格都是基座+bank,不涉及 worker 身份)。

## 五、实现落点

| 文件 | 作用 |
|---|---|
| `scripts/run_finaltest_pretrain_baseline_webshop9b_20261207.py` | 两格驱动(克隆五格驱动删 adopt/export 门;run_fresh_cell 直接 import 自五格驱动;split=final_test 双模式) |
| `scripts/entry_finaltest_pretrain_baseline_webshop9B_8gpu_20261207_r1.sh` | dep 链(uaya5 r7-proven 块逐字克隆)+模型预拷+bank 双 digest 门+split digest 门(f9f08bad)+cfg 渲染(campaign_id=eval_finaltest_pretrain_9b[_smoke])+报告门 |
| `scripts/submit_finaltest_pretrain_baseline_webshop9B_8gpu_20261207_r1.sh` | 提交包装(smoke/formal 双模式,desc≤500 自检) |

**军规㊶/㊸继承**:entry 所有 import yaml 的块排在 dep 链后;汇总 heredoc 引号形态 + argv 传参,发车前本地同形态复跑。烟测 = final_test 分片 × seed 42 × 12 题(单 domain 桶 → max_per_domain 恰裁 12)——直接演练 formal 的 manifest 解析路径。

## 六、迭代记录(随线追加)

### 迭代 1(2026-12-07 晚,栈落地 + 离线电池 → smoke → formal)

- **栈**:驱动(两格全 fresh;`run_fresh_cell`/`cell_mean_std` 直接 import 自五格驱动对象,金测级复用)+entry(dep 链 uaya5 r7-proven 块逐字克隆;双 bank digest 门;split digest 门 f9f08bad;**双模式同用 formal manifest e1_webshop_v2_confirm,烟测以 max_per_domain=12 裁剪——单 domain 桶恰裁 12 题,直接演练 formal manifest 解析路径**)+submit(desc 烟 484/formal 496≤500)。提交 cfe0938。
- **离线验证电池 7/7 绿**:bash -n ×2;驱动真 import(SPLIT=final_test/FORMAL_N=500/seeds {42,123,2024}/两格全基座断言+helper 对象同一性断言);bank digest(23e1b316/e5caf6bb);split digest(f9f08bad58b2e956);desc 字节;报告门同形态复放绿+**fail-closed 反例(problems 非空必 FATAL)验证**;cfg 渲染 dry-run。
- **n=500 钉板来源**:`runs/eval_3arm_webshop_9b_final/eval/eval_final_test_bank_a691cf12_17.json` per_task 恰 500(task id webshop:g00000..g00499);panel/service 层无 final_test 裁剪守卫(controller 的 never-clip 只在 campaign 控制器路径)。
- **配额错峰发车**:20:39 首次提交撞配额门(96 卡上限,当时 88/96=running 64[QREG formal 32/B2 续训 16/adapteval 8/27B 基线 8]+enqueued 24[并行会话三烟测]);自动重试环(600s 节奏)第 4 次尝试于 **21:12 发车成功:烟测 t-20261207211216-dcgrl**,监视器在位(军规㊱/㊷模板)。
- **烟测 dcgrl succeed(22:42,排队 1h+跑 26min)实质全绿**:problems=[]、verdict=SMOKE_STACK_ONLY、24 episode 行(2 格×12 题);**机制形状正确**——M0_final veto=46 步(W1 veto 活体)、Efull_final veto=0(overlay 视图无 W1,与 decision_dev 五格面板形状一致);formal manifest(e1_webshop_v2_confirm f9f08bad)裁剪路径演练通过。
- **formal t-20261207224305-ztttj 直发成功(22:43,烟测刚腾位)**:2 格×500 题×3 seeds=6 面板,预计 ~5-6h,监视器在位。

### 迭代 2(2026-12-08 05:26,formal succeed → 判读收口:BASELINE_READOUT_ONLY)

**ztttj succeed(22:43 排队→pod 00:03 开工→05:26:01 终态,工作 ~5.4h)**。problems=[] 硬门全过(n=1500/格、policy 63eea503、bank digest 23e1b316/e5caf6bb、component_errors=0)。产物:runs/eval_finaltest_pretrain_9b/accept/accept_report.json + episode_baseline.jsonl(3000 行)。

**终表(final_test 500 题 × 3 seeds,成功率 %)**:

| 格 | s42 | s123 | s2024 | **均值±std** | 对照:decision_dev 口径(五格面板) |
|---|---|---|---|---|---|
| M0_final 学生训前(基座+champion) | 22.60 | 24.00 | 22.20 | **22.93% ± 0.95** | 26.74% ± 3.35 |
| Efull_final 教师训前(基座+q-overlay) | 11.00 | 12.80 | 11.60 | **11.80% ± 0.92** | 14.58% ± 7.30 |

**读数(无门,如实入档)**:

- **TEACHER_VIEW_final = Efull−M0 = −11.40pp CI[−14.00,−8.90](42/123 双负 −11.6/−11.2);3-seed −11.13pp CI[−13.33,−9.00] 三 seed 全负(−11.6/−11.2/−10.6);22 恢复 vs 136 退化**。与五格面板 decision_dev 口径(−17.71pp CI[−24.48,−11.46])**同向同形态**——q-overlay 视图对基座运行时的净伤在两个 split 上都成立;final_test 的 CI 窄得多(1500 配对 vs 288)。
- **final_test 的 std 远窄于 decision_dev**(0.95/0.92 vs 3.35/7.30)——500 题面板对 seed 抖动的稳定化立竿见影;decision_dev 的 mean 波动大是 96 题小面板的固有属性,不是身份不稳。
- **机制轴跨 split 一致**:Efull 未购磨死 63.7%(dev 64.2%)、veto=0(overlay 无 W1);M0 veto 3428 步(W1 在 final_test 上被基座重度使用)、决策 17.5 步/题、wall 40.3s。
- **跨 split 难度结论修正(诚实入档)**:迭代 1 曾按旧 1ep 线 full-bank 配对(基座+full:dev 28.65% vs final 51.01%)推断"decision_dev 是更难子集"——**同栈同 seed 协议的今日数据给出相反排序**(champion 配置:dev 26.74 vs final 22.93)。跨 split 难度排序随 bank 配置翻转,不是 split 的稳定属性;旧线 s17 单 seed 产物也不可与现行栈直接配对。**唯一站得住的结论:两口径不可互推,各自内部自洽**。
- **用途落位**:将来轮次产物做 final 评测时,训前对照 = 本表(22.93±0.95 / 11.80±0.92);教师作为策略在 final_test 上更糟(11.80%),学生训后若在 final 评测超 22.93 即为内化增益在最终面板上的直接读数(27B 侧并行线同日在做同型补测,跨环境对照将来合并判读)。
