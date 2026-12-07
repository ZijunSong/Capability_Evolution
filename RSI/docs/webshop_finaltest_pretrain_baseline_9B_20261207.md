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
