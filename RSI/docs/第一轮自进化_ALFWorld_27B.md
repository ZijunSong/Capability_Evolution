# 第一轮自进化(ALFWorld 27B)总结——训练前学生 / 教师 / 训后学生(2026-12-08 收口)

**定位**:与姊妹文档《第一轮自进化_ALFWorld_9B.md》同构,把 27B 这一轮自进化循环(round 20261202)里三个角色的"体检报告"汇总成一份白话档案。三个角色是:

1. **训前学生**(M_0):裸基座 Qwen3.5-27B,什么都不挂
2. **教师**(M_0 + 完整运行时):同一个基座,运行时挂上经验库(full bank,行为与历史冠军逐字节等价)
3. **训后学生**(M_0 + C adapter):基座经过一轮部分内化训练(把候选职责 q 从教师运行时"练进权重"),部署时不挂 bank

所有数字均为 formal 口径(smoke/diagnostic/partial 读数不入档),来源报告与文档见文末溯源节。

---

## 一、这一轮自进化做了什么(白话流程)

1. **背景与转向**:上一轮(1ep 三臂线)已证明 HarnessOPD 训练在 27B 上双轴全胜 Only-RL(final_test 72.89 vs 69.15,token −64%)。本轮计划 v2 的 A 路线(全量再迭代,chqvl,四格矩阵)12-06 判定 **PLATEAU**(全无冠军、剂量单调净负)——按预登记转 B1 路线:**职责拆分内化**。
2. **职责拆分探针(GREEN)**:把外挂里的"完成闸门"按决策依据拆成互斥两块,候选职责 **finish_clear_pending(q)**=光看公开对话就能断定"明显没做完"还提议 finish 的情形。探针 formal(ztaxk,decision_dev 96 题 × seeds 42/123,384 局):full−residual **+2.083pp**(+3.125/+1.042,两种子同号、4 胜 0 负零回退、开销无病态、residual 零拦截)→ q 有资格进入三臂训练。
3. **内化训练(B1 三臂,12-06)**:三臂并行各 21 步 LoRA(r32/α64,61.8M 参数,train seed 17),共用同一 actor 运行时(学生挂残余 bank 60495c0c):A=outcome-only(纯 RL 对照)、B=min 教师、**C=q 教师(sampled_teacher_gap 形态)**。三臂全绿,C 臂 export policy `02956416…`(adapter `905cf2b7…`)。
4. **验收(§7.1 预登记四门)**:nyh12 formal(decision_dev 96 × 2 seed,192 配对/门,10k bootstrap)**四过四=27B 开发晋级成立**(12-07);随后按用户要求把训前基线与训后结果都补到三种子口径(x99y3 / jsee1)。
5. **终考(final_test 对齐,12-08)**:按旧总表同款面板+协议(final_test 134 题 × seeds 42/123/2024,manifest e1_alfworld_v2_confirm)把 B1 线五格工件重测;三 seed 分三台 8 卡车并行,merge 15/15 身份门全过,全表今日收口。

---

## 二、三个角色的档案

### 训前学生(M_0,裸基座,worker 身份面 944c658d——与旧总表正式工件同面)

| 面板 | 成绩 | 备注 |
|---|---|---|
| decision_dev 96 题 × 2 seed(冻结门值) | **50.00%**(96/192) | residual 部署 |
| decision_dev 3 seed(42/123/7 补测) | 49.31±1.20(50.00/50.00/47.92) | n=3 口径 |
| final_test 134 题 × 3 seed | **66.67±3.76**(67.16/70.15/62.69) | tok/ep 733±41 |
| final_test 挂残余 bank | 66.67±3.76,**与 minimal 逐位同分(success 级 0/134 × 3 seed)** | 残余 bank 对裸基座完全惰性 |

### 教师(M_0 + 完整运行时 full bank a8107d83;与历史冠军 7e1ee5ec 行为逐字节等价,smoke parity 门 16/16 实证)

| 面板 | 成绩 | 备注 |
|---|---|---|
| decision_dev 96 题 × 2 seed(冻结门值) | **52.08%**(100/192) | full 部署,比裸学生 +2.08pp |
| decision_dev 3 seed(补测) | 52.43±1.20(53.12/51.04/53.12) | 配对增益 +3.125±2.08pp,**288 配对 9 胜 0 负** |
| final_test 134 题 × 3 seed | **73.88±2.59**(72.39/76.87/72.39) | tok/ep 1054±49 |

教师的运行时效应是真实机制:final_test 上 full−minimal 每 seed 翻转 7/9/13 个任务(触发普查:finish_owner_gate 全 134 任务触发,s2024 有效改写 30 处);**final_test 面板上教师 harness 效应 +7.21pp,与旧总表 teacher−student(+7.21pp)逐位同值**——面板对齐成功的直接证据。

### 训后学生(M_0 + C adapter,export `runs/round_b1_27b_20261202_r1_armc/train/export`,LoRA r32/α64,21 步)

| 面板 | 成绩 | 备注 |
|---|---|---|
| decision_dev 96 题 × 2 seed(冻结门值) | **56.77%**(C_R 合并) | 残余 bank 部署面,四门验收主格 |
| decision_dev 3 seed(42/123/7 补测) | **56.60±0.60**(57.29/56.25/56.25) | 挂完整运行时(C_E)57.29±0.00,三种子逐位同 |
| final_test 134 题 × 3 seed | **77.86±1.88**(79.85/77.61/76.12) | tok/ep 469±20 |
| final_test 挂残余 bank | 77.86±1.88,**与裸 adapter 逐位同分(success 级 0/134 × 3 seed)** | bank 可甩在终考面板复现 |

---

## 三、三个角色并排读(final_test 终表,134 题 × 3 seed,mean±样本 std)

| 角色 | 部署 | 任务成功率 | 平均每任务 actor 输出 token |
|---|---|---|---|
| 训前学生 | min(无 bank) | 66.67±3.76 | 733±41 |
| 教师 | full bank | 73.88±2.59 | 1054±49 |
| **训后学生** | **min(裸 adapter)** | **77.86±1.88** | **469±20** |

三条核心读数(同 seed 配对、同面板口径):

1. **训练增益决定性**:77.86 − 66.67 = **+11.19pp**,CI[+6.72,+15.92](10k task 级 bootstrap,68 胜 23 负);dev 面板同轴 +7.29pp 三种子全同向。旧表 1ep 线同位读数 +10.95pp——**训练效果跨 run、跨栈复现**。
2. **训后学生不弱于教师运行时("内化 > 运行时")**:77.86 − 73.88 = **+3.98pp**(方向正;final_test CI[−0.25,+8.21] 跨 0,单面板不显著);dev 面板同轴 +4.17pp 三种子全同向,且 §7.1 剪除交付门 C_R−(M_parent,E) = +4.69pp PASS。综合三处读数:训后学生不挂任何库,达到并稳定超过教师挂完整运行时的水平,且 token 反而更省。
3. **经验已内化,bank 可甩**:训后学生挂不挂残余 bank 成绩逐位不变(final_test 0/134 × 3 seed;dev 面板 C_E−C_R = +0.69±0.60pp、§7.1 上界 1.56pp<2pp 门 PASS,192 局仅 1 题翻转零反翻)——**部署面等价于裸 adapter**。

---

## 四、代价与诚实话(不入档会误导部署决策的部分)

- **跨栈偏置 +4.7~5.0pp(如实声明)**:本表 final_test 五格跑在 `songzijun-cto:3050749` 镜像栈上,旧总表三行(61.94/69.16/72.89)跑在 `vllm:0.29.0-cu13.0.2` preset 栈。逐位对齐差 BASE_MIN +4.73 / C_MIN +4.97 / BASE_E +4.73——**均匀栈偏置**,根因已闭环(镜像数值学差:权重/yaml/代码均排除,见对齐文档迭代 5)。跨栈绝对值比较需扣此偏置(77.86 − ~4.7 ≈ 73.1 ≈ 旧表 72.89);**栈内结论全部干净**。
- **"显著反超教师"不宜在 final_test 单面板宣称**:点估计 +3.98pp 方向正,但该面板 CI 跨 0;dev 面板三种子同向 +4.17pp。两面板方向一致,显著性证据在 dev 侧。
- **教师验证器开销是计量盲区**:finish 闸门的辅助核验调用(组件内 call_model)不计入 eval JSON 的 token 统计(探针文档 §4 如实声明的盲区)——教师面 1054 tok/ep 只含 actor 输出,真实运行时代价比读数略高。
- **本轮训后学生 token 反而更省**(469 vs 基座 733,−36%):与旧表 1ep 线 HarnessOPD 臂(1943,+135%)不同源——本轮信号形态是 q 职责差(sampled_teacher_gap),学生学会"不提前放弃也不啰嗦"。**与 9B 姊妹线对照鲜明**(9B B1-D 臂 3706 tok/ep,8.7 倍 verbosity 代价)——27B 本轮没有 verbosity 代价。
- **训法形态的适用范围**:27B 上 sampled_teacher_gap 形态 §7.1 一次四门全过;9B 同形态三败、换 legacy paired_differential 形态才过。本轮数字是"该形态在 27B"的数字,不是全家族通用保证。
- **与旧表 trained 行的谱系差异**:旧表 72.89 行=1ep 三臂线 HarnessOPD 臂(42 步,11-30);本表 C_MIN=B1 轮 q 教师臂(21 步,12-06)。两行同槽位、不同训练 run,并排呈现不混同。
- **面板不互推**:decision_dev(96 题)与 final_test(134 题)难度/口径不同,跨面板数字只并排呈现。
- **A 线 PLATEAU 如实入档**:同回合 A 路线(全量再迭代)无冠军收线,B1 职责拆分路线是本轮唯一产出自进化增益的路线。

---

## 五、部署候选面(供拍板,非既成事实)

- **候选发布对**:C adapter(adapter `905cf2b7…`)单独部署——残余 bank 等价裸 adapter,挂不挂皆可。
- 支撑证据链:§7.1 四门全过(27B 开发晋级成立)+ dev 三种子稳健口径 + final_test 三 seed 对齐复测 + bank 惰性双证(对基座、对训后学生均逐位零效应)。
- 部署决策由用户拍板。

---

## 六、溯源(formal 报告与全程记录)

| 项 | 位置 |
|---|---|
| final_test canonical 报告 | `RSI/runs/round_b1_finaltest_align_27b_formal_r1_merged/finaltest_align_report_merged.json`(15 份逐格产物:父 campaign 6 + 分车 `eval_round_b1_finaltest_align_27b_formal_s{42,123,2024}` 各 3,三台 8 卡车并行产出) |
| §7.1 四门验收 | `RSI/runs/round_b1_adapteval_27b_formal_r2/`(作业 nyh12);s7 补测 `…_r3/`(jsee1) |
| 训前基线(探针 formal + s7 补测) | `RSI/runs/round_b1_probe_27b_formal_r1/`(ztaxk)+ `…_r2/`(x99y3) |
| B1 三臂训练 formal | `RSI/runs/round_b1_27b_20261202_r1_arm{a,b,c}/`(作业 ilp0y/rfqct/ht2jj,各 21 步全绿) |
| 主线全程文档 | `RSI/docs/alfworld_roundB1_probe_partial_internalization_20261205.md`(迭代 1-21) |
| final_test 对齐线全程(含分车两次拦截事故) | `RSI/docs/alfworld_roundB1_finaltest_alignment_20261207.md`(迭代 1-8) |
| 回填入总表 | `/mnt/songzijun/HarnessOPD_results.md`(27B 三臂行,2026-12-01 口径;本表为其 B1 轮续行) |
| 身份链 | base 面 944c658d(M_0,与旧表正式工件同面)/ C worker 面 0d6e646c(base+adapter 905cf2b7)/ adapter export 目录 `runs/round_b1_27b_20261202_r1_armc/train/export`(policy 02956416)/ bank:residual 60495c0c、full a8107d83、overlay(训练教师提示)a99e6e7b、empty 1beba6d6 |
