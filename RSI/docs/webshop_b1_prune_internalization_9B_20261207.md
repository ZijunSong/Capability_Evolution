# WebShop 9B B1 剪除部署验收——HarnessOPD 部分内化实验（2026-12-07）

**开线日期:2026-12-07。用户指令:"探针实验说明谁应该是teacher，学生又是什么harness，直接进行HarnessOPD部分内化实验"。**

## 一、这条线是什么(白话)

两条已收口的 formal 证据拼出了部分内化的完整前提:

1. **B0 探针(12-05 formal)**:基座挂三种 bank 视图(champion 23e1b316 / full a691cf12 / c87cc2ed)成功率**全部 28.65%**——运行时 harness 对基座的净值 ≈ 0,**学生的 runtime harness 可以最小化**(剪除不伤基座)。
2. **轮次 3 C 臂(12-07 formal)**:q-teacher 信号训练(教师 = 冻结轮首基座 + e5caf6bb overlay 的 GUIDED 视图),champion 部署下 **+10.94pp CI[+4.17,+18.23] 下界>0 决定性 GREEN**,且把买错率从 64.58% 压回 53.65%。

**探针给出的身份**:teacher = 冻结轮首基座 + q overlay(e5caf6bb,GUIDED 视图)——运行时净值 0 但训练信号已被 C 臂实证有效;学生的 harness = 训练时 champion 23e1b316(轮次 3 原样),**验收时剪除为 minimal(空 bank 1beba6d6,零组件)**。

**部分内化问题(本实验唯一要回答的)**:C 臂 adapter 的增益,在剪除部署(空 bank,不挂任何组件、W1 veto 不在环、8000 窗口 runtime 字段不动)下还能交付吗?
- 能 → harness 的价值已被训进权重(部分内化成立),部署可以甩掉 bank(更简单、更快);
- 不能 → 增益依赖运行时 harness,内化不成立,部署保持 champion。

**诚实边界**:轮次 3 C 臂训练 = 21 步(冻结窗口前半 epoch),不是完整 42 步 epoch;信号形态 = sampled_teacher_gap(q-teacher),不是 ALFWorld B1-D 的 paired_differential——**本实验测的是"已证最优形态训出的 adapter 能否剪除交付",不重训**。若剪除失败,后续才考虑 42 步/paired_differential 重训(不在本实验范围)。

## 二、四格 + 一探索格(预登记,运行后不改)

面板 = decision_dev 96 题 × seeds {42, 123, **2024**}(2024 = plan v2 新终评 seed,与 27B 基线面板同选择);官方 scorer;按 (task, seed) 配对。

| 格 | 身份 | seeds | 来源 |
|---|---|---|---|
| **M_0 学生训前** | base 63eea503 + champion 23e1b316 | 42/123 冻结复用(B0 probe formal 产物,身份重门) + 2024 fresh | 已有 28.65%(2 seed) |
| **E_full 教师训前** | base 63eea503 + e5caf6bb(round_b1_overlay,GUIDED,1 组件) | 42/123/2024 全 fresh | **教师视图首次实测**(顺带回答"教师训前三次测评均值±std") |
| **T_R_min 学生训后·剪除(主格)** | C adapter 47fa67e6(父 63eea503) + **minimal 空 bank 1beba6d6** | 42/123/2024 全 fresh | 本实验新产物 |
| **T_R_champ 训后·champion** | C adapter + 23e1b316 | 42/123 冻结复用(轮次 3 formal 验收 episode 行,身份重门) + 2024 fresh | 已有 39.58%(2 seed) |
| **A_pruned 探索格(无门)** | round-2 adapter dedba8bd + minimal | 42/123/2024 全 fresh | 区分"教师信号内化了 harness"vs"任何 RL 训练都让 bank 多余" |

## 三、判定规则(预登记,先于任何运行)

- **主门(部分内化 PASS)**:T_R_min − M_0 ≥ **+2.0pp** 任务级配对 10k bootstrap(**种子 20261205 = 冻结 P2 仪器,与轮次 2/3 验收同款**),**seeds 42/123**(冻结协议)且双 gate-seed 正向。seed 2024 为第三测量(n=3 均值±std 读数,不进门——与 ALFWorld B1-D s7 补测同纪律)。
- **完全内化读数(无门,如实报 CI)**:T_R_champ − T_R_min——点估计 ≈ 0 且 CI 含 0 = 剪除零代价(完全内化形态);显著为负 = 部分依赖 harness。
- **探索读数(无门)**:A_pruned − M_0;E_full − M_0(教师视图运行时净效应——预期 ≈ 0,探针同分形态的第三次旁证)。
- **能力轴无论判定都报**:买错率、未购(磨)、决策数、veto 步数(minimal 格预期 veto=0——W1 不在环)、token/题、wall/题。
- 每格 3 seeds 均值±样本标准差(ddof=1)入表。
- **多重比较纪律**:主门只设 T_R_min − M_0 一处;其余全部为读数。
- smoke(n=12×seed 42)仅验栈,判定字段不进门。

## 四、身份门(全部硬断言)

- fresh adapter 格:worker = sha256(parent|adapter) 运行时从 export 的 policy_artifact.json 计算(C=47fa67e6/A=dedba8bd,父均 63eea503),expected_policy_digest 硬拒失配;bank digest 运行时 load_bank_ref 计算(23e1b316 / 1beba6d6 / e5caf6bb),expected_bank_digest 硬拒。
- fresh 基座格:产物 policy_digest 前缀 63eea503 断言。
- adopt(M_0):B0 probe 产物逐 artifact 重门(bank 前缀 23e1b316、policy 前缀 63eea503、ok=True、n=96、component_errors=0、任务集==冻结 96 题)。
- adopt(T_R_champ):轮次 3 C 验收 episode 行重门(arm=C、bank 前缀 23e1b316、每 seed 96 行、component_errors 全空、任务集==冻结 96 题;身份链 = C export 重算 worker == 验收报告 pre_registered.identity.worker(4ecabac2…))。
- 汇总 problems=[] 硬门;任何 identity/problems 失配 = FATAL 不出数。

## 五、实现落点

| 文件 | 作用 |
|---|---|
| `scripts/run_round_b1_prune_accept_webshop9b_20261207.py` | 五格驱动(复用验收驱动 run_fresh_cell 泛化:adapter 可 None、bank 可任意 ref;adopt 双源;P2 bootstrap 仪器 import 自 webshop_b0_round_probe) |
| `scripts/entry_round_b1_prune_accept_webshop9B_8gpu_20261207_r1.sh` | dep 链(r7-proven 块逐字克隆)+模型预拷+bank 三 digest 门+cfg 渲染+分格循环+报告门 |
| `scripts/submit_round_b1_prune_accept_webshop9B_8gpu_20261207_r1.sh` | 提交包装(smoke/formal 双模式,desc≤500 自检) |

**军规㊶/㊸继承**:entry 所有 import yaml 的块排在 dep 链后;所有汇总 heredoc 用引号形态 + argv 传参,发车前本地同形态复跑。

## 六、迭代记录(随线追加)

(随线追加)

### 迭代 1(2026-12-07 14:1x-15:2x,栈落地 + 离线验证电池全绿 + 烟测实质全绿 → formal 发车)

- **栈**:驱动(五格循环 + run_fresh_cell 泛化:adapter 可 None、bank 任意 ref 含 minimal;双 adopt 源;P2 bootstrap 仪器 import)+entry(dep 链 r7-proven 逐字克隆、三 bank digest 门、adopt 源存在门、报告门引号 heredoc+argv)+submit。提交 b7f5e32;submit 的 CID 未定义变量被 set -u 发车前拦住 → 修复 7bb2746(教训:set -u 的 fail-fast 是真的拦,submit 里引用 entry 层变量必炸)。
- **离线验证电池 7/7 绿**:bash -n ×2、驱动真 import(P2 断言 N=10000/seed=20261205 过)、worker 身份重算(TRmin/TRchamp=4ecabac2… 与轮次 3 C 验收报告钉死值逐位一致)、金测(M_0 adopt 192 行逐位=28.65%、T_R_champ adopt 192 行逐位=39.58%、自配对 0.00pp CI[0,0]、任务集一致 96 对)、三 bank digest(23e1b316/e5caf6bb/1beba6d6)、desc 字节(烟 452/formal 475≤500)、报告门同形态复放绿。
- **烟测 t-97o4q succeed(14:34→15:24,~50min)实质全绿**:problems=[]、五格全跑通(60 episode 行)、身份链端到端(TRmin worker 4ecabac2/Apruned worker 521d90aa/三 bank digest)、机制形状正确(M_0 veto=26=W1 在环活体;三个 minimal/overlay 格 veto=0=W1 不在环)。n=12 判定不进门(Efull 0% 属噪声)。
- **formal t-20261207152538-uaya5 发车(15:25)**:五格 formal——M_0/T_R_champ 冻结复用(s42/s123)+s2024 fresh,E_full/T_R_min/A_pruned 全 fresh ×3;11 个 fresh 面板 ≈ 5h。判读照 §三:主门 T_R_min−M_0≥+2.0pp(42/123 双 seed 正)→PASS 内化可剪除;剪除代价/教师视图首测/A 剪除探索=无门读数;每格 3 seeds 均值±std 入表。
