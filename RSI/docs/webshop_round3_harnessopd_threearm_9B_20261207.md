# WebShop 9B 轮次 3 HarnessOPD 三臂对比(round3_webshop9b_20261207)实验记录

**开线日期:2026-12-07。用户判词:"outcome能力训练有效,那我们HarnessOPD训练肯定也有效呀"→ 用户拍板 B+C 双臂对比方案。**

**这条线是什么/不是什么**:
- **是**:在轮次 2(纯 outcome,已 GREEN +5.73pp)之上,测**教师信号(HarnessOPD aux 通道)能否在 outcome 之上再加增益**——三臂机器(ALFWorld 9B/27B formal 实证同款)搬到 WebShop 9B,A/B/C 三臂对比。
- **不是**:不是重跑 A 臂(轮次 2 就是 A 臂,验收数据直接复用);不是内化训练(B1 内化三路径仍按探针判死;本轮部署恒为 champion bank 23e1b316 + 8000 窗口不动)。

---

## 一、这条线要解决什么问题(白话)

轮次 2 证明了:champion 部署条件内纯 outcome RL 有效(+5.73pp 双 seed 正向)。但它留了一个尾巴:**买错率反而恶化**(44%→65%)——官方奖励是相似度塑形的,买错商品也拿 0.33-0.8 部分分,模型学会了"早买抓部分分"。

**HarnessOPD 教师信号恰好是可能治这个的工具**:老师(冻基座+overlay 提示)在训练时对每个决策给信号,知道"什么是对的买",不依赖那个会被部分分钻空子的塑形奖励。ALFWorld 先例:三臂 HarnessOPD 训练双模型双轴全胜 Only-RL,且"内化>运行时挂 harness"。

**要测的假设**:教师信号通道(aux loss)在 WebShop 9B 上是否在纯 outcome 之上带来额外增益。**诚实边界**:9B 的三台探针(W1/W2/提示校准)判死的是"运行时提示干预净值",不是"训练信号价值"——机制不同,探针 RED 不预言训练 RED;但也没证明训练 GREEN,所以这是**待测假设,不是推论**。另一个诚实点:9B 的老师是弱老师(裸基座+overlay,其提示在 champion 状态上净值恰好为 0)——aux 信号可能带噪声。这正是对比实验要量的东西。

## 二、固定身份(逐项核实过)

- **三臂定义(plan v2 §5.2,ALFWorld 三臂 formal 实证同款)**:
  - **A 臂 = 轮次 2(已有,不重跑)**:train_arm A、aux_weight 0.0、纯 outcome;验收 = runs/eval_round2_accept_9b_formal(+5.73pp GREEN)。
  - **B 臂(min-teacher gap)**:train_arm B、**aux_weight 0.01**、消费 PLAIN 视图;身份探针 uses_min_teacher == **{1.0}**。
  - **C 臂(q-teacher gap)**:train_arm C、**aux_weight 0.01**、消费 GUIDED/q 视图;身份探针 uses_min_teacher == **{0.0}**。
- **部署条件三臂严格同一致**:student_bank = round_b0_w1_only(**23e1b316 champion**,W1 veto 在环,"在哪个战场训练就在哪个战场打仗");teacher_overlay_bank = round_b1_overlay(e5caf6bb);teacher = frozen_round_start 裸基座(空快照);**teacher_plain_bank 不设**。
- 共同超参(与轮次 2 逐字段一致,唯一 diff = train_arm/aux_weight):lr 1e-5、8 卡 × 2 局/步 = 16 局/步、21 步(batch_start 0)、seed 17、pair-seed-17、官方 outcome 奖励、aux_capability_gated true、skip_globally_zero_signal + 连续 3 零信号批停训。
- runtime 与部署逐字段一致(max_chars 8000 / max_actions 30 / max_new_tokens 512 / temperature 1.0 / react_zero_shot_v1)。
- schedule = 冻结 42 批调度前段(batch_start 0,21 步)——**与轮次 2 同一批窗口**,A/B/C 严格可比(同批同种子)。
- service 契约(service.py:324-341):train_arm ∈ {A,B,C} 仅在 sampled_teacher_gap 下合法;A ⇒ aux=0.0;**B/C ⇒ aux>0.0**(违反即 ProtocolViolation)。entry 按 ALFWorld 模式先做 per-arm 源拷贝替换(campaign_id/train_arm/aux_weight/dump 目录),再 prepare-launch,再逐字段断言。

## 三、判定规则(预登记,先于任何运行)

**训练阶段健康门(每臂)**:opt==21 硬断言(跳批不许凑步数)、臂身份 stamp(train_arm/aux 0.01/auxiliary_mode/teacher_plain 空)、uses_min 精确 == 预期值(B={1.0}/C={0.0},混值=launch 身份漂移即 FATAL)、aux funnel 键在场、奖励流有限、infra=0。烟测(2 步)全绿才发 formal。

**验收阶段(每臂单独 stage-gated,训练 GREEN 后发车)**:
- 面板:decision_dev 96 题 × seeds 42/123,bank=23e1b316 不变,训后 adapter vs 冻结 R(B0 formal 产物复用,复用合法性已核:评测链零 diff)。
- **主门(与轮次 2 同款预登记)**:X−R ≥ +2.0pp 任务级配对 10k bootstrap(种子 20261205)且双 seed 正向 → X 为 GREEN champion 候选。
- **科学读数(无门,如实报 CI)**:**X−A 配对差**(A = 轮次 2 formal 验收产物,同面板同种子)——回答"HarnessOPD 教师信号是否在 outcome 之上加增益"这一用户假设;以及能力轴(买错率是否被教师信号压回、磨预算、决策数、token)。
- 多重比较诚实注记:主门按臂独立预登记(与轮次 2 同款);X−A 是探索性读数不设门,防三两两比较的假阳性。
- 训练期 mean_r 不作判定(与轮次 2 同规)。

## 四、实现落点

| 文件 | 作用 |
|---|---|
| `configs/round_20261202/webshop_9b_round3.yaml` | 冻结模板(round-2 config 克隆 + train_arm: ROUND_TRAIN_ARM 占位/aux 0.01/cid/dump 目录/round_id) |
| `scripts/entry_round3_train_webshop9B_8gpu_20261207_r1.sh` | 单 car 顺序双臂(B→C)训练入口(round-2 entry 骨架 + ALFWorld train_arm() 替换/健康块) |
| `scripts/submit_round3_train_webshop9B_8gpu_20261207_r1.sh` | 提交包装(--env ROUND_TRAIN_SMOKE,retry 5,desc≤500) |
| 验收驱动 | 轮次 2 driver 参数化(--export/--label),X−A 对比器离线读 episode_accept.jsonl |

## 五、迭代记录(时间线)

### 迭代 1(2026-12-07 04:1x,设计 + 实现 + 本地验证)

- 用户判词 + B+C 方案拍板;三臂契约从 service.py 逐行核(B/C ⇒ aux>0);ALFWorld 三臂 entry/config/健康块全部读取为底版。
- round-3 模板 config、单 car 双臂 entry、submit 三件落盘;本地 dry-run(替换 + prepare-launch + 断言双臂模拟)待跑。
- 烟测计划:ROUND_TRAIN_SMOKE=1(双臂各 2 步,smoke-only cid `round3_webshop9b_20261207_r1_smoke_armB/_armC`),全绿发 formal。

## 六、遇到的问题与解决(随线追加)

(随线追加)
