# WebShop 9B q-teacher 完整 1 epoch(42 步)训练——轮次 3 C 臂全长版(2026-12-08)

**开线日期:2026-12-08。用户指令:"直接训一个1epoch的呀"。**

## 一、这条线是什么(白话)

轮次 3 的 C 臂(q-teacher HarnessOPD)只训了 **21 步 = 冻结窗口的前半个 epoch**(batch 0-20),就已拿到全线的决定性判定:X−R = +10.94pp CI[+4.17,+18.23],且五格面板证明训后学生**剪除部署**(空 bank)零代价交付 34.72%(PASS_internalized_prunable)。

用户拍板:**训完整的 1 epoch(42 步)**。科学问题随之升级为两个:

1. **教师信号在完整 epoch 上是否仍增益**——与轮次 2 的 42 步纯 outcome 训练(3gdau,+5.73pp)**批批可比**(同 schedule 42 批、同 seed 17、同 champion 在环、同 lr、同 rank 配置,唯一差异 = aux 项 0.01 q-teacher gap);
2. **完整 epoch 的内化形态**——训后剪除部署(空 bank)还能不能交付(21 步版的答案是可以,零代价)。

**不训 B 臂(min-teacher)**:轮次 3 已判它在 outcome 之上净伤(−3.12pp 双 seed 负),重训无意义。

## 二、训练配置(预登记)

| 键 | 值 | 与轮次 3 C 臂的关系 |
|---|---|---|
| train_arm | **C**(q-teacher gap, GUIDED 视图) | 原样 |
| aux_weight | 0.01,auxiliary_mode=sampled_teacher_gap | 原样 |
| 步数 | **42**(完整 epoch,batch_start=0,batch 0-41) | 轮次 3 = 21(前半窗) |
| init_adapter | **无**(从头训,父 = 基座 63eea503) | 原样(不是 B2 式续训) |
| teacher | 冻结轮首基座 + e5caf6bb overlay(teacher_base_bank 不设) | 原样 |
| 学生 bank(在环) | champion 23e1b316(W1 veto 活体,"train where you fight") | 原样 |
| schedule | data/schedules/round_webshop_20261203_42batch.jsonl(42 批全量,与轮次 2 共享) | 原样文件,预算 42 |
| seed | 17(actor_seed_namespace=pair-seed-17) | 原样 |
| lr / 每 rank 每步 episodes | 1.0e-05 / 2(8 rank × 2 = 16 eps/步) | 原样 |
| outcome | official(CISPO) | 原样 |
| campaign | round3c1ep_webshop9b_20261208_r1[_smoke_armC] | 新 cid,**不覆写**轮次 3 的 21 步产物 |

身份探针(训后硬断言,轮次 3 语义原样):opt==42、uses_min == {0.0} 精确、aux funnel 键在、奖励有限、role=="B1" 戳、teacher_plain_bank 空、export 父 63eea503。

## 三、验收设计(预登记,训练收车后独立 stage-gated 执行)

面板 = decision_dev 96 题 × seeds {42,123,2024},官方 scorer,P2 bootstrap(10k,seed 20261205):

| 格 | 身份 | seeds | 来源 |
|---|---|---|---|
| **C1min(主格)** | 42 步 adapter + minimal 空 bank | 42/123/2024 全 fresh | 本实验 |
| C1champ | 42 步 adapter + champion 23e1b316 | 42/123/2024 全 fresh | 本实验 |
| M_0 | 基座 + champion | 42/123 冻结 adopt(B0 probe)+ 2024 fresh | 同五格面板 |
| TR21min(对照) | 21 步 C adapter + minimal | 42/123 冻结 adopt(uaya5 episode 行)+ 2024 fresh | 同五格面板 |

- **主门(唯一)**:C1min − M_0 ≥ **+2.0pp**(42/123 双 seed 正,任务级配对)→ `PASS_1ep_internalized_prunable`;seed 2024 = 第三测量不进门。
- 读数(无门):PRUNE_COST = C1champ − C1min(完整 epoch 的剪除代价,21 步版 = 精确零);EPOCH_GAIN = C1min − TR21min(全长 vs 半长);CHAMP_MIRROR = C1champ − M_0;能力轴全报。
- smoke(n=12×seed 42)仅验栈。
- 身份门:worker = sha256(parent|adapter) 从新 export 重算;TR21min adopt 行重门(uaya5 报告钉死 worker 4ecabac2… vs 21 步 export 重算,M_0 逐 artifact 重门同五格面板)。

## 四、实现落点

| 文件 | 作用 |
|---|---|
| `scripts/entry_round3c1ep_train_webshop9B_8gpu_20261208_r1.sh` | 训练 entry(轮次 3 entry 逐字克隆,单臂 C、BATCHES=42、新 cid) |
| `scripts/submit_round3c1ep_train_webshop9B_8gpu_20261208_r1.sh` | 训练提交包装(smoke/formal) |
| `scripts/run_round3c1ep_accept_webshop9b_20261208.py` | 四格验收驱动(克隆五格驱动:新 CELLS + TR21min adopt 源) |
| `scripts/entry_round3c1ep_accept_webshop9B_8gpu_20261208_r1.sh` | 验收 entry(克隆 b1 prune entry) |
| `scripts/submit_round3c1ep_accept_webshop9B_8gpu_20261208_r1.sh` | 验收提交包装 |

军规㊶/㊸继承:yaml import 块在 dep 链后;heredoc 引号 + argv,发车前本地同形态复跑。

## 五、迭代记录(随线追加)

### 迭代 1(2026-12-08,栈落地 + 电池 → 训练 smoke → formal)

(随线追加)
