# ALFWorld T3am 10-step 先导实验记录（2026-11-24）

## 用大白话说，这个实验在干什么

这次实验跑的是 HarnessOPD「OPD 当优势用」的 ALFWorld 主方法（T3）10 步快速验证：

- **T3 = OPD-advantage + 环境 outcome 两种信号一起用**。简单说就是：模型每走一步，
  既看「老师（带提示库的分支）会怎么打分这一步」的差距，也看「这一局最后赢没赢」。
- 8 卡、10 个 optimizer step、seed 17、全局 batch 32（每卡 2 个 episode）。
- 如果这个 10 步版本信号正常，后面才值得跑更长的正式训练。

配套的对照：
- T0 = 只用环境 outcome（纯 RL 对照）；
- T2 = 只用老师打分差距（纯 OPD 信号，之前 webshop T2/T3 在 step 4 全塌过，已改
  `opd_normalize=action_mean`）。

## 这次运行发生了什么

- 容器 job：`t-20261124142234-4tdfb`（slave93），19:01 启动
  `scripts/run_alfworld_t3am_10step_8gpu.sh`。
- 六个阶段全部正常走完：依赖链 OK（torch 2.13 + fla + tilelang + textworld +
  alfworld + fast-downward）→ 模型已在 /tmp → 配置改写 → 数据冻结 → bank
  `banks/alfworld_bank_adv_v1`（§5.4-1 guidance bank，readiness 门显式旁路）→
  torchrun 8 rank。
- 19:19 出第一批指标，19:28 跑完 10 步、`TRAINING EXIT rc=0`、`ok=True`，
  checkpoint 落在 `runs/harnessopd_adv_alfworld_v1_s17_t3_10step/train/step_0010`。

## ⚠️ 但是这趟训练是带病跑完的，产物不能用

从 `metrics_global.jsonl` 和 `rank_metrics/` 看到的异常签名：

| step | 16 个 episode 里成功几个 | mean_r | adv_positive_sum | adv_negative_sum |
|---|---|---|---|---|
| 0 | 6/16 | 0.375 | **0.0** | -480 左右（全负） |
| 1 | 1/16 | 0.0625 | 0.0 | 全负 |
| 2~9 | 0/16 | 0.0 | 0.0 | 0.0 |

三个自相矛盾的信号同时出现：

1. step 0 明明 6 个成功 episode（mean_r=0.375 > 0），但「正优势总和」恒等于 0——
   按 batch-centered 逻辑，成功 episode 的优势应该是 +0.625。
2. 所有优势全在负侧 → CISPO 的 signed advantage 把**每一个**采样 token 都往下压。
3. 结果奖励一路塌：0.375 → 0.0625 → 0（之后 9 步全零），策略被自己教坏了。

塌掉产物已归档：`runs/harnessopd_adv_alfworld_v1_s17_t3_10step_outcome_unfilled_collapsed_1928_archived/`。

## 根因（代码级）

一句话：**v2 行的 outcome 优势从来没被填上，训练一直在用「0 减均值」当所有人的优势。**

- `src/rsi/training/collector.py` 里构建 `PolicyGradientRowV2` 时写的是
  `outcome_advantage=0.0`，注释说「下面有 RLOO/centering pass 会填」——
  **但那个 pass 在这个文件里根本不存在**（collector 的 centering 只重写
  `RLRow.advantage`，从不碰 v2 行）。
- `service.py` 的 `outcome_advantage=official` 模式拿到行后做
  `outcome_advantage - mean_r`，于是每个 episode 的每一行都变成 `0 - mean_r`
  （step 0 = **-0.375**，全负；成功 episode 也一样被压）。
- 这也解释了为什么早上 09:57 的 `token_sum_collapsed` 归档和 webshop T2/T3 的
  step-4 塌：换 `opd_normalize=action_mean` 只是减轻了 OPD 项的长度加权，真正的
  独立毒源（全负 outcome）一直都在。

## 修复

- `collector.py:276`：v2 行改为 `outcome_advantage=reward`（真实 episode 奖励），
  service.py 的 official pass 再把它 center 成 `reward - mean_r`。修复后 step 0
  的语义是：成功行 +0.625、失败行 -0.375，正负平衡，CISPO 才能真正「好的多采样、
  坏的少采样」。
- 全仓只有 `collector.py:259` 一个 v2 构建点；并行 collector 不产 v2 行，不受影响。
- 新增回归测试 `tests/integration/test_training_updates.py::test_v2_rows_carry_episode_reward`
  锚定：v2 行必须携带原始 reward、center 后成功行必须为正。
- 烟测：`test_opd_advantage.py` 11 passed、`test_outcome_semantics.py` +
  `test_logprob_and_training_contract.py` 14 passed、`test_training_updates.py`
  6 passed（含新回归测试）。

## 迭代版本问题史

| 版本 | 问题 | 解决 |
|---|---|---|
| r1（09:57 前） | triton 落在坏版本区间，fla gated kernel 结果不对 | 钉 `triton==3.8.0` + 装 tilelang 绕过 |
| r2（10:10） | `opd_normalize=token_sum` 长动作把 OPD 项放大到 ±10，压过 outcome | 改 `action_mean`（这只是缓解，未根治） |
| r3（19:01，4tdfb） | **本次**：v2 行 outcome 恒 0，official centering 造出全负优势，奖励 0.375→0 塌死 | collector 直接填 `outcome_advantage=reward`（20261124 修复），加回归测试 |
| r4 | 待跑：修复后的 t3am 10 步烟测版 | 观察签名：step 0 应有 adv_positive_sum>0，且 reward_trace 不应单调塌到 0 |
| ✅ r4（20:11-21:23，4tdfb 同节点 slave93） | **烟测通过**：10/10 opt step、`ok=True`、checkpoint step_0010、adapter digest `e772358f...`。全程无 skip、无零信号自杀 | 三条验收标准全过：①step 0 起 6/8 rank 出现正优势（max 700，修复前恒 0）；②奖励波动不塌零（rank 成功数 6→4→1→3→2→5→0→3→3→2，mean_r 0.375→0.125 区间波动，step 6 单步零后即回升）；③正负优势两侧并存（如 step 8 pos=2181 / neg=-6394）。**产物：`runs/harnessopd_adv_alfworld_v1_s17_t3_10step/train/step_0010`**，T3am 可进正式排期。注：entry 末尾 "error reading input file" 为 JuiceFS 读脚本瞬时抖动，发生在 train_result 完整落盘后，无害 |

## 下一次运行的验收标准（烟测口径）

1. step 0：`adv_positive_sum > 0`（有正优势行存在）且 `adv_negative_sum < 0`——正负两侧都有信号；
2. `rank_metrics` 里 reward 非 0 的 episode 数量不应在 1-2 步内跌到 0（轻微波动正常，单调塌零是复发信号）；
3. 10 步跑满、`ok=True`、checkpoint 正常导出，才算 T3am 烟测通过，才进正式排期。
