# WebShop Qwen3.5-27B 自进化 Harness 基线验证（zero vs bank，2026-11-27 启动）

## 用大白话说，这个实验在干什么

我们的 RSI pipeline 在 Qwen3.5-9B × WebShop 上已经完整走通并拿到正式结果：
自进化出的 Harness（champion bank a691cf12，5 组件）把 zero 基线 0.2266 拉到
0.4784（+25.0pp），再经 T3am 1-epoch 训练内化后 zero 达 0.6325（+40.6pp）。

现在把 pipeline 搬到 **Qwen3.5-27B** 上。按用户指令（2026-11-27），**先完成
"自进化 Harness" 这一部分**，训练内化部分后续再做。

"自进化 Harness 部分"要回答的问题只有一个：**27B 模型自己进化出的 Harness
（bank）到底能不能提升 27B 自己的表现？提升多少？**

- **A 臂（zero）**：27B 裸模型 + 空 bank（进化前的起点）
- **B 臂（all）**：27B 裸模型 + 27B 自己进化出的 champion bank（进化后的 Harness）
- **ΔH = B − A** 就是"Harness 进化带来的增益"，这是四格 (A,B,C,D) 里的前两格，
  也是后续 HarnessOPD 训练（teacher 挂 bank、student 只跑 H0）的前提。

## 与 9B 流程的对应关系

| 环节 | 9B（已完成） | 27B（本实验） |
|---|---|---|
| 自进化产 champion bank | e1 时代 trace-r11（exm1p，bd397b10/a691cf12，5 组件，panel macro 0.679） | e1 时代 r12（wlesk，1e6cec65/0f84b107，1 组件 goal_constraint_tracker，panel macro 0.619，PLATEAU ok=True） |
| 正式面板验证 ΔH | ckwo9 8 臂（zero 0.2282 / all 0.4784） | **本实验**（同样 8 臂协议） |

**关键决策：不重跑进化，直接复用 e1 时代 r12 的 formal champion bank。**理由：
1. 9B 就是这么做的——bank 来自 e1 时代，当前时代用 3arm/ckwo9 重新验证增益，
   验证通过后才进训练；27B 完全对应。
2. r12 本身就是 formal 收官（PLATEAU ok=True，10 候选，champion gen1 当选），
   进化机自那以后只动了训练侧（HarnessOPD PR-01~10），bank 的执行格式未变。
3. bank 完整性已本地校验（2026-11-27）：当前代码 `load_bank_ref` 加载成功、
   组件实例可构造、`bank_digest` 重算 = `0f84b107...` 与 champion.json 精确一致。
4. 若本实验 ΔH 不复现（bank 在 27B 当前协议下无增益），再考虑用当前代码重跑
   进化——那是升级动作，不是默认路径。

### bank 是什么（白话）

`goal_constraint_tracker` 是一个挂在模型外的"小管家"组件：从任务描述里抽
价格上限、属性要求等硬约束，每步在模型看到的上下文里插一行"约束提醒"，并
阻止模型在没看过几步结果时就提前结束。它不碰模型权重、不碰打分器，只是
改模型的"视野"。

## 实验设计

| 项 | 值 |
|---|---|
| 模型 | `/mnt/songzijun/models/Qwen3.5-27B`（52GB bf16，11 shards，Qwen3_5ForConditionalGeneration） |
| bank | `runs/e1_webshop_27b_r12/candidates/1e6cec65.../bank`（digest 0f84b107） |
| 面板 | frozen `final_test` = 官方 500-goal 面板，split manifest 与 ckwo9 完全同文件（`data/splits/eval_h0_webshop_qwen35_9b.json`，webshop 按 asin 分组、模型无关） |
| 臂 | zero(minimal) + all(bank) × seeds 17/42/123/2024 = **8 臂**（与 ckwo9 完全同协议） |
| runtime | `configs/rsi_webshop_react_27b_v3.yaml` 派生（与 9B v3 仅差 campaign_id/model_path 两行，e1 时代 27B 实跑同款） |
| campaign | `eval_baseline_webshop_27b_20261127`（隔离目录，防 11-22 覆盖事故复发） |
| 资源 | 1 node × 8 GPU（80G/卡），`RSI_PANEL_WORKERS=8`（8 卡全作 worker，对齐 e1 时代 27B H0 eval；ckwo9 用 7 是沿袭 evolve 布局，eval 无 proposer 应该用满 8） |
| 单臂耗时预估 | 27B decode 约为 9B 的 2.7-3 倍 → 单臂约 1.5-2.2h（9B 实测 40.6min/臂）；首臂落地后用实测校准 |
| 全程预估 | ~12-18h，单 job 串行 8 臂 |
| 兜底 | ① per-arm resume（entry 启动时读 `arms_done.json`，已完成的臂跳过——CloudML retry 或 elastic 重启后不重跑已收款臂）；② CloudML retry 2 + JobFailed policy + P2 告警；③ 首臂 sanity gate（见下） |
| 提交 | priority 5（训练队列规范），queue 2334 |

### 硬门（防假绿，全部内嵌 entry）

1. **首臂 sanity gate**（zero seed 17 跑完立即检查）：n=500、nonzero ≥ 25/500
   （5%）、score ≥ 0.05。任何一项不满足 → entry 立即 FATAL 退出。这是 r8
   "500 题秒败全 0 假绿"教训的 27B 落地——27B 基线预期远高于此线（9B 是
   0.2266/147 nonzero，27B 更强），踩线即说明环境坏了，不是模型弱。
2. **收官硬门**：8 行全部 n>0 + 任何臂 nonzero=0 → FATAL（r9 门，逐臂）。
3. **skipped_domains 非空 → 列出并 FATAL**（hipmg 门，沿用 r7）。
4. dep 链沿用 r9/xmccl-r2 淬炼版：`packaging>=23` 先升级、fresh-process
   探针、大包 pip limit 3600s（zdwjq r1 冷节点 900s 超时教训）。

## 产物路径（预期）

- 8 个 eval JSON：`runs/eval_baseline_webshop_27b_20261127/eval/eval_final_test_*.json`
- 汇总：`runs/eval_baseline_webshop_27b_20261127/baseline_summary.json`
- resume 清单：同目录 `arms_done.json`
- 结果写回本文档「正式结果」节，并同步 9B/27B 对照。

## 验收标准

1. 8/8 臂收官，硬门全过（n=500、nonzero>0、无 skipped）；
2. `baseline_summary.json` 与逐个 eval JSON 独立重算一致；
3. 报出 zero / all 各 seed 均值 + std + paired ΔH（同 seed 配对），口径与
   ckwo9（9B）完全一致，可直接进对照表；
4. GPU 利用率：8 worker 全程占卡（agentic eval SM 低属固有，已按现有架构
   用满 panel 并行——见 gpu_utilization_audit_20261126.md）。

## 提交信息（r1，2026-11-27 10:22）

- **任务**：`t-20261127102245-icxb8`（rsi-eval-baseline-webshop-27b-8gpu-20261127-r1），
  yaml `scripts/eval_baseline_webshop_27b_8gpu_20261127_r1.yaml`，queue 2334，
  **priority 5**（训练队列规范），retry 2（JobFailed）+ P2 告警；
- entry：`scripts/entry_baseline_eval_webshop_27B_8gpu_20261127_r1.sh`（r9/xmccl-r2
  淬炼链逐字节继承 + 27B 新增：bank digest 入口校验、RSI_PANEL_WORKERS=8、
  per-arm resume（arms_done.json）、首臂 sanity gate）；
- **提交前本地校验（全绿）**：bank digest 重算一致 + 组件加载 OK（当前代码
  CPU 实测）；27B runtime config 经真实 `rsi.config.load_config` 校验；entry
  bash -n + 8 个 python heredoc 全部 py_compile；arm 定位器 + sanity gate
  用 ckwo9 真实数据 dry-run（正对照 0.2113/155 nonzero 通过，全零负对照
  正确触发）；27B + torch2.10.0 + transformers5.17.0 为 e1 时代 27B 实跑
  同款组合；desc 397 字符 < 500 硬限；
- 预估 12-18h（8 臂 × 1.5-2.2h/臂，首臂实测后校准）；预期产物路径见上节。

## 迭代版本问题史

（随实验推进补记）

| 版本 | 问题 | 解决 |
|---|---|---|
| r1（本版首发） | — | 本地预检：bank digest 重算一致；config 派生 diff 仅 2 行；27B 模型 52GB < 80G/卡；campaign 目录无冲突 |
