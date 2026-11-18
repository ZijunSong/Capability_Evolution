# HarnessOPD 双域 Pilot 排队阻塞报告（2026-11-18）

**面向**：用户决策。两个 pilot 已按指示以 pri5 重提并全部就绪，当前唯一阻塞是 **workspace 共享 GPU 配额占满**，属外部资源问题（非实验失败，无需代码修复）。

---

## 1. 一句话现状

ALFWorld `t-20261118113226-09ubc` / WebShop `t-20261118113238-rrfeh`（均 pri5，11:32 提交，4node32gpu）全部就绪但 enqueued 排队中——**青海集群 `ng1gm402-8-8.20-224` GUARANTEED_PUBLIC workspace 配额 1024 卡 LEFT=0**，物理空闲 78 卡但配额被全组任务占满，gang 无法调度。

## 2. 已排除的原因（不用再查）

| 假设 | 排除证据 |
|---|---|
| 陈旧 enqueued job 占位 | `list --job_status enqueued` 仅这 2 个 job（11:17 的 pri8 版 hnjyj/u6ghy 已按指示停止） |
| gang 资源碎片 | 集群物理空闲 78 卡（`resource idle list`），足够 2×32 |
| 上一轮 job 未停干净 | xzibu=failed / shzji=stopped，均 Terminated |
| job 配置错误 | entry @5a0319b（14 项修复全在），config/champion bank/resume 链路 @afea7ac 预检通过 |

## 3. 配额占用全景（12:40 盘点）

- workspace running 任务约 **120 个**（分 3 页列出），合计约 **1596 卡**（含青海/安康/北京等其他资源池）
- 关键池 `kscn-hd ng1gm402 GUARANTEED_PUBLIC`：**1024 卡 APPLIED / 0 LEFT**
- 本组（songzijun）自身占用：GRPO v65（4node32gpu，2000 step 长任务）+ mbikk smoke（2node16gpu，已 3h11m）= **48 卡**
- 队列中排在我们前面的任务数：**0**（enqueued 仅我们 2 个）——**任一 ≥32 卡的 running 任务跑完即能放行一个 pilot**

## 4. 释放时间线估计（不可精确预知）

可能近期释放的 32 卡档任务（完成任一即可放行）：
- `audio-phone-1/2/3`、`audio-other-1/2`（5 个 32gpu 任务，11-17 启动，已跑 >20h）
- `llm3r-q35-dref2r` / `llm3r-q35-dtok2r2`（32gpu，11-17 启动）
- `exp017-hc-epi-prope-4x8-cont8000`（32gpu，11-16 启动）
- 本组 GRPO v65（32gpu）为 2000-step 长任务（数天量级），不宜指望其近期释放

## 5. 可选项（供决策）

| 选项 | 动作 | 影响 |
|---|---|---|
| **A. 继续等（当前默认）** | cron 每 17min 巡检，配额释放即自动调度 | 零操作成本；pilot 无损 |
| B. 停掉本组 smoke mbikk（16gpu） | 释放 16 卡，**不够**一个 4 节点 gang（需 32 卡且 4 整节点） | 不足以放行，且 mbikk 是另一实验线的 smoke |
| C. 用户协调组内配额/停其他任务 | 找 32gpu 档任务的 owner 协调 | 立即放行，但涉及他人任务，需用户拍板 |
| D. 换 BEST_EFFORT 池重提 | `ng1gm403` BEST_EFFORT_PUBLIC 200 卡同样 LEFT=0 | 当前无余量，不可行 |

## 6. 监控与后续

- 17min cron 巡检中：state 变化 → running 后立即验证健康链（deps→barrier 4/4→torchrun 32 rank→episode rollout→value=/step）
- enqueued 停留期间被平台饿死 stopped（rvt6r 教训）→ 立即 pri8 重提（无需确认）
- SUCCEED 判据不变：`runs/{domain}_confirm_r1/train/train_result.json` → 报 global_steps/reward_trace/adapter_digest/export → E4 达成
