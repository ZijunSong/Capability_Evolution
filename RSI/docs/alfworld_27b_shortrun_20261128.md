# 27B 短跑（计划 §6.3.4）实验记录（2026-11-28）

> 白话版：27B 线的前置审计（信号方向、噪声底、转换 bank 的真本事）都已经做完并拿到
> formal 结论，现在准备把 9B 上验证过的 E1/E2 配对设计搬到 27B 上做"短跑"——
> 一次正式规模的配对训练对照（42 个 batch，单 seed），同时把计划要求的两个收益
> 数字（运行时 champion 的收益、训练后 H0 的收益）在同一个人群面板上量出来。
> 本文记录短跑的设计、材料、发车门和问题史。

## 用大白话说，这个短跑在干什么

9B 线已经证明：只有"环境成败信号"训练（Only-RL）是强的，"老师打分信号"（T3am 旧版）
以前反而是拖后腿的——因为老师走错了前缀。P0-P2 修复后，老师打分信号被改成
"决策前历史 + 冻结老师 + 双前缀配对"，9B 的 E2 筛选正在验证这个修复版信号能不能
在配对比较里赢过纯成败信号（A2 vs A0 ≥ +3pp）。

27B 的前置（都不依赖 9B）已经全部完成：

| 前置 | 作业 | 结论 |
|---|---|---|
| §6.3.1 confirm 24 组（H0 vs 原 champion 运行时配对） | t-20261127125014-o2cox | ΔH=+0.125（4 胜/19 平/1 负），champion 运行时收益方向正确 |
| §6.3.2/3 三臂审计 64 任务（空 bank/champion/转换 bank） | t-20261127192824-u2eqk | formal artifact：转换 bank guid delta 0.022761（≈6.9×对照噪声底）、ok=true；champion bank 在决策前边界结构性无信号（veto_dead 为真） |
| 27B 10-step 烟测（T3am 旧键位，证明 27B 端到端能跑） | t-20261128021213-vcqij（r4） | Succeed：依赖链 + 27B 装载 + 冻结老师配对打分（decision dump 550 决策/rank 全 teacher_status=ok）+ 训练循环 |

计划 §6.3.4 的原文顺序：转换版信号确认后，"再以 9B 的 E1/E2 设计做短跑。沿用 27B
自己验证过的规则与对照，分别报告 runtime champion 的收益和训练后 H0 的收益。"

## 设计（27B 短跑 = 9B E2 设计在 27B 尺度，单 seed）

- **训练臂（配对，同 init adapter、同 episode plan、namespace=pair-seed-17）**：
  - A0：aux_weight=0 + banks/empty（Only-RL 孪生）
  - A2：aux_weight=λ=0.05 + banks/alfworld_bank_adv_v1_27b（转换 bank = 27B 自己验证过的活信号）
  - 每个 42 个 rollout batch（完整训练表，单 seed；9B E2 是 10 batch 筛选，27B 信号已过审计所以直接跑全长）
- **评测（冻结 96 题 dev 面板，seed 42，max_actions=48，profile=react_zero_shot_v1）**：
  - 正式门禁臂：A0-adapter、A2-adapter（harness minimal，无运行时 bank）
  - 记录臂（§6.3.4 双收益，不进门禁）：base-H0（裸模型无 bank）、champion-runtime（bank harness）
- **验收（预注册，与 9B E2 完全同语义）**：A2−A0 ≥ +3pp；≥1 任务家族失败率严格下降；
  A2 截断率上升 ≤2pp；A2 有 d_bank 信号；两臂 init adapter digest 一致；A2 adapter ≠ A0。
- **verdict**：`runs/e2_27b_shortrun_verdict.json`（正式）/ `runs/e2_27b_shortrun_smoke_verdict.json`（烟测）。
- **烟测模式（RSI_SHORTRUN_SMOKE=1）**：同一入口 2 batch × 2 臂 + 12 题冻结烟测面板
  （`data/splits/e2_27b_smoke_panel_12*`，digest `faee4edaf897`，6 家族全覆盖）+ 同一套
  verifier（12 题面板上截断门实际要求双臂截断集完全一致——单题差即 8.3pp > 2pp 门）。
- **发车门**：27B 烟测绿 + 9B E2 verdict 绿（9B E2 绿是"要不要花 27B 的钱"的成本门，
  不是证据替代——27B 自己的 E2-equivalent 就是本短跑的第一阶段，27B 的结论只认 27B
  自己的配对评测数字）。

## 材料清单（2026-11-28 备齐，不占卡）

| 文件 | 说明 |
|---|---|
| `scripts/entry_e2_shortrun_8gpu_27B_20261128_r1.sh` | 短跑入口：依赖链 → pytest 门禁（9B 同款 8 文件 58 用例）→ 27B 模型预拷 → 配置改写 + 旧产物挪 `_prev_<ts>` → 双 manifest prepare/validate → 两臂 torchrun（8 卡）→ 缓存预热 + 4 臂并行评测 → verifier。幂等守卫（verdict 落盘即跳过） |
| `configs/adv_pilot_20261122/alfworld_e2_27b_{a0,a2}_r1.yaml` | 正式训练配置（42 batch），由 9B E2 配置逐键派生，仅改 model_path/campaign/dump 目录/步数/checkpoint；a0↔a2 只差 campaign、aux_weight、两个 dump 目录 |
| `configs/adv_pilot_20261122/alfworld_e2_27b_{a0,a2}_smoke3.yaml` | 烟测训练配置（2 batch） |
| `configs/adv_pilot_20261122/eval_e2_27b_dev_{a0,a2,base,champ}_r1.yaml` | 正式评测配置（96 题冻结面板，7 个协议键逐字对齐 E1 权威口径） |
| `configs/adv_pilot_20261122/eval_e2_27b_smoke_{a0,a2,base,champ}_r1.yaml` | 烟测评测配置（12 题烟测面板） |
| `data/splits/e2_27b_smoke_panel_12{,_manifest}.json` | 12 题烟测面板（seed 271，6 家族分层；与 96 题冻结面板重叠 3 题，仅烟测用、不与正式比较） |
| `scripts/e2_shortrun_27b_smoke_8gpu_20261128_r1.yaml` | 烟测队列 yaml（8 卡，队列 2334，优先级 5，retry 5，哨兵硬失败 staging） |
| `scripts/e2_shortrun_27b_8gpu_20261128_r1.yaml` | 正式队列 yaml（同上，42 batch 版） |

静态校验全部通过：bash -n、4 个内嵌 python 块 py_compile、imageCommand 哨兵对真实文件全过、
verifier 合成夹具双向验证（正例 15 项全 PASS rc=0；负例 Δ=0pp 恰好被三项预注册门拒绝 rc=1）。

### 本入口相对 9B E2 入口的四处有意差异

1. **并行评测 + 缓存预热**（9B E2 入口的缺失项）：`RSI_PANEL_WORKERS=8` +
   `RSI_ALFWORLD_LOAD_CACHE` 单进程预热（bwozi r7-proven 模式）——9B E2 入口漏了
   这个导出，96 题评测落到单卡串行路径（hkoeq 的 eval 阶段 8 卡只有 1 卡在算）。
2. **A2 的 bank 换成 27B 转换 bank**（`banks/alfworld_bank_adv_v1_27b`），champion bank
   只出现在记录评测臂（veto_dead，不做训练信号）。
3. **两个记录臂**（base-H0、champion-runtime）补齐 §6.3.4 的双收益报告；记录臂失败只
   记入 verdict 不翻门禁（避免"verdict 落盘后幂等跳过卡死重跑"陷阱，也无结果购物空间）。
4. **步数 42**（完整表单 seed）而非 9B E2 的 10 步——27B 信号方向已过 64 任务 formal 审计，
   短跑直接出全长数字。

## 进度

| 时间 | 事件 |
|---|---|
| 09:4x-10:3x | 材料备齐：12 配置 + 烟测面板 + 入口 + 双队列 yaml，静态校验 + 夹具双向验证全过 |
| 19:2x | 27B 全部 8 个 eval 配置补 `suite.manifest_is_authoritative: true`（9B E2 发现的缺口：无此键双路径都评全量 788 题而非 manifest 收窄集——27B 短跑 4 臂评测若不修会各烧全量） |
| 22:22 | **发车门之一（9B E2 verdict 绿）未满足——verdict RED（ok=false，§6.1 三门全败，见主线文档正式结果节）→ 27B 短跑按预注册门禁阻断，不发车**。另一门（27B 烟测）已过但不构成放行（两门是与门） |

## 问题史

| 版本 | 问题 | 解决 |
|---|---|---|
| 材料准备期 | 9B E2 入口（entry_e2_screen_8gpu_20261127_r1.sh）漏导出 `RSI_PANEL_WORKERS`，96 题评测落到 evaluation/service.py:226 的默认 workers=1 串行路径——hkoeq attempt 3 的 A0 评测自 08:05 起单卡跑了 2h+，7 卡闲置（通过 e2_a0_eval_full.log 零输出 + parallel.py 的 workers 读取逻辑定位） | 27B 入口从第一天就带 `RSI_PANEL_WORKERS=8` + 预热；09:5x 给 9B E2 入口补同款修复（运行中 attempt 用的是 pod 本地 /tmp 副本，编辑 JuiceFS 源文件安全；若 hkoeq 重试则重试受益） |
| hkoeq 前两次 attempt 死亡（02:45、04:37 两次 entry run，quarantine 目录三批为证） | attempt 1 日志定案：04:23 死于 `ProtocolViolation: runtime.profile is REQUIRED`（eval 配置缺 7 个协议键，profiles.py:101）——正是 07:52 已修复的配置 bug；attempt 2 同因（时间线推断，两次都死在 eval 阶段、训练都成功）。retryConfig 自动重试，attempt 3（06:15 起跑）的评测阶段已吃到修复后配置 | 无需行动——修复已落盘且被 attempt 3 实证（评测跑 2h+ 无 violation）；浪费 2×~1.7h 9B GPU 时，属自动恢复范围 |
| verifier 夹具两轮自纠 | 夹具任务串重复导致 per_task dict 键塌缩（12→6）；离散速率近似超出预注册门（0.525×12→58%）；12 题面板上单题截断差=8.3pp 必超 2pp 门 | 夹具改精确集合构造；三次迭代后正例 rc=0 全 PASS、负例 rc=1 恰好三项门拒绝——verifier 行为正确 |

## 正式结果

（待补；发车后按 smoke / formal artifact 分级记录。）
