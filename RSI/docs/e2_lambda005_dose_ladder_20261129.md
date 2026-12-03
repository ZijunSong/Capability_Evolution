# E2 λ=0.005 收尾剂量点（剂量响应曲线补完，2026-11-29）

> 白话版：λ=0.05 正式判定 RED（有害），λ=0.01 出现首个正向疗效信号（面板
> Δ=+6.25pp，2/3 门 PASS，截断门 +4.17pp FAIL）。本次把剂量再减半到 λ=0.005，
> 补完剂量响应曲线的第三个点：如果"拖拽分量"随剂量缩进门内（≤2pp）而"收益
> 分量"还活着（≥+3pp），三门全绿 → E3 发车门按 §6.1 原计划打开；否则 λ 方向
> 以完整的剂量响应证据收线或转入机制改进 M2。

## 动机与假设（预注册，发车前冻结）

- λ=0.01 的家族分解（见
  `docs/e2_lambda01_rescreen_and_truncation_analysis_20261128.md` 第三部分）：
  净收益全部来自 two_obj 家族（succΔ+6 且截断 13→9 下降），其余 5 家族截断
  各 +1~+2 而成功持平——截断门失败 = aux 信号在 5/6 家族的残余拖拽
  （M1-b 反成功偏置的低剂量残余）。
- **剂量响应外推预测（预注册，不作门禁）**：
  - 拖拽分量（截断增量）：+13.5pp@λ=0.05 → +4.17pp@λ=0.01（÷3.2，次线性，
    幂律指数 ≈0.72）→ λ=0.005 外推 **+2.1pp（线性）~ +2.5pp（幂律）**——门 3
    （≤2pp）真实压线，不确定。
  - 收益分量：two_obj succΔ+6@λ=0.01 缩水预测 +2~4 → 总配对 Δ **≈+2~4pp**——
    门 1（≥+3pp）同样压线。
  - 两门都压线 = 真实的不确定性。本实验的价值是把剂量响应曲线补完：无论
    结果如何，§6.1 在 λ 轴上都有三个点的干净结论。

## 分支预注册（发车前冻结）

1. **三门全绿**（Δ≥+3pp、≥1 家族降、截断 ≤2pp）→ E3 发车门按 §6.1 原计划
   打开（E3=42 batch × seeds 17/29/43 + 134 题 final_test）。
2. **门 3 失败而门 1 过**（拖拽压不进门、收益还在）→ **M2 家族条件化 λ**
   成为预注册后续：two_obj λ=0.01、其余家族 λ=0（机制假设由 λ=0.01 家族
   分解数据支撑：two_obj 是唯一"坚持有回报"的家族）。M2 需改 aux loss
   （家族感知加权），另建预注册文档+烟测，不在本作业内。
3. **门 1 失败**（收益消失快于拖拽）→ λ 方向收线：双信号在 10 batch 尺度
   无可用剂量点，Only-RL 结论加强，入档。

## 预注册设计（发车前冻结）

- **臂**：只重训 A2(λ=0.005)。**A0 臂第三次复用**（aux=0 + 空 bank 与 λ
  数学无关，rows 已验证 0/3954 非零；λ=0.01 全程复用成功二次验证）。
- **训练**：配置由 `alfworld_e2_a2_lam01_r1.yaml` 逐键派生，仅改
  campaign 名、aux_weight=0.005、两个 dump 目录。同 seed 17、同训练
  manifest、同 10 batch、同 `--bank banks/alfworld_bank_adv_v1`、同 init
  adapter 广播路径。
- **评测**：配置由 `eval_e2_lam01_a2_r1.yaml` 逐键派生，仅改 campaign 名。
  刻意保持无 `manifest_is_authoritative`（与 A0 产物同构，评 788 全量、同
  episode 种子枚举）。门禁施加于预注册 96 题面板子集，788 全量 record-only。
- **门禁（§6.1 三门 + 训练侧检查，不放松）**：与 E2/λ=0.01 完全相同。
- **verdict**：`runs/e2_lam005_verdict.json`（不覆盖 λ=0.01 与 E2 RED 的
  verdict）；烟测 verdict `runs/e2_lam005_smoke_verdict.json`。
- **烟测（军规）**：同入口 SMOKE 模式——2 batch 训练 + 12 题烟测面板双臂
  （A0 用现有 formal adapter、A2(λ=0.005) 用烟测新训 adapter）+ 全套
  verifier 实跑；判定看管线全绿+训练侧检查，12 题门禁数值天然噪严需人工判读。
- **事故 4 防御（新增，本次落地）**：`data prepare` 会覆写解析路径上内容
  不匹配的 manifest（validate-and-regenerate-on-mismatch）。正式模式 eval
  配置指向的 96-panel 文件在 STAGE 5 必被覆写为全量池。防御三件套：
  ①冻结权威副本 `data/splits/frozen_panels/`（96-panel digest b188a57f、
  12-panel digest faee4eda）；②STAGE 4 断言冻结副本 digest+题数；③STAGE 8
  verifier 一律读冻结副本，跑后将冻结副本恢复到 data prepare 可解析路径。
- **预算**：正式 = 训练 ~1.7h + 评测 788 题 ~1.7h（λ=0.01 实测 1h37m）+
  verifier ≈ 3.5-4h；烟测 ≈ 40min。
- **不碰的东西**：E2 RED verdict（runs/e2_screen_verdict.json）、λ=0.01
  verdict 与其全部产物（runs/e2_lam01_verdict.json、
  harnessopd_adv_alfworld_e2_a2_lam01_r1、eval_e2_lam01_a2_r1）、A0 全部
  产物、A2(λ=0.05) 全部产物、27B 短跑阻断状态。

## 材料清单

| 文件 | 说明 |
|---|---|
| `configs/adv_pilot_20261122/alfworld_e2_a2_lam005_r1.yaml` | 正式训练配置（λ=0.005） |
| `configs/adv_pilot_20261122/eval_e2_lam005_a2_r1.yaml` | 正式评测配置（788 全量同构配对） |
| `configs/adv_pilot_20261122/alfworld_e2_a2_lam005_smoke.yaml` | 烟测训练配置（2 batch） |
| `configs/adv_pilot_20261122/eval_e2_lam005_{a0,a2}_smoke.yaml` | 烟测评测配置（12 题面板） |
| `scripts/entry_e2_lam005_8gpu_20261129_r1.sh` | 入口（SMOKE\|formal 双模式 + 事故 4 防御三件套） |
| `scripts/e2_lam005_{,smoke_}8gpu_20261129_r1.yaml` | 队列 yaml（嵌套 imageConfig.imageCommand） |
| `data/splits/frozen_panels/` | 冻结权威面板副本（verifier 唯一读取源） |

**材料校验记录（发车前）**：5 配置逐键 diff 精确（4/4/1/1/1 键差异）+ 关键断言
（aux_weight=0.005、target_optimizer_steps 10/2、seed namespace、dump 目录隔离、
formal eval 无 authoritative+96panel 绝对路径、smoke authoritative+12panel）全过；
入口 bash -n + 4 个 PYEOF heredoc 编译 + 冻结面板断言块原样实跑（双副本
digest/题数过）+ lam01 残留审计干净；双 yaml round-trip + 嵌套
imageConfig.imageCommand + 无顶层 imageCommand 键 + desc 422/294 字符含四要素。
**注**：eval 配置里的 `opd.lambda` 是惰性模板元数据（原 E2 双臂 eval 配置均带
0.01，eval 路径无任何消费点——src/rsi/evaluation/ 全文无引用），训练 λ 的唯一
真值是 `training.aux_weight`；故 lam005 eval 配置保持模板血统不动。

## 进度

| 时间 | 事件 |
|---|---|
| 06:0x | 材料备齐并全静态校验（见上）；预注册冻结（本文档动机/分支/设计三节） |
| 05:36 | 烟测已发车 **t-20261129053643-5lhh4**（rsi-e2-lam005-smoke-8gpu-20261129-r1，优先级 5）；describe 已验嵌套 imageCommand + E2_LAM005_MODE=smoke + 哨兵串；watcher 双通道（控制台 STAGE + JuiceFS 评测日志 runs/e2_lam005_smoke_eval_{a0,a2}.log） |
| 05:37-06:23 | 烟测全程 ~47min 干净走完：STAGE 5 data prepare（防御生效）→ STAGE 6 2-batch λ=0.005 训练（06:08）→ 双臂 12 题评测（a0 11min、a2 4min，各 12/12）→ STAGE 8 verifier + 哨兵，终态 **Succeed**。verdict `runs/e2_lam005_smoke_verdict.json`：**管线检查全绿**（12 id 从冻结副本读入——provenance 路径证实事故 4 防御生效、双臂产物 ok、覆盖完整、非合成、双臂训练 ok、batch 10/2、adapter A2 bf758a15≠A0 66d0fc86、init 一致、d_bank 0.014-0.024 在量级）+ 截断门 PASS（5/12→1/12，与 λ=0.01 烟测同向）；门禁数值 RED（Δ=−25pp）= 预注册结构偏置（A0 10-batch 正式 adapter vs A2 2-batch 烟测 adapter、12 题单题 8.3pp）——**人工判读：烟测通过**。跑后 live 96-panel 恢复验证 b188a57f/96 完好 |
| 06:24 | **正式作业已发车 t-20261129062434-0brkk**（rsi-e2-lam005-8gpu-20261129-r1，优先级 5）；describe 已验嵌套 imageCommand + E2_LAM005_MODE=formal + 哨兵。预计 ~3.5-4h：10 batch 训练 + 788 题评测 + verifier（读冻结面板副本）。verdict 落 runs/e2_lam005_verdict.json |
| 07:32-09:21 | 训练 10 batch 完成（~1.5h）→ 788 题评测 1h49m 全数 788/788 → STAGE 8 verifier + 哨兵，终态 **Succeed** |
| 09:26 | **正式判定（runs/e2_lam005_verdict.json，面板 digest b188a57f 校验过）：ok=false——门 1 FAIL（Δ=−1.04pp，A0 38/96 vs A2 37/96，净赢 7 输 8）、门 2 PASS（two_obj 失败 15→11）、门 3 FAIL（截断 47→50，+3.13pp）**；全池 788 record-only Δ=+1.52pp（A0 299 vs A2 311，噪声带内）。**预注册分支 3 触发：λ 方向收线**。剂量响应曲线闭合（见下表）→ 按三次未解决军规上报（docs/harnessopd_9b_alfworld_three_dose_report_20261129.md）。跑后 live 96-panel 恢复验证 b188a57f/96 完好（防御三件套第二次实证） |

### 正式结果与剂量响应曲线（预注册三门，10 batch 筛选尺度，96 题面板）

| λ | 配对 Δ | 截断增量 | 门 2（家族） | two_obj succΔ | 拖拽家族 succΔ | finish 数/96 | verdict |
|---|---|---|---|---|---|---|---|
| 0.05 | −5.21pp | +13.5pp | 0/6 改善 | 负 | 负 | （E2 产物） | RED |
| 0.01 | **+6.25pp** | +4.17pp | 2/6 改善 | **+6** | −1 each | 1（抑制近乎完全） | RED（护栏） |
| 0.005 | −1.04pp | +3.13pp | 1/6 改善（two_obj −4） | **+4** | −1 each ×5 | 9（抑制随 λ 减弱） | RED（疗效+护栏） |

**结论（λ=0.005 预注册分支 3）**：收益（two_obj 家族）随剂量衰减（+6→+4），
拖拽（截断增量）衰减但存在 ~+3pp 地板（13.5→4.17→3.13），拖拽家族的成功损失
恒定 −1 each。唯一疗效为正的剂量点（λ=0.01）护栏不过门；降剂量杀收益快于杀
拖拽。**λ 旋钮在 10 batch 筛选尺度关闭：无任何剂量三门全绿**。E3 发车门维持
阻断，27B 短跑维持阻断，Only-RL（A0）在筛选尺度未被双信号超越的结论加强。

## 问题史

| 版本 | 问题 | 解决 |
|---|---|---|
