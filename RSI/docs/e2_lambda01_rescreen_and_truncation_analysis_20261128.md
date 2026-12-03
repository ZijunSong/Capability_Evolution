# E2 截断机制离线分析 + λ=0.01 敏感性重筛（2026-11-28）

> 白话版：E2 筛选正式判定为 RED（A2 比只看环境成败的 A0 还差 5.2 个百分点，
> 截断暴增）。本文两件事：**第一部分**用零 GPU 的离线分析把"为什么 A2 会变差"
> 的机制链条钉死（基于已验收的 formal 产物，属于 diagnostic 级分析结论）；
> **第二部分**按用户批准的推进顺序，预注册并启动 λ=0.01 敏感性重筛（剂量减到
> 1/5，检验"信号太强拖垮决策"假设，同时给出剂量-响应证据）。

## 第一部分：截断机制离线分析（零 GPU，2026-11-28 23:xx 完成）

### 1. 评测侧语义定案（纠正一个容易搞反的方向）

评测产物 per_task 有 `terminated_reason` 字段，三取值 × 成败交叉表（两臂 788 题）：

| 臂 | env_done（环境判成功） | finish（agent 显式提交/放弃） | max_actions（截断） |
|---|---|---|---|
| A0 | 299 全部成功 | 105 全部失败 | 384 全部失败 |
| A2 | 289 全部成功 | 46 全部失败 | 453 全部失败 |

**关键事实：显式 finish 动作在两臂都是纯失败签名**（任务没完成就宣布结束）。
成功局从来不发 finish——环境直接判成功收尾（env_done）。截断成功率两臂均为 0。

### 2. 配对转移矩阵（同任务同种子逐题对照）

**面板 96 题**（预注册门禁集）：A0→A2
- succ 38→33；trunc 47→60；finish 9→?
- 流向：succ→trunc 9、finish→trunc 8、trunc→succ 3、succ→finish 1、finish→succ 2

**全池 788 题**（record-only）：A0→A2
- succ 299→289（−10）；trunc 384→453（+69）；finish 105→46（−59）
- 进入截断的：succ→trunc **58**、finish→trunc **60**；逃出截断的：trunc→succ **44**、trunc→finish 5
- A0 的 105 个放弃局在 A2 里：**15 个变成功**、60 个变截断、30 个仍放弃

**解读**：抑制放弃（finish→trunc 60 个）本身方向不算错——放弃局里确实有 15 个
被"再坚持一下"救成了成功。但代价是成功局被撞出去更多：**58 个 A0 成功局变截断、
11 个变放弃（−69），只从别处赢回 59**。伤害的大头不在"放弃抑制"，在普通决策上。

### 3. 训练侧信号证据（rows 全量，a2 4127 决策 / a0 3954 决策）

d_bank = 老师带 bank 打分 − 老师不带 bank 打分（配对决策、合法 token 求和、clip ±2）：

| 指标 | finish 决策 (n=55) | 其他决策 (n=4072) |
|---|---|---|
| 均值 | **−0.3189** | −0.0893 |
| 中位数 | **−0.1862** | +0.0039 |
| 为正比例 | **38%** | 50% |
| 逐 token | **−0.0125/tok**（均 28 tok） | **+0.0000/tok**（均 39 tok） |

- finish 决策的 d_bank 是其他决策的 3.6 倍负，且逐 token 归一后更干净（其他决策
  逐 token 恰好 ~0）——**bank 上下文让老师系统性地看低学生的"宣布结束"动作**。
  不是 token 计数伪影（finish 行 token 更少、每 token 更负）。
- **位置梯度**：early −0.1314（46% 正）→ mid −0.0910（50%）→ late −0.0538
  （55% 正，中位数 +0.058）——bank 的压制集中在早期探索动作上。
- **与结局反相关**：成功局 d_bank 均值 −0.1358（46% 正）vs 失败局 −0.0768
  （52% 正）——**bank 偏离老师基线的方向，恰好更不喜欢最终成功轨迹里的动作**。

### 4. 行为证据：训练 rollout 里 A2 臂明显更少宣布结束

两臂各 160 个训练 episode（配对决策宇宙）：
- A2：finish 决策 55 个，**34%** 的 episode 出现过 finish
- A0：finish 决策 73 个，**43%** 的 episode 出现过 finish
- 两臂带 finish 的 episode **全部是失败局**（成功局从不发 finish，与评测语义一致）

### 5. 代码符号链（闭合因果链）

`src/rsi/opd/advantage.py` 的 `cispo_paired_aux_row_loss`（P2 §5.2 的 L_H）：

```
per_tok = −( w_it · d_bank · ℓ_θ )        # w_it = CISPO 比率权重（stop-grad）
row_mean = per_tok.sum() / |M_i|          # 逐决策归一
L_H 贡献  = row_mean / |D_H| · λ           # |D_H| = 全局配对决策数
```

对 ℓ 的梯度 = −w·d_bank/归一 → **d_bank < 0 ⇒ 正梯度 ⇒ SGD 压低该动作的 token
概率**；d_bank > 0 反向。λ 只缩放幅度、不改符号结构（λ=0.01 = 1/5 幅度）。
`build_advantage` 的注释（"negative gaps DECREASE the sampled token's probability"）
与实现一致，无符号反转 bug。

### 6. 结论（M1 机制，两条腿）

- **M1-a（放弃抑制）**：bank 上下文让老师在 finish 决策上给出强负 d_bank
  （−0.32），辅助项按符号把"宣布结束"当负优势惩罚 → 学生学会不提交 → 放弃局
  105→46，其中 60 个变成拖到截断（还是失败，浪费预算）。这条腿方向上其实
  "没错"（放弃全是失败），还救回 15 个，但净产出是"拖沓"。
- **M1-b（反成功偏置，伤害大头）**：辅助项在普通决策上也有系统负偏
  （逐决策 −0.09，且成功局更负 −0.136、早期更负 −0.13）——bank 让老师提高
  期待后，学生"不标准但管用"的成功动作被系统性压低 → 58 个成功局被撞成
  截断、11 个变放弃。反成功偏置的伤害 > 放弃抑制的收益。
- **为什么这是结构性问题**：d_bank 度量的是"bank 上下文把老师的分布挪了多少"，
  被当成优势用隐含假设"老师更喜欢 = 更正确"。但对靠非常规动作成功的策略、
  以及"该停就停"的终止决策，这个假设在 10 batch 尺度上系统性反噬。

## 第二部分：λ=0.01 敏感性重筛（新实验，预注册）

### 动机与假设

- E2 RED（λ=0.05）+ 机制分析表明伤害随 λ 线性缩放（符号结构不变）。
- **剂量响应预测（预注册，不作门禁）**：若 M1-b 线性缩放，λ=0.01 的配对 Δ
  应落在 **−1pp 附近**（−5.21pp × 1/5），截断增量 ≈ +2.7pp（面板 96 题的配对
  分辨率 ±3-4pp，无法统计区分 −1pp 与 0——本实验测的是"伤害是否降到面板
  分辨率以下、门禁是否翻绿"，剂量响应结论取定性方向）。
- 若 λ=0.01 绿（≥+3pp）：说明 λ=0.05 过强、弱剂量可行 → 重开 λ 方向并考虑
  机制改进（如 finish 决策豁免）。
- 若 λ=0.01 仍 RED 且方向与 λ=0.05 一致：剂量响应成立，λ 旋钮此路不通，
  Only-RL 结论加强。
- **预期管理**：机制预测最可能的结局仍是 RED（3pp 门）；这不是翻案实验，
  是把"信号有害"从单点观察升级为剂量响应证据。

### 预注册设计（发车前冻结）

- **臂**：只重训 A2(λ=0.01)。**A0 臂复用现有 formal 产物，不重跑**——A0 是
  aux=0 + 空 bank 训练，aux 项结构性为零（rows 已验证 0/3954 非零），与 λ 取值
  数学无关，其训练产物与 788 题评测产物对 λ 重筛完全有效。
- **训练**：配置由 `alfworld_e2_a2_r1.yaml` 逐键派生，仅改 campaign 名、
  aux_weight=0.01、两个 dump 目录。同 seed 17、同训练 manifest、同 10 batch、
  同 `--bank banks/alfworld_bank_adv_v1`、同 init adapter 广播路径。
- **评测**：配置由 `eval_e2_dev_a2_r1.yaml` 逐键派生，仅改 campaign 名。
  **刻意保持无 `manifest_is_authoritative` 键**（与 A0 产物完全同构，评 788
  全量、同 episode 种子枚举 `eval-seed-{seed}` + 枚举序号），保证与 A0 产物
  逐题精确配对。门禁施加于预注册 96 题面板子集（与 E2 正式判定同一清单），
  788 全量为 record-only。
- **门禁（§6.1 三门 + 训练侧检查，与 E2 完全相同，不放松）**：
  1. 配对成功差 A2−A0 ≥ +3pp（96 题）
  2. ≥1 任务家族失败率严格下降
  3. 截断率上升 ≤2pp
  4. 训练 ok、10 batch、A2 adapter ≠ A0、init digest 一致、d_bank>0
- **verdict**：`runs/e2_lam01_verdict.json`（不覆盖 E2 RED 的
  `runs/e2_screen_verdict.json`）；烟测 verdict 另写
  `runs/e2_lam01_smoke_verdict.json`。verifier 由
  `scripts/verify_e2_screen_20261128.py` 参数化版承担（新增
  --a0-cid/--a2-cid/--a0-train-cid/--a2-train-cid/--expected-tasks/
  --expected-batches/--mode/--note，默认值行为与 E2 完全一致）。
- **烟测（军规）**：同入口 SMOKE 模式——2 batch 训练 + 12 题烟测面板
  （`data/splits/e2_27b_smoke_panel_12_manifest.json`，digest faee4edaf897，
  双臂评测：A0 用现有 adapter、A2(λ=0.01) 用烟测新训 adapter）+ 全套
  verifier 路径实跑（12 题上截断门=单题差即 8.3pp>2pp，与 27B 烟测同样的
  已知严格性；烟测判定看管线全绿+训练侧检查，门禁数值 RED 需人工判读）。
- **预算**：正式 = 训练 ~1.7h + 评测 788 题 ~3h（8 卡）≈ 5h；烟测 ≈ 40min。
- **不碰的东西**：E2 RED verdict、A0/A2 现有训练目录与评测产物、9B E2 原
  配置文件、27B 短跑阻断状态（发车门与门未过，不发车）。

### 材料清单

| 文件 | 说明 |
|---|---|
| `configs/adv_pilot_20261122/alfworld_e2_a2_lam01_r1.yaml` | 正式训练配置（λ=0.01，campaign/dump 目录独立） |
| `configs/adv_pilot_20261122/eval_e2_lam01_a2_r1.yaml` | 正式评测配置（788 全量，与 A0 产物同构配对） |
| `configs/adv_pilot_20261122/alfworld_e2_a2_lam01_smoke.yaml` | 烟测训练配置（2 batch） |
| `configs/adv_pilot_20261122/eval_e2_lam01_{a0,a2}_smoke.yaml` | 烟测评测配置（12 题面板，authoritative=true） |
| `scripts/entry_e2_lam01_8gpu_20261128_r1.sh` | 入口（SMOKE|formal 双模式；依赖链→pytest 门禁→模型预拷→配置改写+断言→torchrun 训练→预热+并行评测→verifier） |
| `scripts/e2_lam01_{smoke_,}8gpu_20261128_r1.yaml` | 队列 yaml（imageConfig.imageCommand 嵌套键，r2 教训） |
| `scripts/verify_e2_screen_20261128.py` | 参数化版 verifier（默认行为不变，夹具双向复验） |

### 进度

| 时间 | 事件 |
|---|---|
| 23:0x-23:4x | 离线机制分析完成（第一部分全部数字落盘）；本文档建立 |
| 23:4x | 材料备齐并全静态校验：5 配置（逐键 diff 精确 4/4/1/3/3 键差异+关键断言）、verifier 参数化（夹具双向+自定义 cid 夹具+RED 逐字回归）、入口（bash -n+4 heredoc 编译+幂等函数序检查）、双队列 yaml（嵌套 imageCommand+round-trip+bash -n） |
| 23:50 | 烟测作业已提交 **t-20261128235014-gtcpz**（rsi-e2-lam01-smoke-8gpu-20261128-r1，队列 2334 优先级 5）；describe 已验证队列实际收到嵌套 imageCommand、E2_LAM01_MODE=smoke（r2 军规执行）；watcher 盯 STAGE 推进 |
| 00:07-00:21 | gtcpz 依赖链/pytest/模型预拷/配置断言全过，STAGE 6 完成：A2(λ=0.01) 2 batch 训练 rc=0（aux_loss 4.3e-06 量级正确、d_bank_abs_mean 0.025 信号在、n_aux_rows 62）；00:21 进 STAGE 7 评 a0 臂 |
| 00:22-01:10 | **事故 1：watcher 盲转**——给 watcher 写了 `cml logs`（unknown command），正确是 `cml custom_train logs`，30 分钟没读到任何日志（作业本身健康）。修正+memory 落盘（后台 watcher 第一拍必须验证真能读到日志） |
| 01:10-01:16 | **事故 2：smoke 评测零可见性**——a0 臂 12 题评 55 分钟无任何外部痕迹（campaign 目录未出现）。两因叠加：①smoke 分支 tee 只落 pod 本地 /tmp；②评测 stdout 经 `tail -20` 缓冲到 EOF 才吐（formal 臂 tee 落 JuiceFS 无此问题）。本地 torch-free 复测 authoritative 收窄路径健康（精确 12 题秒回，274s 为本地首次重建 4027 games 缓存非作业开销）。**决策：kill 盲跑作业重提**（01:17），入口补 tee 到 JuiceFS（runs/e2_lam01_smoke_eval_{a0,a2}.log），训练产物完好幂等跳过重训 |
| 01:17 | 烟测重提 **t-20261129011703-fjibi**（同 yaml，staging 自动取新入口）；describe 验证通过；watcher 双通道（控制台 STAGE + JuiceFS 评测日志） |
| 01:39-01:44 | **事故 3（深层根因，修正昨日"manifest 缺口"归因）**：fjibi 评测日志可见后，worker 分片显示 `start: 98/99 assignments`=788 题——authoritative=true 竟然收窄失败。本地真 loader 复现：`CampaignConfig.resolve_path` 对相对路径按**配置文件所在目录**（configs/adv_pilot_20261122/）解析而非仓库根；该目录下 data prepare 曾静默生成全量池 manifest（`rsi.cli data prepare` 在解析路径缺文件时自动生成 788 题全套 role 的 manifest，digest 自洽校验全过）——configs/ 下两个毒文件 mtime 即 gtcpz STAGE5（00:12）与昨日 r2 救援（16:26）。于是 authoritative=true 精确加载到毒文件→788。昨日 E2 双臂评 788 的直接原因虽确是缺 authoritative 键（provider 回落），但**即使补了键、相对路径也会踩同一坑** |
| 01:45-01:49 | 处置：kill fjibi（01:45）；检疫毒文件 → `configs/adv_pilot_20261122/data/splits.prev_20261129_014832_generated_fullpool/`；3 个 lam01 eval 配置 split_manifest 改绝对路径（train 配置本就是绝对路径故免疫）；27B 全部 8 个 eval 配置同步排雷（该线阻断中无配对风险）；真 loader+真 _build_assignments 复验=12 题（per-worker 2/2/2/1/1/1/1/1）、formal 配置仍无 authoritative（788 by design 不变）。烟测三提 **t-20261129014940-ycy54** |
| 02:08-02:26 | ycy54 烟测全绿推进：训练幂等跳过（gtcpz 2-batch λ=0.01 产物复用，STAGE 6 DONE 02:07）、STAGE 7 双臂 12 题评测各 ~11min、STAGE 8 verifier 完成，终态 **Succeed**。**收窄修复实弹验证**：worker 分片 `start: 1 assignments`、`done (1/2)/(1/1)/(2/2)`——不再是 788 题 |
| 02:28 | 烟测 verdict 判读（`runs/e2_lam01_smoke_verdict.json`，mode=lam01-smoke）：**管线检查全绿**（双臂产物 ok=true、12 id 覆盖、非合成、双臂训练 ok、batch 10/2、adapter A2 5d2bdfcc≠A0 66d0fc86、init digest 一致、d_bank 0.005-0.029 信号在）；门禁数值 RED（Δ=−41.67pp、家族全平/降、截断门实际 PASS 5/12→1/12）——预注册的已知结构偏置（A0=10-batch 正式 adapter vs A2=2-batch 烟测 adapter，12 题单题差 8.3pp），与 27B 烟测同款，**人工判读：烟测通过**。终止语义分布佐证剂量方向：A0 7 succ/0 finish/5 trunc vs A2 2 succ/**9 finish**/1 trunc——λ 减弱→放弃抑制变弱→显式 finish 回升、拖沓截断下降，与 M1-a 预测一致 |
| 02:29 | **正式作业已发车 t-20261129022842-onhev**（rsi-e2-lam01-8gpu-20261128-r1，优先级 5）；describe 已验嵌套 imageConfig.imageCommand + E2_LAM01_MODE=formal + 入口脚本（r2 军规）。预计 ~5h：10 batch 训练 ~1.7h + 788 题评测 ~3h + verifier；verdict 落 runs/e2_lam01_verdict.json |
| 02:51 | STAGE 5 data prepare 静默覆写仓库根真 96-panel manifest（当时不可见，05:1x 才发现——事故 4） |
| 03:34-05:11 | 训练 10 batch 完成（42min，比预估快）→ 788 题评测 1h37m 全数完成 → STAGE 8 verifier + 哨兵，作业终态 **Succeed** |
| 05:1x-05:3x | 发现 pod verdict 门禁算在 788 全池（面板 manifest 被 data prepare 覆写，事故 4）→ 配对完整性验证 → 毒文件归档 → make_e2_dev_panel.py 确定性重建（b188a57f 精确复现）→ 本地重算 verifier。**正式判定：ok=false，2/3 门 PASS（Δ=+6.25pp、家族 2/6 降）、截断门 FAIL（+4.17pp）——方向相对 λ=0.05 定性翻转，详见第三部分** |

## 第三部分：正式结果（2026-11-29 05:11 verdict，11-29 05:3x 修复后重算）

### 1. 事故 4：data prepare 覆写预注册面板 manifest（verifier 门禁算错集合，已修复重算）

onhev（正式作业）STAGE 5 的 `rsi.cli data prepare` **把仓库根的真 96-panel
manifest（digest b188a57f，48KB）覆写成了全量池 manifest（1.1MB，digest
9bf60436，7 roles 788 题）**——mtime 02:51 正是 STAGE 5 窗口。根因比"缺文件才
生成"更深：data prepare 会**校验现有 manifest 与配置 suite 期望是否一致，不一致
就静默重生成**。formal eval 配置刻意无 authoritative（788 by design）→ suite 期望
=全量池 ≠ 现有 96-panel 文件 → 覆写。烟测配置（authoritative=true，期望 12 题）
与文件一致所以没被覆写——这就是为什么烟测 verifier 12 题正常、正式 verifier
却在 788 上算门禁（pod 写的 verdict：Δ=+5.84pp 算在全池）。

处置（05:1x-05:3x，零 GPU）：
1. 配对完整性先验证：A0/A2 产物 788 题**同集合同枚举序**（per_task 键序逐位一致）
   → episode 种子配对（seed+i）有效，评测产物无需重跑。
2. 覆写文件归档为第三例毒实例 →
   `configs/adv_pilot_20261122/data/splits.prev_20261129_014832_generated_fullpool/
   e2_dev_panel_96_manifest.json.regenerated_0251_by_onhev_dataprepare`；真 panel
   json 快照同目录留证。
3. 用冻结源 `data/splits/e2_dev_panel_96.json` + `scripts/make_e2_dev_panel.py`
   （默认 seed 17）**确定性重建**：panel digest `47de1bc1` 精确复现、manifest
   内部 digest `b188a57f` 精确复现、panel json 与预注册快照**字节级一致**。
4. pod 写的 verdict 归档为 `runs/e2_lam01_verdict.prev_fullpool_gating_pod_
   20261129T0511.json`；本地用与入口完全相同的参数对同一 formal 产物重算
   verifier → `runs/e2_lam01_verdict.json`（provenance 完整记录事故与修复链）。

**军规（新增）**：`data prepare` 不是 generate-when-missing，是
validate-and-regenerate-on-mismatch——**任何放在其解析路径上的预注册 manifest
都会在每次 data prepare 被覆写**。今后预注册面板 manifest 的权威副本须放在
data prepare 够不到的位置（或入口在 verifier 前从权威副本恢复）。

### 2. 正式判定（预注册 96 题面板，§6.1 三门不放松）

**runs/e2_lam01_verdict.json：ok=false（2/3 门 PASS，截断门 FAIL）→ 正式仍 RED**

| 门 | 结果 | λ=0.05（E2 RED） | λ=0.01（本次） |
|---|---|---|---|
| ① 配对 A2−A0 ≥ +3pp | **PASS** | −5.21pp | **+6.25pp**（39.58%→45.83%，A2 净赢 13 局 vs 输 7 局） |
| ② ≥1 家族失败率降 | **PASS** | 0/6 家族 | **2/6 家族**（two_obj 15→9、cool 11→10） |
| ③ 截断率升 ≤2pp | **FAIL** | +13.5pp | **+4.17pp**（47→51/96） |

全池 788 题 record-only（高功率 secondary，方向一致）：A0 299（37.94%）vs A2
345（43.78%），Δ=+5.84pp，A2-only wins 95 vs A0-only wins 49；家族 two_obj
失败 132→95（−37，相对降 28%）；截断 384→423（+4.95pp）。

### 3. 终止语义与转移（面板 96 题，λ=0.01）

- A0：38 succ（env_done）+ 47 trunc + 11 finish；A2(λ=0.01)：44 succ + 51 trunc
  + **1 finish**——即使 λ 降到 1/5，放弃抑制仍近乎完全（finish 11→1），符号结构
  λ 不变的机制预测再次验证（只缩幅度）。
- 转移：A0 的 11 个放弃局 → 4 变成功、7 变截断（仍败）；max_actions→env_done 9
  （A2 把 A0 拖死的题做成了）vs env_done→max_actions 7。
- **按家族分解（关键发现）**：净收益 +6.25pp **全部来自 two_obj 家族**
  （succΔ+6，截断 13→9 反而下降——最难的"拿两件物品"家族，aux 信号教会了
  "再坚持一下且坚持对了"）；其余 5 家族截断各 +1~+2 而成功持平或微降
  （look Δ−1）。全池同构：two_obj 截断 112→94（−18），其余家族 +57。
- **门 3 失败的定性**：不是"winning 行为拖预算"，而是 aux 信号在 5/6 家族仍有
  残余拖拽（M1-b 反成功偏置的低剂量残余）。剂量响应非线性：伤害（截断增量）
  13.5pp→4.17pp（÷3.2，次线性），收益在 0.05 被反成功偏置淹没、0.01 才显现。

### 4. 对预注册分支的落位与下一步选项

预注册两分支都不完全命中（预测 Δ≈−1pp 最可能仍 RED——实际 +6.25pp 方向翻转）：
这不是"λ 旋钮此路不通"（分支 B），也不是完整绿（分支 A）——**疗效门与家族门
双绿、护栏门（截断）单红**。按门禁纪律不翻门，正式判定 RED，27B 短跑发车门
维持阻断。选项（待用户定夺，均需新预注册文档+烟测）：

- **A. λ=0.005 收尾剂量点**（~5h）：拖拽分量次线性外推 ≈+2pp（压线过门），
  收益分量同步缩水 Δ≈+3pp 压线——不确定性真实但便宜，把剂量响应曲线补完。
- **B. 机制改进 M2**：家族/结局条件化 λ 或 two_obj 加权——直接放大已证实的
  two_obj 收益、抑制其余家族拖拽；设计复杂度高，需更多机制分析支撑。
- **C. 接受 RED 收线**：λ 方向以"低剂量有益但护栏不过"入档，Only-RL 结论
  部分加强（双信号在 10 batch 尺度、低剂量下首次出现 +6.25pp 面板信号）。

### 问题史

| 版本 | 问题 | 解决 |
|---|---|---|
| 分析期 | episodes_with_finish 首版统计只数"首行即 finish"→ 0/160 假象 | 改为集合级统计（episode 内任一行 finish），得 34% vs 43% |
| 分析期 | "成功局从不发 finish"初看反直觉 | 评测 terminated_reason 交叉表定案：成功=env_done 环境判成功，显式 finish 两臂全败——训练与评测语义一致 |
| 烟测期 | 事故 4（05:1x 发现）：onhev STAGE 5 `data prepare` 静默**覆写**仓库根真 96-panel manifest（b188a57f→9bf60436 全量池）——validate-and-regenerate-on-mismatch，非 generate-when-missing；pod verifier 因此把 §6.1 门禁算在 788 全池而非预注册 96 子集 | 配对完整性先验证（A0/A2 产物同枚举序，无需重跑）；毒文件归档第三例；make_e2_dev_panel.py 确定性重建（digest b188a57f 精确复现、panel json 字节级一致）；pod verdict 归档 .prev；本地同参数重算 verifier → 正式 verdict 恢复预注册口径。军规：预注册 manifest 权威副本必须放在 data prepare 够不到的位置 |
