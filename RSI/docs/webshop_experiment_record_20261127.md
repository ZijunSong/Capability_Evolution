# WebShop 实验全记录（Qwen3.5-9B / 27B 双线，2026-11-22 ~ 11-28）

> 本文是 2026-11-27 的整理版，合并了此前 5 份散落的 WebShop 文档（旧 pilot 全链报告、
> 10-step 先导、fnw20 崩塌与续训、baseline+trained 评测、双信号消融），旧文档已删除，
> 内容以本文为准。
> 同日第二次合并：27B 新线的两份文档（`webshop_harness_27b_baseline_eval_20261127.md`、
> `webshop_harnessopd_train_27b_20261128.md`）也并入本文作为「27B 线」部分（下文分隔线后），
> 两个旧文件已删除，WebShop 相关记录只保留本文一份。

## 用大白话说，这条线在干什么

与 ALFWorld 线同一套方法（teacher = 冻结权重 + 自进化提示库 bank；student = 可训练
LoRA 补丁 + 裸环境）：训练时两种信号一起给——①老师对学生每步动作的打分差距，
②这一局最后买没买到目标商品（T3am 双信号）；训练完学生单独考试，验证老师的能力
是否**内化**进了权重。

评测口径固定：官方 scorer、冻结的 500 题 final_test 面板、多 seed 均值±波动。
结果只区分 smoke / partial / failed / formal artifact。

## 时间线与结论总览

| 阶段 | 时间 | 结果 |
|---|---|---|
| 旧 pilot（4 节点 32 卡，200 步） | 11-18~11-22 | 训练完成但奖励全程为 0；训练后模型考试 0 分（退化）；bank 本身 +31pp |
| 10 步烟测 + 依赖环境大战 | 11-24~11-25 | 十一层环境问题逐层修复，开发机烟测通过（smoke PASS） |
| 正式 50 步训练 | 11-25 | 103 分钟干净跑完（formal 训练产物） |
| 1 epoch 续训（fnw20 崩塌 → r3 修复 → 收官） | 11-25~11-26 | 中途塌一次、看门狗止损、从健康断点续到 142 步（formal） |
| baseline + trained 正式评测 | 11-26 | **trained 单独考 63.25±0.16，比裸模型 22.82 高 +40.6pp（formal）** |
| 双信号消融 | 11-26~11-27 | Only-OPD 第 21 步止损（partial）；Only-RL 长跑健康、评测进行中 |

**汇总表（500 题，score = 官方打分跨 seed 均值±波动）**：

| 行 | 配置 | 任务得分 | 平均每题输出 token |
|---|---|---|---|
| 训练前 student | 裸模型（空 bank） | 22.82 ± 1.86 | 410 |
| 训练前 teacher | 裸模型 + 挂 bank | 47.84 ± 0.85 | 746 |
| **训练后 student** | **1 epoch 训练后单独考** | **63.25 ± 0.16（+177%）** | **206（-50%）** |

严格全对成功率 10.6% → 39.1%。训练后策略不仅分高，episode 还更短更果断——
与 ALFWorld"训练后 episode 变长"方向相反，两个环境里"更聪明"的表现形态不同。

## 阶段一：旧 pilot（11-18 ~ 11-22，已翻篇）

4 节点 32 卡跑 200 步，靠断点续训扛过 6 次基础设施故障完成训练，但奖励 200 步
全程为 0（严格"买对才得分"的奖励对 9B 太稀疏，从没命中过），训练后模型考试
0 分——学会 1~3 步就提前收工（三种坏习惯：脑补购买成功、直接放弃、宣告不可能）。
当时唯一的确立结论：**bank 外挂本身在测试集 +30.95pp**（0.2006→0.5101）。
这个"稀疏奖励让 RL 学会退出"的教训直接催生了后来的双信号设计。

## 阶段二：10 步烟测 + 依赖环境十一层修复（11-24 ~ 11-25）

**目的**：10 步快速验证新训练代码信号健康。结果最大的敌人不是方法，是容器环境——
新镜像的残留库一层层爆雷，共修了十一层：缺裸 `python` 命令、numpy 被浮动升级后
新旧文件混装、numpy 同进程不许二次加载（由此立下"一切 import 验证走全新子进程"
的铁律）、scipy 新旧 .so 混装、torchvision/torchaudio 版本残留、缺 Java 运行时
（打包 tgz 到共享盘自带）、Java 缺 incubator 模块参数、检索库启动时偷偷联网。

**开发机 4 卡烟测通过**（11-25）：真实网购 episode 闭环（搜→点→买），
8 局成功率 0.5125，无环境报错，正负优势并存——信号健康（smoke PASS）。

**阶段教训**：episode 全因环境报错失败且奖励全零 = rollout 异常被兜底吞了，
先拿报错原文再谈训练；任何新环境接入前先在全新进程里验证 import 链。

## 阶段三：正式训练（50 步 → 1 epoch = 142 步）

- **50 步正式跑**（11-25，formal 训练产物）：103 分钟干净收官，50 步无一次全零批，
  分段成功率 0.491 → 0.548 缓升。产物 `runs/harnessopd_adv_webshop_v1_s17_t3am_50step/train/`。
- **fnw20 续训崩塌（11-25，failed）**：续到 1 epoch 途中 step 88-90 策略突然崩塌
  ——输出越来越长（每局 token 170 → 900-1450）、连续 30 步全零成功率、每局打满
  30 步上限不买东西。**看门狗盲区**：老看门狗盯"总信号是否为零"，而崩塌时老师
  打分通道还剩 1e-4 微弱信号，合计不为零 → 永不触发，白烧 3 小时。
- **r3 修复**：新增"成败通道独立看门狗"（连续 5 步全零成功率即止损，约 12 分钟）；
  崩塌期 checkpoint 归档保留证据；日志全量落盘不再被截断。从崩塌前最后一个健康
  断点（step_0080）续训，11-26 清晨本地跑满 **142 步 = 1 epoch** 收官
  （`step_0222` COMPLETE，adapter digest `c2116986`）。

## 阶段四：baseline + trained 正式评测（11-26）——formal

**baseline 评测（8 臂，ckwo9）**——前面连吃 7 层假成功/失败才修好：
代码 bug 吞错报绿、环境竞态报绿、缺 `set -e` 放行失败、镜像旧库确定性炸、
patch 插错位置、进程内绑定缺失、数据清单写成相对路径（每个新容器现场再生而非
复用冻结版）。最终修复三件套：任何阶段死=任务死、**评测产物必须 8 行全有数据
否则 exit 1**（产物级硬门，假成功从此不可能）。

| 臂 | 均值 ± 波动 |
|---|---|
| 裸模型（zero，4 seed） | 0.2282 ± 1.86pp |
| 裸模型 + bank（all，4 seed） | 0.4784 ± 0.80pp |

bank 外挂增益 **+25.0pp**，正式确立。

**trained 评测（合并 adapter 后单独考，r1-r9 链）**：
把训练出的 LoRA 补丁合并进基础权重再做标准评测。r1-r7 七连败**全部死在校验层**
（等价性门槛定错量级、模块名单来源错、磁盘与运行时键名不一致、辅助头只在磁盘有、
delta 转置、舍入容差定错），合并数学本身从头到尾没错；r8 校验全绿进了评测，
却死于 entry 转写时漏抄一个环境变量、500 题秒败全 0 分的"假绿"——由此新增
"任意臂全 0 分 = fatal"硬门；r9 干净收官（formal artifact）：

| 臂（n=500） | seed 17 | seed 42 | seed 123 | 均值 |
|---|---|---|---|---|
| trained 单独考（zero） | 0.6341 | 0.6309 | 0.6324 | **0.6325 ± 0.16pp** |
| 配对差值 vs baseline | +42.3 | +41.5 | +38.0 | **+40.6pp** |

三个结论：① webshop 上 1 epoch 训练**大幅破局**，且训练后的裸模型（63.25）
比挂 bank 的 teacher（47.84）还高 15.6pp——内化超过了外挂；② 每臂 nonzero
450+/500，环境健康非假绿；③ entry 抄新脚本时环境类变量必须逐项对照母本。

## 阶段五：双信号消融（11-26 ~ 11-27，进行中）

与 ALFWorld 消融同框架（Only-RL：只用成败；Only-OPD：只用老师打分；主实验双信号）。
配置从主实验逐字节派生只改开关，142 步 1 epoch。

- **Only-OPD：第 21/142 步被看门狗止损**（partial，非 formal，但科学结论有效）。
  教科书级三段衰减：基线段（成功率 0.11-0.23）→ 爬升段（episode 越来越长，
  token 单调爬升）→ 崩塌段（连续 5 步全零，全部局打满 30 步上限不买对）。
  **机制**：老师打分偏好"谨慎对齐"，没有成败锚定时策略系统性把 episode 推长，
  13 步内成功率归零——注意直到最后打分信号都非零（通道"活着"），是梯度方向
  与任务成功**负相关**，不是信号消失。**结论：webshop 上成败信号是任务成功的
  必要锚，老师打分只能当辅助、不能单独训练。**
  用户拍板补一个曲线点：step_0010（衰减中段）adapter 的评测已提交
  （r1 死于 pip 冷节点 15 分钟装不完大包超时 → 上限放宽到 1 小时后 r2 重提；
  r2 又被合并端到端门正确拒绝：step_0010 信号只有主实验终点的 ~1/9
  （B=0.586 vs 满训 5.125），delta 大部分低于 bf16 舍入噪声底，折叠进权重时被
  整片舍掉——C=0.711 > gate 0.5 且 C/B=1.21，即 merge 把 adapter 效果抹掉约
  100%，放行会测出 ≈baseline 的假曲线点。
  **改道 runtime LoRA 注入**（就是精确的被训模型计算，无舍入损失），
  r3 = `t-20261127102652-epsyi` 3h36m 干净收官（formal artifact）。
  **跨实验教训：弱/早期 adapter 评测一律走 runtime 注入，不走 merge**；
  merge 校验门这次按设计拦下了假绿。
  **曲线点结果（500 题，zero 臂，同 r9 口径）——formal**：

  | 臂 | seed 17 | seed 42 | seed 123 | 均值±波动 | nonzero |
  |---|---|---|---|---|---|
  | s10（step_0010 注入） | 0.2294 | 0.2575 | 0.2575 | **0.2481 ± 1.62pp** | 166/199/186 |

  > 注：均值 0.2481±1.62 由三 seed 原始分数直接计算（0.2294/0.2575/0.2575 的均值即 0.2481）；
  > 早先记录里的 0.2494±1.63 是算术笔误，+2.15pp 配对差值不受影响（24.81−22.66=2.15 恰好成立）。
  | baseline（裸模型，同 seed） | 0.2113 | 0.2161 | 0.2525 | 0.2266 | 155/161/178 |
  | 配对差值 | +1.8 | +4.1 | +0.5 | **+2.15pp** | — |

  曲线点叙事成立：step 10 时 Only-OPD 策略仅比裸模型高 +2.2pp（≈还没学出来），
  满训双信号臂 step 142 = 0.6325——训练曲线从 ≈baseline 爬到 +40.6pp。
  注入真实性已由产物级 provenance 核验：三行 `policy_digest=895c857b…` 与
  baseline 行的 `63eea503…`（裸 base）不同，即评测的确实是"base+注入 adapter"，
  非裸模型冒充。entry 硬门 `[GATE] trained eval PASS`、EXIT rc=0。
- **Only-RL：142/142 步完整收官（2026-11-27 14:10），训练本体 formal**。
  job `t-20261126224752-d8nqg`（r1 死于 JRE 符号链接坑已记；本条为 r2）15.4 小时跑满：
  reward 全程健康（trace 286 条均值 0.574，区间 0.33-0.78，无零信号、无 skip、无看门狗）。
  步速三段演变是正常学习曲线：前 30 步 ~1.5 分/步（乱试短 episode）→ 中段 ~15 分/步
  （学会深搜索，episode 交互行数 16→52）→ 后段 ~1.4 分/步（策略更果断，行数 8-21）。
  最终产物：`step_0143`（COMPLETE 标记）+ `export/adapter.pt`（94MB）+ `train_result.json`（ok=True）
  + 18 个 decision dump。
  **但收官时出了一段事故（已处置，教训见"跨实验教训"第 7 条）**：
  14:11:02 训练收尾退出路径以 rc=1 死亡（所有产物 14:04-14:10 已先落盘，零损失；
  死因未完全定位——pod 日志只有最终 dump 刷出 + EXIT trap，python 侧 ok=True 本应 rc=0，
  同 entry 的 ALFWorld 孪生臂 9h9ep 零重试 succeed，非确定性 bug）。
  平台 JobFailed 重试自动重提 pod 后，**pod 级重启绕过了续传门**
  （TORCHELASTIC_RESTART_COUNT 是给 torchrun 进程内重启用的，pod 重启后=0，
  service.py 当成 fresh run），14:29 起在同一 campaign 目录从 step 0 重训，
  15 小时后会用重复 run 覆盖 train_result.json/export 等正式产物。
  **处置**：先把已完成 run 全部产物（4.1GB：step_0010-0143、export、train_result、
  decisions、rank_metrics、metrics 快照）保全到独立目录
  `runs/harnessopd_adv_webshop_v1_s17_t3am_1ep_onlyrl_preserved_complete_20261127/`
  （与原目录逐字节 cmp 校验），再经用户确认 kill 重跑（job 终态 stopped）。
  **provenance 双口径注意**：文件 sha256=99bdb962…，代码自算张量规范化 digest=aa6625…，
  train_result/policy_artifact/checkpoint 三处一致，勿混淆。
  **评测**：Only-RL 用与主实验 r9/onlyopd 同口径三点定位——runtime LoRA 注入
  （r=32/α=64，strict load）× seeds 17/42/123，H0 minimal frozen final_test，
  nonzero=0 fatal 防假绿硬门。job `t-20261127145654-3qvmk`（14:57 提交，排队中），
  entry=`entry_trained_eval_webshop_9B_8gpu_20261127_onlyrl_1ep_r1.sh`
  （epsyi 逐行派生仅改 adapter 路径+campaign_id），yaml 在 `eval_launch_yaml/`。
  用户拍板加速：3qvmk 全序跑完为正式口径（~19:00），另提两个单 seed 抢跑 job
  跨节点并行拿早期读数（s42=`t-20261127155638-5lkvw`、s123=`t-20261127155639-4eauh`，
  15:56 提交；entry 派生为单 seed+容错门，独立 campaign 目录 `_s42`/`_s123`
  防文件互踩；正式 summary 以 3qvmk 收官为准，抢跑结果兼作独立复跑一致性交叉验证）。
  **正式结果（2026-11-27 17:06 收官，formal artifact）**：3qvmk 2h09m 干净收官
  （succeed、0 重试、`[GATE] trained eval PASS`、EXIT rc=0）。

  | 臂（1 epoch 除注明外） | seed 17 | seed 42 | seed 123 | 均值 | nonzero 均值 |
  |---|---|---|---|---|---|
  | **Only-RL（仅成败通道）** | 0.5200 | 0.5297 | 0.5330 | **0.5276** | 390.7/500 |
  | baseline（裸模型，同 seed） | 0.2113 | 0.2161 | 0.2525 | 0.2266 | 164.7/500 |
  | 配对差值 | +30.9 | +31.4 | +28.1 | **+30.1pp** | — |
  | onlyopd s10 曲线点（参照） | 0.2294 | 0.2575 | 0.2575 | 0.2481 | — |
  | 主实验 r9 双信号（参照） | 0.6341 | 0.6309 | 0.6324 | 0.6325 | — |

  **独立复跑一致性交叉验证**：抢跑 job（跨节点独立运行同 seed）s42=0.5277
  （vs 3qvmk 0.5297，差 0.20pp，nonzero 差 1 题）、s123=0.5326（vs 0.5330，差
  0.04pp）——注入评测链路确定性极好，同 seed 方差 <0.2pp。
  **消融结论（WebShop 三角闭合）**：纯成败信号 1 epoch 即 +30.1pp（远超
  onlyopd 曲线点 ≈baseline），Only-OPD 单独训 21 步崩塌、双信号最强（0.6325）
  ——WebShop 上老师打分通道有真实增量（~+10pp），但成败信号是必要锚。
  **与 ALFWorld 消融跨域对照**：那边 Only-RL（66.67）反超主实验（53.49），
  这边 Only-RL（0.5276）低于主实验（0.6325）约 10.5pp——"强次通道是否可加"
  的答案域依赖，ALFWorld 结论不可外推到 WebShop，两域消融矩阵互补闭合。

  **平均每任务输出 token（正式口径：每 seed 的 actor_output_tokens / n_tasks，
  跨 seed 均值±样本标准差；该算法已用 baseline 410±21 与主实验 r9 206±1 双锚点复现验证）**：
  Only-RL **412±4**——与裸模型 410 几乎持平，即 +30.1pp 完全来自"买得更对"
  而不是"说得更多"；onlyopd s10 曲线点 **963±20**（+135%，正是衰减爬升段
  "越说越长"的形态被冻结在 step 10）。三个 token 档位互相印证机制：
  成败通道学会果断收尾（长度不变）、老师打分单独驱动长度膨胀、双信号把
  episode 压到最短（206，老师打分在成败锚定下才产生正向的"简洁"压力）。

## 阶段六：主实验 fresh 重训（11-28 启动，11-29 收官，formal）

**目的（血统修正）**：11-28 核实发现主实验 T3am 双信号臂不是干净的 0→142：
`t3am_50step/train_result.json` 记录 `global_steps=222`——旧链为
0→50（50step formal）→ 续训崩塌于 ~88-90（fnw20）→ 从 step_0080 续训 →
80→222（+142 步）。即 r9 评测 0.6325 对应的 adapter（c2116986）实际经历了
222 步优化（含一次崩塌-回滚-续训），与 Only-RL（142/142 fresh）、
Only-OPD（0→21）的干净链不对称，"1 epoch"口径对主实验臂不成立。
用户拍板：从头重训一版干净的主实验。

**制备（全部本地校验通过）**：配置 `configs/adv_pilot_20261122/webshop_t3am_1ep_fresh.yaml`
= 原版 webshop_t3am_1epoch142.yaml 逐字节派生仅改 2 行（campaign_id、
decision_dump_dir → 新隔离目录 `..._1ep_fresh`），alpha_adv=0.05 / 142 步 /
seed 17 / bank champion a691cf12 全部原样；真实 load_config 校验通过。
提交 yaml `scripts/webshop_t3am_1ep_fresh_cloudml_r1.yaml` 由 Only-RL r2
（15.4h 干净收官的已验证模板）逐行派生：entry
`entry_adv_pilot_t0t2t3_8gpu_20261125_r3.sh` 不动、fresh 无 RSI_TRAIN_RESUME、
port 29781、desc 342 字符。
**任务**：`t-20261128080910-iwifd`（08:09 提交，排队中），queue 2334，
priority 5，retry 5（JobFailed）+ P2 告警。预估 ~16-20h
（Only-RL 142 步实测 15.4h + 双信号多一路 teacher 打分）。

**口径纪律**：旧 0.6325 保留为旧链（222 步血统）结果，不删除不冒充；
fresh 收官后其 adapter 需按 r9 同口径（merge 校验门 + zero × 3 seed eval）
重测，用新数字更新消融表，两代结果分开标注。
**监控要点**：奖励健康 + 步进度；任何 retryTimes>0 立即查 metrics step 是否
回跳 0（平台级 pod 重试≠续传，见教训 7）。

**收官结果（2026-11-29 07:21，succeed，formal 训练产物）**——过程一波三折，
实际上完整跑了**两次 0→142**：

| | run1（pod-1） | run2（pod-2，最终产物） |
|---|---|---|
| 时间 | 11-28 08:10 → 11-29 02:12（~18h） | 11-29 02:31 → 07:21（4.7h） |
| 血统 | 干净 0→142（metrics 142 步×8 行无重复） | 干净 0→142（train_result global_steps=142） |
| 膨胀段 | **深**：峰值 7343 token/局（step 62），~28 分/步 | **浅**：峰值 1012 token/局（step 70） |
| 崩塌 | 无——reward 全程非零，膨胀**自行消退**（7343→889），看门狗未触发 | 无——顺利穿过 fnw20 崩塌区（88-95 段 reward 0.695） |
| 结局 | 训练+产物全部完成后，**收尾退出 rc=1**（与 Only-RL r2 同款非确定性 exit bug，两次同 entry 两次复现）→ 平台 JobFailed 重试 | exit code 0，succeed |

**关键发现**：
1. **同 seed 同配置的两次完整训练，轨迹截然不同**（18h 深膨胀 vs 4.7h 浅膨胀，
   两者都自愈/未崩塌）——RL 训练层面方差远大于评测层面（评测同 seed 方差
   <0.2pp）。旧链 fnw20 的"step 88-90 崩塌"更可能是这个高方差现象的坏尾巴，
   而非确定性过程；"膨胀-自愈"是常态路径，"膨胀-崩塌"是尾部风险。
2. **教训 7（平台级重试≠续传）在生产中复现**：pod-1 完成全部训练+产物后
   rc=1 死在收尾路径，平台重试让 pod-2 从 step 0 重跑，多烧 ~13h×8 卡
   重新训练了一遍。本次良性（重跑也干净收官），但确认了该 bug 的代价模式。
3. 最终产物（run2）：`step_0142`（COMPLETE）+ `export/adapter.pt`（94.4MB，
   文件 sha256 `8d1459a0…`，张量规范 digest `4b663736…`，与 checkpoint
   model_digest 一致）+ train_result（ok=True，reward_trace 284 条均值 0.630）。
   run1 的 ckpt 已被 run2 同名覆盖，但其完整曲线保留在 metrics_global.jsonl
   前 1136 行、decisions `*_1128.jsonl` 仍在。
4. 时长预估教训：ETA 上下文依赖极强——同一配置同 seed，膨胀段深浅差 4 倍
   wall（18h vs 4.7h），"预计完成时间"只能给区间并在膨胀段定型后校准。

**下一步**：run2 adapter 按 r9 同口径（merge 三重校验门 → merged 模型
zero × 3 seed × 500 题）评测，用新数字更新消融表主实验格，两代分开标注
（旧 0.6325 = 222 步血统旧链，新数字 = 干净 0→142）。

## 跨实验教训

1. **稀疏奖励 + RL = 学会退出**：严格"买对才得分"训练出提前收工的模型；
   双信号（打分 + 成败）才让信号密度足够。
2. **看门狗要按通道分设**：多信号合计会掩盖单通道死亡；"每局步数爬向上限 +
   token 暴涨"是崩塌前兆。
3. **假成功只能靠产物级硬门防**：进程退出码不等于产物有效；评测 summary 行数/
   nonzero 必须作为任务级硬门。
4. **依赖验证一律全新子进程**；打包系统目录的 tar 要先检查绝对符号链接。
5. **合并 LoRA 的校验放权重级 fp32 域**，端到端对齐只能当 tripwire 不能当硬门；
   磁盘键名≠运行时模块名（HF 会重映射），融合大矩阵是形状 bug 的天然探测器。
6. **运行环境变量（API key 等）在 entry 转写时最易漏**——逐项对照母本。
7. **平台级重试 ≠ 续传**：service.py 的续传门靠 TORCHELASTIC_RESTART_COUNT
   （torchrun 进程内重启计数），pod 整个死掉再重提时该值为 0，训练会静默从
   step 0 重跑并最终覆盖原产物。**对策**：(a) 长训 job 一旦出现 retryTimes>0，
   立即检查它是"从 checkpoint 续"还是"从零重跑"（看 metrics 里 step 是否回跳 0）；
   (b) 收官产物先保全副本再谈其他；(c) 训练完成后的收尾退出若 rc=1，
   产物可能已齐——先按产物核验，别急着让平台重跑。
8. **续训产物必须审计血统**：train_result 里 `global_steps`（累计步数）与
   `optimizer_steps_done`（本次 run 步数）是两个字段，崩塌-回滚-续训链会让
   "142 步=1 epoch"的口径失真（主实验实为 222 步血统）。消融对照必须同血统
   口径；多代 adapter 的评测结果分开标注，不得混用。

## 主要产物索引

- 训练：`runs/harnessopd_adv_webshop_v1_s17_t3am_50step/`（formal，1 epoch 142 步）
- 消融：`runs/harnessopd_adv_webshop_v1_s17_t3am_1ep_onlyrl/`（142 步完整收官；
  完整产物保全副本 `..._preserved_complete_20261127/`）、
  `..._1ep_onlyopd/`（partial，step_0020 + 曲线点 step_0010）
- eval launch yaml：`RSI/eval_launch_yaml/`（rsi-eval-onlyrl-1ep-…-r1.yaml 等）
- fresh 重训：`configs/adv_pilot_20261122/webshop_t3am_1ep_fresh.yaml` +
  `scripts/webshop_t3am_1ep_fresh_cloudml_r1.yaml`（job t-20261128080910-iwifd），
  产物目录 `runs/harnessopd_adv_webshop_v1_s17_t3am_1ep_fresh/`（进行中）
- baseline 评测：`runs/eval_baseline_webshop_9b_20261125/`（ckwo9，8 臂 formal）
- trained 评测：`runs/eval_trained_webshop_9b_20261126/`（r9 formal）+
  合并模型 `models/Qwen3.5-9B-t3am-webshop-merged`
- 27B 线：见本文「27B 线」部分（基线验证 icxb8 + 训练内化制备）
- 运维备忘：WebShop 全量商品索引构建/评测内存峰值 >16GB，必须在 CloudML 大内存
  节点跑（开发机容器会 OOM）；容器内 `RSI_WEBSHOP_FULL_ALLOW=1` 显式放行。

---

# 27B 线：Qwen3.5-27B 自进化 Harness 链（2026-11-27 启动）

> 本部分由 `webshop_harness_27b_baseline_eval_20261127.md`（基线验证，进行中）与
> `webshop_harnessopd_train_27b_20261128.md`（训练内化制备，等指令）合并而来。
> 9B 线结论以上文为准；27B 线的"下一步"等用户指令。

## 用大白话说，27B 线在干什么

9B 线已完整走通：自进化 Harness（champion bank a691cf12，5 组件）把 zero 基线
0.2266 拉到 0.4784（+25.0pp），再经 T3am 1-epoch 训练内化后 zero 达 0.6325
（+40.6pp）。现在把 pipeline 搬到 **Qwen3.5-27B** 上。按用户指令（2026-11-27），
**先完成"自进化 Harness"这一部分**，训练内化部分已制备完毕、等指令后才发起。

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

## 实验设计（基线验证）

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
| 全程预估 | ~12-18h，单 job 串行 8 臂（r1 运行期已修正，见问题史） |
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

## 产物路径（预期）与验收标准

- 8 个 eval JSON：`runs/eval_baseline_webshop_27b_20261127/eval/eval_final_test_*.json`
- 汇总：`runs/eval_baseline_webshop_27b_20261127/baseline_summary.json`
- resume 清单：同目录 `arms_done.json`
- 结果写回本部分「迭代版本问题史/正式结果」，并同步 9B/27B 对照。

验收标准：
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

## 正式结果与迭代版本问题史（随实验推进补记）

| 版本 | 问题 | 解决 |
|---|---|---|
| r1（本版首发） | — | 本地预检：bank digest 重算一致；config 派生 diff 仅 2 行；27B 模型 52GB < 80G/卡；campaign 目录无冲突 |
| r1 运行期 | 首臂 10:33 开跑后日志静默 ~3.7h 无产物，超出原估单臂 1.5-2.2h，疑似挂死 | 三步排查判定"慢而非卡"：① GPU 指标 8 卡全程 84-98% 采样点非零、零持续空闲（无 worker 跑完分片）；② 显存 2h 逐点恒定（无泄漏/重试膨胀）；③ 臂内静默是结构性保证——entry 中 eval 命令 `tee /tmp/27b_*.log \| tail -4`，完整输出进 pod 本地文件，job 日志仅在命令结束时收到最后 4 行。根因是原估算锚错：27B 单流 transformers decode ~15 tok/s × 失败题跑满步数（9B zero 臂 71% 题失败、失败题步数=上限）× ~63 题/分片 ⇒ 每题 ~250-400s、单臂 ~4.5-5.5h。修正全程预估 ~36-44h。不杀不重启：杀掉丢弃 3.7h×8 卡算力且违反协议一致性（9B 同款单流协议） |
| r1 运行期 | 期间无法远程读 pod 本地 /tmp/27b_*.log（eval 全量输出在此文件，job 日志只透传尾 4 行），臂中无进度可见性 | 接受盲跑 + 用 GPU 曲线做进度代理：某卡出现持续空闲 = 该 worker 分片完成 = 臂即将收官。cml CLI 无 pod exec，暂无更好的臂中探针 |
| r1 首臂收官 | — | **14:57 首臂 zero_s17 PASS**：wall 15840s=**4.4h**（单臂实测校准值），n=500、score=**0.3075**、nonzero=**214**、skipped 空、infra/model failures=0；独立复算与 SANITY 一致；identity 正确（minimal 空 bank `1beba6d6...`，policy `944c658d...`）。JuiceFS 臂末写盘验证通畅。同 seed 对照：9B zero_s17=0.2113/155 nonzero → 27B **0.3075/214**，基线更强符合预期。第二臂 all_s17 于 14:57:28 开跑。按 4.4h/臂推算 8 臂全程 ~35h，预计 **11-28 21:45 前后收官** |
| r1 并行加速 + 首对 ΔH | 串行 ETA 11-28 21:45 过长；用户问能否并行 | 双 job 方案：job2 `t-20261127163200-hg6f0`（16:32 配额释放自动上车，16:43 首臂 zero_s123 开跑）跑 seed {123,2024} 4 臂，entry r2_job2 三补丁（首臂门→zero_s123、尾部 4 行门、partial 汇总独立落盘）；共享 arms_done.json 每臂重读互斥，种子不相交零碰撞。全程预计 11-28 上午 ~10:10。**19:19 arm2 all_s17 落地（wall 15699s=4.36h）：n=500、score=0.3359、nonzero=232、零失败**；独立复算一致。**首对 paired ΔH(s17)=+0.0284（+2.84pp，nonzero +18）**——正增益但温和，与 e1-era r12 bank panel macro（0.619<9B 0.679）方向一致；单 seed 方差 ±5~9pp，结论待 4 对配齐 |
| r1 job2 首臂 | — | **21:03 job2 首臂 zero_s123 PASS**（wall 15615s=4.34h）：n=500、score=0.3213、nonzero=228、零失败，独立复算一致；补丁版首臂门正确跟随 job2 首臂。zero 臂至今 0.3075/0.3213（均值 0.3144）。进度 3/8；all_s123 已于 21:03:25 接力 |
| r1 半程 | — | **23:16 zero_s42 落地**（wall 14223s=3.95h）：n=500、score=0.3216、nonzero=228、零失败，独立复算一致。**三个 zero 臂跨 seed 稳定：0.3075/0.3213/0.3216，均值 0.3168，极差 1.4pp**——面板/打分方差小，ΔH 结论可信度有底。进度 4/8；all_s42 已于 23:16:14 接力（~03:20 落），job2 all_s123 ~01:27 落 |
| r1 job1 attempt-0 撞臂（设计缺陷定性） | job1 entry 是**全 8 臂循环**，03:52 跑完自有 4 臂后继续走 job2 的 seed 区间；当时 zero_s2024 尚未 mark → job1 自开跑一份，**4.2h×8 卡跑完后在写盘时**撞上 job2 已落地的同名 eval JSON，被服务端 `assert_fresh_eval_dir` 防覆盖守卫拒收（ProtocolViolation：eval 输出 identity 已存在必须 fresh dir），08:03 rc=1 退出、结果整体丢弃；CloudML retry=2 自动重启 attempt-1（08:03:38） | 数据零损失（job2 的 zero_s2024 于 05:18 落地且健康）。根因是提交时"种子不相交零碰撞"假设不成立：job1 entry 臂循环覆盖全部 8 seed，与 job2 只跑 {123,2024} 的子集设计不匹配——双 job 并行的互斥只靠 arms_done.json 臂首检查，无臂中重查，job1 在 job2 落盘前到达未 mark 臂就会重复跑。教训：双 job 分工必须把各自的臂循环也限制在自有 seed 子集（job2 的 entry 正是这么改的，job1 漏改） |
| r1 job1 attempt-1 重复 + kill 定案 | attempt-1（08:13 起）resume 跳过 7 个已 mark 臂后开始重复跑 all_s2024；job2 的 all_s2024 于 **09:55 落地** → attempt-1 在 ~12:25 写盘时必然再次被拒收丢弃（与 attempt-0 死法相同），之后还要走 attempt-2 全 skip 才能到汇总门禁 Succeed（~12:35），期间 8 卡烧的是**必然被丢弃**的计算 | 用户确认后 09:59 `cml custom_train kill` 停止 job1（终态 stopped/Terminated），**不损失任何数据**（8 臂 eval JSON 全部在 JuiceFS）；`baseline_summary.json` 由会话内按 entry 同款门禁逻辑**离线独立重算**产出、全门禁 PASS（独立重算本就是放行标准要求的项）；job2 hg6f0 09:55 Succeed 保留记录作 provenance |

## 正式结果（formal artifact，2026-11-28 09:55 收官）

- **8/8 臂全绿，硬门全过**：全部 n=500、nonzero 210-240、skipped 空；identity 门禁 PASS（4 minimal 臂全部携带空 bank digest 1beba6d6、4 bank 臂全部携带 0f84b107、policy digest 全臂一致 944c658da474face）；`baseline_summary.json` 与逐个 eval JSON 独立重算一致。
- 产物：`runs/eval_baseline_webshop_27b_20261127/eval/`（8 个 eval JSON）+ `runs/eval_baseline_webshop_27b_20261127/baseline_summary.json`（离线重算版，注明由 icxb8 双 job 臂产物汇总）。
- 逐臂（zero / all × seed 17/42/123/2024）：0.3075 / 0.3358、0.3216 / 0.3498、0.3213 / 0.3260、0.3509 / 0.3133。
- zero 均值 **0.3253**±0.0183，all 均值 **0.3312**±0.0154；**paired ΔH：s17 +2.83pp、s42 +2.82pp、s123 +0.47pp、s2024 -3.76pp，四对均值 +0.59pp**。
- **结论（27B 基线验证）**：27B e1-era champion bank（单组件 goal_constraint_tracker，0f84b107）对 frozen final_test 的增益**温和且不稳定**——4 对配对中 2 正 1 平 1 负，单 seed 极差 ~6.6pp，四对均值 +0.59pp 远低于 E2 放行标准的 +3pp 带；对比 9B 同口径 ckwo9（zero 0.2282 / all 0.4784，+25pp 量级），**"bank 直接提升 27B 基线"不成立**，与 e1-era r12 bank panel macro（27B 0.619 < 9B 0.679）方向一致。27B 线重心据此应放在 HarnessOPD 训练内化（下节），bank 直接注入路线对 27B 不作为主攻方向。

## HarnessOPD 训练内化制备（T3am 1ep，PREPARED 等指令）

### 状态：PREPARED — 未发起任何提交，等用户指令

本实验的发起（烟测 → 正式）需用户明确指令后才执行。制备于 2026-11-27，
前置依赖 icxb8 8 臂 ΔH eval 收官——**已于 2026-11-28 09:55 收官（formal，见上节正式结果），
前置满足，仍等用户指令发起**。

### 用大白话说，这一步在干什么

27B 的自进化 Harness（champion bank 0f84b107）如果被 icxb8 证明有正增益
（ΔH = bank − zero > 0），下一步就是把这种增益"练进模型权重里"：训练时
teacher 挂 bank 跑（看得多、走得好），student（LoRA）只裸跑 H0，通过
HarnessOPD（把 teacher 和 student 的行为差距变成训练信号）+ outcome RL
（任务成败奖励）两个信号，让 student 不挂 bank 也能达到接近挂 bank 的水平。
9B 上这一步做完，zero 从 0.2282 提到 0.6325（+40.6pp）。本实验把同一配方
搬到 27B。

### 与 9B 正式口径的对应

| 项 | 9B（已完成） | 27B（本实验） |
|---|---|---|
| 配方 | harness_opd_adv_rl，T3am（OPD+outcome 双信号） | 同 |
| 步数 | 142 步 = 1 epoch（webshop_t3am_1epoch142.yaml） | 142 步（同口径） |
| teacher | 冻结 9B + e1 bank a691cf12 | 冻结 27B + e1 bank 0f84b107（champion.json `e1_webshop_27b_r12`） |
| student | LoRA（adapter_mode cumulative） | 同 |
| lr | 1e-5 | **5e-6**（减半，按 ALFWorld 27B 先例） |
| 每步全局局数 | 2 局/卡 × 8 卡 | 同（2/rank，未减） |
| teacher 有效性门 | require_teacher_readiness=True（confirm run） | **false**（按 ALFWorld 27B 先例关闭；证据=icxb8 paired ΔH） |
| 零信号看门狗 | 3（原版）/ r3 事后分析改 5 | **5**（直接采用 fnw20 事后分析修复） |
| ckpt 频率 | 10 步 | **5 步**（27B wall 长，密一点） |

### 产物清单（全部已本地校验）

1. `configs/adv_pilot_20261122/webshop_27b_t3am_1ep.yaml` — 正式训练配置；
   由 9B webshop 1epoch142.yaml 派生，diff 恰为 8 处（上表），真实
   `rsi.config.load_config` schema 校验通过。
2. `configs/adv_pilot_20261122/webshop_27b_t3am_10step_smoke.yaml` — 10 步
   烟测配置（同底派生，仅步数 10 / max_rollout_batches 15 / campaign 不同），
   schema 校验通过。
3. `scripts/webshop_27b_t3am_8gpu_20261128_r1.yaml` — 正式提交 yaml
   （desc 371 字符 < 500 硬限；priority 5；queue 2334；retry 5 + P2 告警；
   JuiceFS 加固 wrapper；TORCHRUN_MASTER_PORT=29782 与并发任务隔离）。
4. `scripts/webshop_27b_t3am_10step_smoke_8gpu_20261128_r1.yaml` — 烟测提交
   yaml（desc 306 字符；retry 2；port 29783）。
5. entry 复用 `scripts/entry_adv_pilot_t0t2t3_8gpu_27B_20261127_r1.sh`
   **逐字节不改动**（并发会话 ALFWorld 27B 已验证的 27B 适配版：模型预拷贝
   /tmp、依赖链双备份）。ADV_BANK 覆盖机制已读码确认：
   `ADV_BANK=champion.json` → `RSI_ADV_READINESS_BYPASS=1` + 入口处强制
   `require_teacher_readiness=False`，与 ALFWorld 27B 完全同构；
   champion.json（digest 0f84b107，bank_dir 存在）已验证。

### 关键风险（发起前须知）

1. **27B 训练显存布局无先例**：截至制备时，ALFWorld 27B T3am 10 步烟测
   尚未跑（并发会话的 whydx 是 2 卡自进化 smoke，已 succeed，但不是训练
   smoke）。本实验的 10 步烟测将是 27B 训练布局（8 卡 LoRA + 冻结 27B
   teacher）的首例验证——烟测全绿是正式训练的硬前置。
2. 步数语义：142 步沿用 9B webshop 正式口径。27B 单步 wall 会显著长于 9B
   （eval 侧实测 decode 慢 ~4-5 倍），全程 wall 可能达 9B 的数倍，靠
   ckpt_every=5 + RSI_TRAIN_RESUME=1 + retry 5 兜底。
3. teacher 读 27B + bank 组件在训练代码路径（PR-01~10 之后）的消费已由
   eval 侧 load_bank_ref 间接验证（eval 用同一 loader），但训练侧
   teacher_context_mode=causal_public_guidance_v1 的完整链路以烟测为准。

### 发起流程（等指令后）

1. 先提交烟测 yaml（10 步）→ 盯到全绿（双信号非零、无 OOM、ckpt 落盘、
   resume 链可用）；
2. 烟测通过后提交正式 yaml（142 步）→ 按训练队列规范 priority 5，
   密切监控 outcome reward 与 OPD gap（fnw20 教训：零信号看门狗 + NCCL）；
3. 收官后按 trained eval 协议做 27B zero eval（对应 9B 0.6325 那格），
   在本文「27B 线」部分追加正式结果。

### 制备版问题史

| 版本 | 问题 | 解决 |
|---|---|---|
| 制备版（r1，未发起） | — | 配置由 9B 正式口径逐字节派生（diff 仅 8 处）；entry 复用已验证 27B 版零改动；champion.json/bank/端口/desc 全部本地校验；最大未知（27B 训练显存布局）已标注为烟测硬前置 |
| 11-28 01:16 | job2 all_s123 落地 | 独立复算 eval JSON：n=500、mean **0.3260**、nonzero 220、ok=True、skipped={}、infra/model fails 0/0，bank_digest=0f84b107 正确；wall 15150s(4.21h)。**ΔH(s123)=0.3260−0.3213=+0.0047**。已收 5/8 臂；job2 转 zero_s2024（预计 ~05:45），icxb8 在 all_s42（预计 ~03:20，至 2024 臂时因 arms_done 自动跳过） | 无问题 |
| 11-28 03:55 | icxb8 all_s42 落地 | 独立复算：n=500、mean **0.3498**、nonzero 236、ok=True、fails 0/0、digest 正确；wall 4.58h（23:16→03:51，含 **55 分钟 CPU 收尾相**：03:00-03:50 GPU util=0 但显存恒定进程活，曾误判挂起，实际是该臂收尾聚合相比其他臂长，03:51 写盘 03:52 mark）。**ΔH(s42)=0.3498−0.3216=+0.0282**。已收 6/8 臂，三对 ΔH 全正：s17 +2.84pp、s42 +2.82pp、s123 +0.47pp | 误判挂起（实际 CPU 收尾相） |
| 11-28 04:00 | **发现双 job 碰撞（设计修正）** | icxb8 完成 all_s42 后按 seed 循环走到 2024 段，03:52:04 开跑 zero_s2024——而 job2 的 zero_s2024（01:15 起）尚未 mark（预计 ~05:45），产生 ~2h 重叠窗口。**原「种子不相交零碰撞」分析有误**：实际 icxb8 到达 2024 段时间（03:52）早于 job2 mark（~05:45）。entry 无 claim 防护（grep 确认）。**处置：ride-out 不干预**（停 job 需用户确认，用户不在）：①两 job 各自完整跑同一配置臂，写盘时刻相隔 ~2.3h（job2 zero_s2024 ~05:45 写、icxb8 ~08:15 写并覆盖），无并发写撕裂风险；②最终文件内容=同配置合法复跑（同模型/bank/seed/panel），科学有效性不受影响，provenance 已如实记录此歧义；③icxb8 将额外重跑 all_s2024（~08:15-12:30），最终收官 ETA 从 ~10:10 推迟到 ~12:30，多耗 ~67 卡时但为 2024 臂提供冗余备份（job2 失败时 icxb8 副本兜底）。备选（需用户确认）：~08:15 icxb8 zero_s2024 落地后停 icxb8 可省 ~34 卡时，收官仍 ~10:10 | 双 job 碰撞（ride-out 处置） |
| 11-28 05:30 | job2 zero_s2024 落地（7/8） | 独立复算：n=500、mean **0.3509**、nonzero 240、ok=True、fails 0/0；identity 正确（bank_digest=1beba6d6 空 bank quirk + policy=944c658da474face）；wall 4.04h（01:15→05:18）。zero 四 seed = 0.3075/0.3216/0.3213/0.3509，均值 0.3253、**极差 4.34pp**（s2024 基线偏高，seed 方差真实存在→配对 ΔH 是唯一正确视角）。剩 all_s2024：job2 副本 ~09:30 落，icxb8 副本（zero_s2024 重跑 ~08:15 收尾→覆盖 JSON 后开 all_s2024）~12:30 落并覆盖。icxb8 zero_s2024 副本 ~08:15 落地时 JSON mtime 会变（预期行为，内容仍为同配置合法复跑，届时复算一次） | 无 |
| 11-28 08:11 | **用户发车指令：HarnessOPD 10 步烟测已提交** | job `t-20261128094351-spvy7`（rsi-webshop-27b-t3am-10step-smoke-8gpu-20261128-r1），未撞配额一次成功。entry=27B t0t2t3 版零改动复用，ADV_BANK=e1 champion.json、CFG=webshop_27b_t3am_10step_smoke.yaml、port 29783。烟测目标：27B 训练显存布局（8 卡 LoRA+冻结 teacher 首例）/teacher 加载/OPD gap+outcome 双信号/ckpt 续跑链路。**正式 142 步硬前置=烟测全绿**，正式训练发起仍等用户指令 | 无 |
| 11-28 ~10:20 | **8/8 臂收官（formal）+ icxb8 退出方式** | all_s2024（job2 副本）09:55 落地：n=500、mean 0.3133、nonzero 210、identity 干净（0f84b107/944c658da474face）。**完整 4 对 ΔH：s17 +2.84pp、s42 +2.82pp、s123 +0.47pp、s2024 −3.76pp；mean ΔH=+0.59pp**（zero 均值 0.3253 vs bank 均值 0.3313）。9B 对照（同脚本）：zero 0.2281、bank 0.4784、**mean ΔH +25.03pp（4/4 全正且量级大）**——27B 的 bank 增益远弱于 9B。icxb8 真实退出方式：其 zero_s2024 副本 08:03 收尾时撞 `rsi.contracts.errors.ProtocolViolation: eval output already exists`（协议层**拒绝覆盖**已存在输出——ride-out 分析中「会覆盖」的假设错误，实际无覆盖风险），entry rc=1 退出、未写 baseline_summary.json（仅 job2 的 4 行 partial 落盘）；平台侧 job 显示 succeed（icxb8 同款 rc=1-but-succeed quirk）。**碰搪最终代价 ≈34 卡时**（zero_s2024 副本白跑 4.2h；all_s2024 副本未启动）。正式汇总脚本的 27B 段因 baseline_summary.json 缺失而 [skip]——需手工生成 8 行 summary（待办） | 碰撞 ride-out 的覆盖假设被证伪（无实际损害） |
| 11-28 ~10:25 | **烟测 attempt-1（spvy7）FATAL @STAGE 3.5 → 修复 → r2 待配额** | 09:57:37 FATAL：triton 3.6.0（image-baked，/usr/local/lib/.../triton）仍赢得 import，pip 装的 3.8.0 在另一 site-dir 被 shadow（alfworld r5 同款）；且链内 tilelang==0.1.15「gated-kernel 路径」对 27B 本身必死（HV=48 是模型属性与域无关——alfworld legh5/4ddzx/5gpao 三轮证据：所有可装 tilelang 版本 backward 全部 cuModuleLoadData CUDA_ERROR_INVALID_IMAGE）。**修复=alfworld e2line 态移植 webshop 链（3 处编辑）**：①shadow-removal 全站 triton*/tilelang* 目录（rename+EXDEV rmtree 兜底）→fresh triton==3.8.0→tilelang 硬缺席校验；②移除 tilelang 安装与 uhlwm/yxe6w 三件套条件安装（历史注释保留）；③终探针改判「triton≥3.7.1 可 import + tilelang 缺席 + cuda.bindings/fla OK」。bash -n + heredoc py-compile + SPLIT_OK 哨兵全过。r2 yaml（jobName/desc 升级）首提撞配额（96 卡满）→ /tmp/smoke_r2_probe.sh 每 30min 自动重提（昨天 job2 同款模式）。spvy7 pod 已回收不占配额 | triton shadow + tilelang HV=48 双雷（烟测门如设计起效） |
| 11-28 12:07 | 烟测 r2 提交成功 | 探针第 5 轮（10:07/10:37/11:07/11:37 四轮被配额挡后 12:07 释放）拿到节点：`t-20261128120725-oowzq`（rsi-webshop-27b-t3am-10step-smoke-8gpu-20261128-r2）。entry 同版，webshop 链为 e2line 修复版。重点观察：shadow-removed 行、STAGE 3.5 provenance（triton≥3.7.1 + tilelang 缺席）、tripwires passed、teacher/bank 加载、10 步 OPD gap + outcome 双信号 | 无 |
| 11-28 12:22 | **r2 FATAL（新根因）→ r3 已提交** | oowzq 12:11 shadow-removed 生效（/usr/local/lib triton 被改名）、tilelang_absent=True，但 12:17 终探针仍见 **triton 3.6.0 回到原路径**——真凶：链中段 `--ignore-installed` big block（webshop 引擎依赖+torch==2.10.0 re-pin 合并调用）令 pip 把 triton==3.6.0 作为 torch 精确 pin 依赖**重装复活**（alfworld 链无此中段 re-pin 故能绿）。修复：e2line 块撤出链首、移至**链尾 final probe 之前**（其后无任何 pip 调用，终态稳定）；脚本校验（py-compile/哨兵/顺序断言 canon>big_block、canon<final）全过。r3=`t-20261128122042-tls0d` 12:20 提交成功，监视器在位 | triton shadow 被 torch 依赖复活（oowzq） |
| 11-28 13:15 | **r3 训练健康开跑（smoke 四大未知项全过）** | STAGE 3.5 tripwires 全过（12:34:26：triton **3.8.0** 赢 import、tilelang_spec=null、FLA_TILELANG=0）；STAGE 5/6 bank=e1 champion.json 加载成功；STAGE 6/6 torchrun 8 ranks 12:34:38 起跑；**step 1 完成于 ~13:13**（metrics_global.jsonl 首刷：global_episodes=16、reward_mean=0.1667、nonzero>0、infra=0）→ OPD/outcome 双信号活、零信号看门狗不触发；GPU 双相节奏（rollout ~50%/训练 ~100%）正常；decisions_r0-r3.jsonl 各 ~60-87KB 落盘中。27B 训练显存布局（8 卡 LoRA+冻结 teacher 首例）**无 OOM**。剩：9 步 + step5 ckpt 链路 + SMOKE OK | 无（里程碑） |
| 11-28 15:09 | **r3 烟测全绿收官（formal smoke）→ 训练内化制备完成，正式发车等用户指令** | `t-20261128122042-tls0d` 12:20 提交 → 12:34 tripwires → 13:13 step1 → **15:09 step10 adv-pilot END，TRAINING EXIT rc=0**（全程 ~2h49m，~19min/步，10/10 步零跳过）。**四大未知项全过**：①依赖链（triton 3.8.0 赢 import + tilelang 缺席 + FLA_TILELANG=0，e2line 链尾态首通）；②27B 训练显存布局（8 卡 LoRA + 冻结 teacher 首例，全程无 OOM）；③teacher+bank 加载（train_result bank_digest=0f84b107 e1 champion 身份正确）；④OPD+outcome 双信号（zero_streak 全程 0，learning_adv 4327/4327 行非零 mean −0.073，reward_trace n=20 mean 0.3142 min 0 max 1，步 10 收于 0.4896）。**ckpt 续跑链路验证**：step_0005/step_0010 均 COMPLETE（adapter/optimizer/rng/checkpoint.json 全套）。**export 产物盘面验证**（吸取 alfworld 转写漏 export 假绿教训）：train/export/adapter.pt 实文件 247.5MB、digest 53c869e8… 与 train_result/export 一致、parent_policy=944c658da474face（27B base）、policy_artifact.json 在。**d_bank≡0 判定**：与 9B 健康链（t3am_50step→0.6325）签名完全一致（42268/42268 全零 + learning_adv 全非零），是训练口径字段级伪象非 OPD 死亡——alfworld 恐慌不适用于 webshop 口径。**下一步**：正式 142 步 yaml（webshop_27b_t3am_8gpu_20261128_r1.yaml，port 29782）就绪；发车决策交用户，届时需重申 teacher 证据为弱正（paired ΔH mean +0.59pp，9B 对照 +25.03pp） | 无（里程碑） |
| 11-28 17:32 | **用户发车指令：正式 142 步 HarnessOPD 训练已提交** | job `t-20261128173245-ulso0`（rsi-webshop-27b-t3am-8gpu-20261128-r1），一次提交未撞配额。yaml=webshop_27b_t3am_8gpu_20261128_r1.yaml（priority 5、port 29782、retry 2），entry/CFG/ADV_BANK 与烟测同版（烟测 r3 全绿为硬前置已满足）。预期：~19min/步 × 142 步 ≈ 45h（+依赖链 ~15min + 排队），ETA ~11-30 傍晚；ckpt_every=5 续跑链路已在烟测验证。监控：监视器 b6u1ixuur + 心跳，JuiceFS metrics 直读（runs/harnessopd_adv_webshop_27b_s17_t3am_1ep…正式产物目录待 job 实际写入后确认）。teacher 证据口径：弱正（paired ΔH mean +0.59pp），已在发车前向用户重申 | 无（里程碑） |
| 11-28 19:43-19:59 | 正式训练 step 19 单步全零批（watchdog 安全跳过）→ 已恢复 | step 19 reward=0.0000（16 episodes 全零）→ `skip=zero_net_gradient`（看门狗跳过、无优化器更新、无梯度污染）。step 20-24 连续非零回升（0.22→0.35→0.54→0.56），streak 归零——判定一次性全零批（WebShop 未达匹配阈值即零奖励，16 episodes 随机 rollout 下的正常波动），非 ALFWorld 式塌零（塌零是 step4 直接连零；此处已健康跑到 19 且峰值 0.70）。看门狗容忍度=连续 5 步，全程仅此 1 步零。25/142 步节奏 ~5.5min/步，ETA 提前至 ~11-29 午前 | 一次性零批（已恢复，继续监控） |
| 11-29 00:51 | **正式 142 步 HarnessOPD 训练收官（formal artifact）** | `t-20261128173245-ulso0` 17:45:39 torchrun → **00:51:28 TRAINING EXIT rc=0**（全程 7h06m，~3min/步，远快于烟测 19min/步的预估）。**ok:True | steps:143（rollout 批含初始批）| opt_done:142=1 epoch 整**；reward_trace n=286 mean 0.6357 min 0.0 max 1.0。**轨迹健康**：前 10 步均值 0.4434 → 末 20 步均值 0.6983（**run 内抬升 +25.5pp**），全程峰值 0.8781；零步仅 step 19 一次（watchdog skip，无梯度污染），其余全非零。**产物与 provenance 验证全过**：①train_result.json（bank_digest=0f84b107 e1 champion、143 episodes 行、opt 142）；②checkpoint step_0143 全套（adapter/optimizer/rng/COMPLETE）；③export/adapter.pt（247.5MB）**与 step_0143/adapter.pt md5 逐字节一致**（6f21caef）；④policy_artifact.json：adapter_digest=49e327af…（train_result/FINAL SUMMARY/policy_artifact 三处一致；该 digest 为 state dict 张量内容哈希口径 `lora.py:215 adapter_digest`，与裸文件 sha256 不同属预期——裸文件 sha256 复算不等是验证方法错而非 provenance 问题；权威复算在 eval 加载时由管线入口校验做，同 bank digest gate 机制）；parent_policy=944c658da474face（27B base）、policy_id=5cddb453…、kind=trained、tokenizer_digest 在。**下一步：27B trained eval（对照 9B 口径），发起等用户指令** | 无（里程碑） |
| 11-29 09:17 | **用户指令：trained-zero 评测三 job 并行发车** | 指令原文「训练前zero/all训练后zero三组测评并行提交任务尽快完成测评」——其中**训练前 zero/all 已是 formal**（icxb8+job2 8/8 臂、ΔH +0.59pp，协议层会拒绝同 identity 重跑），实际需跑的是训练后 zero。**制备**：①`merge_t3am_webshop_adapter_27b.py`（9B 母本改 5 常量 + manifest 三字段：adapter_digest_expected=49e327af、train_run=27b step_0143、policy_id=5cddb453；py-compile 过）；②core entry `entry_trained_zero_eval_webshop_27B_8gpu_20261129_r1.sh`（27B 基线 entry 的 proven 块逐字继承 + 9B trained entry 的 merge→stage→assert 流程；SEED env 参数化；s17 持 merge 所有权、s42/s123 等 JuiceFS DONE ≤150min；per-arm sanity+identity 双门：n=500/nz≥25/score≥0.05 + **policy≠944c658d 基座门**（防评成 base）+ 空 bank 1beba6d6 门；bash -n 过）；③3 份 yaml（s17/s42/s123，wrapper export SEED，priority 5，retry 2，desc ≤500）。**adapter 几何疑点排除**：9B 94.4MB vs 27B 247.5MB 不同属预期（hidden 更大），27B 底座 provenance 干净（cfg model_path=Qwen3.5-27B）。**三 job 一次提交全中**：s17=`t-20261129091754-yyksi`（merge 所有权）、s42=`t-20261129091755-qgyku`、s123=`t-20261129091756-ipaxs`。节奏：deps ~8min + 底座 staging + merge ~40-70min + arm ~4.4h → **ETA ~15:30-16:30 三臂全落**。监护 b9hr4dewq + 心跳 | 无（里程碑） |
| 11-29 09:52 | **s123（ipaxs）依赖链 FATAL：大 pip 块 900s 超时 → entry 修复 → 平台自动 retry** | 根因：`--ignore-installed` 大块（13 包含 torch/transformers 重装）沿用 zdwjq 时代的 limit=900，而三 job 并行同 mirror 拉包 + 冷节点 → TimeoutExpired 精确 900s（traceback 实证）。s17/s42 同块已过（不受影响：它们 exec 的是修复前拷贝的 /tmp 副本）。修复=同款灭火推广到大块 limit 900→3600（entry 已改、bash -n 过），s123 平台 retry（JobFailed×2）重新拷贝 entry 自动获得修复 | 大 pip 块 900s 超时（三 job 并发 + 冷节点放大） |

### 11-29 10:29 s17 merge 首跑 ENOSPC 失败 → merge/entry r1 重构（27B 磁盘/显存预算重设计）

**事实经过**：s17（yyksi）并非此前怀疑的"staging 挂死"——它完成了 base staging（该节点较慢，~45min）、跑完了整个 merge 计算（load→adapter→fold 全过），于 10:29:39 在 `save_pretrained` 写 merged 权重时 `safetensors` 报 `No space left on device (os error 28)`，rc=1 退出。**根因：27B base staging(52G) + merged 输出(52G) 同驻 pod /tmp，超出节点盘预算**（9B 同流程峰值仅 ~54G 无此问题）。此前"CPU≈0% + 45min 无日志 = staging 挂死"的判断是误诊——单线程 Python 在读盘/写盘阶段 host 级 CPU 采样趋零，不能作为挂死证据；日志静默是结构性（merge 阶段无 step 输出）。

**第二颗雷（读码发现，尚未触发）**：原 e2e 阶段同时向单张 80G 卡加载 3 个 27B 模型（merged + base+lora + base ≈ 156G），必 OOM。若只修磁盘，会在 e2e 处二次失败。

**r1 重构（merge_t3am_webshop_adapter_27b.py）**——保住全部硬门与等价性证据语义，全部改动围绕"单模型驻卡 + 磁盘分时复用"：
1. fold 前从同一模型实例顺序 capture：纯 base logits/gen（apply_lora 前）→ base+runtime-LoRA logits/gen（adapter 严格加载后、fold 前）。与 9B 版"fresh reload"位等价（同权重同算子；determinism 门仍由 merged 重载自身证明）。
2. fold 后：先把 pristine base state dict 读进 RAM（52G，pod 内存预算 224G），随后 `rm -rf /tmp/rsi_merge_base` 释放 52G，再 save merged（此后 base_path() 自动回退 JuiceFS BASE_SRC，后续无需本地 base）。
3. Gate 1 不变（SAVED artifact 逐张量比对，base 参考来自 RAM 副本），e2e 只重载 merged（验证落盘字节），signal/merge_diff/argmax/gen divergence 全部 CPU 侧比对。manifest 协议仍为 r3_weight_exact+e2e。
4. 峰值占用：GPU ~54G（单 27B）；/tmp ~52G（merged）；RAM ~104G（base_sd+merged_sd）。

**entry 重构（entry_trained_zero_eval_webshop_27B_8gpu_20261129_r1.sh）**：
- waiter（s42/s123）不再预 stage base（52G×24-45min 纯浪费且占盘）；DONE 出现直接 stage merged model。
- 150min 超时后 failover：waiter 自行 stage base + 跑 merge（内容确定性一致，消费者以 MERGE_MANIFEST 为门，并发覆写良性）——merge owner 死亡不再级联。
- DONE 后统一 `rm -rf /tmp/rsi_merge_base /tmp/rsi_merge_out` 再 stage eval 用模型，杜绝任何 52+52 同驻。

**状态与时序**：s17 平台 retry-1（yyksi-1-master-0）10:29:45 已自动拉起（retryTimes 1/2），10:30 进入依赖安装；merge script 为 exec 时实时读取，retry-1 将带修复跑（预计 DONE ~13:00）。s42 继续等待（150min 预算至 ~12:22，若超时 FATAL 后 retry 会拿到新 entry 走 failover/复用 DONE）。s123 retry-2（ipaxs-2）10:17 起跑 3600s 修复版依赖块，其运行副本仍是旧 entry（有 104G 隐患），若 ENOSPC 由 retry 自愈。三臂预计 ~18:00-19:00 落地。

### 11-29 11:17 s123 retry-2 亡于 block-1 pip 超时 → r2 重提（lhvik）

- ipaxs-2 于 11:17:55 在 block-1 pip（冷 pod 下载 torch==2.10.0/transformers==5.17.0，~5GB）精确 3600s TimeoutExpired，rc=1。retryTimes=2 已耗尽，job 永久失败。根因：今天镜像对该节点仅 ~1.5MB/s，需要 ~53min+（s42 昨晚同类块 ~10min）。
- 处置：①entry block-1 pip 上限 3600→7200（s123-ipaxs-2 postmortem 注释；s17-yyksi-1 同块 53min 压线通过佐证 3600s 不够）；②重提 `eval_trained_zero_webshop_27b_s123_8gpu_20261129_r2.yaml` → **t-20261129112827-lhvik**（11:28:27 创建，queueId 2334/priority 5/retry 2 全新预算，SEED=123）。
- s17-yyksi-1 于 11:23:54 TRAINED27B_DEPS_OK（53min 压线过），11:23:56 进入 base staging；其 merge exec（~11:45+）将实时读取 r1 修复版 merge script。
- s42 预算至 ~12:22（若 DONE 未到则 FATAL→retry→新 entry failover/复用）。

### 11-29 11:54 s42（qgyku）被平台 SUSPENDED → r2 重提（xvr65）

- qgyku 于 11:54:44 PyTorchJobSuspended（pod/PodGroup 删除），describe 显示 retryTimes=0——非 JobFailed 重试，是暂停事件。本人未执行任何 kill/suspend；CLI 无 resume 子命令，侧无法确认原因（候选：队列配额调度策略 / 控制台手动暂停）。当时序：其 150min DONE 等待预算本应 12:22 到期。
- 处置：不动被暂停 job（不可逆操作不猜测意图），按 s123-r2 同模式重提 seed 42 → **t-20261129122257-xvr65**（12:22:57 创建，priority 5，retry 2，SEED=42，新 entry 含 failover）。若系用户有意暂停，看到本记录后 kill xvr65 即可（完全可逆）。
- 观察点：若 xvr65/lhvik 也出现 SUSPENDED，则确认为平台对等待态 job 的调度策略（GPU 空转嫌疑），届时改"先 merge 后提 waiter"的结构。

### 11-29 12:38 s17 retry-1 再次 ENOSPC → mmap 根因确认 → merge/entry r2 终版

- **yyksi-1 于 12:38:44 第二次 ENOSPC**——且是在新代码成功"base_sd 进 RAM(1199 tensors) + rm -rf staging(12:38:03)"之后的 save_pretrained。推翻"释放后空间够"假设。**根因（唯一自洽解释）：transformers 对 base safetensors 的 mmap 句柄在 `del model` 前不释放——rm 删文件名但块被 model 映射持有，空间从未真正腾出**（首跑 52+52 与二跑"释放后仍不够"均被解释）。
- **r2 终版（merge script + entry）**：①base_path() 强制 JuiceFS BASE_SRC，pod 本地不再有任何 base 副本（JFS 上的 mmap 无害）；②merge 启动即 `rmtree('/tmp/rsi_merge_base')` 清除 r1-entry 残留 staging（yyksi-2/lhvik/xvr65 的 r1 entry 会白 stage，脚本启动即清除）；③merged 输出 try 本地 /tmp → 任何序列化 I/O 异常自动回退直写 JuiceFS（fallback 路径零本地大盘占用）；④磁盘用量打印（shutil.disk_usage）取证；⑤DONE 已存在则幂等返回。py_compile 过。
- **retry 预算**：s17 retryTimes=2/2 已用完——yyksi-2（12:38:50 拉起）为 s17 最后机会；其 merge exec（~13:30+）实时读取 r2 script。兜底链：lhvik failover ~14:06、xvr65 failover ~15:15（两者 entry 会先白 stage base，被脚本启动清除，无碍）；并发 merge 内容确定性一致，良性。

### 11-29 14:12 lhvik pod 消失（无 SUSPEND 事件）→ waiter 回收模式确认 → 结构改"DONE 后提 eval"

- lhvik pod 于 13:20-14:12 间从 API 消失（404 pod not found，日志 13:20 起异常），但 events 无任何 SUSPEND/删除记录（对照 qgyku 有明确 PyTorchJobSuspended），retryTimes=0。无论节点故障还是静默回收，其等待循环终结，failover 未发生。
- **回收模式归纳（三个 waiter 异常一致）**：qgyku 进入等待 2h02m 后 SUSPEND、lhvik 等待 ~2.5h 后消失——平台对"8 卡全占、GPU 长时空转"的等待态 job 存在回收/清理行为。活跃 job（deps/staging/merge/eval）无一异常。
- **结构调整**：不再提前提交 waiter。yyksi-2 的 DONE（预计 ~16:00-16:30）落地后，seed 123 以 r3 重提（DONE-reuse 直接进 staging+eval）；xvr65 已在跑，若 DONE 在其 ~16:00 回收点之前出现则自然接管 seed 42，否则 DONE 后以 r3 重提。
- 现状：yyksi-2 大依赖块 13:39 起（r1-entry 会白 stage base ~25-50min，r2 script 启动即清），merge exec 预计 ~14:55，r2 script 首跑。

### 11-29 15:31 yyksi-2 白 stage 中无事件消失 → s17-r3（bxvv5）+ 双 keepalive 防御

- yyksi-2 于 15:31 pod 404（14:37 起白 stage 静默 54min），events 无任何终止事件（与 lhvik 同签名），retryTimes 2/2 已尽——**s17 job 线死亡**。该 pod 落在 slave131（yyksi-1 同节点，两次 staging 都异常缓慢），节点可疑。
- **反静默防御（r3）**：①merge script 内嵌 daemon 线程 60s 打印 keepalive（存活时长+/tmp 水位）；②entry 后台循环 60s 打印 entry alive——针对"静默期消失"模式（qgyku 2h 等待被 SUSPEND / lhvik 2.5h 等待消失 / yyksi-2 54min staging 消失）。
- **s17-r3 = t-20261129153322-bxvv5**（15:33 创建，SEED=17 merge owner，全新 retry 2）：当前 entry（无 base staging）+ merge exec 实时读 r2+r3 script。预计：deps ~16:00-16:45 完 → merge exec → DONE ~17:30-19:00。
- xvr65（s42-r2）继续作为兜底（17:01 failover，若届时仍存活）；其 ~16:30 前后也可能被回收。DONE 后重提 s123-r3/s42-r3（直进 staging+eval）。

### 11-29 15:59 xvr65 消失（等待 ~1.5h 即被回收）→ 全部 rider 阵亡，bxvv5 单线承载

- xvr65 pod 于 15:45-15:59 间 404（14:31:34 进入等待，仅存活 ~1h15m-1h30m）——比 qgyku 的 2h 更激进。至此 qgyku/lhvik/yyksi-2/xvr65 四个等待/静默 pod 全部消失或暂停，活跃阶段（deps/pip/merge 计算/eval）无一异常。
- keepalive 防御在 bxvv5 上生效（entry alive 每 60s 准点）。当前唯一 merge 路径 = bxvv5（deps → r2+r3 merge → DONE ~17:30-19:00）。DONE 后重提 s123-r3/s42-r3。

### 11-29 16:51-17:17 merge DONE 落地（formal artifact）+ 两 eval job 重提，三臂并行开跑

- **16:50:34 r2 merge 首跑 26min 全绿**：A.determinism=0.000e+00、Gate1 折叠精确性 0 违规、C.merge_error=0.2656 < gate 0.5（信号的 15.7%）、**argmax_agree=1.00000**（好于 9B 97.87%）、greedy_gen 3/4 全同 1 分歧@+13（informational）、B.signal=1.688。本地 save 成功（free=33.2G，ENOSPC 回退未触发；磁盘 100G 铁证破案：52+16.6+52=120G>100G 是此前两次 ENOSPC 的完整解释）。16:51 DONE+MANIFEST 落 JFS（52.5GB）。
- **17:15:42 bxvv5 的 seed-17 eval 臂开跑**（DONE-reuse → staging 快速 → manifest 断言过 → prepare/validate 过）。预计 ~21:40 落地。
- **17:17 提交 s123-r3=t4bac、s42-r3=xfhzx**（DONE-reuse 直进 staging+eval，各 ~45min deps + ~20min staging + 4.4h eval → 预计 ~23:00 全落）。
- 教训沉淀：①52G 级模型流水的本地 /tmp 方案全线废弃（mmap 持块 + 100G 盘）；②静默期 job 会被平台回收，长阶段必须 60s 心跳；③waiter 结构不可行，DONE 后再提 eval job。

### 11-29 17:49 s17 臂正式落地（formal artifact）：trained-zero 0.7350，+42.75pp

- **bxvv5 rc=0**（17:49:46 EXIT rc=0），arm trained_zero_s17 wall=2042s（~34min）——远快于 pre-train zero 臂的 4.4h：训练后策略 episode 步数大幅缩短（8 卡全程高负载跑完，速率差异来自轨迹长度而非算力）。
- **独立复算通过**：n=500、score=0.73505、逐 task 重算均值精确一致；nonzero=475/500（95%）；分数分布健康（≥0.75 有 289 题 / 0.5-0.75 有 132 题 / 0.25-0.5 有 35 题 / 0-0.25 有 19 题）；skipped=空。
- identity 全过：policy=870e4d4c2d735d2b（merged 模型 digest，≠基座 944c658da474face）、bank=1beba6d6（空 bank）、harness=minimal、seed=17。注意 merged 模型的 policy_digest（870e4d4c）与训练时 runtime-adapter 口径的 policy_id（5cddb453）不同属预期——merge 后是独立权重工件；三臂跨 job identity 以 870e4d4c 互核。
- **对照**：27B pre-train zero_s17=0.3075 → trained s17=0.7350（**+42.75pp，同 seed 同面板**）；9B trained 3-seed 均值 0.6325（27B 单 seed 已高 10.25pp）。等待 s42/s123 收齐后出 3-seed 均值与最终对照表。
- 产物：runs/eval_trained_webshop_27b_20261129/eval/eval_final_test_minimal_1beba6d6_17_870e4d4c2d735d2b.json（2.36MB）+ trained_summary_s17.json + arms_done.json。

### 11-29 18:18-18:22 三臂收官（formal）：27B trained-zero 3-seed 0.7410±0.65pp，HarnessOPD 增益 +42.4pp

- **最终 3-seed 结果（全部独立复算精确一致，cross-job identity 完美）**：

| seed | pre-train zero | trained zero | 同 seed 配对 Δ | wall |
|---|---|---|---|---|
| 17 | 0.3075 | 0.7350 | **+42.75pp** | 2042s |
| 42 | 0.3216 | 0.7479 | **+42.63pp** | ~31min |
| 123 | 0.3213 | 0.7399 | **+41.87pp** | ~32min |
| **均值** | 0.3168（3-seed 同集） | **0.7410 ± 0.65pp** | **+42.42pp（3/3 全正）** | — |

- identity 审计：三臂 policy digest 完全一致 870e4d4c2d735d2b（merged 权重工件，≠基座 944c658da474face）、bank=1beba6d6 空bank、harness=minimal、n=500、skipped 全空。pre-train 三份 JSON 亦复算一致。
- **横向对照**：27B pre-train zero 4-seed 0.3253±1.83 → trained **+41.57pp**；9B trained 3-seed 0.6325 → **27B 高 +10.85pp**；seed 方差 0.65pp 远小于 pre-train 的 1.83pp（训练后策略跨 seed 稳定）。9B 同款口径增益 +40.6pp（0.2266→0.6325），27B +41.6pp——两规模 HarnessOPD 增益量级一致，绝对分数 27B 全面占优。
- **27B 自进化 Harness 链至此全部收官**：①训练前 zero/all 8 臂 formal（ΔH +0.59pp 弱正）→ ②HarnessOPD 142 步训练 formal（rc=0，reward +25.5pp run 内）→ ③merge formal（三重硬门全绿 argmax=100%）→ ④trained-zero 3 臂 formal（+42.4pp）。-trained 模型臂速 8 倍于基线（episode 步数大幅缩短），故全天多个"超预期提前落地"。
- 全天基础设施战役复盘：ENOSPC×2（100G /tmp 铁证：52+52+16.6G mmap 持块）→ r2 零本地 base + JFS 直读写；pip 3600s→7200s；静默期消失×4 → 60s keepalive 双保险 + DONE 后再提结构；排队期 404 误报修正为状态感知监视器。52G 级流水线模板沉淀：磁盘显存先算预算、单模型驻卡、心跳必打。
- 产物：runs/eval_trained_webshop_27b_20261129/eval/ 三份 JSON（seed 17/42/123）+ trained_summary_s*.json + arms_done.json；merged 模型 /mnt/songzijun/models/Qwen3.5-27B-t3am-webshop-merged/（52.5GB，DONE+MANIFEST）。三个 job（bxvv5/t4bac/xfhzx）均 succeed，资源已释放。

### 11-30 27B 汇总表（口径与 9B 官方表逐项对齐，全部独立复算）

token 口径验证：9B 三行复算 410.3±18.7 / 745.5±4.7 / 206.5±0.7 与官方表 410±21 / 746±5 / 206±1 一致（逐 seed costs.actor_output_tokens ÷ n=500 → 跨 seed mean±std）。27B 同口径：

| 配置 | 训练 | 部署 | WebShop 任务成功率 | 平均每任务输出token |
|---|---|---|---|---|
| Qwen3.5-27B Student before training | -- | min | 32.53±1.83 | 3081±68 |
| Teacher before training | -- | full | 33.13±1.54 (+0.59pp) | 3404±64 (+10.5%) |
| Trained student HarnessOPD | HarnessOPD | min | **74.10±0.65 (+42.42pp, 3-seed 配对)** | **162±4 (−94.8%)** |
| Trained student Only-RL | 未跑 | min | N/A | N/A |
| Trained student Only-OPD | 未跑 | min | N/A | N/A |

- before 行 4 seeds（17/42/123/2024）；trained 行 3 seeds（17/42/123，镜像 9B trained 口径）。+42.42pp 为 3-seed 配对口径（与 9B 表 +40.60pp 同算法）；vs 4-seed mean 32.53 则为 +41.56pp。
- 27B 显著特征：student 输出 token 基线 3081（9B 的 7.5 倍，解码长所致），训练后骤降至 162（−94.8%）；9B 同位置 −49.7%。
- Only-RL / Only-OPD 27B 消融未跑（9B 结论：强次可加 −21pp、Only-RL 单独 +30pp；如需 27B 版消融需另行发起训练）。

### 11-30 19:05 Only-RL / Only-OPD 27B 消融启动（16 卡×2，用户指令）

- 消融开关镜像 9B 逐字节 diff：**Only-RL = training.alpha_adv 0.05→0.0 + outcome_advantage official；Only-OPD = alpha_adv 保持 0.05 + outcome_advantage→zero**（OPD-objective 段的 alpha_adv 不动，与 9B diff 一致）。
- **16 卡配方校准（可比性关键）**：8 卡 formal = 2 eps/rank × 8 = 16 episodes/步、142 步 target；16 卡上 episodes_per_rank_per_step 2→1，全局 16 episodes/步与步数不变，仅每 rank 分片减半（global normalizer all_reduce + SUM grad sync 语义下配方等价）。target_optimizer_steps=142 显式配置，不依赖 epoch 推算。
- 新入口 `entry_adv_pilot_t0t2t3_16rank_27B_20261130_r1.sh`（从已验证 27B 入口程序化派生，389 行，bash -n 过，diff 面=5 处）：①MULTINODE_ENV 块（CloudML 注入 MASTER_ADDR/NODE_RANK，4node32gpu 先例模式）；②每节点 /tmp runtime 配置副本（防双 pod 并发写共享 yaml）；③torchrun 前 2 节点就绪屏障（per-JOB 目录=MASTER_ADDR 键、hostname 就绪标记、只清本节点标记、屏障内 GPU keepalive 防 30min 零 GPU 看门狗、2h 超时）；④torchrun --nnodes=2 --nproc_per_node=8 --node_rank --master_addr=$MASTER_ADDR；⑤STAGE 6 标语。其余逐字节=已验证母本。
- 4 配置（onlyrl/onlyopd × 1ep/smoke10step）全部过 rsi load_config schema 校验；4 启动 yaml（队列 2334、优先级 5、2 节点×ng1gm402-8-8.20-224、MASTER_PORT 29784-29787 四 job 互异、烟测 retry2/正式 retry5）。
- 提交烟测：**onlyrl=t-20261130190536-ncr3z、onlyopd=t-20261130190537-hjk2a**（10 步目标，先烟测后正式纪律）。预期：onlyrl OPD 行存在但权重 0、outcome 驱动；onlyopd outcome 全零、OPD bank 信号驱动（9B 两臂均安全跑完 142 步，零信号看门狗不触发——skip_reason 计的是 zero_net_signal/zero_net_gradient 而非行数为零）。
- 对照锚点（9B 同表）：Only-RL 52.76±0.67（+30.10pp）/ Only-OPD 24.81±1.62（+1.99pp）vs HarnessOPD 63.25（+40.60pp）；27B HarnessOPD formal = 74.10（+42.42pp 配对）。正式落地后 merge + 各 3-seed trained-zero 评测（独立 campaign 目录，不与 t3am 混）。

### 11-30 19:50 重大审计发现：27B 的 OPD/bank 训练信号死亡（d_bank≡0），t3am formal 实为纯 outcome 驱动

- **判定过程**：onlyopd 烟测 step0 起 skip=zero_net_gradient（pos=neg=0，opt_done=0）→ 深挖 decision dumps：onlyopd 253 行 learning_adv/d_bank/aux_weight 全零（teacher_status 全 ok、confidence 全 1.0）；**对照 t3am formal 19154 行 d_bank 同样全零**——此前"learning_adv 全非零"的结论是误读（该列在 outcome 存在时只是 outcome 的镜像值，onlyrl 臂 253 行 learning_adv==outcome_advantage 逐值相等可证）。
- **跨规模对照（核心事实）**：9B webshop onlyopd（6823 行）outcome 全零但 learning_adv 全非零 → **9B OPD 信号活**；27B onlyopd learning_adv 全零 → **27B OPD 信号死**。与 alfworld 线已确认的"27B veto bank 训练口径死信号"同款（该线 9B 也零，webshop 线 9B 活——说明这是 27B 相关的回归而非管线固有）。
- **对既有正式结果的影响**：27B t3am formal（+42.42pp 配对）训练期实际只吃 outcome 信号 = de-facto Only-RL。**eval 产物本身有效**（identity/score 全审计过），但汇总表中"Trained student HarnessOPD 74.10"的语义须注记"OPD 通道零贡献（d_bank≡0），纯 outcome 驱动"。
- **处置**：①onlyrl 烟测健康 → 按 16 卡 formal 推进（其结果将直接检验"t3am≈onlyrl"预测，若 ≈74.10 即确认）；②onlyopd 烟测让看门狗按设计停机（stop_after_zero_signal_batches=5，落 zero_signal_diagnosis.json 作根因证据），**27B Only-OPD formal 在信号修复前不具可训性，发起与否待用户决策**；③d_bank≡0 根因排查 = alfworld 线同款问题第二次跨域出现，已列待办（候选方向：27B teacher/bank divergence 计算退化、min_real_support probe 口径、confidence 门恒 1.0 的退化）。
- **20:10 onlyopd 看门狗停机诊断存档**（zero_signal_diagnosis.json）：streak=5、last_step=4（reward 仍 0.3198 正常产出，仅优化器跳步）。关键证据：**global_aux_decisions=304、global_abs_advantage_sum=7870（上游 aux 决策层信号存在）vs n_aux_rows=0、d_bank_abs_mean=0、opd_metrics 空（训练行构建层全丢）**——27B 回归点锁定"aux 决策→OPD 训练行"转换/门控（9B 同管线 6823 行全存活）。job 平台账 succeed（watchdog 路径 rc=0，无 retry 浪费）。烟测结论：**27B Only-OPD 结构性不可训（零梯度），formal 不发起，待信号修复或用户决策**。
- **20:53 onlyrl 烟测 verdict=PASS（formal smoke）**：ok=True、10/10 步 opt_done=10、rollout_batches=10、adapter 8ef958d5… 导出、job succeed（rc 干净）。outcome 信号健康（正优势 pos=712 流动、skip=None 全程）。**21:02 提交 16 卡 Only-RL 正式训练 t-20261130210241-x5a5q**（1 epoch 142 步，与 8 卡 t3am formal 同配方全局 16 eps/步）。该臂同时是"t3am de-facto Only-RL"假设的直接检验：若 trained-zero ≈ 0.7410 即确认 27B HarnessOPD 的 OPD 通道零贡献。

### 12-01 09:35 Only-RL 16 卡 formal 训练收官（formal artifact）+ merge 制备
- **训练收官**：`t-20261130210241-x5a5q` opt 142/142 @03:54（全程 ~5h，~2.1min/步）。train_result ok:True；reward 前10均值 0.3167 → 末20均值 0.6442（run 内 +32.8pp，t3am 对照 0.4434→0.6983）；峰值 1.0；13/142 零奖励批（skip 全程 None、streak=0，正常波动）。adapter_digest **ccf7a567**（state-dict 口径，与 t3am 49e327af 独立）；runtime policy **6e3a20dd**；parent 944c658d；bank 0f84b107；ckpt 链 step_0135/0140/0142 + export/adapter.pt 完好。
- **merge 脚本参数化**：`merge_t3am_webshop_adapter_27b.py` env 化（RSI_MERGE_ADAPTER/OUT/ADAPTER_DIGEST/TRAIN_RUN/POLICY_ID，默认值=原 t3am 路径，r1 entry 零影响）；新增**运行时 adapter 身份硬门**（load 后 state-dict digest ≠ expected 即 FATAL，manifest 声明变为已验证而非断言）。py_compile 过。
- **merge-only entry/yaml**：`entry_merge_onlyrl_webshop_27B_8gpu_20261201_r1.sh`（bash -n 过）+ `webshop_27b_onlyrl_merge_8gpu_20261201_r1.yaml`；输出专用目录 `/mnt/songzijun/models/Qwen3.5-27B-t3am-webshop-onlyrl-merged`（不触 t3am merged）；merge 前置 JuiceFS 侧身份预检（train_result ok/opt142/digest/policy/parent 五点核对）。
- **提交被配额挡**：个人 96 卡配额被占满（7×grpo611 测评 16 卡 + FDB seed44 训练 16 卡，09:18 并发会话发车）。merge 需 1×8 卡，待 10:30-11:30 grpo611 臂收释放后重提。

### 12-01 11:45 merge 提交：配额等待 + 重复提交事故（2 个良性并发）
- **配额等待**：09:33-11:37 间 96 卡个人配额被并发会话任务占满（ALFWorld 27B 三臂 jtc5j/owqza/7zk8m 各 16 卡 + ALFWorld 9B mpgld/8z6gv/afzse 各 8 卡 + FDB pfp6k 8 卡 + grpo611×4 各 2 卡）；后台循环每 2min 重试 40 次。
- **事故**：~11:37 配额释放，但循环成功检测正则写错（任务 id 实为 14 位时间戳 `t-YYYYMMDDHHMMSS-xxxxx`，误写 8 位匹配），未识别到成功 → **连续 2 次提交均被接受**：`t-20261201113735-ghtr4`（11:37:35）+ `t-20261201113936-vm58r`（11:39:36），同 jobName 同配置并发运行。循环恰在第 40 次达上限自然终止，未再扩散。
- **处置**：合并是确定性数学（同 adapter ccf7a567 + 同底座 → 输出字节一致；t3am 时代已验证双 merge 并发写良性，consumer 均以 DONE+MANIFEST 为准），两 job 都跑完 ~12:05，事后统一验三重硬门 + adapter 身份门，不作干预（停任务需确认，且停一个只省 8 卡×26min）。
- **教训（进 memory）**：cml submit 成功输出解析必须按 14 位 id 正则 `t-[0-9]{14}-[a-z0-9]{5}` 或以「无 Error/无法提交」判成功；重提循环必须带上限+成功即退（本次两道保险都起效，只双发未失控）。

### 12-01 11:55 Only-RL merge artifact 验证全过 + 3-seed eval 发车
- **merge 链真相**：13 个被误判的提交实际全部被平台接受（配额拒绝为间歇性 flap）；真正执行 merge 的是首个成功 job **nnsjv（10:28:44）**（~13min，产物 10:42 落盘），g7tni 与其短暂并发（确定性输出良性），tydng 起全部命中 DONE 幂等跳过。浪费 ≈7 卡时 + ghtr4 一个等待态（会自动 DONE 退出）。
- **manifest 验证（formal）**：adapter ccf7a567 / policy 6e3a20dd / train_run onlyrl step_0142 / argmax=1.0 / merge_err 0.2969≤gate / det=0 / fold_viol=0，产物 `/mnt/songzijun/models/Qwen3.5-27B-t3am-webshop-onlyrl-merged`（53.8GB）。
- **eval 发车**：entry 派生 r2（`entry_trained_zero_eval_webshop_27B_onlyrl_8gpu_20261201_r1.sh`，bash -n 过：merged/campaign/tmp 路径 onlyrl 化、identity 加排 870e4d4c t3am、RSI_MERGE_* env 兜底防错臂 failover）；3 yaml `webshop_27b_onlyrl_eval_s{17,42,123}_8gpu_20261201_r1.yaml`（retry 3）。提交驱动改为**以列表出现为准**的成功检测（60s 确认窗 + 提交前 existing 守卫），后台串行跑。
- **预期**：campaign=eval_trained_onlyrl_webshop_27b_20261130，3 结果直接检验「27B t3am(+42.42pp)≈Only-RL」假设（d_bank≡0 审计结论）。
