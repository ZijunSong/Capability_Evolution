# WebShop 9B 轮次 2 能力训练(round2_webshop9b_20261206)实验记录

**开线日期:2026-12-06。用户指令:"轮次2训练吧"。背景:B0 探针终判 RED,其裁决文本明确"剩余能力缺口(买错 44%、磨预算 27%)归轮次 2 训练领地";视图层三形态(加法/减法/预算)同日全测闭合,全部 RED,部署面不再有杠杆——下一杠杆只剩权重本身。**

**线定位(先说清这条线不是什么)**:
- 不是 B0T 三训练臂——那是"内化信号对比"设计,门 = B0 GREEN,B0 实际 RED,按预登记不排期,保持关闭;
- 不是 W1 内化训练——9B 的 W1 内化已被探针判死(部署 +17.71pp GREEN 但训不进权重);
- **是轮次 2 能力训练:champion 部署条件不变,在部署"里面"训权重,攻能力缺口。**

---

## 一、这条线要解决什么问题(白话)

Round A 拿到 champion:bank = round_b0_w1_only(23e1b316),decision_dev 47.84%(minimal 22.82% → +25.02pp,增益几乎全来自 W1 拦截)。但 B0 探针同时量出了两个**权重层面**的缺口:

| 缺口 | B0 量到的形态 | 白话 |
|---|---|---|
| **买错 44%** | 购买里 44% 买了错商品(harsh_success=0) | 模型会买,但经常买不对 |
| **磨预算 27%** | 27% 的回合没买就结束(被 W1 拦截后磨到动作耗尽) | 被拦"还没买完"之后,模型不会真的去找对的东西买,只会空耗 |

这两个缺口都是**在 champion 部署条件下**(W1 在环、8000 窗口)量出来的——所以训练也必须在**同一条件**下进行,否则训出来的改进对不上部署的真实工况。这就是"在哪个战场训练就在哪个战场打仗"。

**机制假设**:官方成绩就是纯结果奖励(买对=1、买错/没买=0)。让模型在 champion 部署条件下大量滚动回合,买错的拿 0 分、磨预算的拿 0 分、买对的拿 1 分——策略梯度会自然压"买错"和"磨预算"两种行为的概率,不需要任何老师信号。**这条线没有任何 aux/老师通道**(arm A,aux_weight=0)——内化通道已被判死,轮次 2 只信结果。

## 二、固定身份(逐项核实过)

- **父权重**:裸 Qwen3.5-9B(`/mnt/songzijun/models/Qwen3.5-9B`,无 init_adapter)。核实:round A 的 9B 线是 bank 演化(`evolution.editable_scope: bank_only`,config 里 lr 0.001 是摆设),**round A 从未训过 9B 权重**;所有冻结评测产物(B0/ledger/budget 的 R 臂,policy digest 63eea503)评的都是这个裸基座。轮次 2 = 9B WebShop 权重第一次被训。
- **student_bank(训练时的在环 bank)= round_b0_w1_only(23e1b316)**,即 champion 部署本身:训练回合里 W1 拦截真实生效,模型学会"被拦之后继续找、买对"。entry 里加了 digest 钉(≠23e1b316 直接 FATAL)。
- teacher_overlay_bank = round_b1_overlay(e5caf6bb):**仅身份簿记**(harness_plan 结构要求三件套齐全);arm A 消费为零(ALFWorld 三臂 formal 实证:arm A aux_upd=0)。teacher_plain_bank 不设。
- **训练臂 = train_arm A(纯 outcome)**:aux_weight=0.0;`service.py` 契约强制 arm A 必须 aux=0(双向校验,config 和 manifest 两头断)。arm A 机器已在 9B ALFWorld 三臂 formal(fmdlx)21 步全绿验证。
- teacher_sync=frozen_round_start(空快照=冻基座老师,身份面);seed 17,pair-seed-17。
- **超参(9B 值,来自 9B B1 模板)**:lr 1e-5、8 卡 × 2 局/步 = 16 局/步、21 步(batch_start 0,42 批冻结调度的前段窗口)、checkpoint 每 5 步、skip_globally_zero_signal + 连续 3 个零信号批停训(防训练空转)、retry 5 + RSI_TRAIN_RESUME=1。
- schedule = `data/schedules/round_webshop_20261203_42batch.jsonl`(冻结,16 局/步 × 42 步)。
- runtime 与部署逐字段一致:max_chars 8000、max_actions 30、max_new_tokens 512、temperature 1.0、profile react_zero_shot_v1。
- round_manifest role 戳 = "B1"(service 按"无 init + harness_plan"组合派生,与 campaign 名无关——这是戳的语义,不是本线目标)。

## 三、判定规则(预登记,先于任何运行)

**训练阶段(本 entry,train-only)不产 GREEN/RED**——训练健康门只有:步数=批数、arm-A 纯 outcome 身份(uses_min==0、aux rows==0)、奖励流有限、pytest 门、config 断言、bank digest 钉。跳批不许凑步数(opt==21 硬断言)。

**验收阶段(单独 stage-gated,训练 GREEN 后另行发车)**:
- 面板:decision_dev 96 题 × seeds 42/123,bank=round_b0_w1_only(部署不变),训后权重 vs 冻结 R 臂(B0 formal 产物,同面板同种子)。
- **主门(预登记)**:任务级配对 10k bootstrap 点估计 **≥ +2.0pp 且双 seed 正向 → GREEN**:训后权重成为 champion 候选(部署升级 = 训后 adapter + 同 bank 23e1b316 + 8000 窗口不动);不达标 → RED 按军规⑲写形态。
- **能力轴读数(无论 GREEN/RED 都报)**:购买率、**买错率**(purchased∧¬harsh_success,冻结 R 实测 **44.3pp**)、**未购率**(磨预算的实测形态 = 终止原因 max_actions 动作耗尽,冻结 R 实测 **27.1pp**;注意"finish 收尾但没买"在冻结 R 恒 0,是死轴,不采用)、决策数、veto 步、每任务输出 token——对照 B0 基线(成功率 28.65%、买错 44%、磨预算 27%),看缺口是否真被训练填了。
- 无成本帽(训练成本轴在训练阶段已有 reward 流监控;验收按 B0 同款配对机器,如实报)。

## 四、实现落点

| 文件 | 作用 |
|---|---|
| `configs/round_20261202/webshop_9b_round2.yaml` | 冻结源配置(9B B1 模板派生,5 处改动:cid/dump 目录/aux 0.0/train_arm A/round_id) |
| `scripts/entry_round2_train_webshop9B_8gpu_20261206_r1.sh` | 8 卡 train-only 入口(B1 entry 字节克隆 + round-2 手术:bank 钉/arm-A 断言/健康检查换 arm-A 语义) |
| `scripts/submit_round2_train_webshop9B_8gpu_20261206_r1.sh` | 提交包装(retry 2→5,desc≤500 字节核过) |

## 五、迭代记录(时间线)

### 迭代 1(2026-12-06,设计 + 实现 + 本地验证,发烟测前)

- 侦察定案:计划书 §9 item 2 的 B0T 三臂门 = B0 GREEN,B0 RED → 不排期;B0 裁决把能力缺口划归轮次 2 训练领地 → 开本轮次。
- 设计关键决策:**训练在 champion 部署条件内**(student_bank=w1_only),不是 residual(那内化目标已判死);信号纯 outcome(arm A),不带任何老师通道。
- config 派生(5 处改动逐字段断言,diff 审过)、entry 手术、submit 重写。
- 本地验证:bash -n 双脚本过;config 解析过、无 init_adapter 占位符;student bank digest 钉 23e1b316 实核过;desc 314 字节 ≤500。
- 烟测计划:ROUND_TRAIN_MODE=smoke(2 步,smoke-only cid `round2_webshop9b_20261206_r1_smoke`),烟测全绿才发 formal。

### 迭代 2(2026-12-07 00:33,烟测 mnop9 三连败 → 第一现场验尸 → 两处修复 → ws3j7 重发)

- **烟测车 t-20261206232405-mnop9 三次尝试全败**。事件链:attempt-2 在 00:15:41 退出码 1(torchrun 8 rank ChildFailedError);attempt-3 同点死;停车(kill)修复。
- **第一现场(平台 pod-2 日志,rank 级 traceback)**:
  ```
  rsi.contracts.errors.ProtocolViolation: harness_plan.train_arm / harness_plan.teacher_base_bank are only
  meaningful under auxiliary_mode=sampled_teacher_gap (plan v2 §5.2) — refusing a silently miscombined legacy config
  ```
- **根因 1(配置)**:三臂机器(plan v2 §5.2 的 sampled_teacher_gap/train_arm)是后来加到 **ALFWorld** B1 配置的;我从 **WebShop** B1 模板派生,该模板没有 `training.auxiliary_mode` 键 → 默认 paired_differential,与 `train_arm: A` 组合被 service 在 startup 直接拒绝。**修复**:config 补 `auxiliary_mode: sampled_teacher_gap`;entry STAGE 4 加同名断言(把致命点前移到 torchrun 之前);本地复刻 service 守卫逻辑预检通过。
- **根因 2(烟测模式从未进舱)**:submit 包装没有 `--env` 透传,`ROUND_TRAIN_SMOKE` 从未到达 pod,entry 默认 TRAIN_SMOKE=0 → **标着 smoke 名字的 job 跑的是 formal cid**(`runs/round2_webshop9b_20261206_r1/`)。EXIT trap 打印的 cid 无 _smoke 后缀是唯一直接线索。**修复**:submit 加 `--env ROUND_TRAIN_SMOKE="$SMOKE"`(ledger probe 已证模式);失败产物归档 `runs/round2_webshop9b_20261206_r1_failed_auxmode_20261207`(内含旧配置解析的 stale launch,不可复用)。
- 修复 commit 0f2ac61;烟测 t-20261207003338-ws3j7 重发(--env 生效后 smoke-only cid)。

### 迭代 3(2026-12-07 01:01,烟测 ws3j7 succeed → arm-A 形态实质全绿 → formal 3gdau 发车)

- **烟测产物直核(不空信平台状态)**:rollout 2/2 = opt 2/2 零跳批;manifest 逐字段 = 设计身份(role B1 戳语义、**train_arm A、aux_weight 0.0、auxiliary_mode sampled_teacher_gap、student_bank 23e1b316 champion**、teacher_plain_bank 空);teacher = frozen_round_start + 空 snapshot(裸基座);**arm-A 纯度探针 uses_min_teacher = 0.0/0.0**(零老师消费,健康检查新语义生效);奖励流 mean_r 0.428 → 0.542,有限且量级正确(champion 部署 dev ~48% 语境);ckpt step_0002 + export 齐。
- **formal t-20261207010137-3gdau 发车**(21 步,8 卡 × 2 局/步 = 16 局/步,冻结调度前段;预估 ~2-8h)。
- 奖励读数语义提醒(迭代 3 记录):训练期 mean_r 是 temperature 1.0 探索性 rollout 的官方成绩均值,B0 champion 同工况 dev ≈ 0.48——训练中该值上行 = 好,但**验收只认 decision_dev 96×2 seed 配对门**,训练曲线不作判定。
- **教训**:①跨家族克隆 config 必查"机器版本"——三臂键是 ALFWorld 侧后加的,WebShop 模板停在旧世界;②平台重试会在同一个确定性错误上烧满 retry,第一现场要趁 pod 日志还在就拉(tee 的文件会被下次尝试覆写);③冒烟名字 ≠ 冒烟语义,env 透传必须显式验证(EXIT 行的 cid 是最容易的核对点)。

### 迭代 4(2026-12-07 02:20,formal 3gdau succeed → 终验实质全绿 → 验收链落盘)

- **formal 训练车 t-20261207010137-3gdau succeed**(21 步,~1h15m)。按军规穿透平台状态对真实产物终验:
  - **身份全对**:train_arm A / aux_weight 0.0 / auxiliary_mode sampled_teacher_gap / student_bank 23e1b316(champion)/ overlay e5caf6bb 纯簿记 / teacher_plain 空 / 父 63eea503 裸基座 / capability finish_clear_pending / seed 17 / batch_start 0 / role B1(戳语义)。
  - **步数 21/21** 连续零 skip,zero_signal_streak 全 0,**infra=0**,optimizer_updates_with_aux = **0×21**(arm-A 纯度),uses_min_teacher = 0.0。
  - **奖励流** 0.372 → 后段 0.53–0.76 带,末步 0.741(champion dev ≈0.48 语境;按预登记,训练曲线不作判定)。
  - **export 落盘**:export/policy_artifact.json,parent 63eea503 + adapter dedba8bd40…。
- **验收链落盘**(训练 GREEN 门已过,验收按预登记发车):
  - `scripts/run_round2_accept_webshop9b_20261207.py`(driver):R2 fresh(run_eval,R adapter env 挂载+worker 身份 = sha256(parent|adapter) 运行时计算,公式已离线对照 27B 实证 MATCH)vs R 冻结复用(身份门:bank 23e1b316/policy 63eea503/n 题/零 component_errors,逐产物);能力轴含买错率/未购率;预登记门 ≥+2.0pp 且双 seed 正向 → GREEN champion 候选。
  - `scripts/entry_round2_accept_webshop9B_8gpu_20261207_r1.sh` + `submit_…r1.sh`(desc 双 mode 压到 442/489 字节 ≤500;--env ACCEPT_MODE 透传,mnop9 教训)。
  - **离线干跑全通**:冻结 R 收集 smoke 24 行/formal 192 行 success 28.65%(与 B0 预登记基线逐位一致,零 problems);gate 机器三向(GREEN +6.25pp CI[2.08,11.46] / 贴线 2.08→GREEN / 单 seed 正→RED 双 seed 门拦截);driver import + 真实 export 运行时身份(worker 521d90aa…)。
  - 修两个自测抓到的 bug:①`run_r2_cell` 默认参数 `split=SPLIT` 在定义前求值(import 即 NameError)→ 改 None 调用时解析;②能力轴初版含 `unpurchased_finish_end_rate`(冻结 R 实测恒 0 死轴)→ 换成买错率/未购率/max_actions 收尾计数。
- 下一步:验收烟测(**t-20261207022123-rqhqv**,12 题 × 42/123,R 冻结烟测产物复用)全绿 → 验收 formal(96 × 42/123)出预登记判定。

### 迭代 5(2026-12-07 02:50,验收烟测 rqhqv succeed 链路全绿 → 形状预警记档 → formal 发车)

- **烟测车 t-20261207022123-rqhqv succeed,机器面全绿**:accept_report problems=[]、身份链端到端(R2 worker 521d90aa… = sha256(63eea503|dedba8bd) 运行时算,adapter 实跑生效)、R 冻结复用干净(24 行 identity 门全过)、驱动链/报告门/report schema 全通。n=12 判 RED 是预期(烟测只验链,formal 96 题才是判定门)。
- **能力轴形状预警(如实记档,formal 判定)**:R2 购买率 **100%**(R 66.7%)、买错率 **79.2%**(R 50%)、决策数 **5.7**(R 19.2)、veto **0**(R 46)、token/任务 **150.7**(R 841.2,5.6×省)——"早买抓部分分"形状。
- **机制核实(设计假设与实际信号不符,重要)**:collector 无 reward_fn 覆写 → 训练奖励 = `record.value` = **官方 WebShop 塑形奖励**(相似度 0-1,webshop_env.py:636;买错也拿 0.33-0.8,harsh_success 才是 ==1.0,webshop_env.py:647)。迭代 1 写的"买错/没买=0"是设计假设错误;训练 mean_r 0.74 > dev 成功 0.48 的差值就是部分分。**预登记门量的是 harsh_success(任务级 diffs 取 harsh_success 1.0/0.0),formal 会如实测出"塑形奖励是否买来部分分而牺牲买对"**——若成立,RED 形态=部分分农场(reward hacking on partial credit),这是本轮最有信息量的可能结局。
- **formal 按预登记发车**(烟测绿 → CLAUDE.md 流程直发 formal,优先级 5)。

### 迭代 6(2026-12-07 03:50,验收 formal fr7ev succeed → **判定 GREEN_champion_candidate**)

- **formal 车 t-20261207024343-fr7ev succeed(~65 分钟)**:R2 fresh 96 题×2 seed(训后模型局短,~23s/局)+ R 冻结复用零重跑;report problems=[](R2 逐产物身份门/bank/worker digest/n=96/零 component_errors/零 infra 全过)。
- **预登记主门 PASS**:
  - **R2 − R = +5.73pp**(CI [−1.04, +13.02])≥ +2.0pp ✓;
  - **双 seed 正向:s42 +7.29pp / s123 +4.17pp** ✓;
  - 28 局恢复 / 17 局退化;n_pairs=192。
  - R2 成功率 **34.38%** vs R(冻结 champion)28.65%(+5.73pp = 差值逐位吻合)。
- **能力轴(无论判定都报,如实)**:
  - **磨预算缺口消灭**:未购率 27.08% → **1.04%**(max_actions 收尾 52/192 → 2/192;veto 步 455 → **0**——模型几乎不再提议未购收尾,W1 拦截转入休眠);
  - **买错率上升**:44.27% → **64.58%**(+20.3pp)——塑形奖励"早买抓部分分"形状在轴上真实存在(迭代 5 预警被 formal 证实为部分真);
  - **但净方向为正**:新买下的 26pp 里足够多买对 → 成功率 +5.73pp。塑形部分分农场与买对净增益并存,GREEN 是"净赚"不是"治好买错";
  - **成本轴大改善**:输出 token/任务 816.6 → 157.3(**5.2×省**)、墙钟 48.9s → 23.3s(**2.1×快**)、决策数 17.74 → 5.95。
- **诚实边界**:①CI 下界 −1.04 跨 0——门是预登记的点估计+双 seed 正向,GREEN 成立,但精度边界如实注记(MDE ~2.5pp 同 B0 先例);②买错率 +20.3pp 如实入档——买对率本身没被治,是"磨预算→购买"转化净赚;③W1 veto 在部署里保留(休眠非移除)。
- **处置(按预登记)**:训后 adapter(dedba8bd,父 63eea503)+ 同 champion bank 23e1b316 + 8000 窗口不动 = **champion 候选**;是否实际切换部署身份由用户拍板(本轮不改 champion 部署配置)。

## 六、遇到的问题与解决(随线追加)

1. **(设计层,记录备查)round_manifest 的 role 戳对轮次 2 仍是 "B1"**:service 按 (init_adapter, harness_plan) 组合派生 role,与 campaign 名无关。健康断言保留 role=="B1" 并加注释说明这是戳语义——不要被名字带偏。
2. **submit 包装生成时 ENTRY 变量漏改**(还指 B1 entry):sed 只替换了 submit 自身文件名的引用串。修后 grep + test -f 双重验证。军规:克隆式生成 submit 后,必须逐行核对 `ENTRY=` 指向。
3. **config 跨家族克隆踩"机器版本"坑**(迭代 2 根因 1):train_arm/sampled_teacher_gap 三臂键只在 ALFWorld B1 配置里,WebShop B1 模板没有;派生新 config 时必须对照"承载这套机器的最新配置"而不是同名模板。
4. **烟测模式没进舱**(迭代 2 根因 2):submit 无 --env 透传时,smoke 只是 job 名字;env 必须显式 `--env KEY=$VAL` 并在 EXIT 行核对 cid 后缀。
5. **监视器 describe 语法**:`cml custom_train describe` 是位置参数 JOB_ID,不是 `--job_id` flag——用错时 describe 恒空,监视器只会 WARN 空转直到过期,永远看不见终态。
6. **能力轴必须先用真实冻结数据干跑**:验收轴初版的"未购收尾率"在冻结 R 上实测恒 0(死轴)——磨预算的真实形态是 max_actions 动作耗尽(52/192=27.1pp)。没跑过真实数据的指标定义会在 formal 报告里报 0 误导判读;干跑同时白送基线逐位核对(28.65%/44.3%/27.1% 与 B0 判定全吻合)。
7. **函数默认参数引用后面定义的模块常量 = import 即 NameError**(`split=SPLIT` 求值早于赋值);py_compile 只查语法不查名字解析——driver 类脚本必须跑一次真 import 测试,这一次就抓到了。
