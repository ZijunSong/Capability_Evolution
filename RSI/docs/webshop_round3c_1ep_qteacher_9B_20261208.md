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

## 五、迭代记录(随线追加)### 迭代 1(2026-12-08,栈落地 + 电池 → 训练 smoke 发车 + 验收栈预置)

- **训练栈**:entry/submit 由轮次 3 训练栈逐字克隆 + surgical delta(BATCHES=42、单臂 C 29833、CID_BASE=round3c1ep_webshop9b_20261208_r1、/tmp 路径改名、无 stale-cid 检查);bash -n 双绿;desc 烟 480/formal 421 ≤500。**本地 dry-run 全链绿**:per-arm 源码拷贝断言 → `prepare-launch --batches 42`(optimizer_budget: 42)→ 身份断言 PASS(arm C identity asserts PASS)。提交 5e552f1。
- **发车**:07:47:44 烟测 **t-20261208074743-cmjov** attempt 1 即中(队列有余位),监视器在位(军规㊱/㊷ 模板)。
- **验收栈预置**(训练在跑时并行建完):四格驱动 `run_round3c1ep_accept_webshop9b_20261208.py`(克隆五格驱动:CELLS 换 C1min/C1champ/M0/TR21、**TR21 adopt 源 = uaya5 episode 行 arm=='TRmin' s42/s123** + uaya5 报告钉死 worker 重门、M0 adopt 同五格 probe 重门、读数 PRUNE_COST/EPOCH_GAIN/CHAMP_MIRROR、唯一门 EPOCH_GATE);entry/submit 克隆 b1 prune 验收栈 + delta(双 export 门 42 步/21 步、uaya5 TRmin 行数门 ≥192、campaign_id eval_round3c1ep_accept_9b[_smoke]、schema webshop_round3c1ep_accept_report_v1)。
- **离线电池 8/8 绿**:驱动真 import(常量/格身份/helper 对象同一性);entry TRmin grep 门形态对真实 uaya5 产物逐字匹配(n=288,s42+s123=192);probe glob 门形态匹配(n=2);**TR21 身份链对真实 21 步 export 预验通过(worker 4ecabac29aef8b69 == uaya5 钉死值)**;报告门三态复放(formal PASS 过门/problems 非空必 FATAL/smoke 判定不进门)。
- **执行序**:训练 smoke cmjov 绿 → 训练 formal(~3h,42 步)→ 验收 smoke → 验收 formal(~4h,8 fresh 面板×96=768 episode)→ 判读 C1min−M_0 门。
- **cmjov 外杀事件(08:02,平台侧,脚本无辜)**:烟测运行 14.4 分钟,死在 dep 预检大 pip 中段(stdout 骤停在 08:00:28 的 pip --ignore-installed 行,之后仅 EXIT rc=0 line=1)。**events 定性:08:02:23 `PyTorchJobSuspended: PyTorchJob is suspended` → Killing → Deleted pod——队列侧 suspend 外杀,非脚本故障**(STAGE 2 pytest 及之后从未到达;dry-run 已证明脚本本体)。两个新形态入档:①state=stopped 时 enableRetry(policySets=[JobFailed]) **不触发**——平台只对 failed 重试,stopped 直接终态,外层重发环是唯一兜底;②"EXIT rc=0 line=1"出现在外杀时刻是 trap 在信号下的残留伪迹,**rc=0 不代表成功,必须穿透 events/logs 判真伪**(军规①同族)。处置:脚本零改动,ROUND_TRAIN_TAG=-r2 重发(重发环 600s 节奏)。
- **r2 sgjzy 同形态外杀(08:28,STAGE 1-3 全绿死在 STAGE 4 启动秒)→ 定性升级为队列级容量事件**:并行会话 ALFWorld c2/c3 同秒形态连杀 + 27B an2kz 2h33m 被杀 + 全队列 0 running 而 pending 视角 50 RUNNING=他租户占容(gang 放行后下周期收回)。**上报文档 docs/queue_suspension_incident_20261208.md 已立**(军规㊽ 全文)。兜底升级=**持续自愈环**(submit→监视→非绿 600s 自动重发 tag 递增,30 cycles),formal/验收链同构跟进。
- **✅ 烟测 srady 自愈环 cycle 3 绿(09:33:50 succeed,09:03 running 起 30 分钟完整跑穿)**:STAGE 1-3 与 cmjov/sgjzy 同路径但这次容量窗口撑住了全程;**train-health PASS: batches=2 opt=2 uses_min={0.0} 精确(reward n=2,0.409→0.656 有限上行);aux_used 每步非零(29.0/8.0,教师信号参与);export OK 父 63eea503 adapter 803e5321(smoke cid);STAGE 8 ok=True;EXIT rc=0 真绿(完整成功内容在前,与外杀伪迹 rc=0 截然不同)**。42 步 formal 路径的 prepunch(源码拷贝/prepare-launch --batches 42/身份断言/健康断言)全部验证。
- **线暂停(用户 08:35 拍板,业务部署优先)**:自愈环用户手动停(注:被停前 cycle 3 已自发跑到绿);同时拍板停掉两个旧线常驻服务释放 4 卡(voice-light-compute 2×M402 + msa-1201d-step312-8liqz TP2 FP8)。**复跑入口:/tmp/r3c1ep_smoke_selfheal.sh 已完成使命,下一步=/tmp/r3c1ep_formal_retry.sh(formal 42 步 ~3h)→ 验收栈 e075aa6(电池 8/8 绿)→ C1min−M_0 门。等用户发话。
- **✅ 用户发话发 formal(部署跑完后拍板"现在发")**:formal 自愈环在轨(submit→监视→非 succeed 600s 自动重发,tag 递增,军规㊽兜底),验收链将随 formal 绿自动跟进。

### 迭代 2(2026-12-08,formal 42 步 succeed → 验收链跟进)

- **✅ formal t-20261208094906-swmpg succeed(09:49 发车即中,09:52 开工→11:46:30,工作 ~1h54m,一次成型零重试)**。**训练健康断言全过(预登记逐条)**:batches=42 opt=42、**uses_min == {0.0} 精确**(C 臂全 epoch 不碰 min bank)、reward n=42 **first=0.428 last=0.711 全程上行无塌缩**(尾段 0.573→0.600→0.616→0.670→0.812→0.711 健康震荡)、**aux_used 42 步全非零**(6-11 每步,教师信号全程参与)、export **父 63eea503 → adapter 7cfcc03c**(42 步版身份;21 步版=47fa67e6)、role 戳/ckpt_step=42/STAGE 8 ok=True。cycle 1 即被完整放行=晨间容量事件已缓解(suspend 风暴 09:33 后未再发生)。
- **验收自愈链已挂上**(bymp2husg:验收 smoke → 绿后自动验收 formal ~4h);判读点=四格 C1min−M_0 ≥ +2.0pp(42/123 双 seed 正)→ PASS_1ep_internalized_prunable;读数 PRUNE_COST(21 步版=精确零)/EPOCH_GAIN(vs TR21 47fa67e6 半长对照)/CHAMP_MIRROR。
- **✅ 验收烟测 t-20261208114659-jeuvb succeed(11:47 发车→12:23,36 分钟)**:报告 problems=[]、verdict=SMOKE_STACK_ONLY;**身份链在真实链路闭合——C1_worker e522c4f0a0e8810d(=42 步 adapter 7cfcc03c 的 worker)、TR21_worker 4ecabac2…与 uaya5 钉死值逐字吻合**;veto 形状对(训后格 C1min/C1champ/TR21 全 0 / M_0=26 W1 活体)。包装链脚本的 local JID 作用域 bug 误报 SMOKE_NEVER_GREEN(烟测本体无过;军规:自愈包装脚本的函数回传值必须走全局变量并实测),修复后直发验收 formal。

### 迭代 3(2026-12-08,final_test 读数栈落地 → 链路自动化)

- **final_test 读数栈 §六 全栈落地**(驱动/entry/submit 三件 + battery):**离线电池全绿**——worker 身份对真实 42 步 export 重算(e522c4f0/父 63eea503)、helper 对象同一性、冻结基线 1500 行逐门(500/seed × bank 23e1b316/零 component_errors)、报告门三态复放(positive PASS/problems fail-closed/schema fail-closed)。**电池抓出一个真 FATAL bug**:entry 报告门对冻结格直取 `s['success_rate']`,而驱动产出的 M0_final_frozen 格只有 n3/per_seed/note 三键——真车跑到门必崩;修复=冻结节渲染走 `[frozen]` 分支。另修两处静默 replace 漏改的 step 标记行(delta 编辑链军规:replace 不报错,改后必须 grep 回验)。
- **提交 f2a8128**(4 文件,574 行)。
- **链路自动化自愈环在轨**(smoke→等 yiwnu 绿→formal 三段式):烟测 **t-20261208143128-oznfl** 14:31 发车(12 题 × seed 42,同 formal manifest);yiwnu 绿前 formal 不发(预登记顺序:门在 yiwnu)。yiwnu 判读在轨(12:24 起,预计 ~15:00-15:30)。

### 迭代 4(2026-12-08,验收 formal yiwnu succeed → 判读收口)

- **✅ 验收 formal t-20261208122422-yiwnu succeed(12:24 发车→14:54:57,~2.5h,零重试)**:problems=[]、verdict=**PASS_1ep_internalized_prunable**(按预登记唯一门)。
- **四格终表**(decision_dev 96 题 × seeds 42/123/2024,mean±std):
  | 格 | 身份 | 成功率 | per-seed | veto |
  |---|---|---|---|---|
  | **C1min(主格)** | 42 步 7cfcc03c + 空 bank | **34.03%±1.59** | 34.38/32.29/35.42 | 0 |
  | C1champ | 42 步 + champion | 34.03%±1.59(与 C1min 逐位同) | 同上 | 3 |
  | M_0 | 基座 + champion | 26.74%±3.35 | 29.17/28.12/22.92 | 673 |
  | TR21(对照) | 21 步 47fa67e6 + 空 bank | 34.72%±8.48 | 38.54/40.62/25.00 | 0 |
- **唯一门 EPOCH_GATE:C1min−M_0 = +4.69pp CI[−1.56,+11.46],per-seed +5.21/+4.17 双正,点估计 ≥+2.0pp → PASS**。诚实边界:**贴线过门形态**——CI 下界微跨 0(−1.56),弱于 21 步版 uaya5 的决定性(+10.94pp CI[+4.17,+18.23] 下界>0)。内化成立但本面板上置信度降级。
- **三读数(预登记无门)**:
  1. **PRUNE_COST = 精确零**(0pp CI[0,0],192/192 零翻转)——**完整 epoch 版同样不需要 bank**(与 21 步版结论复制;C1champ 与 C1min 三 seed 逐位同分)。
  2. **EPOCH_GAIN = −6.25pp CI[−13.54,+1.04],per-seed −4.17/−8.33 双负——epoch 加倍不增益且方向为净伤**:21 步版本在 42/123 更强(38.54/40.62 vs 34.38/32.29),但 seed 2024 崩(25.00,故 std ±8.48);42 步版本低一点但三 seed 紧密(±1.59)。**两个候选形态互补:TR21=高点估计高方差 / C1min=略低但稳**;CI 上界 +1.04 跨 0=方向性非决定性。
  3. CHAMP_MIRROR = +4.69pp(=门同值,剪除代价为零的直接推论)。
- **能力轴(C1min vs M_0)**:购买率 98.61% vs 71.88%、**磨预算缺口消灭**(未购 1.39% vs 28.12%)、买错率 64.58% vs 45.14%(round-2 形态复现,如实入档)、决策 6.17 vs 17.97 步、token/题 259.5 vs 866.9(3.3× 省)、veto 训后格 0/3 vs 基座 673(**RL 训后 bank 不承重跨训练长度成立**)。
- **科学结论**:①完整 epoch q-teacher 训练依然内化成立(过门)且剪除部署零代价——但**贴线**;②**剂量单调性不存在:1 epoch 不优于半 epoch**(配对净伤 −6.25pp,方向性);③教师信号在 21 步剂量上已接近饱和/过剂量迹象,与 ALFWorld 1ep 线"内化>运行时挂 harness"的步数经济性同向。**champion 候选维持 47fa67e6(21 步)不因本次而换;42 步 7cfcc03c 作为"更稳形态"候选入档,部署=用户拍板。**
- final_test 读数链自动化在轨:oznfl 烟测 14:34 enqueued(排队中);yiwnu 绿后自愈环将自动发 ft formal(500×3,~2.7h),配对读数 vs 冻结 M_0_final 22.93±0.95。

### 迭代 5(2026-12-08,final_test 训后读数 formal succeed → 全线收口)

- **✅ ft 烟测 t-20261208143128-oznfl succeed(14:31 发车→16:10:46,30 分钟,排队 66 分钟)**:problems=[]、身份链真链闭合(worker e522c4f0/父 63eea503/adapter 7cfcc03c)、bank 1beba6d6、verdict=SMOKE_STACK_ONLY。
- **✅ ft formal t-20261208161047-qa1qg succeed(16:10 烟测绿后自愈环 1 秒内直发,排队 1h42m,17:56 开工→19:59:34,工作 ~2h04m)**:problems=[]、全部硬门过(n==500×3/worker 重算/bank/component_errors=0/任务集与冻结基线逐位一致)、verdict=**FINALTEST_READOUT_ONLY**(预登记无统计门)。
- **C1min_final 终表(final_test 500 题 × seeds 42/123/2024,42 步 adapter 7cfcc03c + 空 bank 剪除部署形态)**:
  - **成功率 26.67%±0.76**(25.80/27.20/27.00,三 seed 紧密——500 题稳定化,与 ztttj std 0.95 同形态)
  - 能力轴:购买率 97.2%、**买错率 70.53%**(decision_dev 64.58%→final 70.53%,更高)、**未购 2.8%**(磨预算缺口在最终面板同样消灭)、决策 5.91 步/题、veto 0、token 247.9/题(3.5× 省 vs 基座 866.9)
- **配对读数(任务级 10k bootstrap,冻结 P2 仪器 seed 20261205;训前对照 = ztttj 冻结行 adopt,不重烧)**:
  - **GAIN_VS_M0_FINAL(42/123):+3.2pp CI[+0.3,+6.2]**,per-seed +3.2/+3.2 双正(1000 对)
  - **GAIN_VS_M0_FINAL_3seed:+3.73pp CI[+1.27,+6.2]**,per-seed +3.2/+3.2/+4.8 **三 seed 全正、CI 下界>0**(1500 对)
  - 训前基线 22.93±0.95(22.60/24.00/22.20)→ 训后 26.67±0.76:**内化增益在最终面板的直接读数为正,且比 decision_dev 的贴线过门(+4.69 CI[−1.56,+11.46])置信度更好**
- **跨 split 汇总**(round3c 1ep 42 步 q-teacher 学生的完整画像):
  | 口径 | C1min(训后剪除) | M_0(训前) | 配对差 |
  |---|---|---|---|
  | decision_dev 96×3 | 34.03%±1.59 | 26.74%±3.35 | +4.69pp CI[−1.56,+11.46](门 PASS 贴线) |
  | **final_test 500×3** | **26.67%±0.76** | **22.93%±0.95** | **+3.73pp CI[+1.27,+6.2](三 seed 全正 CI>0)** |
- **线收口**:训练绿(swmpg 42 步 → 7cfcc03c)→ 验收 PASS_1ep_internalized_prunable(贴线)→ final_test 读数正(CI>0)→ **完整证据链闭合**。科学结论汇总:①1 epoch 内化成立但剂量不增益(EPOCH_GAIN −6.25pp 双 seed 负,21 步 47fa67e6 点估计更高);②剪除代价精确零跨训练长度成立(bank 不承重);③买错率是遗留主缺口(dev 64.58%/final 70.53%,较训前恶化——与轮次 2/3 逐版一致,"买对净赚"与"买错恶化"并存);④磨预算缺口 28%→2.8% 持续压制在低位。**champion 候选维持 47fa67e6(21 步,decision_dev 决定性 +10.94pp);7cfcc03c(42 步)作为"更稳形态+final_test 口径读数"候选入档。部署切换 = 用户拍板。**

## 六、final_test 训后读数补测(预登记,2026-12-08 用户拍板,先于任何运行写入)

**起因**:用户问"student after training 在 final test 上的测评正在跑是吗?"——核实:在跑的 yiwnu 是 decision_dev 验收面板,final_test 上只有训前基线(ztttj:M_0 22.93±0.95 / E_full 11.80±0.92)。用户拍板补 C1min(主格)。

**面板(单格,final_test 500 题 × seeds {42,123,2024},全 fresh——该 adapter 在 final_test 无任何可 adopt 产物)**:

| 格 | 身份 | seeds | 说明 |
|---|---|---|---|
| **C1min_final** | 42 步 adapter 7cfcc03c(worker e522c4f0a0e8810d)+ minimal 空 bank 1beba6d6 | 42/123/2024 全 fresh | 剪除部署形态在最终面板的读数 |

**判定规则(预登记)**:
- **无统计门**:verdict = `FINALTEST_READOUT_ONLY`。decision_dev 的门在 yiwnu;final_test 定位=最终产物评测口径的直接读数。
- **读数(任务级配对 10k bootstrap,冻结 P2 仪器 seed 20261205)**:C1min_final − M_0_final(ztttj 冻结行 adopt:episode_baseline.jsonl arm=='M0_final',身份重门 bank 23e1b316/500 行/seed/component_errors=0),seeds 42/123 与 3-seed 两口径——**训前对照不重烧,直接配对今天凌晨的冻结基线**;学生训后超 22.93% 即为内化增益在最终面板上的直接读数。
- **硬门(身份/完整性,非统计)**:formal n==500/面板;policy == worker e522c4f0a0e8810d(C1EP export 重算,drift 即 FATAL);bank digest 1beba6d6;component_errors=0;C1min_final 与冻结 M_0_final 任务集逐位一致(配对前提);problems=[]。
- smoke(12 题 × seed 42,final_test manifest 同 ztttj 裁剪路径)仅验栈,不做冻结配对(12≠500 任务集必然不等)。

**落点**:`scripts/run_round3c1ep_finaltest_webshop9b_20261208.py`(单格驱动,冻结基线配对读数)+ entry/submit(克隆 ztttj 栈换格身份)。执行序:验收面板 yiwnu 绿后自动发(smoke→formal)。
