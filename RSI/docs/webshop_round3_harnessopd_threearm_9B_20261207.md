# WebShop 9B 轮次 3 HarnessOPD 三臂对比(round3_webshop9b_20261207)实验记录

**开线日期:2026-12-07。用户判词:"outcome能力训练有效,那我们HarnessOPD训练肯定也有效呀"→ 用户拍板 B+C 双臂对比方案。**

**这条线是什么/不是什么**:
- **是**:在轮次 2(纯 outcome,已 GREEN +5.73pp)之上,测**教师信号(HarnessOPD aux 通道)能否在 outcome 之上再加增益**——三臂机器(ALFWorld 9B/27B formal 实证同款)搬到 WebShop 9B,A/B/C 三臂对比。
- **不是**:不是重跑 A 臂(轮次 2 就是 A 臂,验收数据直接复用);不是内化训练(B1 内化三路径仍按探针判死;本轮部署恒为 champion bank 23e1b316 + 8000 窗口不动)。

---

## 一、这条线要解决什么问题(白话)

轮次 2 证明了:champion 部署条件内纯 outcome RL 有效(+5.73pp 双 seed 正向)。但它留了一个尾巴:**买错率反而恶化**(44%→65%)——官方奖励是相似度塑形的,买错商品也拿 0.33-0.8 部分分,模型学会了"早买抓部分分"。

**HarnessOPD 教师信号恰好是可能治这个的工具**:老师(冻基座+overlay 提示)在训练时对每个决策给信号,知道"什么是对的买",不依赖那个会被部分分钻空子的塑形奖励。ALFWorld 先例:三臂 HarnessOPD 训练双模型双轴全胜 Only-RL,且"内化>运行时挂 harness"。

**要测的假设**:教师信号通道(aux loss)在 WebShop 9B 上是否在纯 outcome 之上带来额外增益。**诚实边界**:9B 的三台探针(W1/W2/提示校准)判死的是"运行时提示干预净值",不是"训练信号价值"——机制不同,探针 RED 不预言训练 RED;但也没证明训练 GREEN,所以这是**待测假设,不是推论**。另一个诚实点:9B 的老师是弱老师(裸基座+overlay,其提示在 champion 状态上净值恰好为 0)——aux 信号可能带噪声。这正是对比实验要量的东西。

## 二、固定身份(逐项核实过)

- **三臂定义(plan v2 §5.2,ALFWorld 三臂 formal 实证同款)**:
  - **A 臂 = 轮次 2(已有,不重跑)**:train_arm A、aux_weight 0.0、纯 outcome;验收 = runs/eval_round2_accept_9b_formal(+5.73pp GREEN)。
  - **B 臂(min-teacher gap)**:train_arm B、**aux_weight 0.01**、消费 PLAIN 视图;身份探针 uses_min_teacher == **{1.0}**。
  - **C 臂(q-teacher gap)**:train_arm C、**aux_weight 0.01**、消费 GUIDED/q 视图;身份探针 uses_min_teacher == **{0.0}**。
- **部署条件三臂严格同一致**:student_bank = round_b0_w1_only(**23e1b316 champion**,W1 veto 在环,"在哪个战场训练就在哪个战场打仗");teacher_overlay_bank = round_b1_overlay(e5caf6bb);teacher = frozen_round_start 裸基座(空快照);**teacher_plain_bank 不设**。
- 共同超参(与轮次 2 逐字段一致,唯一 diff = train_arm/aux_weight):lr 1e-5、8 卡 × 2 局/步 = 16 局/步、21 步(batch_start 0)、seed 17、pair-seed-17、官方 outcome 奖励、aux_capability_gated true、skip_globally_zero_signal + 连续 3 零信号批停训。
- runtime 与部署逐字段一致(max_chars 8000 / max_actions 30 / max_new_tokens 512 / temperature 1.0 / react_zero_shot_v1)。
- schedule = 冻结 42 批调度前段(batch_start 0,21 步)——**与轮次 2 同一批窗口**,A/B/C 严格可比(同批同种子)。
- service 契约(service.py:324-341):train_arm ∈ {A,B,C} 仅在 sampled_teacher_gap 下合法;A ⇒ aux=0.0;**B/C ⇒ aux>0.0**(违反即 ProtocolViolation)。entry 按 ALFWorld 模式先做 per-arm 源拷贝替换(campaign_id/train_arm/aux_weight/dump 目录),再 prepare-launch,再逐字段断言。

## 三、判定规则(预登记,先于任何运行)

**训练阶段健康门(每臂)**:opt==21 硬断言(跳批不许凑步数)、臂身份 stamp(train_arm/aux 0.01/auxiliary_mode/teacher_plain 空)、uses_min 精确 == 预期值(B={1.0}/C={0.0},混值=launch 身份漂移即 FATAL)、aux funnel 键在场、奖励流有限、infra=0。烟测(2 步)全绿才发 formal。

**验收阶段(每臂单独 stage-gated,训练 GREEN 后发车)**:
- 面板:decision_dev 96 题 × seeds 42/123,bank=23e1b316 不变,训后 adapter vs 冻结 R(B0 formal 产物复用,复用合法性已核:评测链零 diff)。
- **主门(与轮次 2 同款预登记)**:X−R ≥ +2.0pp 任务级配对 10k bootstrap(种子 20261205)且双 seed 正向 → X 为 GREEN champion 候选。
- **科学读数(无门,如实报 CI)**:**X−A 配对差**(A = 轮次 2 formal 验收产物,同面板同种子)——回答"HarnessOPD 教师信号是否在 outcome 之上加增益"这一用户假设;以及能力轴(买错率是否被教师信号压回、磨预算、决策数、token)。
- 多重比较诚实注记:主门按臂独立预登记(与轮次 2 同款);X−A 是探索性读数不设门,防三两两比较的假阳性。
- 训练期 mean_r 不作判定(与轮次 2 同规)。

## 四、实现落点

| 文件 | 作用 |
|---|---|
| `configs/round_20261202/webshop_9b_round3.yaml` | 冻结模板(round-2 config 克隆 + train_arm: ROUND_TRAIN_ARM 占位/aux 0.01/cid/dump 目录/round_id) |
| `scripts/entry_round3_train_webshop9B_8gpu_20261207_r1.sh` | 单 car 顺序双臂(B→C)训练入口(round-2 entry 骨架 + ALFWorld train_arm() 替换/健康块) |
| `scripts/submit_round3_train_webshop9B_8gpu_20261207_r1.sh` | 提交包装(--env ROUND_TRAIN_SMOKE,retry 5,desc≤500) |
| 验收驱动 | 轮次 2 driver 参数化(--export/--label),X−A 对比器离线读 episode_accept.jsonl |

## 五、迭代记录(时间线)

### 迭代 1(2026-12-07 04:1x,设计 + 实现 + 本地验证)

- 用户判词 + B+C 方案拍板;三臂契约从 service.py 逐行核(B/C ⇒ aux>0);ALFWorld 三臂 entry/config/健康块全部读取为底版。
- round-3 模板 config、单 car 双臂 entry、submit 三件落盘;本地 dry-run(替换 + prepare-launch + 断言双臂模拟)待跑。
- 烟测计划:ROUND_TRAIN_SMOKE=1(双臂各 2 步,smoke-only cid `round3_webshop9b_20261207_r1_smoke_armB/_armC`),全绿发 formal。

## 六、遇到的问题与解决(随线追加)

(随线追加)

### 迭代 2(2026-12-07 08:0x,烟测首跑 45 秒即死 + 修复;验收驱动参数化)

- **首发烟测 t-20261207080216-kxmhz 45 秒即死**(pod 08:06:07 起、08:06:51 亡,零 run 目录)。死因不在新机器:entry 把 import yaml 的模板自检 heredoc 放在了 STAGE 1 之前,而**基座 pod 镜像的 python3 没有 PyYAML——只有 dep 链(_deps_webshop_chain.sh:22)负责安装**。轮次 2 的第一个 yaml import 在 STAGE 1 之后,所以从未踩雷;对照组证据:round-2 smoke ws3j7 00:45 同镜像 `import yaml` 成功(在 dep 链之后)。
- 修复:模板自检 yaml heredoc 移到 STAGE 1 之后(preflight 只留 grep 检查);bash -n + 4/4 臂形 dry-run 重验全绿(替换→真 prepare-launch→身份断言→真 service 门 _resolve_round_plan,plan 逐键复核:arm/student 23e1b316/overlay e5caf6bb/plain None/capability finish_clear_pending)。
- **教训 1(军规㊶ 全线入册):新增 entry 时所有 import yaml 的 python 块必须排在 dep 链之后**;"本地 dry-run 能跑"≠"pod 能跑"——pod 基座 python 缺 PyYAML,本地验证要在无 yaml 环境复演一遍才算数(本地 python 恰好有 yaml,所以首跑前没拦住)。
- 同期:轮次 2 验收驱动参数化完成(--export/--label/--a-rows/--a-label,默认值逐字节复现轮次 2 调用),X−A 对比器离线金测全绿:轮次 2 formal 384 行回喂 → summary 轴逐位复现(34.38/64.58/1.04 vs 28.65/44.27/27.08)、X−R 金测 +5.73pp CI[−1.04,13.02] per-seed +7.29/+4.17 逐位复现、自配对 0.00pp CI[0,0]。

### 迭代 3(2026-12-07 08:56,烟测实质全绿双臂 → formal 发车)

- **烟测 r2 t-ttt8e succeed(08:19→08:55,~37 分钟)双臂实质全绿**:
  - 臂 B(08:31 identity asserts PASS → 08:44 训毕 rc=0 → health PASS):**uses_min={1.0} 精确命中**(真实消费 PLAIN 视图)、opt=2/2、aux updates 2/2、aux funnel 全活(trigger 310→193/views_differ 264→144/nonzero_pairs 264→144)、reward 0.391→0.589、manifest 逐字段对(role B1/aux 0.01/student 23e1b316/teacher_plain 空)、export parent 63eea503 adapter a22417fc。
  - 臂 C(08:45 identity asserts PASS → 08:55 训毕 rc=0 → health PASS):**uses_min={0.0} 精确命中**(真实消费 GUIDED 视图)、opt=2/2、aux updates 2/2(aux_dec 270→149)、reward 0.409→0.653、manifest 逐字段对、export parent 63eea503 adapter 15a8dc2a。
  - 两臂身份探针互斥且各自精确命中 = launch 身份链端到端实证(每臂的消费视图与设计完全一致,无漂移)。
- **formal t-20261207085624-zaifk 发车(08:56)**:B→C 各 21 步、冻结窗口(batch_start 0/seed 17)与轮次 2 批批可比、champion bank 23e1b316 在环;ETA ~4h。判读分支照预登记(§三):双臂训毕各自终验(opt==21/uses_min 精确/aux 戳/父 63eea503)→ 全绿发验收烟测(双臂 12 题×冻结 R 烟测复用)→ formal 验收(X−R≥+2.0pp 双 seed 正=该臂 GREEN 候选;X−A=探索读数)。

### 迭代 4(2026-12-07 10:50,formal 双臂训练收口全绿 → 验收烟测发车)

- **formal t-zaifk succeed(08:56→10:48,1h52m)双臂实质全绿,逐项核验通过**:
  - 臂 B:opt=21/21、**aux_updates 1→21 全步非零**(教师信号每步参与)、uses_min 全 21 行精确 {1.0}、奖励 0.372→末 0.682 无塌缩、infra 0/零跳批/零信号连击 0、manifest 逐字段对、export 父 63eea503 adapter dd2a793f。
  - 臂 C:opt=21/21、aux_updates 1→21 全步非零、uses_min 全 21 行精确 {0.0}、奖励 0.409→末 0.708 无塌缩、infra 0/零跳批、manifest 逐字段对、export 父 63eea503 adapter 47fa67e6。
  - 双臂身份探针全程互斥精确命中(21 步零混值)——训练期 launch 身份链全程无漂移。
- **验收烟测 t-20261207105009-kkakd 发车(10:50)**:双臂 B→C 各 12 题×seed 42/123,champion bank 23e1b316 冻结复用 + identity 门;判读=n 仅验栈(problems=[]/身份链/驱动链),X−A 读数 smoke 不跑。全绿发 formal 验收(96 题,X−R≥+2.0pp 双 seed 正=该臂 GREEN 门;X−A 探索读数)。

### 迭代 5(2026-12-07 11:1x,验收烟测 attempt-0 双臂面板全绿 + 入口收尾段 NameError 死因闭环 → 直发 formal)

- **验收烟测 t-kkakd attempt-0(10:50→11:20)双臂 driver 全面板跑完、产物完整落盘**:臂 B X−R=+16.67pp CI[4.17,29.17] 双 seed 同、problems=[]、身份链绿、报告门断言本地回放全过;臂 C X−R=+8.33pp CI[0.0,20.83] 双 seed 同、problems=[]、门断言回放全过(smoke n=12 仅验栈,判定字段无门)。
- **attempt-0 死于面板之后的收尾汇总 heredoc(非科学路径)**:f-string 里 `{ACCEPT_MODE}` 在无引号 heredoc 中 bash 不替换(无 $ 前缀)→python NameError→set -e 杀车;平台 retry 起 attempt-1(注定同死,入口已随 submit 固化)→ **主动 kill 止损,不烧重试环**。本地逐字复现 NameError 定罪 + per-arm 门回放全过(死亡点唯一性证明)。
- **修复**:汇总 heredoc 改引号形态 + mode 走 argv(整类免疫);bash -n + 真 attempt-0 报告回放全绿("arm B: GREEN_champion_candidate (16.67pp vs R)" / "arm C: ... (8.33pp vs R)") + 全入口无引号 heredoc 类扫描 CLEAN。
- **军规㊸(heredoc 双重解释器)**:无引号 heredoc 里 f-string 的 `{VAR}`(无 $ 前缀)bash 不替换、python 求值→NameError;`$VAR` 与 `{VAR}` 在 heredoc 里是两个解释器的两种变量,新写 heredoc 后必须本地以相同形态复跑一遍。对照:训练 entry 的 STAGE 8 汇总(fmdlx 克隆)无此病、两次 formal 实证跑通。
- **处置:按预登记直发 formal 验收**——smoke 的预登记内容(problems=[]/身份链/驱动链/门)已由 attempt-0 产物实达,死亡行是门后修饰段且已本地回放修复;重跑 smoke 只烧 ~1.5h 队列零信息增益。formal=双臂各 96 题×seed 42/123,X−R≥+2.0pp 双 seed 正=该臂 GREEN 门;X−A(vs 轮次 2 臂 A 行 384 行)=探索读数如实报 CI。

### 迭代 6(2026-12-07 12:3x,formal 验收 o9mjg succeed 48 分钟双臂收口 → 三臂终表)

- **formal t-20261207113036-o9mjg succeed(11:30:42→12:18,runTime 2867s,远快于 9h 预估——7 并发 panel 下 192 局/臂仅 ~24 分钟)**:双臂 problems=[]、worker digest 离线重算 MATCH(B=dd2a793f/C=47fa67e6)、冻结 R 复用行逐位=B0 基线(28.65%/44.27%,双臂一致)、X−A 探索读数如期注入(384 行 A 源)。
- **三臂终表(decision_dev 96 题 × seed 42/123,n=192/臂)**:

| 臂 | 成功率 | X−R(主门) | X−A(vs 轮次2,探索) | 买错率 | 未购(磨) | 购买率 | 决策数 | token/题 |
|---|---|---|---|---|---|---|---|---|
| R(冻结 B0) | 28.65% | — | — | 44.27% | 27.08% | 72.92% | 17.74 | 816.6 |
| A(轮次2 纯outcome) | 34.38% | +5.73pp CI[−1.04,+13.02] 双seed正 | — | 64.58% | 1.04% | 98.96% | 5.95 | (不复用) |
| B(min-teacher) | 31.25% | **+2.60pp CI[−4.69,+9.90] 双seed正(+2.08/+3.12)=GREEN** | **−3.12pp CI[−10.42,+3.65] 双seed负** | 67.19% | 1.56% | 98.44% | 7.67 | 199.9 |
| C(q-teacher) | **39.58%** | **+10.94pp CI[+4.17,+18.23] 双seed正(+9.38/+12.50)=GREEN,下界>0 决定性** | **+5.21pp CI[−1.04,+11.46] 双seed正(+2.08/+8.33)** | **53.65%** | 6.77% | 93.23% | 9.42 | 249.2 |

- **判定(按预登记)**:双臂 X−R 均过门 → **两臂 GREEN_champion_candidate**。但科学读数分岔决定性:**B−A=−3.12pp 双 seed 负**(min-teacher 信号在 outcome 之上是净伤:成功率低于纯 outcome、买错恶化到 67.19%);**C−A=+5.21pp 双 seed 正**(q-teacher 信号在 outcome 之上净赚)——**回答用户假设:教师信号有效,但形态选择性:q-gap(GUIDED 视图)有效,min-gap(PLAIN 视图)无效**。且 C 把轮次 2 的买错恶化(64.58%)压回 53.65%(−11pp)同时成功率反升——教师信号"治买错"假设在 C 臂成立,B 臂反向。
- **C 臂与轮次 2 A 臂的判定强度差**:A 的 +5.73pp CI 下界跨 0(−1.04);C 的 +10.94pp **CI[+4.17,+18.23] 下界不跨 0**——同为 GREEN,C 是本线首个决定性强度的判定。
- **成本轴**:C vs R 快 2.0×(24.3s vs 48.9s wall/题)、省 3.3× token(249 vs 817);veto 全训臂 0-1 步(W1 休眠保持)。
- **诚实边界**:①B 臂 GREEN 是贴线过门(+2.60pp,CI 下界 −4.69 跨 0)——过门=预登记规则如实执行,但"贴线 GREEN+对 A 净负"两个事实都要报;②C−A 是探索读数无门(CI 下界 −1.04 微跨 0,双 seed 正);③C 的未购 6.77% 高于 A 的 1.04%(保留少量磨预算,C 用更多决策步换成功率)。多重比较纪律:X−A 无门,X−C/X−B 两两比较不另设门。
- **部署处置**:champion 候选=C 臂 adapter **47fa67e6**+同 bank 23e1b316+8000 窗口不动(换/不换=用户拍板;A 臂 dedba8bd 候选被 C 全面压制:成功率 −5.21pp、买错 +11pp)。
- **军规㊱重犯教训(监视器)**:o9mjg 监视器 grep `"status"` → describe 里根本没有该键(正确键=`"state"`,军规㊱原文)→ 连续 6 次空读假警报;job 实际 48 分钟就 succeed 了。监视器模板必须从军规㊱原文复制,不许凭记忆重写。
