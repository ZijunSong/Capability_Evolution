# ALFWorld 1 epoch 三臂对照（9B + 27B 双模型，2026-11-30，用户指令）

> 白话版：自进化 Harness 的"运行时挂 bank"在两个模型上都确认有效（9B 配对
> 面板 +45.83pp、27B +12.5pp，都是正式产物）。用户据此拍板：把"把 harness
> 能力练进权重"的三种训练方式（HarnessOPD 双信号 / Only-OPD 只用老师打分 /
> Only-RL 只用成败）在 9B 和 27B 上各训一个完整 epoch，三个臂并行，直接看
> 全预算下的最终成绩。这等于把此前"10 batch 筛选尺度"的收线升级为"42 batch
> 全预算"的重考——筛选门挡住的是"便宜先看一眼"，本实验是用户直接下令的全量
> 考试（用户有权推翻 §6.1 筛选门）。

## 目的

1. **修复后的代码在 1 epoch 全预算下，三种信号组合谁最强？** 旧代码时代的
   正式矩阵（T3am 53.49 / Only-OPD 28.85 / Only-RL 66.67，134 题 final_test）
   是在"老师走错前缀、信号全是噪声"的坏代码下测的；P0-P2 修复 + 确定性栈
   之后只做过 10 batch 筛选（四次判定全 RED），从未在 42 batch 全预算下考过。
2. **27B 的训练内化从未发生**——27B T3am 烟测（r7 vcqij）暴露了 veto bank
   信号通道死 + outcome 塌零两个问题后正式训练被阻断直到方向收线。本次用
   修复包（转换版 guidance bank + lr 2e-6）首次把 27B 训完。
3. 双模型交叉印证：9B 上 Only-RL > 双信号的结论是否在 27B 上复现。

## 臂设计（两个模型完全同构，唯二差异=模型与学习率）

| 臂 | outcome 项 | 老师项 | 配置键 |
|---|---|---|---|
| HarnessOPD（双信号） | 开（official，alpha_adv 0.05） | 开，λ=0.01 | `outcome_advantage: official` + `aux_weight: 0.01` + bank |
| Only-OPD（只用老师打分） | 关 | 开，λ=0.01 | `outcome_advantage: zero` + `aux_weight: 0.01` + bank |
| Only-RL（只用成败） | 开（official，alpha_adv 0.05） | 关 | `outcome_advantage: official` + `aux_weight: 0.0` |

**冻结的设计决定（发车前写死）**：

1. **λ=0.01**（不是旧矩阵的 alpha_adv=0.05 剂量）：修复后代码的筛选实验已
   正式确立 0.05 有害（−5.21pp）、0.01 是唯一正剂量（+6.25pp）。跑一个已知
   有害的剂量会浪费这次全预算考试。旧矩阵可比性靠的是"三臂同代码同 seed 同
   评测"的内部对照，不是剂量本身。
2. **Only-OPD 必须带 `aux_skip_zero_outcome_batches: false`**：该键的跳过
   判据用的是 raw reward 方差（service.py:770），outcome=zero 臂的整批同奖励
   局会误跳老师项——Only-OPD 语义要求老师项无条件生效。
3. **42 rollout batches = 1 epoch**（与旧矩阵"三臂 step 数严格同为 42"对齐）；
   `target_optimizer_steps: 42` 同步设。
4. **训练 seed 17**（`actor_seed_namespace: pair-seed-17`，P1 配对纪律）；
   **评测 134 题 final_test × seeds 42/123/2024、minimal harness、不挂 bank**
   ——与旧矩阵完全同口径（"训练后模型单独考"）。
5. **27B 特有**：lr **2e-6**（r7 烟测 outcome 塌零的工程默认修复）；bank 用
   **转换版 guidance bank `banks/alfworld_bank_adv_v1_27b`**（champion veto
   bank 在训练口径 d_bank≡0 结构性死，r7 军规：训练信号必须在消费端口径非零）；
   **16 卡 = 2 节点 × 8 卡**（用户指令；CloudML 注入 MASTER_ADDR/NODE_RANK，
   torchrun 显式传参——TRIM 线 4node/8node RL DDP 实证过的平台机制）。
   9B 臂 lr 5e-6（本线全程实证无塌零）。
6. **训后必查 d_bank 非零**（信号臂）——r7 军规：succeed≠信号真的在训。
7. 评测协议 = 训练后评测现役模板（`entry_trained_eval_alfworld_9B_8gpu_*`）：
   运行时构造 eval 配置（基座 `configs/rsi_alfworld_react_{9b,27b 对应版}`）+
   绝对路径 split_manifest（e1_alfworld_v2_confirm.json 的 final_test=134）+
   RSI_POLICY_ADAPTER 注入 + per-seed `rsi.cli eval --harness minimal --split
   final_test` + 汇总 trained_eval_summary.json。
8. **27B 的 1 epoch = 42 步 × 每步 16 局，靠 `episodes_per_rank_per_step: 1`
   保持**：9B 是 8 卡 × 每卡 2 局 = 16 局/步；27B 16 卡若沿用每卡 2 局会变成
   32 局/步（batch 翻倍，步数语义就变了），所以 27B 每卡 1 局。这与并行会话
   WebShop 27B 16 卡线的独立推导完全一致（"episodes_per_rank=1 保持全局 16
   episodes/步与 8 卡 formal 配方一致"），两条线互为印证。`batch_episodes`
   是惰性键（代码无消费者），真正被读的是 `episodes_per_rank_per_step`
   （service.py:359）。
9. **42 步有效性 = `optimizer_steps_done == 42` 断言**（不只看 rollout 批数）：
   训练循环里被跳过的 batch 也会消耗 rollout 预算（service.py:560-573），所以
   健康门必须数"真实参数更新次数"。入口脚本内置此断言。
10. **Only-OPD 臂三重安全验证**（发车前逐条核对过代码）：①跳步看门狗
    `zero_net_signal` 的绝对信号计算包含老师行（joint.py:150），bank 有信号就
    不跳步；②fnw20 零奖励看门狗判据是 raw reward 均值 ≤0（service.py:452），
    与 outcome 模式无关，三臂通用；③跳过开关本身已显式关（第 2 条）。
    Only-RL 臂 d_bank 结构零断言（aux_weight=0 + banks/empty，入口脚本内置）。

## 判定（预注册，发车前冻结）

- **主判定**：每个模型内部三臂对照（同 seed 同 134 题同 harness，3 seed 均值
  ± 样本标准差）。9B 臂与旧矩阵并列读（修复是否改变结论：Only-RL 是否仍然
  最强、双信号是否仍被压制）；27B 臂为首次基线（无旧值可比）。
- **训练健康门（非成绩门）**：信号臂 d_bank 非零行数 >0；奖励不塌零（连续
  3 批全零由 `stop_after_zero_signal_batches: 3` 看门狗止损）；27B 无 OOM。
- 不设 §6.1 三门（本实验是全预算对照考试，不是筛选）；**不做门禁翻案**：
  若 Only-RL 仍最强，结论如实记录（与筛选尺度的家族分解证据互相印证）。
- 全部产物落 `runs/harnessopd_adv_alfworld_1ep{9b,27b}_<arm>_r1/` 与
  `runs/eval_1ep_threearm_<model>_<arm>/`；不碰既往任何 verdict/产物。

## 预算（desc 用）

| 作业 | 卡数 | 预估 | 构成 |
|---|---|---|---|
| 9B 三臂 formal | 3×8 | 各 ~9h | staging 0.5h + 训练 42b ~3.5h + 评测 402 题 ~2h + 裕量 |
| 9B smoke | 8 | ~1.5h | 3 臂 × (2 batch 训练 + 134 题 seed42 评测) |
| 27B 三臂 formal | 3×16 | 各 ~12h | staging 1h + 训练 42b ~4h + 评测 402 题 ~2.5h + 裕量 |
| 27B smoke | 16 | ~2.5h | 3 臂 × (2 batch 训练 + 134 题 seed42 评测)，验多节点 rendezvous |

总需求 72 卡 > 96 卡限额内并行（另有 ~56 卡被并行线占用）→ 超出部分自然排队。

## 烟测→正式流程（军规）

smoke 全绿（管线 rc=0、三臂训练产物 ok、d_bank 检查过、eval 产物 ok）→
提交 6 个 formal。**smoke 不看 134 题成绩数值**（2 batch 训练的 adapter
没有判读意义），只看管线与训练健康。

## 材料清单（全部就绪后发车）

| 材料 | 状态 |
|---|---|
| 12 个训练配置 `configs/adv_pilot_20261122/alfworld_1ep{9b,27b}_{三臂}[_smoke].yaml`（派生脚本 `scripts/make_1ep_threearm_configs_20261130.py`，每配置 15 项断言 + load_config 全过） | ✅ |
| 9B 入口 `scripts/entry_1ep_threearm_9B_8gpu_20261130_r1.sh`（7 heredoc 编译过；42 步断言、d_bank 断言、per-seed eval 单文件校验、n==134 池门） | ✅ |
| 27B 入口 `scripts/entry_1ep_threearm_27B_16gpu_20261130_r1.sh`（9 heredoc 编译过；双节点对称 skip、attempt 命名空间 barrier 自愈、set -euo pipefail、backend provenance probe、n==134 池门） | ✅ |
| 8 个队列 yaml `scripts/1ep_threearm_{9b,27b}_{smoke,三臂}_*gpu_20261130_r1.yaml`（生成脚本 `scripts/make_1ep_threearm_yamls_20261130.py`：嵌套 imageConfig.imageCommand round-trip + 键位与两 proven 形态逐键对齐 + desc ≤500 四要素） | ✅ |
| 镜像 = vllm preset（`0.29.0-cu13.0.2-py3.12`）：ALFWorld 线两模型尺度均实证（9B e2_m2、27B e2_shortrun vcqij） | ✅ |
| 依赖链 `scripts/_deps_alfworld_chain.sh`（ALFWORLD_DEPS_OK 哨兵在位） | ✅ |
| split manifest `data/splits/e1_alfworld_v2_confirm.json`（work_train 664 / final_test 134，digest 145942fc95f54f29） | ✅ |
| 27B 转换版 bank `banks/alfworld_bank_adv_v1_27b` | ✅ |

**多节点机制来源**：并行会话今日实证的 4node32gpu-proven 模式（`entry_adv_pilot_t0t2t3_16rank_27B_20261130_r1.sh`）——CloudML 注入 MASTER_ADDR（node0 IP）+ 节点索引 env；NODE_RANK fallback 链 + FATAL guard；per-node /tmp 配置副本；torchrun `--nnodes=2` 显式传参 + 901s store 超时前必须 barrier；本会话在此基础上加固 barrier（node0 进场清场 + `.cleaned` 门 + 双向自愈 + GPU keepalive）。

## 进度

| 时间 | 事件 |
|---|---|
| 11-30 晚 | 用户指令：两模型三臂并行 1 epoch（9B 8 卡、27B ≥16 卡、超限额排队）；澄清限额 ≥96 卡。材料盘查完成：三臂机制在当前代码全可表达（outcome_advantage zero/official + aux_weight）、42 batch 配置已有 27B 先例、多节点 MASTER_ADDR/NODE_RANK 平台注入有 TRIM 先例、训练后评测有现役模板。发现并修复一个配置陷阱：Only-OPD 臂若沿用 aux_skip_zero_outcome_batches=true 会被 raw-reward 方差判据误跳老师项 |
| 11-30 深夜 | 材料全部落位：12 配置（15 断言×12 全过）、两入口（16 heredoc 编译过、5 项自审修复：27B 对称 skip / barrier attempt 清场 / set -e / per-seed eval 单文件校验 / n==134 池门）、8 队列 yaml（round-trip + 逐键对齐 proven 形态）。提交 2 smoke：9B `t-20261130193446-81mfi`（8 卡）、27B `t-20261130193453-krtlj`（16 卡=2 节点） |
| 11-30 21:07 | **9B smoke 全绿**（`runs/1ep_threearm_9b_smoke_verdict.json` ok=true：三臂 report/train/eval 全过、d_bank harnessopd 0.024>0 / onlyopd 0.024>0 / onlyrl 结构零）。**27B smoke 关键验证过**：多节点 rendezvous 双节点协同训完、27B 转换版 bank 训练口径活了（onlyopd 臂 d_bank_max=0.062>0，r7 veto bank 死亡问题确认修复）。按 standing 授权提交 3 个 9B formal：harnessopd `t-20261130210810-7bvuc`、onlyopd `t-20261130210811-efvj7`、onlyrl `t-20261130210819-iwetw`。27B formal 等 27B smoke 三臂全绿后提交 |
| 11-30 21:48 | 用户指令提前发 27B formal（不等 smoke 最后一个臂）：harnessopd `t-20261130214812-jtc5j` 成功入队（deploying）；onlyopd/onlyrl 撞配额墙被拒（96 卡占满）。挂自动补位循环（每 3 分钟重提，有卡释放即入队），27B smoke 结束后即空出 16 卡 |
| 11-30 22:05-22:20 | **两起事故连发 + 双修复**。①27B smoke 挂在最后环节：`metrics_global.jsonl` 20 行中 4 行被双节点并发 append 撕碎（service.py:886 无 rank 守卫，16 rank 全写同一共享文件；单节点 8 写者单客户端实证干净、双节点两客户端概率性撕行），健康检查逐行 json.loads 炸——训练本身完全健康（opt_done=2）。修复：service.py 加 rank0-only 守卫（除根）+ 两入口 4 处解析改容错（真凶文件上验证：db_max=0 结构零完好、4 撕行跳过）。②三个 9B formal 全灭于 STAGE 4：配置生成器 formal cid 带 `_r1` 而入口断言没带（smoke cid 无后缀所以烟测没暴露）——入口断言正确拦截。修复：两入口 TRAIN_CID formal 模式补 `_r1`（12/12 一致性核验过）。27B formal 在途车会自愈（attempt 2 起 staging 拿修复版入口） |
| 11-30 22:16 | 9B formal 重提：harnessopd `t-20261130221629-m8pw9` ✓、onlyopd `t-20261130221630-bwill` ✓、onlyrl 撞配额墙 → 自动补位循环（buq9x23kl）。27B onlyrl formal `t-20261130220750-owqza` 在跑。formal 总盯防 watcher 18h 窗口（b733owq1q） |
| 12-01 02:27 | 9B onlyrl formal 补位成功 `t-20261201022738-mpgld`。27B 三臂过 STAGE 4（cid 修复实证）全部进入训练，d_bank 签名各臂正确 |
| 12-01 上午 | **9B harnessopd formal 全绿收车：42/42 步 + 134 题×3 seeds eval，mean 0.6841**（0.6567/0.7239/0.6716，minimal harness 无 bank）——超旧坏代码矩阵全部三臂（旧 T3am 53.49 / 旧 Only-RL 66.67）。9B onlyrl 训完 42/42 进评测。**9B onlyopd 塌缩事件**：6 批后 5 连批 mean_r=0.000（80 集全败，infra=0、动作格式正常——老师信号把策略带偏，非 bug），fnw20 看门狗正确止损；快照塌缩证据（`*_watchdogstop_b6`）；按用户全预算指令对该臂关看门狗（`stop_after_zero_reward_batches: 0`，注册 config key 后 load_config 验证）重提 `t-20261201084627-cwck6`。**27B onlyopd NCCL 事故**：slave82 节点对反复断连烧尽 torchrun 3 次重启（16/42 步），健康门拦截，重提换节点对 `t-20261201084811-7zk8m` |
| 12-01 09:2x | **用户指令：Only-RL 三 seed 评测拆并行提交**（mpgld 作业内是串行 3 seed ~1.5h）。实现=eval-only 入口 `scripts/entry_1ep_threearm_evalonly_9B_8gpu_20261201_r1.sh`（复刻主入口评测构造逐字节一致→产物**同名同位**；每 seed 去重保目录恒 3 文件；best-effort 收集器=与主入口同一收集器，3 seed 齐即写同一报告）+ 2 个 8 卡 yaml（s123/s2024，端口 29804/29805，`make_1ep_evalonly_yamls_20261201.py` 生成+round-trip/键位对齐验证）。**文件名收敛契约已实证**：产物名 `eval_{split}_{harness}_{bank_digest[:8]}_{seed}_{policy_digest[:16]}`（evaluation/service.py:298），policy_digest=sha256(base_policy_id|adapter 内容 digest)（providers/factory.py:190）——基座只吃模型路径字符串、adapter 取共享盘同一文件，均与 pod 无关；配置文件路径/campaign_id 不入 tag。首提撞 96 卡配额墙（grpo611 舰队+FDB 回放占满）→ 挂 3 分钟补位循环（12h 窗口）。mpgld 内部串行 123/2024 会重跑（per-seed skip 是死代码），重复计算可接受：确定性产物同名覆盖、收集器只认 3 行 |
| 12-01 10:25 | **并行评测收束为 s2024 单车**：mpgld 串行进展快于腾卡速度——seed 42（09:19）、123（~10:05）已落盘，仅剩 2024 在跑；s123 并行车若入队=重跑已存在产物的空耗（违反不空跑占卡）。补位循环重写为仅补 s2024（新增拒绝原因日志防静默循环+提前落盘自动退出），原双车循环停止。s2024 车三重价值：唯一缺口 / mpgld 死亡时的救援车 / 提前腾卡则先出分。27B 双臂（jtc5j/owqza）42/42 训完进评测；cwck6 17/42（关看门狗无塌缩止损）、7zk8m 7/42 |
| 12-01 10:45 | **用户指令：Only-OPD 必然塌缩就停车用崩塌前最后 ckpt 测评**。数据定罪：9B cwck6 step0 0.4375→step1 0.125→**step2-17 连续 16 批 mean_r=0.000（0/16 每批）**，与 v3 首跑同签名（seed17 确定性塌缩）→ 必然塌缩坐实，`cml custom_train kill` 停车（18 步处）；**27B 7zk8m 全程健康**（0.31-0.69）→ 继续 42 步不动。ckpt 盘点：`checkpoint_every: 5`、塌缩起点 step2 → **严格意义的"崩塌前"ckpt 不存在**，取最早可用 `step_0005`（checkpoint.json 溯源：global_step=5、sampler_position=4、方法/数据/bank digest 齐全）并在报告中如实记 cadence_note。eval-only 入口升级：多 seed（EVAL_SEEDS 循环）+ adapter 覆盖（EVAL_ADAPTER_DIR，factory 直收 .pt 文件）+ **塌缩臂专用收集器**（EVAL_REPORT_TAG=collapseckpt_step0005 → `runs/1ep_threearm_9b_onlyopd_collapseckpt_step0005_report.json`：mode=user_ordered_collapse_ckpt_eval、16 批塌缩证据、ckpt 溯源、解读规则=与其他臂全预算 formal 对读须记预算不对称）——绝不冒充全预算 formal。配额未即时回吐 → 挂有序补位循环（ckpt 车优先、s2024 殿后且 2024 落盘即自动退出） |
| 12-01 11:0x | **9B onlyrl formal 收车（mpgld）：mean 0.6766 ± 0.0262**（0.6493/0.7015/0.6791，42/42 步，d_bank 结构零正确）——**9B 双臂对照成形：HarnessOPD 0.6841 vs Only-RL 0.6766**（+0.0075，样本 std 0.026 内基本持平，双信号臂略前）。两车补位成功：ckpt 评测车 `t-20261201104414-afzse`（10:44，吃 cwck6 腾出的卡）、s2024 救援车 `t-20261201104716-8z6gv`（10:47）。**7zk8m attempt0 死亡、attempt1 自愈重启**：pod 名 `-1` 后缀实锤平台 retryConfig 生效，11:08 新节点对（slave34/slave59）全新调度；run dir 重建 → metrics 重写（跨 attempt 不续写，attempt0 的 7 批作废），attempt1 6/42 健康（0.44-0.69） |
| 12-01 13:2x | **27B harnessopd formal 收车（jtc5j）：mean 0.7289 ± 0.0156**（0.7463/0.7164/0.7239，42/42 步，d_bank_max 0.0502 健康）——27B 首臂全绿。7zk8m attempt1 也死（~6 批），**attempt2 于 13:21 同节点对重启，14:17 实测 5/42 健康**（0.44-0.69）。owqza 42+123 seed 落盘、2024 在跑 |
| 12-01 14:3x | **事故⑥：两辆 eval-only 车 3 attempts 全灭（afzse/8z6gv，11:34 同秒终态）**。验尸=exit code 1 非 141：`python3 -m rsi.cli` → `ModuleNotFoundError: No module named 'rsi'`——**eval-only 入口漏了主入口第 44 行的 `export PYTHONPATH="$RSI_ROOT/src:..."`**（src-layout 包不自带路径）。**流程教训（军规级）：eval-only 入口为赶配额窗口未烟测直接 formal，违反烟测先行军规，两车 6 attempts 烧在自己代码上**；修法=补 PYTHONPATH 导出（本地 `import rsi.cli` + cfg 构造双验证过）→ 有序补位循环 v2 重提（ckpt 车优先）+ 专用监视器（新形态：提交日志解析 job ID → describe 轮询状态，防"提交后失败三小时无人知"） |
| 12-01 16:3x | **trgia（ckpt 评测车）修复实证出分中**：seed 42@15:32、123@16:16 落盘（policy digest f4ac237ae506ab83=step_0005 ckpt），2024 在跑 ~17:00 → 塌缩报告。s2024 救援车被循环自动跳过（2024 已由 mpgld 落盘）。**7zk8m attempt2 验尸翻案：不是"死在 5 批"而是训到 18/42**（opt_done=18、reward mean 0.4444 健康、已导出 adapter），又一次 NCCL socket abort → 健康门 18≠42 正确拦截；三死三节点对（slave82、slave34/59×2）——间歇性跨节点网络抖动实锤（同代码 jtc5j/owqza 同期全程健康）。**续训加固**：发现 service.py:396 跨 attempt 不续训（TORCHELASTIC_RESTART_COUNT=0 不触发 resume，attempt3 从零重滚）→ 27B 入口加 `export RSI_TRAIN_RESUME=1`（显式续训：新 attempt 从共享盘最新 step_* ckpt 恢复 model+optimizer+RNG；首次启动无 ckpt 时为 no-op）+ onlyopd 配置 checkpoint_every 10→5（每次死亡损失 ≤5 批）。attempt3 在跑不受影响（pod 已拷贝旧入口/配置）；若 attempt3 也死则终态 failed → 带加固重提即续训 |
| 12-01 17:1x | 实验结果.md 表格已填 8/10 格（ALFWorld 区块），剩 § 标注缺口。**用户指令：§标注的几行缺失值都帮我测评一下** → 补测战役开线（见下节"§缺口补测"） |
| 12-01 18:2x | **7zk8m attempt3 终态 failed + 验尸 = 27B Only-OPD 塌缩首次发作**：batch 1-11 健康（0.375-0.75，均值 ~0.58）→ **batch 12-16 五连零**（每批 0/16、infra=0、动作 token 正常、teacher 信号仍在发 d_bank 0.018-0.043）→ 原始奖励看门狗 zero_reward_mean streak=5 止损（ok=true@16 批、已导出 adapter），入口健康门 16≠42 拦截 → 终态 failed。与 9B 同签名（健康暖机→悬崖式全零）、晚发作（step12 vs step2）。**处置（按用户"必然崩塌用崩塌前最后 ckpt 测评"指令延伸）**：①隔离塌缩段 `step_0015` → `quarantine_step_0015_collapse_w17/`（躲开 resume 的 `step_[0-9]*[0-9]` glob；注意 12-16 批的参数更新≈0——adv 全零+token_adv_loss=0+aux≈1e-6，塌缩致病更新在更早批次）；②带续训加固重提 `t-20261201182537-iknu3`——**从 step_0010（严格塌缩前、健康态、均值 0.57）位回放**：确定性栈同 seed 位回放 batch 11+，若塌缩复现（~batch12 再次悬崖）→ 二次实证 27B 必然塌缩 → 按 directives 用 step_0010 做塌缩 ckpt 评测（该 ckpt 健康、读数有真实意义，非 9B 式全零）；若不复现 → 车队自然跑满 42 → 全预算 formal（更好的结局）。监视器 /tmp/watch_27b_onlyopd.sh |
| 12-01 20:2x | **§补测 phase-1 三车全 succeed + 烟测门 PASS**（产物：9B teacher s42 `eval_final_test_bank_c31e0e88_42_63eea503707c6dc0`、27B student s42 `eval_final_test_minimal_1beba6d6_42_944c658da474face`、27B teacher s42 `eval_final_test_bank_7e1ee5ec_42_944c658da474face`，全 ok+n=134）。**监视器 bug 事故⑦（我方代码）**：烟测门 python 输出 "GATE-PASS 文件名" 整行，watcher 用 `[ "$G" = "GATE-PASS" ]` 比较整行失败走 else 分支——三辆 phase-1 的 phase-2 全部没自动提交且被标记已提交。修复=手动补提三辆 phase-2（`8zg1o` 9B teacher / `p9hhv` 27B student / `shiie` 27B teacher，tee 进监视器 submit log 接管盯防）。**军规：watcher 对子命令输出做断言前，先确认输出的完整格式——多 token 输出按整行比较必翻车。** seed-42 首读（单 seed 不定论）：9B teacher 43.28%（champion 远强于 adv bank 存档的 ~24.8%，champion 口径坐实；训练后 harnessopd 68.41 反超 teacher 运行时 +25pp）；27B student base 63.43%（27B 基座远强于 9B，三臂增益空间小：onlyrl 69.15 / harnessopd 72.89 = +5.7/+9.5pp）；27B teacher 68.66%（vs student +5.2pp，与 +12.5pp 面板方向一致；训练后 harnessopd 72.89 亦反超 teacher 运行时） |
| 12-01 22:3x | **事故⑧（我方生成器 bug）：三辆 phase-2 车（8zg1o/p9hhv/shiie）各 3 attempts 全灭于 STAGE 4**，exit 1、seed 123 产物零落盘。验尸（history_logs）= `--seed '123\'` invalid int——yaml 生成器 `seeds.replace(" ", "\\ ")` 在双引号内保留反斜杠，`EVAL_SEEDS="123\ 2024"` → 入口 `for SEED in $SEEDS` 拆出带反斜杠的 `123\`。**教训：①双引号内 `\ 空格` 不被 bash 吃掉，转义是纯毒；②被克隆的 proven yaml 原本就是纯空格形式，"改进"克隆形态=制造事故；③本地只做 bash -n 抓不到运行时展开类 bug，验证必须真实执行（本次补做了 imageCommand env 展开 + 入口分词双执行测试）。** 修复=去转义+重生成+真实执行验证 → 重提 `nbe2v`（9B teacher）/`tcd6i`（27B student）/`pwjax`（27B teacher）。代价：3 车×3 attempts×~16min staging 白烧 + 1.5h 延误。监视器会从 submit log 自动接管新车 ID |
| 12-01 22:4x | **v9 破案：iknu3 全新重训根因=入口归档门（line 313-315）与服务级 RSI_TRAIN_RESUME 结构性冲突**——partial run 重提时 node0 先把 run dir 整体 `mv` 成 `.prev_TS` 再开跑，resume 的 step_* glob 永远空转；"step_0010 被删"实为搬进 `.prev_20261201_213721/train/`（完好，与 quarantine 同在）。修复=归档门加 `-z RSI_TRAIN_RESUME` 跳过条件（bash -n 过，惠及未来重提；iknu3 已带旧入口不受影响）。iknu3 全新重训健康：batch 1-6 = 0.625/0.25/0.5/0.625/0.5/0.6875，~batch 12（约 23:30-00:05）解答 27B 塌缩必然性。phase-2 三车 nbe2v/tcd6i/pwjax enqueued 等卡 |
| 12-02 06:3x | **§ 补测三格收口 + 27B 塌缩必然性二证坐实 + 塌缩 ckpt 车发车**。①phase-2 三车 succeed（nbe2v/tcd6i/pwjax）→ 三份 formal report 落盘：**9B teacher 47.76±4.48**（43.28/47.76/52.24，1389±27 tok）、**27B student 61.94±1.49**（63.43/60.45/61.94，828±50 tok）、**27B teacher 69.16±0.86**（68.66/70.15/68.66，1280±31 tok）→ 实验结果.md § 三格填毕，27B trained 行 pp 补齐（onlyrl +7.21pp / harnessopd +10.95pp）。②iknu3 终态 failed（02:46）验尸=**塌缩精确复现**：attempt0 batch 1-11 健康（0.25-0.75）→ 12-16 五连零（与 7zk8m attempt3 同悬崖同形状）；3 个 within-job retry 从毒区 ckpt 续训全零、看门狗各 5 批止损（retryConfig 烧尽）——行为全部符合预期（train_result.json 落盘后 train_valid 视为有效→归档门不再触发→服务级续训正常工作，只是从毒 ckpt 续）。**27B 必然塌缩=二证**（7zk8m attempt3 + iknu3 attempt0，同位置同形状）。③按用户指令用塌缩前最后健康 ckpt（iknu3 step_0010，batch_identity "step=10"，batch 1-11 全健康——严格崩塌前，优于 9B 口径）发塌缩 ckpt 评测车 `t-20261202082140-fbbsd`（8 卡，3 seed 串行）：入口 `entry_1ep_threearm_evalonly_27B_8gpu_20261202_r1.sh`（9B evalonly+evalfill 27B 双 pod 验证母本克隆；PYCK ckpt 身份门 positive/negative 双测过；PYCOLLAPSE collector 用真 27B student 三 seed 产物仿真全绿——证据解析精确：cliff@12、5 连零、3 retry 段全零、ckpt step=10）。监视器 /tmp/watch_27b_collapseckpt.sh。**科学读法补完**：内化>运行时挂 harness 坐实——训练后 harnessopd 两模型均反超 teacher 运行时（9B 68.41 vs 47.76 = +20.65pp；27B 72.89 vs 69.16 = +3.73pp）；27B onlyrl（69.15）恰与 teacher 运行时（69.16）打平 |
| 12-02 12:2x | **fbbsd succeed（12:19，8h04m）→ 表格 10/10 全满**：27B Only-OPD 塌缩 ckpt（step_0010，10/42 步）= **58.96±1.97%**（60.45/59.70/56.72，2502±37 tok/题），REPORT-GATE-PASS（rows==3、n=134、cliff 证据 cliff@12/5 连零/3 retry 段全零、ckpt step=10 全过）。**读法**：仅 10 步纯老师信号即低于 base 3pp（61.94）+ token 膨胀 +202%（828→2502）——OPD-only 信号从训练初期就损害策略（无 outcome 锚定），12 步悬崖塌零收尾；与 9B（step2 直接塌零）构成完整剂量响应：**outcome 项是老师信号的必要锚而非可选增强，抽掉它该臂两尺度皆毁**。实验结果.md 最后一格 + † 脚注 + 核心读法已终版；adapter 评测节拍实证 69-73 min/seed（base 29 min 的 ~2.4 倍） |

## §缺口补测（12-01 17:3x 发车，用户指令）

**补什么**：实验结果.md 里 ALFWorld 区块三个无 formal 存档的格子——①9B Teacher before training（134 题 full harness 绝对分）；②27B Student before training（min harness）；③27B Teacher before training（full harness）。目的：让表格每一行都同池（134 final_test）同 seeds（42/123/2024）可比。

**口径决定（发车前冻结，关键发现）**：
- 存档盘查发现 `runs/eval_baseline_alfworld_9b_20261126/` 里**已有** 9B bank-harness 134 题×4 seeds 的 formal（mean 24.82±1.87、~513 tok/题）——但它挂的是 **adv 转换 bank（8d1f0e01=banks/alfworld_bank_adv_v1，训练信号形态）**，不是 confirm 面板 +45.83pp 用的 **champion bank（c31e0e88）**。两个 bank 运行时行为完全不同（转换 bank 只 +4.1pp）。所以 teacher 格不采用该存档口径，改跑 champion——与 confirm 面板同源。该存档作为"训练信号 bank 运行时表现"参考口径记录，不混入表格。
- teacher=base 模型无 adapter + `--harness bank` + champion bank（9B: `runs/e1_alfworld_9b_r5/evolve/champion.json` c31e0e88；27B: `runs/e1_alfworld_27b_r5/evolve/champion.json` 7e1ee5ec——confirm_h_r0.json 溯源一致）；student=base 模型 + minimal。
- 运行时 cfg 用与三臂正式行**同一个基座 yaml**（`configs/rsi_alfworld_react_{9b,27b}_v3.yaml`），只有 harness 不同——表内行间可比性优先；confirm 面板自己的 cfg（24 题）永远只是面板参考。

**材料**：入口 `scripts/entry_evalfill_alfworld_8gpu_20261201_r1.sh`（EVAL_MODEL/EVAL_HARNESS/EVAL_SEEDS 参数化；本地验证=bash -n、5 heredoc 编译、champion bank 经 eval 同款 resolve_bank 摘要断言过、两模型 cfg 构造干跑过、收集器用 3 个存档 bank 文件全管线仿真出报告）；6 yaml `scripts/evalfill_alfworld_*_8gpu_20261201_r1.yaml`（生成器 `make_evalfill_yamls_20261201.py`：round-trip+键位对齐 proven 形态+desc≤500）。**形态策略：seed-42 车兼作烟测**——产物本身是正式 seed 文件，3 seed 齐才写报告（rows==3 门），smoke 不可能冒充 formal；phase-1 三车 succeed+seed42 产物过门后，监视器自动提交 phase-2（123+2024）车。

**作业**：phase-1 `t-20261201173758-rpyv7`（9B teacher s42）、`t-20261201173759-c11ls`（27B student s42）、`t-20261201173800-ysfpg`（27B teacher s42），各 8 卡；phase-2 三车由监视器烟测过门后自动提交。报告落点 `runs/evalfill_alfworld_{9b_bank,27b_minimal,27b_bank}_report.json`（含 tok/题）。预估：9B teacher ~1h/seed、27B ~2.5-3h/seed。监视器 `/tmp/watch_evalfill.sh`（日志 /tmp/evalfill_watch.log）。

## 问题史

| 版本 | 问题 | 解决 |
|---|---|---|
| v1 | 27B smoke 死于双节点并发写共享 metrics 文件撕行（service.py:886 无 rank 守卫），健康检查逐行解析炸 rc=1，2/2 重试烧尽 | service.py 加 `dist_info.rank == 0` 守卫（所有 rank 写的 global 摘要逐字节相同，信息无损）+ 两入口 4 处 metrics 解析改容错跳过撕行；真凶文件验证通过 |
| v2 | 3× 9B formal 全灭于 STAGE 4 断言：配置 formal cid `..._r1` ≠ 入口期望 `...`（无后缀）——配置生成器与入口各自命名，smoke 侧巧合一致没暴露 | 入口 TRAIN_CID formal 模式补 `_r1`（if 形态防 set -e 陷阱）；12 配置 × 入口逻辑 12/12 一致性核验；failed formal 人工重提 |
| v3 | 9B onlyopd formal 6 批后连续 5 批 mean_r=0（80 集全败但 infra=0、动作格式正常），fnw20 零奖励看门狗止损退出 rc=0，健康门 6≠42 拦截 | 诊断=真实训练塌缩（Only-OPD 老师信号无 outcome 锚定把 9B 策略带偏，与旧矩阵 Only-OPD 垫底方向一致；27B onlyopd 同臂 0.5+ 健康 → 9B 特异）；塌缩证据快照 `runs/..._watchdogstop_b6_20261201`；按用户全预算指令仅此臂关看门狗（`stop_after_zero_reward_batches: 0`，config.py 注册新键 + load_config 三方验证）重提 cwck6 |
| v4 | 27B onlyopd formal attempt3 死于 NCCL 跨节点断连（slave82 节点对，socket errors → Abort），4 attempts 烧尽，训练 16/42 | 判定为节点对级网络抖动（同批 jtc5j/owqza 两对节点全程健康）；重提换节点对全新训练 7zk8m；健康门 16≠42 正确拦截半截产物 |
| v5 | 9B onlyopd 关看门狗重跑（cwck6）复现必然塌缩：step2-17 连续 16 批 mean_r=0（与 v3 同签名，seed17 确定性），烧满 42 步无意义 | **用户指令定策**：必然塌缩的臂停车、用崩塌前最后 ckpt 测评。`cml custom_train kill` 停车（18 步）；checkpoint_every=5 且塌缩起点 step2 → 严格"崩塌前"ckpt 不存在，取最早可用 step_0005（最少损伤可用点，报告记 cadence_note）；27B 同臂健康不动。塌缩→9B 尺度 × Only-OPD 老师信号（无 outcome 锚定）的确定性现象，两车两证 |
| v6 | 两辆 eval-only 车（afzse ckpt 评测 / 8z6gv s2024）3 attempts 全灭于 STAGE 3：`python3 -m rsi.cli` 报 `ModuleNotFoundError: No module named 'rsi'`（exit 1，非平台 141）——eval-only 入口漏抄主入口的 `export PYTHONPATH="$RSI_ROOT/src:..."`；根因兼流程违规：新入口为赶配额窗口未烟测直接 formal | 入口补 PYTHONPATH 导出（本地 import rsi.cli + STAGE 3 cfg 构造双验证）；重挂有序补位循环 v2（ckpt 优先、s2024 殿后）+ 专用监视器（解析提交日志拿 job ID → describe 轮询，失败即时可见）。**军规沉淀：任何新入口上 formal 前必须过 pod 形态烟测——哪怕"只是复刻主入口评测段"，漏一行 env 就烧 6 attempts** |
| v7 | 7zk8m attempt3（27B onlyopd）塌缩首次发作：11 批健康后 12-16 五连零（infra=0、动作正常、teacher 信号仍发）→ 看门狗止损@16 批 → 健康门 16≠42 → 终态 failed。这是 27B 的第一次塌缩事件（此前三次 attempt 均死于 NCCL、死时健康） | 塌缩段 step_0015 隔离为 `quarantine_step_0015_collapse_w17`（避开 resume glob；且 12-16 批参数更新≈0，毒不在该段而在更早更新）；从 step_0010（严格塌缩前）位重提 iknu3 做确定性位回放：复现→二次实证必然塌缩→按用户指令用 step_0010 塌缩 ckpt 评测（健康态读数真实）；不复现→自然跑满 42 收全预算 formal。两种结局都直接服务表格最后一格 |
| v8 | 事故⑧：三辆 phase-2 补测车 9 attempts 全灭于 `--seed '123\'` invalid int——生成器把空格转义成 `\ `（双引号内保留），入口分词后 seed 带反斜杠；本地验证只做了 bash -n（语法层），抓不到运行时展开 bug | 去转义（proven 形态本就是纯空格）、重生成 yaml、补真实执行验证（imageCommand env 展开 + 入口 `for SEED in $SEEDS` 分词双执行测试）后重提 nbe2v/tcd6i/pwjax。军规：①双引号内转义空格=纯毒；②克隆 proven 形态逐字节照抄，不做无据"改进"；③yaml imageCommand 类材料必须过真实执行验证，bash -n 只算语法烟测 |
| v9 | iknu3 未从 step_0010 续训而是全新重训（RSI_TRAIN_RESUME=1 在位却 fresh start）。排查 rsi 代码全部排除（service.py resume glob 无删除、checkpoint.py 无 keep-N 清理、metrics 仅 append 写、入口 rm 只碰 cache/model/barrier）→ **真凶=入口自身 line 313-315 归档门**：node0 开跑前若 run dir 非 train_valid（batches≠42）就把整目录 `mv` 成 `.prev_TS` 再全新开跑——partial run 的任何重提都被归档清场，服务级 resume 的 `step_*` glob 永远空转。step_0010/"消失"实为搬进 `.prev_20261201_213721/train/`（与 quarantine 一起完好，共 8 个 .prev 对应历次 attempt） | 入口归档门加 `[ -z "${RSI_TRAIN_RESUME:-}" ]` 条件：显式续训模式跳过归档，让 run dir 原地保留、service.py:396 的 step_* glob 找到 ckpt（bash -n 过）。iknu3 已带旧入口在跑不受影响——其全新重训本身健康（batch 1-6：0.625/0.25/0.5/0.625/0.5/0.6875），会在 batch 10 写出自己的塌缩前 ckpt、~batch 12 回答塌缩必然性。军规：**hardening 前必须先 trace 入口自身的 run-dir 生命周期——入口级归档门会抢在服务级 resume 之前清场；跨 attempt 的 .prev 归档是 ckpt 的真实归宿** |
| v10 | ①iknu3 终局验尸翻案：3 个 within-job retry 不是"归档门没触发"，而是 **train_result.json 落盘后 train_valid 视为有效**（watchdog 止损也写 ok=true）→ 归档门跳过 → 服务级续训正常工作——但从毒区 step_0015/0019/0023 续，策略已塌，续出来 5 批全零、看门狗各止损（retryConfig 烧尽终态 failed）。行为符合预期，塌缩后策略不可恢复（粘性）。②事故⑨（我方）：collector 仿真第一次跑用了**真实 report tag**——report 文件名不含 eval_cid（设计如此），仿真把学生产物分数写进了正式报告路径 `1ep_threearm_27b_onlyopd_collapseckpt_step0010_report.json`，若车失败未跑 collector 就会留下伪造报告 | ①无需修码——与"塌缩臂不重试续训"结论一致（毒后必死，看门狗兜底止损）。②立即删除污染报告 + 重跑仿真改用一次性 tag（SIMTEST_TAG）；军规：**collector/report 路径是 canonical 时，仿真必须用一次性 tag，仿真后断言正式路径未被触碰** |
