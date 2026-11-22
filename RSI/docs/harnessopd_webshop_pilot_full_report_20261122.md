# HarnessOPD WebShop Pilot 全链报告（2026-11-22）

**范围**：WebShop 域 HarnessOPD 训练 pilot 全链——实现、训练细节、三臂 final_test 评测、结果、结论、bad cases。
**结论先行**：①自进化 Harness 在测试集上 **+30.95pp（+154%）** 正式确立；②trained student **退化到 0.0**（early-finish 塌缩）——pipeline 全通但 **recall-only reward 在 9B zero-shot 起点上信号密度不足**，这是 pilot 最有价值的负结果，直接支撑 E5 前 reward 重设计。

---

## 1. 实现架构

### 1.1 All-Teacher / Zero-Student 双 Harness

| | Student（可训练） | Teacher（冻结自蒸馏） |
|---|---|---|
| Harness | **H0 精简 ReAct**（空 bank） | **H0 + champion bank**（bd397b10 五组件） |
| 策略 | 同一 LoRA policy（训练中更新） | 同一 frozen policy snapshot（batch 级同步） |
| 产物 | RL rows（outcome advantage） | OPD rows（对齐后监督） |

- Teacher fork（`src/rsi/opd/teacher.py`）：在 Student decision 点 fork `H0+bank` 分支，`max_shadow_events=8` 预算跑 shadow 动作；**永不写回 Student 环境**（`TEACHER_PRIVATE` 直到对齐晋升）
- 对齐（`src/rsi/opd/anchors.py`）：native_anchor 过滤（组件私有事件不可学）→ realizability 门（禁看未来）→ skip-to-anchor
- 联合更新（`src/rsi/training/joint.py`）：`harness_opd_rl` = RL policy-gradient + `sr_opd_ce`（λ=0.01）

### 1.2 训练配置

- 模型 Qwen3.5-9B（`/mnt/songzijun/models/Qwen3.5-9B`），LoRA r32 α64（target: q/k/v/o_proj + linear_attn out_proj/in_proj_qkv），lr 1e-4，**checkpoint_every=5**，32 rank 数据并行（4node32gpu，`episodes_per_rank_per_step=1`）
- 训练池 `work_train` ≈2,267 goals（12,087 全冻结扣 500 final + 250 transfer 后 asin 组五等分）；200 step × 32 = 6,400 episodes ≈ **2.8 epochs**（无限循环采样，seed 按绝对步号）
- reward = **task_outcome strict**（WebShop 官方 get_reward，买到正确商品=1 否则=0）
- PR-05 hard gate ON（teacher readiness `runs/webshop_confirm_r1/teacher_readiness.json`，confirm +27.4pp reward / probe admitted 34/34 grad 8.5 coverage 58.8%）

### 1.3 评测实现（三臂 final_test）

新代码 `build_policy` 的 `_maybe_load_trained_adapter`（`src/rsi/providers/factory.py`）：`RSI_POLICY_ADAPTER` env → `apply_lora` + `load_lora_state_dict` 把 `export/adapter.pt`（160 keys lora_state_dict）注入 eval policy；toy 冒烟（匹配子集加载 + lora_A 非零 + artifact 升级 trained）。臂③ harness 保持 H0——**隔离"训练内化"变量**（与臂② 的"harness 内化"正交）。

三臂同 config（`rsi_webshop_react_9b_v3.yaml`，react_zero_shot_v1 profile）、同 seed 17、同官方 final_test（frozen_goals[0:500]，与 baseline_models/test.py 口径一致）、同 8gpu 单节点 7 panel workers。

---

## 2. 训练细节与全 job 链

### 2.1 Job 链（每次失败从最新整 5 checkpoint 接续，200 步零损失）

| # | Job | 进度 | 死点 | 处置 |
|---|---|---|---|---|
| 1 | rrfeh | 30/200 | 21:48 后 slave31 节点网络层故障 → 240min NCCL watchdog → 4 次 restart 撞同坏 pod | 续训 vvwug（RSI_TRAIN_RESUME=1 @186f491） |
| 2 | vvwug | **50/200 SUCCEED** | — | 用户指令续 200 |
| 3 | mbruy | 110/200 | step111 rank7 C 层卡死（GIL 饿死 Python watchdog）→ 240min NCCL → 4 restart 撞坏 pod | r4 续训 u9o7s |
| 4 | u9o7s | 160/200 | step161 rank3 同款卡死（+watchdog patch 自身 UnboundLocalError 被 elastic restart ×3 接住后修复） | r5 2q7y0 |
| 5 | 2q7y0 | 0/40 | **entry watchdog 误杀自己**（继承上一 run 陈旧 progress mtime 507min>150min） | arm-gate 修复 → xth9h |
| 6 | **xth9h** | **161→200 SUCCEED** | — | arm-gate + worker-kill watchdog 全链实证 |

### 2.2 Watchdog 杀链迭代（基础设施自愈能力的四代演进）

C 层卡死（CUDA kernel/NCCL/socket）不释放 GIL → Python 线程级 watchdog 全部饿死，唯一可靠的兜底是**进程级**：

| 代 | 机制 | 漏洞 |
|---|---|---|
| 1 | episode watchdog（`run_episode` 内 daemon 线程，90min os._exit(70)） | 只覆盖 rollout，joint_update 盲区（1hxsn 实证）；C 层卡死 GIL 饿死（qnzfn 实证） |
| 2 | + step watchdog（`run_train`，120min，覆盖全 step） | GIL 饿死同病 |
| 3 | + **进程级 entry watchdog**（bash 每 60s 查 progress.json mtime，停滞 150min 杀） | 初版杀 agent 自杀（2q7y0/66wxj：陈旧 mtime 未 arm-gate） |
| 4 | + arm-gate（仅本 run 首个 checkpoint 后 armed） | `pkill -f rsi.cli` 匹配 agent cmdline（abhcf） |
| 5（终版） | **pgrep 逐 PID 过滤 /proc/cmdline 排除 torchrun，只杀 worker** | —（xth9h 全程实证无自杀、卡死自愈） |

### 2.3 训练过程数据

- **reward_trace 全 0.0**（200 步，无一步非零）——strict reward 在 9B zero-shot 训练池上从未命中
- r5v2 40 步合计：rl_rows=66、opd_rows=19（≈1.65/step）；rrfeh 段实测 n_rl 24→1、n_opd 2→0 的稀疏形态
- 吞吐：~10-15min/step（长 episode 批次可达 28min/step）；40 个 checkpoint（step_0005..step_0200）全落盘 bank=a691cf12 校验一致
- 最终产物：**adapter_digest=10a48c38fbc3...ddca**、policy_id=8b989c54、export/adapter.pt（160 keys r32）

---

## 3. 三臂 final_test 评测结果（formal artifact）

**`docs/eval_3arm_final_test_webshop_20261122.csv`**｜job fhujt SUCCEED @11-22 10:27｜官方 500-goal panel｜seed 17

| 臂 | 配置 | mean_reward | nonzero | n_dec 中位行为 |
|---|---|---|---|---|
| ① H0 minimal（进化前 harness） | base policy 63eea503 + 空 bank | **0.2006** | 147/500 | 探索型（10+ 步） |
| ② H0 + champion bank（进化后 harness） | H0 + bank a691cf12（五组件） | **0.5101** | 362/500 | 组件引导下持续操作（3-8 步为主，env_done 366） |
| ③ trained student（200-step adapter） | H0 + adapter 10a48c38 | **0.0000** | 0/500 | **early-finish（1-3 步：347+114+26）** |

**增量**：
- **臂②−臂① = +0.3095（+154%）**——自进化 Harness 在测试集上的增益正式确立（非开发集过拟合）
- **臂③−臂① = −0.2006**——训练退化（详见 §4）

**口径说明**：三臂同 config/seed/split，相互对比有效；与更早 H0 报告（0.0309，不同 profile）不可横比。臂①原始 json 被 arm③ 同名覆盖（eval 文件名 `split_harness_bankdigest_seed` 不含 policy digest——已记录待修），其值于覆盖前抢读存档。

---

## 4. 训练退化分析（arm③ 深挖）

### 4.1 行为塌缩证据

- n_decisions 分布：**1 步 347 / 2 步 114 / 3 步 26 / 4 步 10 / 5 步 3**（全部 500 task terminated_reason=finish）
- 对照臂②：3-8 步为主，366 个 env_done（组件 gate 引导下走完流程）、134 个 max_actions
- 首步动作正常（search query 合理）→ 1-3 步内直接 `finish`/`answer`

### 4.2 根因链

```
strict reward（买到才=1） → 9B zero-shot 训练池 strict 完成率≈0
→ 200 步 reward 全 0 → CISPO advantage 全 0 → 无有效学习信号
→ 但 LoRA 被数值噪声/正则项微弱更新 → 模型学到"探索是浪费、早结束更安全"
→ early-finish 捷径 → 测试集 0.0（连 base 的 0.2006 都保不住）
```

与 TRIM 侧 **h3eb8（reward hacking 铁证）同构**：奖励稀疏时 RL 找到的是退出路径而非任务解。

### 4.3 对照：ALFWorld 为何没退化到全 0

ALFWorld champion bank 对应 probe grad=52.5 / coverage=87.4%（WebShop 8.5/58.8%），且其 reward（completion_gate 判定的 partial 信号）在训练中出现过 0.2 均值——**信号密度决定 RL 可学性**。两域三臂对照将成为 E5 reward 设计的直接依据。

---

## 5. Bad Cases（arm③ early-finish 三型）

**型 A — 草率宣称成功**（g00000，n_dec=2）：首步 search 正确 → 第 2 步直接 answer "Found a suitable product…（Page 4, Item 5）"——**未点进商品页、未 click buy**，模型从搜索结果列表摘要里"脑补"了购买。

**型 B — 立即放弃**（g00001，n_dec=1）：首步即 `{"answer": null, "type": "finish"}`——零操作直接退出。

**型 C — 搜后宣告不可满足**（g00003，n_dec=3）：search 后 answer "Unable to fulfill the request. Despite searching with highly specific keywords…"——把"没搜到精确匹配"当"任务不可完成"，而 base/臂② 会继续翻页/换词。

**对照**（臂② 同 task g00000）：search → click → click… 30 步持续操作（max_actions 终止），组件 gate 阻止中途放弃。

---

## 6. 结论与后续

1. **Harness 内化通道有效**：+30.95pp 测试集增益证明自进化组件价值真实，且 EvalH0（臂①）→E1（臂②）全链可复现。
2. **Policy 内化通道（本 pilot 形态）失败**：recall-only/strict-only reward 下 200 步训练造成退化——**不是工程问题，是信号问题**。
3. **E5 前置条件（新决策点）**：
   - reward 改造：partial credit（按 turn 进度给分）/ turn-gated（TRIM recall_turn 同款）/ strict+shaping
   - 或提升 OPD λ（0.01→0.1+，WebShop grad 8.5 太薄）
   - 或降低起点难度（SFT 冷启动后再 RL）
4. **基础设施资产**（可复用）：四代 watchdog 自愈链、RSI_TRAIN_RESUME 续训协议、RSI_POLICY_ADAPTER 三臂评测钩子、三臂评测 entry/submit 模板（ALFWorld 同款待 50-step SUCCEED 后启用）。

**产物索引**：训练 `runs/train_harness_opd_webshop_9b_pilot50_32gpu/train/`（200-step train_result.json + 40 ckpts + export/）；评测 `runs/eval_3arm_webshop_9b_final/`（arm②③ 原始 json + pair_eval/three_arm_summary.json）；CSV `docs/eval_3arm_final_test_webshop_20261122.csv`；失败复盘全程 `docs/pilot_status_and_issues_20261118.md`。
