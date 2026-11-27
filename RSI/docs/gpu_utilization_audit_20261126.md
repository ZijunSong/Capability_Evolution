# GPU 利用率审计与优化（2026-11-26 14:00 快照）

> 依据 /mnt/songzijun/GPU 利用率提升实践.md。目标：训练/eval ≥70%，agentic/RL ≥50%。

## 队列快照（14:00，6 running × 8 卡 = 48 卡，个人配额 64）

| 任务 | 类型 | SM 利用率 | 阶段 | 判定 |
|---|---|---|---|---|
| ir10r A-sft | SFT 训练 | 0%（n=208） | 13:58 才进 torchrun，前 25min 全是 dep 安装+模型拷贝 | ⚠️ 准备期占卡不计算 |
| ohp4e B-sft | SFT 训练 | 0%（n=184） | verl deps 安装中 | ⚠️ 同上 |
| ckwo9 webshop baseline eval | agentic eval | 3.0%（max 17%） | 8 arms 串行 × 500 goals，agent 逐任务与环境交互 | ⚠️ agentic 固有低，但有优化空间 |
| nys3o base bf16 eval deploy | 推理部署 | 0%（n=120） | keepalive 循环等 vLLM :9002 ready（每 60s curl） | ❌ 占卡不计算 |
| jxbbd grpo253 eval deploy | 推理部署 | 0%（n=152） | 同上 | ❌ 占卡不计算 |
| 4gfp0 alfworld eval | agentic eval | — | 13:53 死于 scipy missing（僵尸 pod 占卡）→ 已 kill | ❌ 已处理 |

## 发现的利用率问题（按文档分类）

### ❌ 占卡不计算（文档§三.1）——最大问题
1. **nys3o/jxbbd（16 卡）**：eval deploy 任务先起 pod 占 8 卡，再 keepalive 等模型/服务 ready。等待期 GPU 0%。
   - 文档对策：「下载数据、配置环境尽量提前完成」——模型应预拷到 JuiceFS/共享缓存，部署脚本应在申请卡之前完成依赖准备。
   - 这两个是部署类任务（xiongzhuang3 的 dispatch 脚本），需要部署流程改造，已记录待跟进。
2. **SFT 的 25 分钟准备期**：dep 安装（pip 大块）+ 27B 模型 /tmp 拷贝在占卡后进行。
   - 文档对策：模型预拷贝可以挪到申请卡之前（JuiceFS 直接读或提前 cp）；verl env cache 已有 writeback 机制（本轮已在用），第二次起会快。
3. **僵尸 pod**：4gfp0 entry exit rc=1 后 pod 未回收，持续占 8 卡 → 已手动 kill 释放。

### ⚠️ agentic eval 串行等待（文档§四.2）
ckwo9 webshop eval SM 3%（max 17%）：agent 逐 decision 与环境串行交互，GPU 只在 LLM 生成时工作。
- 文档对策：「并行运行多条轨迹」——RSI eval 已有 RSI_PANEL_WORKERS=7 并行，但 worker 内单 agent 的环境步进仍是串行等待。
- 已按现有架构用满 panel workers；进一步提升需要环境实例池化（webshop Lucene JVM 实例开销大），列为后续项。

### ✅ 正常预期
- SFT 训练期（ir10r 13:58 起 torchrun）：预期 SM 70%+，待 15min 后复查验证。
- 训练队列 free 26/43 实例——没有排长队，占卡不计算是当前主要浪费。

## 已执行动作
1. kill 4gfp0 僵尸 pod（释放 8 卡）
2. alfworld baseline eval r2 重提（tyxpq，修 scipy==1.15.3 缺失，等卡中）
3. 本审计文档落盘

## 待验证/后续
- 14:15 复查 ir10r/ohp4e SFT 训练期 SM（预期 70%+；若仍低则查 batch/micro-batch 配置）
- nys3o/jxbbd 部署改造建议反馈给部署 owner（预拷模型 + 先备环境再占卡）
- eval 类任务常态化审计：占卡后 10 分钟内 SM 仍 0% 的任务应告警
