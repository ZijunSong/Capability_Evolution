# 持久化实例与队列准入故障记录（2026-11-24，三轮未全解，交人工/平台）

日期：2026-11-24（北京时间）
环境：青海 kscn-hd-cloudml-prod / 队列 2334 / workspace songzijun-cto

## 一、持久化 code-server 实例（code-server-persistence.md 路线）

### 现象时间线
| 代次 | job | 结果 |
|---|---|---|
| r1 kivyu | code-server 前台 exec | 起跑正常（HTTP listening），~8min 静默退出，pod "完成"，无错误日志 |
| r2 ragrs | 提交后立即停止（jobName sed 事故） | — |
| r3 6okrd | + persist_agent + 监督循环前身 | 跑 82min：agent 通道全链验证成功（command.json 10s 消费、GPU probe 回写），但 agent.log 显示 20min 内 4 次重启 = crash loop，最终回队 |
| r5 aimwm | + XDG 本地盘 + telemetry off + agent inflight 恢复 | entry 起跑（pod 日志有 echo），但 **对 JuiceFS 零写入**（agent.log/warm.log/codeserver.log 全无、command.json 未消费），21min 后回队 |
| probe na26a | 极简探针（只写 marker+心跳） | **marker 写成功**（12:57:44-49），但 30s 心跳只活了 1 次 → 客户端写入中途 stall |
| r2 nhxun | 同 probe 重试 | 30min GPU 利用率 0 被平台警告强停 |

### 诊断结论
- **JuiceFS 客户端写入 stall 是随机性平台侧故障**：同一卷同一集群，r3 全程可写、r5 整生命周期零写、probe 写成功一次后 stall。entry/agent 代码已排查无启动即死路径。
- **svc-dns 引导挂起是另一个独立间歇故障**：probe r1 卡 "waiting for master svc dns" 24min+（entry 从未执行）。
- 我方已加固：code-server 监督循环（崩溃 5s 自愈）、XDG 数据目录本地盘、agent 命令 inflight 持久化恢复、崩溃原因落 JuiceFS。
- **未解**：平台侧 stall 根因无法从我们侧观测；建议平台排查 gm402 节点 JuiceFS 客户端日志与 master svc dns bootstrap。

## 二、训练队列 gang 准入冻结（同日）

### 现象
- 全天 GPU free 在 2-10 震荡，但我们 1/2/4/8 卡规格的 job 全部长时间 enqueued（最久 5h+）。
- 有效窗口全天只出现 2 次（13:22 webshop T0 后、14:05 alfworld T3am），窗口内一次只放行一个 job。
- 15:26 起 GPU free=6 持续 20min+，连 2 卡 gang 都不被调度 → 怀疑节点级碎片（单节点需 2 卡+20CPU 同节点齐备）或调度器队首阻塞（我们 workspace 内 5 个 pending gang，含 2 个非 RSI 的用户实验）。
- workspace quota 无压力（GPU 1024/used 0）。

### 已试手段
1. stop+resubmit 刷新排队位（14:05 alfworld 曾因此起跑；15:33 再试无效）
2. 降规格 8→4→2 卡（4 卡 2slyg、2 卡 serial 3vrhr 均未准入）
3. 清理我们自己重复 gang（停 podi1）
4. --priority 8 flag 确认写入（describe 验证）

### 建议
- 用户侧：两个非 RSI 实验（4tdfb 研究实验、yzcrb 业务实验-codeserver）排在队首，若不急可暂停其一以解锁 FIFO；
- 平台侧：排查 gang scheduler 在碎片期的队首阻塞与节点碎片合并策略。

## 三、HarnessOPD 实验状态（等待 GPU 空窗期间全部就绪）

- 塌缩修复已实现+测试：`opd_normalize=action_mean`（per-action OPD total = α·mean(gap)，长度无关）+ per-decision gap JSONL 落盘；18 unit tests 绿。
- 等待数据的 job：3vrhr（2 卡 serial 3 步诊断）、2slyg（4 卡 10 步）、yi8cc（8 卡 alfworld 对照，tilelang 缓存修复已入 entry）。
- 50 步 pilot 配置就绪（webshop_t3am_50step.yaml）；cron fe8fdd20 每 30min 自动判读→不塌缩自动提 pilot。
- 塌缩基线：修复前 T2/T3 三臂 step4 起 mean_r=0.000（token_sum 下 30-token 动作累计 α·(-2)·30=-3.0 压倒 ±0.25 outcome）。
