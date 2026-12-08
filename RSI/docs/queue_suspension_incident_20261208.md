# 12-08 晨训练队列系统性外杀事件上报（round3c 1ep 线 + 全队列）

**性质:平台/容量层事件,非任何一方脚本问题。按实验流程规范("同一问题连续三次未能解决,整理 .md 上报")立此文。**

## 一、现象(白话)

2026-12-08 晨 05:28 起,记忆对话组-训练队列(2334)上**所有新提交的车都会在开跑 10~25 分钟后被平台强制暂停(suspend)杀死**——不管是谁的、什么脚本。已经死掉的车(按死亡时刻):

| 时刻 | 车主 | 车 | 死前跑 | 死法 |
|---|---|---|---|---|
| 07:43:28 | 本项目(并行会话) | c2 yeiuu(ALFWorld B1-D 烟测) | 9 分钟 | PyTorchJobSuspended |
| 08:02:23 | 本会话 | cmjov(round3c 1ep 烟测 r1) | 14 分钟,死于 dep 预检 pip 中段 | PyTorchJobSuspended |
| 08:24:05 | 本项目(并行会话) | c3 6cyjo(ALFWorld B1-D 烟测) | 16 分钟 | PyTorchJobSuspended |
| 08:28:27 | 本会话 | sgjzy(烟测 r2) | 22 分钟,**STAGE 1-3 全绿(dep链/pytest/模型拷贝)死在 STAGE 4 启动的同一秒** | PyTorchJobSuspended |
| ~晨间 | 本项目(并行会话) | **an2kz(27B final_test formal,预估 16-20h)** | **2小时33分** | stopped |
| ~晨间 | 本项目 | kujq9(QREG 量化车)、ruoyw(9h)、u3ted(6h55m) | 长车 | stopped |

**此刻全队列 0 个 running**(扫最近 150 个 job),而 `cml queue pending` 视角显示队列 2334 有 **50 个 RUNNING 任务=他租户占着集群容量**。

## 二、定性(证据链)

1. **脚本无辜**:sgjzy 死前 STAGE 1(dep 链)/STAGE 2(pytest 门)/STAGE 3(模型拷贝)全绿,死亡与 STAGE 4 启动同一秒;cmjov 死在 dep 预检 pip 中段。死因都是外部信号,不是代码。
2. **events 逐字**:`PyTorchJobSuspended: PyTorchJob tj-…-… is suspended.` → `Killing: Stopping container pytorch` → `Deleted pod`。这是队列调度器主动收回,不是崩溃。
3. **重试不触发**:我们的车都带 `enableRetry maxRetryTimes 5 policySets=[JobFailed]`,但 suspend 产生的终态是 **stopped 不是 failed**——平台只对 failed 自动重试,**stopped 直接终态,自动重试形同虚设**。
4. **容量矛盾**:队列配额视图 GPU 67/328 远未满,但 pending 视角 50 个 RUNNING(其他租户)。gang 调度器先放行我们的 8 卡车,下个调度周期发现真实容量不足,就把刚放行的车 suspend 收回。**GUARANTeeED_PUBLIC 池在集群物理层面被其他租户占满。**
5. **波及两个会话**:我的 round3c 烟测 2 连杀;并行会话 ALFWorld B1-D 烟测 c2/c3 连杀(c1 是另一回事:脚本退出码 1 烧光 3 次重试),以及 27B 16-20h 大 formal an2kz 在 2h33m 处被杀(该车的进度损失最大)。

## 三、已采取的兜底(无需用户操作)

1. **持续自愈环**(本会话):submit → 120s 轮询至终态 → 非 succeed 记账后 600s 自动重发(tag 递增),上限 30 cycles(~数小时窗口)。容量一有真实空窗,烟测就会完整跑完。
2. **后续 formal/验收全部走同类重试环**,不依赖平台 enableRetry(它对 stopped 无效)。
3. 脚本零改动——两车死点都不在脚本控制的段位,且 dry-run/离线电池 8/8 绿。

## 四、给用户的信息与可选动作

- 若自愈环 30 cycles(~半天)内仍进不去,说明集群容量短缺会持续,可选:
  1. 联系平台管理员核实 ng1gm402 池(PodGroup 反复 suspend 的调度原因,是否他租户抢占/GUARANTEED 公平性策略);
  2. 换队列/换资源池(如果 17685 Dev 队列或别的 node 组有空容);
  3. 错峰(昨日深夜-凌晨的窗口 jvzwk/ztttj 都完整跑完,容量显然是时段性的)。
- 本上报同时覆盖并行会话(ALFWorld B1-D c2/c3、27B an2kz)——同一根因,不需要各自再写。

## 五、军规沉淀(已入记忆)

- **㊽**:`state=stopped + events PyTorchJobSuspended` = 平台外杀,脚本无辜勿查代码直接重发;`enableRetry(JobFailed)` 对 stopped 不触发,外层自愈环是唯一兜底;被杀时刻日志里的 "EXIT rc=0 line=1" 是 trap 在信号下的伪迹,rc=0 不代表成功——终态真伪必须穿透 history_logs + events 判。
- 附:stdout 被清(logs_files stdout 为空)时,`cml custom_train history_logs JOB --pod_name POD --log_type stdout` 是唯一取日志窗口。
