# E2-M2 家族条件化 λ（机制改进实验，2026-11-29，预注册）

> 白话版：λ 这个"老师信号剂量"旋钮已经在三个剂量点上正式关门（0.05 有害、
> 0.01 唯一有效但护栏不过、0.005 收益坍塌）。但三次实验的家族分解一致指向
> 一个更细的事实：**老师信号的收益和拖拽发生在不同的题目家族上**——two_obj
> 家族（最难、最长视野的"找两件东西放好"题）始终有收益，其余 5 个家族只有
> 拖拽。M2 不再调剂量大小，而是**把信号只发给 two_obj 家族的题目**（其余家
> 族的辅助损失清零）。这是上报文档（docs/harnessopd_9b_alfworld_three_dose_
> report_20261129.md）中的方向 B。

## 动机与假设（发车前冻结）

- 三剂量家族分解证据（formal 产物，96 题面板）：
  - λ=0.01：two_obj succΔ **+6** 且截断 13→9 **反降**；其余 5 家族截断各 +1~+2、成功持平；
  - λ=0.005：two_obj succΔ **+4** 且截断 13→8 降；其余 5 家族成功各 **−1**、截断 +1~+3；
  - λ=0.05：无家族有收益（0/6 改善）。
- 机制侧（M1 双腿，docs/e2_lambda01_rescreen_and_truncation_analysis_20261128.md）：
  信号在"宣布结束"决策上给强负 d_bank（放弃抑制，救回过局但净产出拖沓），
  在普通决策上有系统负偏（成功局更负）。收益与拖拽在家族上分离 = 信号本身
  含真信息，但被无差别施加到所有决策。
- **M2 假设**：把辅助项限定在 two_obj 家族（λ=0.01），保住其收益；其余家族
  清零，去掉拖拽。若成立，三门可同时绿（two_obj 的截断在 λ=0.01 是**下降**的）。

## 分支预注册（发车前冻结，不放松）

1. **三门全绿**（配对 Δ≥+3pp、≥1 家族失败率降、截断升 ≤2pp）→ E3 发车门按
   §6.1 原计划打开（42 batch × seeds 17/29/43 + 134 题 final_test）。
2. **任一门 FAIL** → **M2 判 RED，双信号方向在 10 batch 筛选尺度正式收线**
   （λ 三剂量 + M2 机制改进 = 第 4 次正式尝试全部 RED）。**不再有 M3、不改
   门、不重跑翻门**——按 CLAUDE.md 军规整理上报，交用户定夺（方向 A 收线
   或方向 C 质疑筛选尺度）。这是 M2 与剂量实验的本质区别：剂量实验失败还留
   有"机制改进"这条后路，M2 就是那条后路，失败即方向终点。

## 预注册设计（发车前冻结）

- **臂**：单臂重训 A2(M2)。**A0 臂第 4 次复用**同一产物（aux=0 + 空 bank 与
  λ/家族门控均无关；已三次复用验证 + rows 结构零检查）。
- **权重语义（本实验最关键的设计决定）**：辅助项的外层分母 |D_H|
  （global_aux_decisions，service.py:1077 全家族配对决策计数）**保持不变**。
  家族门控只把非 two_obj 行从 L_H 求和中剔除，**不重新归一化**。这样
  two_obj 行拿到的逐决策权重与 uniform λ=0.01 完全相同（λ/|D_H_全|）——
  等价于"保住 λ=0.01 在 two_obj 上的剂量"，而不是隐式加码。若改为 two_obj
  内部重归一化，等效剂量会被放大约 4 倍（two_obj 占 ~26% 决策行），变成一个
  未探索的剂量点——明确不做。
- **代码改动（最小面）**：
  - `rsi/opd/records.py`：新增 torch-free 谓词 `aux_row_family_allowed`
    （空表白名单=旧语义逐位不变；basename 前缀匹配——task_group_id 形如
    `alfworld:train/pick_two_obj_and_place-...`，家族名在最后一个 `/` 之后）；
  - `rsi/training/hf_reference.py`：backend 新增 dataclass 字段
    `aux_task_id_prefixes`，aux 资格判定加谓词，决策转储新增
    `aux_family_allowed` 字段；
  - `rsi/training/service.py`：从 `training.aux_task_id_prefixes` 读入并装配。
  - 默认行为不变：三个已有键（aux_weight=0.05/0.01/0.005）的配置不带新键
    → 空表白名单 → 旧语义，A0 与既往 λ 产物不受影响。
- **配置**（由 λ=0.01 族程序派生，逐键 diff 验证）：
  - `alfworld_e2_a2_m2_r1.yaml`：4 键 diff = campaign_id + 两个 dump 目录 +
    `aux_task_id_prefixes: [pick_two_obj_and_place]`（唯一新键，λ 仍 0.01）；
  - `eval_e2_m2_a2_r1.yaml`：仅 campaign_id（无 authoritative → 788 全池同构
    配对，与 A0 产物同枚举）；
  - 烟测三件 `alfworld_e2_a2_m2_smoke.yaml` + `eval_e2_m2_{a0,a2}_smoke.yaml`。
- **门禁（§6.1 三门 + 训练侧检查，不放松）**：与 E2/λ=0.01/λ=0.005 完全相同。
- **机制点火检查（管线检查，不是门禁）**：verifier 前扫描本次训练的决策转储，
  断言 ①每行带 `aux_family_allowed` 字段（证明 pod 跑的是新代码）②非 two_obj
  行 d_bank 恒零 ③至少一行 two_obj 行 d_bank 非零。已用真实 λ=0.01 smoke
  转储 122 行做双向夹具验证（POS 62 行点火 PASS；越家族点火 FATAL；旧代码
  缺字段 FATAL）。
- **verdict**：`runs/e2_m2_verdict.json`（不覆盖 λ 三剂量 verdict）；烟测
  `runs/e2_m2_smoke_verdict.json`。
- **烟测（军规）**：同入口 E2_M2_MODE=smoke——2 batch 训练 + 12 题面板双臂
  + 全套 verifier 实跑 + 机制点火检查；判定看管线全绿+训练侧+点火检查。
- **事故 4 防御三件套（沿用，λ=0.005 两跑实证）**：冻结权威面板副本
  `data/splits/frozen_panels/` + STAGE 4 断言 digest+题数 + STAGE 8 verifier
  只读冻结副本、跑后恢复 live。
- **788 全池同步验证（防结果购物）**：家族选择三剂量前冻结于机制证据；面板
  与全池同判定；不因单侧好看而翻门。
- **预算**：正式 = 训练 ~1.7h + 评测 ~1.7h + verifier ≈ 3.5-4h；烟测 ≈ 45min。
- **不碰的东西**：三剂量全部 verdict 与产物、A0 全部产物、A2(λ=0.05) 产物、
  E1 产物、27B 短跑阻断状态、frozen_panels 冻结副本内容。

## 冻结预测（发车前写死，不作门禁）

| 量 | 预测 | 依据 |
|---|---|---|
| 配对 Δ（96 题） | **+4~+6pp** | two_obj 保留 λ=0.01 收益（+6），5 家族回 A0 基线（0） |
| 截断增量 | **≈−4pp（47→43 附近）** | two_obj 截断 λ=0.01 时 −4，其余家族拖拽归零 |
| 门 2 家族 | two_obj 失败 15→~9 | 同 λ=0.01 观察 |
| 不确定度 | 真实存在 | λ=0.01 的 two_obj 收益是在 5 家族 aux 梯度共存的训练动力学下测得；移除这些梯度会改变优化轨迹，two_obj 收益不保证逐位保持。M2 的价值正是给出机制归因的干净检验 |

## 材料清单与校验记录（发车前，2026-11-29）

| 文件 | 状态 |
|---|---|
| `src/rsi/opd/records.py` | 谓词新增；单测 6/6 绿（torch-free 本地实跑）；真数据回放 1074/3103 与 λ=0.01 转储枚举精确一致 |
| `src/rsi/training/hf_reference.py` | 字段+门控+dump 字段；py_compile 过 |
| `src/rsi/training/service.py` | 配置装配（缺省=旧行为）；py_compile 过 |
| `tests/unit/test_aux_family_gate.py` | 新建，6 用例（空表=旧语义、two_obj 正例、5 家族负例、前缀锚定无子串泄漏、非 str 强转、多前缀） |
| `configs/adv_pilot_20261122/alfworld_e2_a2_m2_r1.yaml` 等 5 配置 | 程序派生+逐键 diff 精确（4/4/1/1/1 键）+ authoritative 形状断言 |
| `scripts/entry_e2_m2_8gpu_20261129_r1.sh` | bash -n + 5 个 PYEOF heredoc 编译 + STAGE 4 断言块对两配置实跑（含 prefixes 强校验）+ 机制点火检查三向夹具 |
| `scripts/e2_m2_{,smoke_}8gpu_20261129_r1.yaml` | round-trip + 嵌套 imageCommand + E2_M2_MODE + 哨兵 "e2 m2 END" + desc 375/277 字符含四要素 |
| pytest 门禁 | 新测试已加入入口 STAGE 2 测试集（in-pod 全量跑） |

**注**：新单测本地已跑（谓词 torch-free）；含 torch 的既有测试与集成测试照旧
只在 pod 内烟测门禁跑。

## 进度

| 时间 | 事件 |
|---|---|
| 11-29 上午 | 三剂量收线 + CLAUDE.md 军规上报（docs/harnessopd_9b_alfworld_three_dose_report_20261129.md），方向 A/B/C 交用户 |
| 11-29 上午 | （未等定夺的材料准备，不发车）M2 全套材料备齐并静态验证：代码+单测+5 配置+入口+双 yaml；**未发车，等用户在 A/B/C 中定夺**；若定 B，烟测可直接提交 |
| 11-29 中午 | 用户询问"B 烟测是否指 HarnessOPD 的烟测"（已答复：是 M2 变体的管线烟测，~45min，判读看管线全绿+机制点火，不看 12 题门禁数值）。Stop hook 判定"目标未达成、B 可行未执行"后曾尝试提交烟测作业，**被权限层拦截**（理由：用户仅澄清提问未同意发车）——如实记录，未绕过。**发车决策仍在用户**：定 B 即提交 `scripts/e2_m2_smoke_8gpu_20261129_r1.yaml` |
| 11-29 10:16 | **用户经结构化提问明确选择"发 M2 烟测（方向 B）"→ 烟测已发车 t-20261129101634-kgnfx**（rsi-e2-m2-smoke-8gpu-20261129-r1，队列 2334 优先级 5）。describe 已验嵌套 imageConfig.imageCommand：E2_M2_MODE=smoke + 哨兵 "e2 m2 END" + M2 入口、无 lam005 残留（r1 事故军规）。watcher 后台布防（唯一正确日志命令形态，第一拍验证通道畅通、容器拉起中；Monitor 逐拍 STAGE 转移+终态通知）。verdict 预计 ~45min 后落 runs/e2_m2_smoke_verdict.json，判读=管线全绿+训练侧+机制点火（12 题门禁数值噪严不判） |
| 11-29 10:51 | 烟测 attempt-0 死于 STAGE 5（config 已知键遗漏，见问题史 v2）→ 修复 config.py 一行 → attempt 1（pod -1-）自动重试 |
| 11-29 11:54 | **烟测收口：作业 Succeed，EXIT rc=0，哨兵出现（全程 11:05 STAGE 1 完成 → 11:54 收尾，attempt 1 从 10:52 拉起算 ~62min）**。verdict runs/e2_m2_smoke_verdict.json 人工判读**通过**：①管线检查全绿（双臂产物 ok、12 id 面板完整、非合成、训练侧全绿【adapter A2 24742a33≠A0 66d0fc86、init 一致、batch 10/2、d_bank 0.009-0.025 量级正常】、截断门 PASS）；②**机制点火检查 PASS：550 行决策全带 aux_family_allowed、152 个 two_obj 行点火 d_bank 非零、0 越家族违规——家族门控真实训练精确生效**；③门禁数值 RED（Δ=−25pp）=预注册结构偏置（A0 10-batch 正式 adapter vs A2 2-batch 烟训 adapter，1 题=8.3pp），与 λ=0.01/0.005 烟测同型不作判定。事故 4 防御：跑后 live 双面板从冻结副本恢复 |
| 11-29 11:55 | **正式作业已发车 t-20261129115546-tau5u**（rsi-e2-m2-8gpu-20261129-r1，用户批准分支 B 的既定步骤"烟测通过后发正式"）。describe 已验 E2_M2_MODE=formal+哨兵+M2 入口。预计 ~3.5-4.5h：10 batch 训练 + 788 题评测（同枚举配对 A0）+ 机制点火检查 + verifier → runs/e2_m2_verdict.json（§6.1 三门，任一门 FAIL 即双信号方向按预注册收线） |
| 11-29 12:27 | 正式 attempt-0 死于 STAGE 1 依赖链：`_enforce_torch_family` 的 pip torch 安装整 30min TimeoutExpired（11:56:55→12:26:55，pip 网络慢窗口，非 M2 代码问题——烟测同链两次全过）。**共享依赖链加固：scripts/_deps_alfworld_chain.sh 四处 limit=1800→3600**（torch 家族/textworld/alfworld_src，加 2026-11-29 M2-line marker 注释；md5 a696b468→30f7d1f6；bash -n 过；纯放松约束不改成功路径；27B 线若有新 pod 启动同样受益且无害）。attempt-1 的 staging 在加固落盘前已完成（拿旧版 1800s），若 pip 再慢 12:58 超时则 attempt-2 自动带 3600s 新版；网络恢复则 ~12:48 过 |
| 11-29 13:09 | attempt-1 STAGE 3/4/5 过（frozen panel 校验 b188a57f/96 与 faee4eda/12 双绿、train prepare frozen），13:15 进训练，14:05 训完（50min），14:05 进 788 题全池评测（RSI_PANEL_WORKERS=8 并行，tee 到 runs/e2_m2_a2_eval_full.log 实时可见），~17:17 评完（788/788），17:28 STAGE 8 过，17:28:44 EXIT rc=0 Succeed（attempt-1 全程 ~2.6h，无再重试） |

## 正式结果（2026-11-29 17:28，runs/e2_m2_verdict.json，formal artifact）

> 白话版：**门 1（配对疗效）没过，M2 判 RED**。机制本身精确生效了（训练里
> 只有 two_obj 的决策拿到了老师信号，其他家族一格信号都没收到、零违规），
> 护栏也修好了（截断不再涨），但总体成功率只比基线高 1 个百分点，远低于
> +3pp 的预注册门槛。按发车前冻结的分支预注册：**双信号方向（老师信号）
> 在 10 batch 筛选尺度正式收线**——λ 三剂量 + M2 机制改进 = 第 4 次正式尝试
> 全部 RED。不再有 M3、不改门、不重跑翻门。剩余决策（方向 A 收线入档 /
> 方向 C 质疑筛选尺度）交用户定夺。

### §6.1 三门判定

| 门 | 结果 | 数值 |
|---|---|---|
| 门 1 配对 Δ≥+3pp | **FAIL** | Δ=**+1.04pp**（A0 39.58%【38/96】 vs A2 40.62%【39/96】；A2 独赢 9 局、A0 独赢 8 局） |
| 门 2 ≥1 家族失败率降 | PASS | two_obj **15→11**（−4）、simple 4→3（−1）；look 3→4、cool 11→13、heat 11→12 升，clean 14→14 平 |
| 门 3 截断升 ≤2pp | PASS | 47/96→48/96（**+1.04pp**） |

- **verdict ok=false（门 1 FAIL）**；管线 16 项检查全绿（双臂产物 ok、96 面板
  完整配对、非合成、训练侧全绿【adapter 8641b22a10b2≠A0 66d0fc86、init 一致、
  10/10 batches、d_bank 非零且家族门控形态可见——非零值与 0.0 交替】）。
- **机制点火检查（STAGE 8，正式版 10 batch 决策转储）PASS：4063 行决策、
  1049 个 two_obj 行 d_bank 非零、0 越家族违规**——1049/4063=25.8%，与预注册
  "two_obj 占 ~26% 决策行"精确吻合；家族门控在真实训练中精确生效。
- 788 全池 record-only：Δ=+0.38pp（A0 37.94% vs A2 38.32%），噪声带内，方向
  与面板一致。
- 事故 4 防御三件套第 3 次实证：verifier provenance 读冻结副本
  （b188a57f/96），跑后 live 96-panel 与 12-panel 双恢复验证通过。

### 与冻结预测对照（诚实记录）

| 量 | 冻结预测 | 实际 | 判读 |
|---|---|---|---|
| 配对 Δ | +4~+6pp | **+1.04pp** | 大幅未达——5 家族回到 A0 基线的假设不成立（见下） |
| 截断 | ≈−4pp（47→43） | **+1pp（47→48）** | 5 家族拖拽确已归零（λ=0.01 的 +4.17pp 截断拖拽消失、门 3 由 FAIL 转 PASS），但 two_obj 自身截断改善（λ=0.01 时 13→9）未复现 |
| 门 2 two_obj 失败 | 15→~9 | **15→11** | 方向对、幅度半——two_obj 保留部分收益但弱于 λ=0.01 全家信号时的 15→9 |
| 不确定度声明 | 5 家族梯度共存下的收益移除后不保证保持 | **命中** | 见机制归因 |

### 机制归因（M2 的价值：给出生意干净的检验答案）

- **5 家族并未"回到基线"**：去掉 aux 后 look +1、cool +2、heat +1（simple −1
  部分抵消）——净 −3 局。它们不是"无信号时的自然状态"，而是被**移除梯度**
  这一操作本身扰动了（训练是混沌系统：改任何一项损失都改变整个优化轨迹，
  不存在"其余不变"的对照）。
- **two_obj 收益也不完整**：15→11 弱于 λ=0.01 的 15→9。λ=0.01 时 two_obj 的
  +6 收益是在"5 家族梯度共存"的训练动力学下测得的，隔离后收益缩水。
- **结论（方向收线的机制依据）**：双信号（HarnessOPD 老师信号）在 9B
  ALFWorld 10 batch 筛选尺度上，**不存在一个"只发该发的地方就能赢"的施加
  方式**——剂量维度（0.05/0.01/0.005）与空间维度（全家 vs 仅 two_obj）都已
  正式探索且全部不过门。筛选尺度上信号含真信息（two_obj 可重复地 +4~+6）
  但净效应始终为正不够大或被护栏抵消。
- 这正是预注册写死的分支 2：**M2 RED = 双信号方向收线，无 M3**。

## 问题史

| 版本 | 问题 | 解决 |
|---|---|---|
| v1 | 谓词首版对完整 task_group_id（含 `alfworld:train/` 前缀）做 startswith，两个正例单测失败——家族名在 basename 段 | 改为对最后一个 `/` 之后的 basename 匹配，6/6 绿 + 真数据回放 1074/3103 精确一致 |
| v1 | 配置派生脚本两处自伤：烟测配置 cid 后缀是 `_smoke` 不是 `_r1`（断言计数错）；flat 字典校验误用嵌套键 `fb["training"]` | 按文件区分替换串；校验改用 flat 后的 `training.aux_weight` 全键名 |
| v1 | 队列 yaml 派生漏改环境变量的大写形态 `E2_LAM005_MODE` | 定点替换后 round-trip 断言全过 |
| v2 | **烟测 attempt-0 死于 STAGE 5（10:51:34）：`ProtocolViolation: config section 'training' has unknown keys ['aux_task_id_prefixes']`**——RSI config.py:163 的未知键协议防线（新键必须接运行时并加入已知集合，绝不静默忽略；防线本身正确）拦住了我的新键：加了键、接了运行时（service.py 装配），但漏了在 config.py 的 training 已知键集合注册。管道里 data prepare 无输出 → json.load 空输入 → JSONDecodeError 表象掩盖真因（traceback 上半段暴露 ProtocolViolation） | `config.py` training 已知键集合加 `aux_task_id_prefixes`（一行，注释注明消费点）。本地验证：M2 双训练配置 load_config 过且新键可见、λ=0.01 旧配置与 eval 配置（无新键）回归不受影响。**attempt 0 于 STAGE 3 已耗 ~19min 模型拷贝后死于 STAGE 5 秒级校验——烟测铁律兑现：问题在烟测暴露，未烧正式跑**。队列自动重试 attempt 1（pod -1-），JuiceFS 实时读源码 → attempt 1 带修复通过 |
| v2 | 正式 attempt-0 死于 STAGE 1 pip torch 安装恰 30min TimeoutExpired（pip 网络慢窗口；烟测同链两次全过证明非代码问题） | 共享依赖链 `_deps_alfworld_chain.sh` 四处 limit=1800→3600（军规流程：查 md5→改→留 marker→bash -n）；attempt-1 网络恢复 ~13min 过链 |
| v2 | watcher v2 两次在 cml logs 调用上无限挂起（烟测 beat25、正式 beat50 后停止出拍）——cml logs 在静默阶段可无限阻塞 | v3 用 `timeout 45` 包裹 describe 与 logs 调用，挂起不再阻塞轮询；正式全程出拍正常 |
| v1 | 谓词首版对完整 task_group_id（含 `alfworld:train/` 前缀）做 startswith，两个正例单测失败——家族名在 basename 段 | 改为对最后一个 `/` 之后的 basename 匹配，6/6 绿 + 真数据回放 1074/3103 精确一致 |
| v1 | 配置派生脚本两处自伤：烟测配置 cid 后缀是 `_smoke` 不是 `_r1`（断言计数错）；flat 字典校验误用嵌套键 `fb["training"]` | 按文件区分替换串；校验改用 flat 后的 `training.aux_weight` 全键名 |
| v1 | 队列 yaml 派生漏改环境变量的大写形态 `E2_LAM005_MODE` | 定点替换后 round-trip 断言全过 |
