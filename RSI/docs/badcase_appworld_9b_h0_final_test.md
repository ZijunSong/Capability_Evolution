# AppWorld 9B H0 final_test 53 题 bad case 分析（2026-11-05）

> 数据源：`runs/eval_h0_appworld_qwen35_9b_bench_r2/eval/eval_final_test_minimal_1beba6d6_17.json`
> （H0 formal，TGC=0%，macro=0.0）+ 每题 AppWorld 官方 `evaluation/report.md` + `dbs/*.jsonl` SQL 变更日志。
> 用户质疑："9B 不至于一道题都做不对" —— **结论：模型确实在做题，但被两个系统性断点卡死，1 道都没过线。**

## 一句话结论

**41/53 题（77%）败在 answer 从未被提交**：`Finish` 动作的 `answer` 字段没有被 adapter 传给
AppWorld supervisor（`appworld_env.py:151-158` 的 Finish 分支完全没消费 `action.answer`，
也没调 `supervisor.respond()`），官方 evaluator 读到的 `predicted_answer` 恒为初始占位
`"<<NOT_GIVEN>>"`。这是 **harness 断链，不是模型能力为 0**。

## 失败模式分解（53 题 = 5 模板 × 变体）

| 模板 | 变体 | 均值分 | 有业务 DB 操作 | 平均过测 | 主失败断言 |
|---|---|---|---|---|---|
| 76f2c72（电费汇总，纯读） | 12 | 0.500 | 12/12 | 1.0/2 | 仅 `answers match` 失败 |
| 68ee2c9（文件系统） | 12 | 0.200 | 8/12 | 1.0/5 | answers + `file_system.File/Directory` 变更 |
| 3c13f5a（venmo 付款请求） | 12 | 0.167 | 12/12 | 1.0/6 | answers + `venmo.Notification/PaymentRequest` |
| 29caf6f（phone 群发） | 5 | 0.125 | 5/5 | 1.0/8 | answers + `phone.GlobalTextMessage` 等 |
| cf6abd2（simple_note 勾 to-do） | 12 | 0.125 | **0/12** | 1.0/8 | answers + `simple_note.Note` 更新 |

- 每题平均通过 1 个测试（多为 "no model changes"/"0 removed" 这类只读断言）。
- 答案断言：41 题显示 `pred='<<not_given>>'`（未提交），12 题（76f2c72 组）断言格式略异但
  supervisor DB 里 answer 字段同样是 `"<<NOT_GIVEN>>"`。**53/53 的 answer 断言全部因未提交答案而挂。**

## 证据链（answer 断链）

1. `rsi.contracts.action.Finish` 有 `answer: str | None` 字段（`action.py:29-38`）。
2. `AppWorldAdapter.step()` 的 Finish 分支只查 `self._env.task_completed()` 返回
   `finished (task_completed=...)`，**从不读取 `action.answer`**，也从不调
   `apis.supervisor.respond(...)`（`appworld_env.py:151-158`）。
3. AppWorld 官方评分链：`ground_truth/evaluation.py:24-39` →
   `predicted_answer = supervisor Task.answer 字段`；该字段只能由
   `supervisor.respond(answer)` API 写入，初始值即 `"<<NOT_GIVEN>>"`。
4. 53 题实测 supervisor DB `answer` 字段全部为 `"<<NOT_GIVEN>>"`（逐题核对 dbs/supervisor.jsonl）。
5. prompt 侧同样零指引：`prompts/h0_react_v1.md` 只说 "Submit a finish action"；
   `configs/env_docs/appworld_v1.md` 全文没有提 answer 提交机制。

讽刺案例：`07b42fd_1` 的 GT answer 是 `null`（正确答案就是"无操作"）——模型只要
`respond("null")` 就能过答案断言，但两个断点让这不可能。

## 第二类 bad case：操作打错对象（07b42fd 实锤）

`07b42fd_1`（unfollow 任务，E0 16 题）：模型对 `spotify.jsonl` 执行了 8 条
`DELETE FROM user_artist_followings WHERE id IN (200..207)`，但 base DB 里该表 id
只有 1..12——**模型把别的东西（疑 artist_id 或幻觉 id）当成了 follow 记录主键**，
DELETE 0 行生效，DB 无变化，evaluator 判 `changed_model_names=set()`。
模型"动手了但打错靶子"。

`cf6abd2` 组（最简单 difficulty-1 题，12/12 零业务操作）：simple_note 勾 to-do 都没写成
——模型在这组完全没有成功调用任何业务 API。

## 测量盲区（顺带发现）

- 所有实验的 `logs/api_calls.jsonl` 都是 0 字节——RSI loop 没有把模型的 python_exec
  代码/输出写入 AppWorld 的 api 日志，**中途行为（读了什么、算了什么）无法事后审计**。
  建议后续在 adapter 的 python_exec 分支同步写 api_calls.jsonl（AppWorld 官方格式）。
- `per_task.steps`（含 trace）只在内存，run 目录无落盘——轨迹审计同样依赖重跑。

## 对 E1 PLATEAU 的解释

E1 三战役（appworld-9B 3gwab/vb3b5、webshop-27B evimr）全 0.0 与本分析一致：
在"answer 恒 NOT_GIVEN ⇒ 答案断言必挂 ⇒ strict success 恒 0"的 harness 下，
**任何候选组件都无法产生非零区分度**（除非组件自己去修 answer 提交——这恰是
self-evolution 该发现的第一优先修复，但 9B proposer 没能想到）。
webshop 域没有 answer 断链问题，所以 r9 能出 0.45 champion。

## 修复建议（按优先级）

1. **P0 adapter 补 answer 链**：`Finish` 分支若 `action.answer` 非空，调用
   `env.execute("apis.supervisor.show_account_passwords()")` 之外的正确 API——按 AppWorld
   官方协议是 `python_exec` 内 `apis.supervisor.respond(<answer>)`（或 env 直接
   `self._env.requester.request("supervisor", "respond", answer=...)`）。
   同时 prompt/env_doc 加一行"finish 前必须先 respond 答案"或让 Finish 自动代为 respond。
2. **P0 对照实验**：修复后重跑 E0-ReAct（16 题，53min）——预期答案断言解禁后 TGC 显著
   非零（41 题里大量"只差答案"的题会得分），这才是 9B 真实水平。
3. **P1 id 打错靶**：属模型能力问题，E1 的 progress 攻略（error message 回读、verify-after-mutate）
   正对症；可把"操作后 verify 影响行数"写进 env doc conventions。
4. **P1 测量盲区**：python_exec 同步写 api_calls.jsonl；per_task steps 落盘到 run 目录。
