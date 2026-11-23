# Teacher 评分前缀缺陷 — 三轮未彻底解决，交人工处理

日期：2026-11-23
分支：rsi-implementation @ f962844+（§5.4-1 bank 改造之后）

## 问题一句话

审计里 teacher 对学生动作打分所用的前缀，始终是**学生自己的 prompt**，而不是
teacher branch 带 bank 指导的 prompt——导致三个 bank（webshop 5 组件、alfworld
veto champion、alfworld §5.4-1 指导版）全部测出 gap≈噪声、且 guid 版与 veto 版
数字完全相同，bank 改造的真实效果无法从审计中分辨。

## 三轮经过

1. **r6（11-22 夜）**：alfworld veto champion 审计 delta=0.0013 < 空bank控制
   0.0017。当时正确地归因到 §5.4（veto 型 bank 不改 logits），据此做了 §5.4-1
   bank 改造。审计工具本身的问题（`student_prefix_fallback` 461/461）被
   coverage=1.0 的表象掩盖。
2. **r10/r12（11-23）**：webshop 5 组件 bank 审计 delta=0.0019 vs 控制 0.0015
   （1.3x，低于 2x 门槛）；alfworld guid bank 审计 delta 与 veto 版**完全相同**
   （0.0013）。`student_prefix_fallback` 出现在两域全部 reject 计数里——此时
   才确认审计打分从未用过 teacher 侧前缀。
3. **代码根因定位（本轮）**：`opd/teacher.py` 的
   `decision_prompt_ids` 捕获块在 11-22 的 patch 中**没有真正写入文件**
   （patch 脚本在该文件上做过多次字符串替换，其中一次正则匹配失败被
   `if old_prompt not in src` 分支静默跳过——见 git log 581dd66 的 part2 patch）。
   `TeacherBranch.decision_prompt_token_ids` 恒为空 →
   `score_student_decision` 全部走 `student_prefix_fallback`。

## 已做的修复（等待验证）

- `teacher.py` 重新插入捕获块（apply_before_model 之后、首个 sample 之前，
  持久化 `tuple(prompt_ids)`）。
- 需要重跑 webshop 审计 + alfworld guid 审计（bump r 号），才能得到
  **bank 指导真实进入 teacher 前缀**的 gap 数据。

## 为什么交人工

- 三轮审计烧掉的 GPU 时间都带同一个隐藏缺陷，2x 门槛判定（webshop 1.3x
  FAIL）目前**不可信**——修复后 webshop 可能直接 PASS，T2/T3 放行决策被延误。
- 建议人工检查两点：
  1. `git show 581dd66 -- RSI/src/rsi/opd/teacher.py` 确认当时的 patch 意图
     与实际落盘差异，判断是否还有其他同样被静默跳过的 patch；
  2. 重跑前先用 toy smoke 断言 `branch.decision_prompt_token_ids` 非空
     （一个 5 行的单元测试即可防止第四轮）。

## 附：当前可信的部分

- coverage/changed-view/空bank控制等**统计口径**不受此缺陷影响；
- webshop finish 类动作 gap abs=0.009 且负向占比 46%（学生前缀下测得），
  是目前最强的"bank 有分布效应"正面信号——修复后大概率放大而非缩小。
