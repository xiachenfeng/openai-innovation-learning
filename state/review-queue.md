# Review Queue

规则见 `AGENTS.md`「Review queue 规则」：每周一个复测块，最多 3 题；correctness ≥ 3 且 algorithmic_mechanism ≥ 3 即通过；同一项最多复测两次（importance 4 的节点一次），用完仍没通过就移出并在概念卡记"已知缺口"。

「已复测」从首次评分之后算起，不含 lesson 里的检查题。分数不抄在这里，见 `state/answer-history.csv`。

| 复测块 | 节点 | 短板 | Importance | 已复测 | 要考什么 |
|---|---|---|---:|---:|---|
| 1（2026-12-27 出题） | A3 GPT-2（与 A5 合并） | few-shot 当成第三种读法，条件与读法没分开；第二次复测已换教法 | 4 | 1，本次为最后一次（换教法，破例） | 用自己的任务填"条件 × 读法"2×2 表 |
| 1（2026-12-27 出题） | A5 GPT-3 ICL | 信息路径没说到注意力；KV cache 生命周期不清 | 5 | 0 | 示例 → 注意力 → 查询位置 → logits；KV cache 何时丢弃；三个实验设计条件 |
| 1（2026-12-27 出题） | A2 实验解读 | 单种子结论当成立；答不出预训练为何无效 | 5 | 1，本次为最后一次 | 用差值与均值标准误判断显著性；样本是否独立；表征—任务错配 |
| 2（下周） | A4 Scaling Laws | 欠训练假象与 Chinchilla 批评的联系 | 5 | 1，下次为最后一次 | 补答第 4 问；换一个 C 用两套指数算 N、D |
| 2（下周） | A1 Transformer decoder | 多头拆分 shape；不知第二子层是 MLP | 5 | 1，下次为最后一次 | 另一组 B/T/d/n_head 填拆分五步 shape；CE 算出数值 |
| 2（下周） | A2 GPT-1 机制 | 学习率与梯度流混淆 | 5 | 0 | 四种 input transformation 拼法与取位规则；linear probe 与 full fine-tune |
