# Current Learning State

Last updated: 2026-12-27（流程规则调整；本文件只写阶段、当前任务和决定）

## Long-term Goal

沿四条主线掌握 OpenAI 的公开算法创新：Pretraining & Scaling、Alignment、Reasoning、Agents & Systems。Multimodal 与 Voice 只做 survey。

## Time Budget

每周 3～4 小时，用户偏好拆成多次 40 分钟。目标：转岗。算力：一台 NVIDIA 4090 云主机。模型 API key：进 Track C（E5）前办。

时间分配规则（幂律原则，见 curriculum.md 设计原则 2）：
- 每周最多一个课程节点，不因为"感觉慢"加速；
- importance 5 节点未到 mastery 2 不进入下一节，两次复测后仍不到就记为已知缺口并放行；2 → 3 靠迁移题或实验结果解读题（见 curriculum.md 设计原则 2）；
- 每周一个 40 分钟复测块，最多 3 题；
- importance 4 节点复测一次后无论分数直接走，不追加课时；
- 周报里记录"本周耗时最多的节点及其 importance"，连续两周不是 5 就要调整。

## Current Phase

Track B 第 1 周（2026-10-15 起；10-26 之后停了约两个月，2026-12-27 恢复）。用户 10-15 决定在 A5 复测与 E3 之前先开 Track B；A5 的复测、E3 与 Track A 因果表并行补，不阻塞 B 线。

## Current Focus

B1 PPO 与 Learning from Human Preferences：已讲解，复述与检查题未交，交齐之前追问不入卡。

掌握度见 `state/mastery.md`，错题见 `state/mistakes.md`，复测安排见 `state/review-queue.md`，这里不抄。

## Source Baseline

截至 2026-09-13：GPT 主线最新公开模型为 GPT-6 Astra（2026-09-03 发布，尚未纳入课程，见 knowledge/F-frontier）。GPT-5.6 系列（Sol/Terra/Luna）为课程 Track C、D 引用的最新已分类版本。所有前沿模型的完整底层架构均未公开。

## Recent Progress

2026-09-13：完成课程设计评审与重构（见 sessions/2026-09-13-course-redesign.md）。
2026-09-13：完成 8 题前置诊断，进入 A1。
2026-09-15～16：A1 讲解、六个追问写入知识卡；作业 3/5 对，softmax 重做通过；E1 骨架写好并在本地 CPU 验证参考解。
2026-09-17：追问 7、8（logits vs 注意力分数、大词表 LM head）写入知识卡；用户填空并在 4090 跑通 E1 smoke。
2026-09-17（下午）：A2 讲解完成，两道检查题（3/2 分），A2 mastery 0 → 2；新增防乱码规则 + Stop hook、图板 Artifact 规则。
2026-09-18：用户在 AutoDL 4090 填完 sft.py、跑通 16 组并推送；云主机 git 工作流（sync.sh）建立。
2026-09-19：E1 结果解读（用户答不出，讲解入卡）；A2 → 3；A3 GPT-2 讲解完成，四个追问入卡。
2026-09-19（晚）：用户跑完 run_seeds（24 行，脚本跑了两遍，seed 不完全确定）；第 1 周周报写好；source status 更新（GPT-6 Astra 09-03 发布，新增两条 watch 线索）。
2026-09-19～20：A4 Scaling Laws 讲解（图板 7 张图），九个追问入卡；E2 骨架推送；知识卡图例规范固化到 AGENTS.md（竖向、A4 可打印）；检查题两道（3/1 分），A4 保持 1。
2026-09-20：E2 两轮跑完，A4 解读复测 → mastery 2。
2026-09-27～28：复测块（A2 解读、A3 读法、A1 多头 shape、CE 手算），A2 降到 2、A3 升到 1；session 文件未保存。
2026-09-28：A5 GPT-3 与 ICL 讲解，canonical 卡 + 4 张图入卡；E3 骨架推送（commit b3f3f54）。
2026-09-29～10-11：A5 八个追问入卡（§11.1～11.8），图板加到 10 张；来源表加 A-9、R-5。
2026-10-11：A5 检查题评分 → mastery 1；新建论文台账 knowledge/papers.md（P-1～P-21）并把规则写入 AGENTS.md。
2026-10-15：B1 讲解（两篇 2017 论文），canonical 卡、图板 7 张、台账 P-25～P-28、来源 B-16～B-19 与 R-9；检查题待答。
2026-12-27（维护）：流程评审后改规则：答案与题目分开存放、追问入卡设上限、升降级只看 correctness 与 mechanism、每周一个复测块最多 3 题、实验提示只写思路；新增 `tools/sync_state.py` 与 `tools/save-session.sh`。

## Active Experiment

E3 骨架已推送，待用户填三处空并在 4090 上跑（GPT-2 四尺寸 × K × 5 组示例，SST-2）。E1、E2 完成；E2 可选第三轮（s1/s2 换 lr 1e-3）未跑。

## Next Recommended Action

顺序：复测块 1 → B1 复述与检查题 → 进 B2（E4 启动）。E3 与 Track A 因果表随时可补。具体条目见 `state/todo.md`。
