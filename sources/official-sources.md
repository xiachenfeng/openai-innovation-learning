# Official OpenAI Sources

Last verified: 2026-09-13

核验方式说明：
- **搜索命中**：2026-09-13 用限定 openai.com 域名的搜索确认 URL 存在，未打开页面；
- **知识确认**：URL 来自模型记忆且属于 2025 年中之前的经典页面，本次未逐条打开；
- **待核验**：本次新增、来自记忆、需在首次使用时打开确认。

2026-12-28 实测 curl 可以取到 openai.com 的页面正文，下表 OpenAI 网址都返回 200（只确认能打开，内容未逐页阅读，「核验」列不变）。此前返回 403；若又被拒绝，由用户在自己浏览器中打开。

## Track A：Pretraining & Scaling

| # | 资料 | URL | 核验 |
|---|---|---|---|
| A-1 | Unsupervised Sentiment Neuron（2017） | https://openai.com/index/unsupervised-sentiment-neuron/ | 待核验 |
| A-2 | GPT-1 页面 | https://openai.com/index/language-unsupervised/ | 知识确认 |
| A-3 | GPT-1 论文 PDF | https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf | 打开确认（HTTP 200） |
| A-4 | GPT-2 | https://openai.com/index/better-language-models/ | 知识确认 |
| A-5 | Scaling Laws | https://openai.com/index/scaling-laws-for-neural-language-models/ | 知识确认 |
| A-6 | GPT-3 | https://openai.com/index/language-models-are-few-shot-learners/ | 知识确认 |
| A-7 | GPT-4 research（predictable scaling 部分） | https://openai.com/index/gpt-4-research/ | 知识确认 |
| A-8 | Generative models（2016，背景） | https://openai.com/index/generative-models/ | 知识确认 |
| A-9 | An Empirical Model of Large-Batch Training（McCandlish 等，2018，梯度噪声尺度与临界 batch） | https://arxiv.org/abs/1812.06162 | 知识确认，A5 §11.4 引用 |
| A-10 | Scaling Laws for Transfer（Hernandez 等，2021，有效迁移数据量） | https://arxiv.org/abs/2102.01293 | 仅凭记忆，链接与常数待核对；A4 §11.21 引用 |

## Track B：Alignment

| # | 资料 | URL | 核验 |
|---|---|---|---|
| B-1 | Learning from Human Preferences（2017） | https://openai.com/index/learning-from-human-preferences/ | 待核验 |
| B-2 | PPO（2017） | https://openai.com/index/openai-baselines-ppo/ | 待核验 |
| B-3 | Learning to Summarize with Human Feedback | https://openai.com/index/learning-to-summarize-with-human-feedback/ | 知识确认 |
| B-4 | InstructGPT | https://openai.com/index/instruction-following/ | 知识确认 |
| B-5 | ChatGPT | https://openai.com/index/chatgpt/ | 知识确认 |
| B-6 | Our approach to alignment research | https://openai.com/index/our-approach-to-alignment-research/ | 知识确认 |
| B-7 | CriticGPT | https://openai.com/index/finding-gpt4s-mistakes-with-gpt-4/ | 知识确认 |
| B-8 | Prover-Verifier Games | https://openai.com/index/prover-verifier-games-improve-legibility/ | 待核验 |
| B-9 | Weak-to-strong Generalization | https://openai.com/index/weak-to-strong-generalization/ | 待核验 |
| B-10 | Deliberative Alignment | https://openai.com/index/deliberative-alignment/ | 知识确认 |
| B-11 | Instruction Hierarchy | https://openai.com/index/the-instruction-hierarchy/ | 待核验 |
| B-12 | Model Spec | https://model-spec.openai.com/ | 待核验 |
| B-13 | CoT Monitoring | https://openai.com/index/chain-of-thought-monitoring/ | 知识确认 |
| B-14 | GPT-Red 页面 | https://openai.com/index/unlocking-self-improvement-gpt-red/ | 搜索命中 |
| B-15 | GPT-Red 论文 PDF | https://cdn.openai.com/pdf/gpt-red-automated-red-teaming-via-self-play-at-scale.pdf | 搜索命中 |
| B-16 | Deep RL from Human Preferences 论文（Christiano 等，2017，与 DeepMind 合作） | https://arxiv.org/abs/1706.03741 | 打开确认（2026-10-15，HTML v4 全文核对） |
| B-17 | PPO 论文（Schulman 等，2017） | https://arxiv.org/abs/1707.06347 | 打开确认（2026-10-15，abs 页；正文凭记忆） |
| B-18 | openai/baselines（PPO 官方实现） | https://github.com/openai/baselines | 打开确认（2026-10-15，HTTP 200） |
| B-19 | Fine-Tuning Language Models from Human Preferences（Ziegler 等，2019） | https://arxiv.org/abs/1909.08593 | 打开确认（2026-10-15，abs 页） |

## Track C：Reasoning

| # | 资料 | URL | 核验 |
|---|---|---|---|
| C-1 | Process Supervision（Let's Verify Step by Step） | https://openai.com/index/improving-mathematical-reasoning-with-process-supervision/ | 知识确认 |
| C-2 | PRM800K 数据集 | https://github.com/openai/prm800k | 待核验 |
| C-3 | o1 Learning to Reason | https://openai.com/index/learning-to-reason-with-llms/ | 搜索命中（2026-10-23） |
| C-4 | o1 System Card | https://openai.com/index/openai-o1-system-card/ | 搜索命中（2026-10-23，cdn PDF 与 arXiv 2412.16720） |
| C-5 | o3 and o4-mini | https://openai.com/index/introducing-o3-and-o4-mini/ | 知识确认 |
| C-6 | Introducing GPT-5 | https://openai.com/index/introducing-gpt-5/ | 知识确认 |
| C-7 | GPT-5 System Card | https://openai.com/index/gpt-5-system-card/ | 知识确认 |
| C-8 | GPT-5.5 System Card | https://openai.com/index/gpt-5-5-system-card/ | 搜索命中 |
| C-9 | GPT-5.6 发布 | https://openai.com/index/gpt-5-6/ | 搜索命中 |
| C-10 | GPT-5.6 System Card | https://deploymentsafety.openai.com/gpt-5-6 | 搜索命中 |
| C-11 | Reasoning effort 参数文档 | https://developers.openai.com/api/docs/guides/latest-model | 搜索命中 |

## Track D：Agents & Systems

| # | 资料 | URL | 核验 |
|---|---|---|---|
| D-1 | Codex 2021 页面 | https://openai.com/index/openai-codex/ | 待核验 |
| D-2 | WebGPT | https://openai.com/index/webgpt/ | 知识确认 |
| D-3 | New tools for building agents | https://openai.com/index/new-tools-for-building-agents/ | 知识确认 |
| D-4 | Deep Research | https://openai.com/index/introducing-deep-research/ | 知识确认 |
| D-5 | Introducing Codex（2025） | https://openai.com/index/introducing-codex/ | 知识确认 |
| D-6 | GPT-5-Codex system card addendum | https://openai.com/index/gpt-5-system-card-addendum-gpt-5-codex/ | 知识确认 |
| D-7 | Unrolling the Codex agent loop | https://openai.com/index/unrolling-the-codex-agent-loop/ | 搜索命中 |
| D-8 | Unlocking the Codex harness（App Server） | https://openai.com/index/unlocking-the-codex-harness/ | 搜索命中 |
| D-9 | Harness engineering | https://openai.com/index/harness-engineering/ | 搜索命中 |
| D-10 | Symphony | https://openai.com/index/open-source-codex-orchestration-symphony/ | 搜索命中 |
| D-11 | Codex subagents 文档 | https://learn.chatgpt.com/docs/agent-configuration/subagents | 搜索命中；2026-12-28 由 developers.openai.com/codex/subagents 跳转到此 |
| D-12 | gpt-oss | https://openai.com/index/introducing-gpt-oss/ | 知识确认 |
| D-13 | GPT-5.4 | https://openai.com/index/introducing-gpt-5-4/ | 搜索命中 |
| D-14 | GPT-5.5 | https://openai.com/index/introducing-gpt-5-5/ | 搜索命中 |
| D-15 | GPT-5.6 efficiency | https://openai.com/index/gpt-5-6-frontier-intelligence-efficiency/ | 搜索命中 |

## Track S：Survey

| # | 资料 | URL | 核验 |
|---|---|---|---|
| S-1 | CLIP | https://openai.com/index/clip/ | 知识确认 |
| S-2 | Whisper | https://openai.com/index/whisper/ | 知识确认 |
| S-3 | GPT-4o | https://openai.com/index/hello-gpt-4o/ | 知识确认 |
| S-4 | Sora / world simulators | https://openai.com/index/video-generation-models-as-world-simulators/ | 知识确认 |
| S-5 | GPT-Live | https://openai.com/index/introducing-gpt-live/ | 搜索命中 |
| S-6 | GPT-Live realtime system 博客 | https://openai.com/index/continuous-voice-interaction-with-gpt-live/ | 搜索命中 |
| S-7 | GPT-Live System Card | https://deploymentsafety.openai.com/gpt-live | 搜索命中 |

## Track F：Frontier（待分类）

| # | 资料 | URL | 核验 |
|---|---|---|---|
| F-1 | GPT-6 Astra | https://openai.com/index/gpt-6-astra/ | 搜索命中 |
| F-2 | GPT-6 Astra System Card | https://deploymentsafety.openai.com/gpt-6-astra | 搜索命中 |
| F-3 | Safety overview: GPT-6 Astra | https://openai.com/index/safety-overview-gpt-6-astra/ | 搜索命中 |
| F-4 | Path to Astra | https://openai.com/index/path-to-astra/ | 搜索命中 |
| F-5 | OpenAI Research Index | https://openai.com/research/ | 知识确认 |

## 非 OpenAI 参考（前置或对照，不得用于推断 OpenAI 内部实现）

| # | 资料 | 用途 | URL | 核验 |
|---|---|---|---|---|
| R-1 | Attention Is All You Need（2017） | A1 前置 | https://arxiv.org/abs/1706.03762 | 知识确认 |
| R-2 | Chinchilla / Training Compute-Optimal LLMs（2022） | A4 对照 | https://arxiv.org/abs/2203.15556 | 知识确认 |
| R-3 | DPO（2023） | B3 对照 | https://arxiv.org/abs/2305.18290 | 知识确认 |
| R-4 | Self-Consistency（2022） | C3 对照 | https://arxiv.org/abs/2203.11171 | 知识确认 |
| R-5 | µP / µTransfer，Tensor Programs V（2022，微软主导，OpenAI 合著；前作 Tensor Programs IV arXiv 2011.14522） | A5 §11.4 对照（lr 随宽度缩小的事后解释） | https://arxiv.org/abs/2203.03466 | 知识确认，作者名单待核对 |
| R-6 | Are Emergent Abilities of LLMs a Mirage?（Schaeffer 等，2023） | A5 §11.12 对照（涌现与阈值指标） | https://arxiv.org/abs/2304.15004 | 知识确认 |
| R-6 | A Mathematical Framework for Transformer Circuits（2021，Anthropic） | A5 §11.5 对照（两层 attention-only 模型里的 induction 电路，K-composition） | https://transformer-circuits.pub/2021/framework/index.html | 知识确认 |
| R-7 | In-context Learning and Induction Heads（2022，Anthropic） | A5 §11.5 对照（ICL 机制假设、相变证据）；Semantic Scholar 2026-10-11 引用约 1,075，在 Anthropic LLM 论文里约第 8～9 位 | https://arxiv.org/abs/2209.11895 | 知识确认，引用数 API 取得 |
| R-8 | Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks（Finn、Abbeel、Levine，2017） | A5 §11.15 对照（显式梯度式 meta-learning 与 ICL 的对照） | https://arxiv.org/abs/1703.03400 | 知识确认 |
| R-9 | Trust Region Policy Optimization（Schulman 等，UC Berkeley，2015） | B1 前置（PPO 承接的瓶颈） | https://arxiv.org/abs/1502.05477 | 打开确认（2026-10-15，abs 页） |
| R-10 | Sequence Level Training with RNNs（MIXER，Ranzato 等，Facebook，2015） | B1 §11.1 前史（LM 当策略做序列级 RL 早于 OpenAI） | https://arxiv.org/abs/1511.06732 | 待核验（凭记忆） |
| R-11 | High-Dimensional Continuous Control Using Generalized Advantage Estimation（GAE，Schulman 等，UC Berkeley，2016） | B1 §11.3 前置（PPO 的优势估计与基线 V(s)） | https://arxiv.org/abs/1506.02438 | 搜索命中（2026-10-23，arXiv v5 贡献列表） |
| R-12 | Learning to Predict by the Methods of Temporal Differences（Sutton，1988，Machine Learning 3） | B1 §11.15 前置（TD(0)、δ_t、TD(λ)） | https://doi.org/10.1007/BF00115009 | 待核验（凭记忆） |
| R-13 | Simple Statistical Gradient-Following Algorithms for Connectionist RL（REINFORCE，Williams，1992，Machine Learning 8） | B1 §11.15 前置（REINFORCE、基线） | https://doi.org/10.1007/BF00992696 | 待核验（凭记忆） |
| R-14 | Policy Gradient Methods for RL with Function Approximation（Sutton、McAllester、Singh、Mansour，NeurIPS 1999，2000 出版） | B1 §11.15 前置（策略梯度定理） | NeurIPS 1999 论文集（URL 待补） | 待核验（凭记忆） |
| R-15 | An Analysis of Actor/Critic Algorithms Using Eligibility Traces（Kimura、Kobayashi，ICML 1998） | B1 §11.17 前史（GAE 公式的早期出处） | URL 待补（题名见 Berkeley CS285 lec 6 讲义） | 搜索命中（2026-10-23，二手引用） |
| R-16 | Real-time Reinforcement Learning by Sequential Actor–Critics and Experience Replay（Wawrzyński，2009，Neural Networks） | B1 §11.17 前史（GAE 公式的早期出处之一） | URL 待补 | 待核验（题名凭记忆） |
| R-17 | Policy Invariance under Reward Transformations（Ng、Harada、Russell，ICML 1999） | B1 §11.19 对照（稀疏奖励的 reward shaping） | URL 待补 | 待核验（凭记忆） |
| R-18 | DeepSeekMath（GRPO，Shao 等，DeepSeek，2024） | B1 §11.3、§11.20 对照（无价值模型的组内基线） | https://arxiv.org/abs/2402.03300 | 待核验（凭记忆） |
| R-19 | What's Behind PPO's Collapse in Long-CoT?（VC-PPO，Yuan 等，ByteDance Seed，2025） | B1 §11.20 对照（长序列下价值模型与 GAE 衰减） | https://arxiv.org/abs/2503.01491 | 搜索命中（2026-10-23） |

## Rules

- 关于 OpenAI 当前模型和产品的事实只使用官方 OpenAI 来源；
- 未公开的参数量、网络结构和训练配方标记为 Unknown；
- System Card 是能力、安全和系统行为的重要证据；
- 新发布先进入 candidate，再决定是否修改主课程；
- "待核验"条目在首次引用前必须打开确认，确认后改状态。
