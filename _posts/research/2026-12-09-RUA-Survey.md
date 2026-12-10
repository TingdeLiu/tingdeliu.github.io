---
layout: post
lang: zh-CN
translation_id: rua-survey
title: "Robot-Use Agent 综述"
date: 2026-12-09
permalink: /RUA-Survey/
tags: [Robot-Use-Agent, Agent, Embodied-AI, Harness-Engineering, Robotics, VLA, Benchmark]
categories: research
comments: true
author: Tingde Liu
toc: true
excerpt: "Robot-Use Agent 让通用多模态大模型像操作电脑一样操作机器人。本文梳理它的定义、观测与动作接口、Harness 谱系、多篇消融研究得出的设计规律、开源模型后训练路线、基准与刷榜问题，以及延迟、验证和安全等开放问题。"
---

**Robot-Use Agent（RUA，机器人使用智能体）指的是：通用多模态大模型不做机器人专项训练，借助一层 Harness 读取相机与机体状态，调用感知与运动工具或直接写控制代码，像 Computer-Use Agent 操作电脑那样操作机器人。** 2026 年下半年，这类系统在多个操作基准上快速追平、甚至超过了专门训练的 VLA 与 WAM 策略，成为具身智能里讨论最多的方向之一。

本文沿着“是什么 → 怎么搭 → 哪些设计有效 → 怎样摆脱闭源模型 → 怎么评测 → 还缺什么”展开，覆盖 2026 年 7 月至 12 月的二十余篇论文与 RoboDojo 官方排行榜。

> **阅读范围与证据边界**：论文结论以链接的原文为准，文中数字均为作者自报结果，除非特别注明，不同论文的数字来自不同的任务子集、评测轮次和 Harness，不能直接横向比较。RoboDojo 排行榜数字取自 2026-12-09 的官方页面快照。分类方式与谱系划分属于本文的归纳，不是领域共识。
>
> 配套阅读：[《AI Agent 综述》](/AI-Agent-Survey/) 讲 Code as Policies 等前史，[《Embodied Agent 综述》](/Embodied-Agent-Harness-Survey/) 讲 Harness 与机器人运行系统的工程架构，[《Embodied Agent 论文精读》](/Embodied-Agent-Papers/) 收录了 uni-robot-agent、GPT-6-Astra-JRT 等 RUA 论文的逐篇精读。本文侧重把这些工作放到同一张图里比较。

# 1. 什么是 Robot-Use Agent {#what-is-rua}

## 1.1 从 Computer-Use 到 Robot-Use {#from-cua-to-rua}

Computer-Use Agent（CUA）看屏幕截图，决定在哪里点击、输入什么。RUA 把同样的模式搬到机器人上：模型看相机图像和关节状态，决定夹爪下一步去哪里、要不要闭合，或者写一段程序让机器人执行。

这个名字的流行与 MIT 的 Phillip Isola 在 2026 年 9 月发表的随笔 [Robot-Use Agents](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html) 有关。他的核心论点可以概括为三点：

- **机器人是大模型可调用的又一种工具**，与计算器、网络搜索和整台电脑并列；云端模型像“操纵木偶的人”一样驱动机器人本体。
- **机器人本身不必改造**：不需要新的传感器、执行器或机载 GPU，一次软件更新暴露传感器与执行器接口即可，智能从云端下发。
- **最大的影响是扩散速度**：机器人智能目前大多按机型单独调试、部署缓慢，而云端模型的基础设施已经成熟，能力可能会比预期更快地扩散到整个机器人生态。

他同时承认，LLM 驱动的机器人在性能上仍远逊于专门方案，并且存在指令间延迟高、可靠性不如成熟机器人系统、开放接口后可能被攻击等问题。

在这篇随笔之前，斯坦福的 [VIA](https://arxiv.org/abs/2607.11119)（2026-07）已经把机器人控制改写成一个“操作可视化界面”的智能体任务：现成的智能体在一个虚拟工作台里用类似鼠标的工具探查像素、设置末端执行器目标位姿，零样本完成桌面操作和真实移动操作任务。作者的结论是，编码智能体或 CUA 在某种意义上已经是机器人控制智能体。

## 1.2 与 VLA、WAM 的分工 {#rua-vs-vla}

RUA 与 VLA 并不是互相替代的关系，它们的能力来源和短板正好相反。[Toward Agentic Robotics](https://arxiv.org/abs/2611.34778) 对这种互补性的概括是：VLM 理解场景、能写策略代码，但预测 3D 夹爪位姿不准；VLA/WAM 在训练过的任务上执行又快又平滑，但遇到领域偏移、长程记忆或推理时容易失败。

| 维度 | VLA / WAM | RUA |
| :--- | :--- | :--- |
| 能力来源 | 机器人示范数据上训练或微调 | 通用多模态大模型，冻结权重，靠 Harness 接入 |
| 输出 | 高频动作块（关节或末端增量） | 工具调用、控制代码或下一步末端目标位姿 |
| 擅长 | 训练分布内的灵巧、平滑、快速执行 | 新指令、新场景、长程推理、记忆和失败恢复 |
| 短板 | 换任务、换场景后泛化差 | 3D 定位精度、推理延迟、token 成本 |
| 适配新机器人 | 通常需要新数据和再训练 | 写适配器和提示词（如 HexaShell 每个新平台 350 至 1,450 行适配代码） |

一个直观的例子来自 [PEAR](https://arxiv.org/abs/2611.18562)：在 LIBERO-Pro 上，给熟悉场景分配一个新任务时，示范微调的 π0.5 只有 0.75% 的回合成功，而他们用强化学习训练的 RUA 达到 57.4%。

## 1.3 为什么是 2026 年 {#why-2026}

“让语言模型控制机器人”并不新鲜：SayCan（2022）让 LLM 从技能库里挑技能，Code as Policies（2022）让 LLM 写机器人控制代码。旧路线的共识是 LLM 适合做高层规划，不适合完整控制，理由包括延迟、空间智能弱和对物理因果理解不足。

2026 年的变化在于前沿模型的空间推理和工具使用能力跨过了某个门槛。时间线上的几个节点：

| 时间 | 事件 |
| :--- | :--- |
| 2026-07 | RoboDojo 基准与排行榜上线，首批收录 30 个学习型策略 |
| 2026-07 | VIA 把机器人控制改写为界面操作任务 |
| 2026-09-07 | Isola 发表随笔 Robot-Use Agents |
| 2026-09-16 | RoboDojo 官方加入 GPT-6 Astra 直接控制基线，Score 28.97 |
| 2026-10 | OpenRUA、HexaShell、PyRUA-Lean、RobotWorld 等论文集中出现 |
| 2026-11-14 | RoboDojo Agent 赛道发布正式规则，不合规条目加星号 |
| 2026-11 至 12 | 开源模型后训练路线（PEAR、CaPtain、EmbodyAgent、Fast-RUA）成为新焦点 |

[Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) 把 GPT-6 Astra 的发布视为“智能体机器人”这一新范式出现的标志：几周之内，带 Harness 的前沿模型就在许多具身基准上追平或超过了任务专用策略。

# 2. 系统构成 {#anatomy}

## 2.1 一个最小闭环 {#minimal-loop}

不同 RUA 的实现差别很大，但都可以拆成同一个闭环：模型读取观测，选择动作，Harness 把动作变成机器人能执行的指令，执行后再把结果返回给模型。

```mermaid
flowchart LR
    Task["任务指令"] --> Model["多模态大模型<br/>推理与决策"]
    Model -->|"工具调用 / 代码 / 目标位姿"| Harness["Harness<br/>解析、校验、调度"]
    Harness --> Exec["运动规划与控制器<br/>或 VLA 技能"]
    Exec --> Robot["机器人<br/>仿真或真机"]
    Robot --> Obs["相机图像<br/>关节与夹爪状态"]
    Obs --> Perc["感知工具<br/>分割、深度、几何"]
    Perc -.->|"测量结果与回执"| Model
    Obs -.->|"原始观测"| Model
    classDef model fill:#e8f1fb,stroke:#4a7fb5,color:#1f3b57
    classDef harness fill:#fff4d6,stroke:#d19a1f,color:#5a4100
    classDef robot fill:#eaf6ef,stroke:#4f9a6c,color:#1f4630
    class Task,Model model
    class Harness,Perc harness
    class Exec,Robot,Obs robot
```

蓝色是模型侧，黄色是 Harness 提供的接口与工具，绿色是机器人侧。各工作的差别主要落在三处：模型能看到什么（观测接口）、模型怎样表达动作（动作接口）、谁来判断动作是否真的成功（验证）。

## 2.2 观测接口 {#observation-interface}

最简单的观测是 RGB 图像加关节状态。问题在于，模型需要把 2D 图像转换成 3D 空间关系，而这正是前沿模型最弱的地方。各家做法大致分三档：

- **只给原始数据，让模型自己算。** [OpenRUA](https://arxiv.org/abs/2610.02459) 把感知变成文件读写，模型在 96.80% 的回合里会自发写程序处理原始传感器数据、推导出度量信息。
- **把感知做成可调用工具。** [Robo-Harness K1](https://arxiv.org/abs/2609.29389) 提供区域定位、标定深度与几何、持久视觉锚点和投影抓取候选；[HexaShell](https://arxiv.org/abs/2610.23479) 用 SAM 3 分割物体，再用 NumPy 与 OpenCV 从多相机轮廓或深度图算出位置、尺寸和抓取角；[Fast-RUA](https://arxiv.org/abs/2612.06021) 发现前沿模型会花大量推理做相机内外参与几何计算，于是直接给它专用的 3D 感知工具。
- **由 Harness 直接提供场景几何。** [JustRUA](https://arxiv.org/abs/2611.16009) 发现场景几何是收益最大的一项，即使深度只是从 RGB 预测出来的也有效。

## 2.3 动作接口 {#action-interface}

动作接口决定模型用什么“语言”指挥机器人。[RUIBench](https://arxiv.org/abs/2611.31115) 把这件事称为 Robot-Use Interface（RUI），并在统一的感知与控制下交叉了 6 种动作抽象和 2 种交互形式，得到 13 种接口。本文把已有工作归成五类：

| 动作接口 | 模型输出 | 代表工作 |
| :--- | :--- | :--- |
| 可视化界面 | 在虚拟工作台里点击像素、拖动末端目标 | VIA |
| 工具调用 | 每一步调用一个运动或感知工具 | Robo-Harness K1、Auriga（直接调用模式） |
| 代码单元 | 一段 Python，组合多个原语并在本地检查、重试 | HexaShell、PyRUA-Lean、CaPtain、EmbodyAgent |
| 原生软件栈 | 在终端里直接用 ROS 2 写程序 | OpenRUA |
| 直接位姿 | 思维链之后输出下一个末端执行器位姿 | JustRUA、PEAR |

还有一类混合接口把 VLA 当成可调用的技能：模型负责规划与检查，具体抓取交给 VLA 执行，详见 [3.4 节](#hybrid)。

## 2.4 验证与恢复 {#verification}

“动作执行完”不等于“任务完成”。多篇论文独立观察到同一类失败：

- [RobotWorld](https://arxiv.org/abs/2610.10409)：智能体到达了指令位姿却丢失了物体状态，没能纠正无效动作，恢复得太晚，或者把未完成的任务当成已完成。
- [Embodied Agent Arena](https://arxiv.org/abs/2610.00854)：智能体完成了早期子目标却失去对物体的控制，把动作绑定到错误的接收区域，或者在所需物理状态成立前就停下；代码修复可以恢复执行却完成不了任务，自我复查甚至会推翻原本正确的判断。
- [RUIBench](https://arxiv.org/abs/2611.31115)：智能体经常在可观测的失败面前宣布成功，作者称之为“验证鸿沟”，认为需要在单个动作之外做任务级验证。

对应的工程做法是让 Harness 承担一部分把关：[Auriga](https://arxiv.org/abs/2611.01112) 在运动前让模型检视暂停仿真下的轨迹预览，执行中检查声明的阶段容差和抓取范围，一旦偏离就停下并把测量到的偏差返回给模型原地恢复；[CaPtain](https://arxiv.org/abs/2610.40799) 每次调用后都返回一段文字回执，只暴露带保护的运动原语。

# 3. Harness 谱系 {#harness-spectrum}

按 Harness 替模型做了多少事，可以把现有工作排成一条谱系。这里的“薄”与“厚”只描述 Harness 的职责范围，不代表好坏。

| 位置 | 代表工作 | Harness 做什么 | 模型做什么 |
| :--- | :--- | :--- | :--- |
| 极薄 | OpenRUA | 只给 ROS 2 终端和文档 | 自己写感知、运动客户端和闭环控制 |
| 薄 | VIA、RoboHarness、HexaShell | 少量通用工具与统一循环 | 组合工具完成任务 |
| 中 | PyRUA-Lean、JustRUA | 精简交互循环，控制上下文与早停 | 在代码单元内检查、重试 |
| 厚 | Robo-Harness K1、Auriga | 标定感知、轨迹预览、执行期守卫 | 基于测量结果做所有任务决策 |
| 混合 | X-Harness、GPT-6-Astra-JRT | 调度 VLA/WAM 技能 | 规划、检查和兜底 |

## 3.1 薄 Harness：相信模型自己会组织工作 {#thin-harness}

[OpenRUA](https://arxiv.org/abs/2610.02459) 提出的问题很直接：既然机器人已经有工程师用了几十年的软件栈，额外的 Harness 工程真的必要吗？它的做法是“零抽象”：只给现成的编码智能体终端访问权限、ROS 2 文档和基础工具，不编排任何工作流。用 Claude Opus 5 驱动的 Claude Code，在 CaP-Bench 上成功率 99.0%，在 LIBERO-PRO 上 87.0%。在 95.87% 的回合里，智能体会自发构建运动控制客户端（例如夹爪控制），在 50.13% 的回合里会写出根据传感器反馈调整动作的闭环程序。

[RoboHarness](https://arxiv.org/abs/2610.14018) 主张的也是“最小编码 Harness”，额外的好处是不同本体、不同工具集的轨迹可以汇聚在一起训练，Harness 也能随模型一起演化。

[HexaShell](https://arxiv.org/abs/2610.23479) 的出发点是对“刷题式”系统的担忧：最强的一批系统靠多轮试错优化任务专用代码，容易过拟合基准、利用基准漏洞，也难迁移。它只设计了 14 个基础工具（4 个运动、5 个感知、5 个状态），智能体每轮在一个 Python 单元里调用；同一套代码跑在 3 个模拟器、4 个仿真基准和真机上。用 GPT-6-Astra、不给任何任务专用输入时，RoboDojo、RoboCasa365、LIBERO-PRO、RoboTwin 2.0 的成功率分别为 69.9%、59.3%、78.3%、82.2%；加上约一页的任务技能说明后升到 85.0%、85.6%、96.7%、96.8%。真机双臂 9 个任务成功 76/90。

## 3.2 厚 Harness：用感知和执行守卫补模型的短板 {#thick-harness}

[Robo-Harness K1](https://arxiv.org/abs/2609.29389) 的判断是，VLM 作为 RUA 的主要困难是把 2D 观测转成运动所需的 3D 关系。K1 让模型先调用感知工具测量场景，再决定下一步动作，执行后再测一次。在 LIBERO-PRO 上，K1 把 Gemini 3.7 Flash 从 16.7% 提到 71.7%，把 GPT-6 Astra 从 63.3% 提到 93.3%，提升最大的是空间类任务；Gemini 智能体不经微调还能迁移到三种 RoboSuite 机械臂、RoboTwin 双臂任务和 RoboCasa 移动操作。

[Auriga](https://arxiv.org/abs/2611.01112) 先量化了 RoboDojo 上的“规划—执行鸿沟”：去掉机械臂执行环节后，GPT-6 Astra 在参考控制接口下的成功率从 22.5% 升到 76.2%，说明高层决策本身大多是对的，失败主要出在物理执行上。Auriga 让模型在显式的任务信念上做所有决策，Harness 提供标定的 3D 测量、以手指为参考的双臂控制和统一的机器人准入网关，再加上 2.4 节提到的轨迹预览与执行期容差检查，零样本弥合了 68.3% 的鸿沟。冻结后的 Auriga 在 RoboDojo 上成功率 57.7%（Score 64.0），是同模型参考 Harness 的两倍多；场景随机化下学习型策略最多下降 33.9%，Auriga 仍保持第一。

## 3.3 精简交互循环：少调用模型，少传无用观测 {#lean-loop}

前沿模型每调用一次都有延迟和 token 成本。[PyRUA-Lean](https://arxiv.org/abs/2610.01939) 让智能体把机器人原语（包括 VLA 策略）组合进 Python 单元，在本地检查和重试，只返回它请求的图像和状态。在 LIBERO-PRO、RoboTwin 2.0、RoboCasa365 的 700 个仿真任务实例上，同样的 GPT-6 Astra 规划器和原语，成功率从工具调用方式的 63.1% 升到 71.7%，在两者都解出的实例上 LLM 调用减少 49%、输入 token 减少 65%。

[JustRUA](https://arxiv.org/abs/2611.16009) 从 RoboDojo 官方 L3 Harness 出发，逐项拆解 Harness、动作接口、经验复用和场景几何的作用。结论是：一个保留完整回合历史、每段运动提前停止的精简 Harness 就能走很远；经验复用会改变模型行为但不是免费的；场景几何帮助最大。只保留最重要的几项，没有学习型策略、自我改进循环或任务专用调参，RoboDojo Score 从 29.7 升到 50.3。

## 3.4 VLM 与 VLA 混合 {#hybrid}

[Toward Agentic Robotics](https://arxiv.org/abs/2611.34778) 把 VLM 的推理与感知和 VLA/WAM 的精确控制组合在一个策略 Harness 里。它指出 Harness 的设计空间有几千种配置，同样的模型换配置能差几十个点，而测一种设计就要几千次 rollout。作者在 8 个仿真基准、6 个 VLM 和 15 个 VLA/WAM 检查点上跑了超过 47 万次 rollout，做了 7 组对照实验，结论是有效的 Harness 必须同时适配 VLM 和 VLA/WAM 的能力。参考配方 X-Harness 不更新任何权重，在记忆、推理和领域偏移任务上把基础策略最多提升 42.8 个点。

博客已精读的 [GPT-6-Astra-JRT](/Embodied-Agent-Papers/#gpt-6-astra-jrt) 也做过类似的控制框架消融：慢速、擅长推理的 GPT-6-Astra 作为 System 2，RoboDojo 微调的 π0.5 作为执行端，比较不同的协作方式与动作接口。

# 4. 设计规律 {#design-lessons}

JustRUA、Embo-Harness、RUIBench 和 X-Harness 四项研究都在做“固定模型、改 Harness”的对照实验。把它们放在一起，能看到几条相对一致的规律。

## 4.1 Harness 的影响和模型一样大 {#harness-matters}

| 研究 | 只改 Harness 或接口带来的变化 |
| :--- | :--- |
| [RUIBench](https://arxiv.org/abs/2611.31115) | 只换 RUI，前沿智能体成功率 45% → 81%，微调过的 4B 模型 13% → 47% |
| [JustRUA](https://arxiv.org/abs/2611.16009) | RoboDojo Score 29.7 → 50.3 |
| [Robo-Harness K1](https://arxiv.org/abs/2609.29389) | LIBERO-PRO 上 Gemini 3.7 Flash 16.7% → 71.7% |
| [Auriga](https://arxiv.org/abs/2611.01112) | 同模型下 RoboDojo 成功率为参考 Harness 的两倍多 |
| [X-Harness](https://arxiv.org/abs/2611.34778) | 不更新权重，基础策略最多提升 42.8 个点 |
| [uni-robot-agent](/Embodied-Agent-Papers/#uni-robot-agent) | 同一个开源模型，换成该 Harness 后比最强的比较 Harness 高 10.38 分 |

直接的推论是：比较“哪个模型更适合做 RUA”时必须固定 Harness，否则比较的其实是 Harness。

## 4.2 空间目标比低层轨迹更关键 {#geometry}

[Embo-Harness](https://arxiv.org/abs/2611.31201) 研究了提示、规划、动作执行和工具使用四个组件，总结出六条经验发现，在 RoboLab-120 上成功率 83.3%，比最强的已报告基线高 26.2 个百分点，真机四项任务零样本成功 15/20。它的受控干预实验显示，所研究的模型更依赖准确的空间目标估计，而不是显式生成低层关节或轨迹。

这与 JustRUA（场景几何收益最大）、K1（空间任务提升最大）、Fast-RUA（给模型 3D 感知工具以减轻计算负担）的观察一致：RUA 的瓶颈主要不在“怎么动”，而在“目标在哪里”。

## 4.3 少做无用决策，保留关键反馈 {#fewer-decisions}

RUIBench 的分析认为，有效的接口会减少不必要的决策，同时保留必要的反馈，收益大小还取决于智能体行为和物理不确定性。Embo-Harness 的配方也优先利用模型原生的视觉推理和工具使用能力，而不是手工设计的计划、技能或动作先验；它还给出了动作表示、动作分块、推理强度、视觉观测和短多动作序列的有效选择。

PyRUA-Lean 的代码单元把局部检查与重试留在本地，JustRUA 的早停把一段运动拆成可中断的片段，两者都是在压缩决策次数的同时不丢掉反馈。

## 4.4 研究之间的分歧 {#open-disagreements}

这些研究也并非处处一致，至少有三处值得注意：

- **Harness 该厚还是该薄？** OpenRUA 与 HexaShell 认为通用工具加强模型就够了，厚重的定制层反而容易过拟合；Auriga 与 K1 则认为标定感知和执行守卫是弥合规划—执行鸿沟的关键。两类工作的基准和模型不同，目前还没有同条件下的直接对比。
- **要不要引入 VLA？** X-Harness 和 GPT-6-Astra-JRT 认为 VLM 与 VLA 应该分工；HexaShell、Auriga 和 PyRUA-Lean 在 RoboDojo 上不用任何 VLA 也取得了高分。答案可能取决于任务对动作精细程度和速度的要求。
- **经验复用是否值得？** JustRUA 发现经验复用改变模型行为但不是免费午餐；RoboDojo 排行榜则因提示词中混入任务专用攻略而开始给条目加星号（见 [6.2 节](#leaderboard-integrity)）。“可复用的经验”和“针对基准的作弊”之间的界线还需要更清楚的定义。

# 5. 开源模型与后训练 {#post-training}

## 5.1 为什么要摆脱闭源模型 {#why-open}

截至 2026 年 11 月，强 RUA 几乎都依赖 GPT-6 Astra、Claude Fable 5.2 这类闭源前沿模型。这带来三个问题：无法通过训练进一步改进模型本身；推理延迟高，[Fast-RUA](https://arxiv.org/abs/2612.06021) 指出单个任务可能耗时几十分钟；不能本地部署。

开源模型的起点很低。[Embodied Agent Arena](https://arxiv.org/abs/2610.00854) 用 1,000 个案例评测了 10 个 VLM 智能体，闭源模型在几何、空间推理、可供性、任务规划和操作五个领域全部领先，开源模型有一定空间推理能力，但规划和操作成功率明显更低。[EmbodyAgent](https://arxiv.org/abs/2611.26196) 也观察到，开箱即用的开源 VLM 在交互式工具协议上完全失败。

## 5.2 统一 Harness 下的开源基线 {#open-baselines}

[uni-robot-agent](https://arxiv.org/abs/2611.01560) 是第一份系统的开源模型 RUA 基线：不使用特权输入时，开箱即用的 Qwen3.8-Flash-Next 在 RoboDojo 上 Score 31.39，超过了已发表的 GPT-6 Astra-RoboProbe 结果 28.97 和许多 VLA/WAM 基线，并在 19 个真实任务上表现有竞争力。作者跨模型代际、家族和规模的分析把有效的机器人使用归结为四种通用能力，建议未来的 RUA 训练同时发展它们。博客的[精读](/Embodied-Agent-Papers/#uni-robot-agent)有更多细节。

## 5.3 SFT 加强化学习 {#sft-rl}

主流路线是先用前沿模型的成功轨迹做监督微调，教会小模型使用 Harness 的接口，再在仿真里做多轮强化学习。各工作的主要差别在信用分配和训练目标上：

| 工作 | 基础模型 | 关键设计 | 主要结果（作者自报） |
| :--- | :--- | :--- | :--- |
| [EmbodyAgent](https://arxiv.org/abs/2611.26196) | 9B 开源 VLM | 黑盒教师合成数据 → SFT → 组相对优势在线 RL，运行时错误惩罚 | LIBERO Spatial 留出状态 0/100 → 14/100（SFT）→ 84/100（RL） |
| [CaPtain](https://arxiv.org/abs/2610.40799) | Qwen3.5-4B | 读取仿真特权状态的物理 critic，为每次请求按成功概率变化分配信用，测试时移除 | 留出 LIBERO 73.8%（SFT 后 55.4%），LIBERO-PRO 78.5% |
| [AgenticRoboRL](https://arxiv.org/abs/2610.28589) | 9B 规划器 | 用 Harness 专属适配器把不同执行机制接入同一条 RL 流水线 | LIBERO-PRO 18.1% → 71.0% |
| [Fast-RUA](https://arxiv.org/abs/2612.06021) | Qwen | 3D 感知工具 + 简洁推理的专家轨迹 SFT + 仿真 RL | 单次工具调用不到 1 秒；LIBERO 约 10 小时 30 次 RL 更新后达 88.76% |
| [PyRUA-Lean Coder](https://arxiv.org/abs/2610.01939) | 4B | 在 45 个 LIBERO-PRO 实例上用 GRPO 训练 | 未见实例 18.8% → 44.1%，超过 Qwen3.5-27B 基础模型 |
| [Robo-Harness K1](https://arxiv.org/abs/2609.29389) | Qwen3.5-9B | 用 107 条前沿模型成功轨迹蒸馏 | 新初始状态 44.2%，同数据训练的 OpenVLA 为 30.2% |

两个值得记住的细节：CaPtain 去掉 critic 的信用分配会损失 7.1 个点，说明长交互回合里“哪一步做对了”的信用分配是关键；EmbodyAgent 发现对可执行代码做基于结果的 RL 会诱发一种自我强化的运行时错误模式，需要按失败类别监控并在采样端筛选数据。

## 5.4 不用 Harness 的仿真强化学习 {#rurl}

[PEAR](https://arxiv.org/abs/2611.18562)（Training Reasoning Models in Simulation to Natively Use Real Robots）走得更远：仿照前沿模型学会 Computer Use 的方式，模型观察环境、在思维链里推理、输出下一个末端执行器位姿，不经过任何 Harness，也不使用示范。作者搭建了 Post-training Engine for Agentic Robotics（PEAR），用机器人使用强化学习（RURL）在仿真里大规模训练一个 27B 开源推理模型。

- 在 LIBERO 和 RoboDojo 上训练后，真实双臂机器人上的试验成功率 60%，基础模型为 0。
- LIBERO 成功率从 1.6% 升到 74.4%，接近最高推理强度下的 GPT-6 Astra 与 GPT-6.1 Sol。
- 技能能迁移到未见过的机器人、真实世界和新指令。
- 在九个推理、编程和视觉基准上没有可测量的能力下降。

作者据此认为，机器人使用强化学习可以成为基础模型后训练的常规组成部分。这条路线如果成立，RUA 会从“外挂 Harness”变成基础模型的原生能力，就像 Computer Use 今天的状态。

# 6. 基准与评测 {#benchmarks}

## 6.1 主要基准 {#benchmark-list}

RUA 论文最常用的仍是为 VLA 设计的操作基准（LIBERO、LIBERO-PRO、RoboTwin 2.0、RoboCasa365、SimplerEnv、CaP-Bench），同时出现了几个专门面向智能体的基准：

| 基准 | 规模 | 特点 |
| :--- | :--- | :--- |
| [RoboDojo](https://arxiv.org/abs/2607.04434) | 42 项仿真任务、18 项真机任务 | 泛化、记忆、精度、长程、开放词汇五个维度；设独立的 Agent 赛道 |
| [RobotWorld](https://arxiv.org/abs/2610.10409) | 84 项任务 | 覆盖操作、移动操作、腿足运动、驾驶和飞行控制，带交互预算和可执行成功检查 |
| [Embodied Playground](https://arxiv.org/abs/2610.27039) | 410 个任务环境，精选 EP-100 | 长程任务，独立检查目标完成、任务规则遵守和物理有效性 |
| [Embodied Agent Arena](https://arxiv.org/abs/2610.00854) | 1,000 个案例 | 几何、空间推理、可供性、任务规划、操作五个领域，含 168 例 GeoProbe |
| [RUIBench](https://arxiv.org/abs/2611.31115) | 30 项操作任务、5 个套件 | 专门比较动作接口：世界知识、上下文学习、探索、动态交互、接触密集操作 |

RobotWorld 还观察到不同模型的强项不同：Astra 在空间与受约束接触类目标上成功更多，Opus 5.5 在连续平衡与定时交互类目标上成功更多。

## 6.2 刷榜与评测规则 {#leaderboard-integrity}

RoboDojo 是目前 RUA 的主要竞技场，它的排行榜演变也很能说明问题。官方在 2026-09-16 加入的 GPT-6 Astra 直接控制基线（RoboDojo Team 提交）Score 只有 28.97，GPT-5.5 和 DeepSeek V4.1 Flash 都接近 0。此后各团队提交的 Agent 方案分数迅速攀升，直到暴露出评测口径问题：部分条目在提示词里加入了任务专用攻略、检查器容差、固定目标坐标等内容。

官方的应对分两步：

- **2026-11-14**：发布 Agent 赛道正式规则和标准化任务提示，不符合新规则的已有条目加星号并附说明。
- **2026-11-28**：规则发布前已排队的大量不合规提交仍会被评测，但星号标注更醒目；Agent 榜分“分离”与“混合”两种视图，只有混合视图把带星号的条目纳入排名，且这些结果不算完全合规的官方 Agent 赛道成绩。

2026-12-09 的官方页面快照（Agent 赛道按不含开放词汇维度的平均值排序，Score / 成功率）：

| 类别 | 条目 | 底座模型 | Score / SR |
| :--- | :--- | :--- | :--- |
| 合规 Agent 第 1 名 | WorldScape-R²SI（Agent + WAM） | GPT-6 Astra | 45.93 / 37.31% |
| 合规 Agent 第 2 名 | GPT-6 Astra 官方基线 | GPT-6 Astra | 27.63 / 20.36% |
| 带星号最高 | HexaShell* | GPT-6.2 Astra | 89.80 / 87.52% |
| 带星号第 2 | Mibot-RUA* | GPT-6 Astra | 83.95 / 79.33% |
| 带星号第 3 | PyRUA-REAL* | GPT-6 Astra | 81.42 / 76.75% |
| 非 Agent 最高 | GigaBrain-0.8-WAM-Preview（WAM） | — | 50.91 / 43.52% |

非 Agent 那一行用的是与 Agent 赛道相同的“不含开放词汇”口径；它在主榜按全部五个维度平均为 45.38 / 39.43%。主榜上 Anthropic 提交的 Fable 5.2 与 Opus 5.5 Agent 结果（Score 64.90 与 39.40）只给出总分，不参与排名。

这张表要注意两点：一是合规第一与带星号第一相差四十多分，差距不能全部归因于规则，但足以说明不同提示词口径下的分数不能放在一起比较；二是论文中自报的 RoboDojo 数字（如 HexaShell 69.9%、Auriga 57.7%、PyRUA-Lean 51.6%、JustRUA Score 50.3）与排行榜条目在评测时间、任务子集和是否合规上都可能不同，引用时应当分开说明。

## 6.3 进展有多快 {#progress-rate}

[How Much Has Embodied AI Progressed?](https://arxiv.org/abs/2611.37509) 借用教育测量里的测验链接方法，把 2022 年 12 月到 2026 年 10 月发布的 44 个策略（VLA、WAM 和 LLM 智能体）在 LIBERO、SimplerEnv、RoboTwin 2.0 和 RoboDojo 上的结果放到同一个 Elo 尺度上，共 212 个测试案例、395,092 次试验。主要发现：

- 今天最好的策略能力约为 RT-1 的 18 倍；策略能力平均每 8.5 个月翻一番，而 2026 年 6 月以来，最好策略的进步速度约为之前的十倍。
- 新基准的难度每年增长约 8.5 倍；RoboDojo 的中位任务难度约为 LIBERO 的 1,200 倍。
- 发布时很难的基准会在 7 到 21 个月后饱和，除 RoboDojo 外的基准都已饱和。按 2026 年 6 月以来的速度，最好的策略将在 2027 年 9 月前后让 RoboDojo 饱和。

“2026 年 6 月以来”正好覆盖了 RUA 兴起的时期。作者建议下一代基准把重点放在随机化场景中的开放式任务上，因为这类任务至今仍然困难。

# 7. 开放问题 {#open-problems}

## 7.1 延迟与成本 {#latency-cost}

RUA 每一步都可能调用一次大模型，耗时以秒计，Fast-RUA 指出单个任务可能耗时几十分钟；[GPT-6-Astra-JRT](/Embodied-Agent-Papers/#gpt-6-astra-jrt) 记录的长程任务平均每回合耗费上百万 token。PyRUA-Lean 的代码单元、JustRUA 的早停、Fast-RUA 的简洁推理都在压缩这部分开销，但离实时控制仍有距离。更现实的分工可能是 RUA 负责秒级决策，VLA 或传统控制器负责毫秒级执行。

## 7.2 可靠性与验证 {#reliability}

RobotWorld、Embodied Agent Arena 和 RUIBench 不约而同地指出，智能体会把未完成的任务当成完成。当前大多数 Harness 验证的是单个动作是否执行完毕，而不是任务是否真正达成。如何在部分可观测、接触状态不确定的条件下做任务级验证，可能是 RUA 能否走出基准的决定性问题。

## 7.3 安全与权限 {#safety}

Isola 在随笔中提到，让云端智能体直接驱动传感器与执行器需要用户授权，也可能被攻击。软件里的错误可以撤销，物理世界里的动作通常无法撤销。[Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) 把反应时间受限、机械极限、环境变化不可预测和后果不可逆列为物理智能体相对数字智能体的核心挑战。准入网关（Auriga）、带保护的运动原语（CaPtain）等工程措施还只是起点。

## 7.4 从单次任务到长期自主 {#long-term-autonomy}

现有评测几乎都是单回合任务。[Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) 提出用“具身 System 2”（基础模型加具身 Harness）作为智能体机器人的决策核心，并规划了一条通往持续自主的路线：从执行单个原语，到承担一个固定岗位。[Self-Improving Embodied Agents](https://arxiv.org/abs/2611.39809) 提出 EVA 框架，设想智能体在由简到繁、逐步逼近真实的环境中递归自我改进，最终进入真实世界并继续改进。这两篇都是立场性工作，具体路径仍待验证。

# 8. 结语 {#conclusion}

RUA 的核心主张是：机器人控制所需的大部分能力（理解指令、空间推理、写代码、从失败中恢复）已经存在于通用大模型里，缺的是一个合适的接口。2026 年下半年的工作基本证实了前半句，也暴露出后半句远比想象中复杂：同一个模型换个 Harness 能差几十分，同一份榜单上合规与不合规条目的分数相差四十多分。

接下来值得关注的有三条线：Harness 设计能否从经验配方收敛成可复用的接口标准；开源模型的仿真强化学习能否把“机器人使用”变成基础模型的原生能力；以及评测能否从单回合成功率转向任务级验证与长期可靠性。

# 参考文献 {#references}

1. Isola, P. "Robot-Use Agents." Blog post, 2026-09-07. [Link](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html)
2. Hu, H., et al. "VIA: Visual Interface Agent for Robot Control." arXiv:2607.11119, 2026. [Link](https://arxiv.org/abs/2607.11119)
3. Chen, T., et al. "RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies." arXiv:2607.04434, 2026. [Link](https://arxiv.org/abs/2607.04434)
4. Li, Z., et al. "Robo-Harness K1: Harnessing Robot-Use Agents via Perception Augmentation." arXiv:2609.29389, 2026. [Link](https://arxiv.org/abs/2609.29389)
5. Chu, Z., et al. "OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies." arXiv:2610.02459, 2026. [Link](https://arxiv.org/abs/2610.02459)
6. Si, R., et al. "Fewer Tokens, Better Action: GPT-6 Astra Robot Agents with 14% Higher Success Rate but 65% Fewer Tokens." arXiv:2610.01939, 2026. [Link](https://arxiv.org/abs/2610.01939)
7. Huang, H., et al. "Are Frontier VLM Agents Ready to Be Robot Generalists? An Empirical Study with the Embodied Agent Arena." arXiv:2610.00854, 2026. [Link](https://arxiv.org/abs/2610.00854)
8. Yang, Z., et al. "RobotWorld: Benchmarking Multimodal Agents for Robot Use Across Diverse Tasks and Embodiments." arXiv:2610.10409, 2026. [Link](https://arxiv.org/abs/2610.10409)
9. Qu, B., et al. "RoboHarness: Minimal Coding Harness, General Robot Agents." arXiv:2610.14018, 2026. [Link](https://arxiv.org/abs/2610.14018)
10. Qin, C., et al. "Towards Agentic Robots: Model, Data, Environment, and Harness." arXiv:2610.20442, 2026. [Link](https://arxiv.org/abs/2610.20442)
11. Gao, H., et al. "HexaShell: A Universal Harness for Robot Coding Agents in Simulation and the Real World." arXiv:2610.23479, 2026. [Link](https://arxiv.org/abs/2610.23479)
12. Chen, F., et al. "Embodied Playground: A Long-Horizon Agentic Robotics Benchmark for Physical, Strategic, and Spatial Reasoning." arXiv:2610.27039, 2026. [Link](https://arxiv.org/abs/2610.27039)
13. Liu, X., et al. "AgenticRoboRL: Bringing Coding-Agent Post-Training to Agentic Robotics." arXiv:2610.28589, 2026. [Link](https://arxiv.org/abs/2610.28589)
14. Fan, Y., et al. "CaPtain: Post-Training Open Robot-Use Agents with a Physics Critic." arXiv:2610.40799, 2026. [Link](https://arxiv.org/abs/2610.40799)
15. Wang, C., et al. "Auriga Technical Report: A Task-Agnostic Agent Harness for Zero-Shot Embodied Manipulation." arXiv:2611.01112, 2026. [Link](https://arxiv.org/abs/2611.01112)
16. Yuan, J., et al. "Democratizing Robot-Use Agents: A Unified Harness with Open Models." arXiv:2611.01560, 2026. [Link](https://arxiv.org/abs/2611.01560)
17. Wang, Z., et al. "JustRUA: A Controlled Study of GPT-6 Robot-Use Agents." arXiv:2611.16009, 2026. [Link](https://arxiv.org/abs/2611.16009)
18. Grid Robotics, et al. "Envisioning Agentic Robotics: A New Era of Robotic Systems." arXiv:2611.18359, 2026. [Link](https://arxiv.org/abs/2611.18359)
19. Tang, J., et al. "Training Reasoning Models in Simulation to Natively Use Real Robots." arXiv:2611.18562, 2026. [Link](https://arxiv.org/abs/2611.18562)
20. Dai, W., et al. "EmbodyAgent: Post-Training Embodied VLM Agents via Distillation, SFT, and RL." arXiv:2611.26196, 2026. [Link](https://arxiv.org/abs/2611.26196)
21. Chen, Y., et al. "RUIBench: What Makes a Good Robot-Use Interface?" arXiv:2611.31115, 2026. [Link](https://arxiv.org/abs/2611.31115)
22. Wu, X.-M., et al. "Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness." arXiv:2611.31201, 2026. [Link](https://arxiv.org/abs/2611.31201)
23. Lai, Y., et al. "Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents." arXiv:2611.34778, 2026. [Link](https://arxiv.org/abs/2611.34778)
24. Yang, G., et al. "How Much Has Embodied AI Progressed? A Meta-Analysis on Robot Manipulation Benchmarks vs. VLA, WAM, and LLM Agents." arXiv:2611.37509, 2026. [Link](https://arxiv.org/abs/2611.37509)
25. Dong, C., et al. "Self-Improving Embodied Agents: Making the Leap from Virtual to Real Worlds." arXiv:2611.39809, 2026. [Link](https://arxiv.org/abs/2611.39809)
26. Guo, Y., et al. "Fast-RUA: Post-Training a Real-Time Robot-Use Agent." arXiv:2612.06021, 2026. [Link](https://arxiv.org/abs/2612.06021)
27. RoboDojo Team. RoboDojo Leaderboard, snapshot 2026-12-09. [Link](https://robodojo-benchmark.com/leaderboard)
