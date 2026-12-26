---
layout: post
lang: zh-CN
translation_id: rua-survey
title: "Robot-Use Agent 综述"
date: 2026-12-26
rua_survey: true
permalink: /RUA-Survey/
tags: [Robot-Use-Agent, Agent, Computer-Use, Embodied-AI, Harness-Engineering, Robotics, VLA, Benchmark]
categories: research
comments: true
author: Tingde Liu
toc: true
excerpt: "Robot-Use Agent 让通用多模态大模型像操作电脑一样操作机器人。本文先回顾它的源头 Computer Use 的十年演进，再梳理 RUA 的观测与动作接口、Harness 谱系、设计规律、自我改进、开源模型后训练、实时性、基准与刷榜问题，最后对 24 篇代表论文逐篇精读。"
---

**Robot-Use Agent（RUA，机器人使用智能体）通过多模态模型反复读取相机和机体状态，调用工具、编写代码或直接给出运动目标，再根据执行反馈调整下一步。** 有些系统直接使用通用模型，另一些则用机器人轨迹和交互反馈训练模型。 2026 年下半年，这类系统在多个操作基准上快速追平、甚至超过了专门训练的 VLA 与 WAM 策略，成为具身智能里讨论最多的方向之一。

本文沿着“是什么 → 从哪里来 → 怎么搭 → 哪些设计有效 → 怎样自我改进 → 怎样摆脱闭源模型 → 怎样变快 → 怎么评测 → 还缺什么”展开，第 11 章对 24 篇代表论文逐篇精读。覆盖范围是 2026 年 7 月至 12 月的五十余篇论文、项目与 RoboDojo 官方排行榜，加上 2017 年以来 Computer Use 方向的代表工作。

> **阅读范围与证据边界**：论文结论以链接的原文为准，文中数字均为作者自报结果，除非特别注明，不同论文的数字来自不同的任务子集、评测轮次和 Harness，不能直接横向比较。RoboDojo 排行榜数字取自 2026-12-09 的官方页面快照。分类方式与谱系划分属于本文的归纳，不是领域共识。精读部分有少量细节来自论文附录，已尽量核对正文；若与原文冲突，以原文为准。
>
> 配套阅读：[《AI Agent 综述》](/AI-Agent-Survey/) 讲 Code as Policies 等前史，[《Embodied Agent：Harness 与运行系统架构》](/Embodied-Agent-Harness-Survey/) 讲 Harness 与机器人运行系统的工程架构，[《Embodied Agent 论文精读》](/Embodied-Agent-Papers/) 收录了 uni-robot-agent、GPT-6-Astra-JRT 等 RUA 论文的逐篇精读。本文侧重把这些工作放到同一张图里比较。

# 1. 什么是 Robot-Use Agent {#what-is-rua}

## 1.1 从 Computer-Use 到 Robot-Use {#from-cua-to-rua}

Computer-Use Agent（CUA）看屏幕截图，决定在哪里点击、输入什么。RUA 把同样的模式搬到机器人上：模型看相机图像和关节状态，决定夹爪下一步去哪里、要不要闭合，或者写一段程序让机器人执行。打个比方，CUA 是一个隔着远程桌面帮你操作电脑的助手，RUA 则是隔着摄像头和遥控器帮你操作机械臂的助手：脑子是同一个，换的只是“手”和“眼”。

<figure class="rua-fig">
<div class="rua-compare">
<div class="head">Computer-Use Agent</div><div></div><div class="head">Robot-Use Agent</div>
<div class="rua-node">截图 / 无障碍树 / DOM</div><div class="lab">观测</div><div class="rua-node robot">RGB(-D) 图像 / 关节 / 夹爪</div>
<div class="rua-node model shared"><b>多模态大模型（同一个）</b><small>决策：脑子不换，换的只是“眼”和“手”</small></div>
<div class="rua-node"><code>click(x,y)</code> / <code>type</code> / 写脚本</div><div class="lab">动作</div><div class="rua-node robot"><code>move_pose</code> / <code>grasp</code> / 写程序</div>
<div class="rua-node">操作系统、浏览器<small>大多可撤销</small></div><div class="lab">环境</div><div class="rua-node robot">物理世界<small class="warn">往往不可撤销</small></div>
</div>
<figcaption>CUA 与 RUA 共用同一个多模态模型，差别落在观测、动作和环境三层；最要紧的区别是物理世界里的动作往往撤销不了。</figcaption>
</figure>

这个名字的流行与 MIT 的 Phillip Isola 在 2026 年 9 月发表的随笔 [Robot-Use Agents](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html) 有关。他的核心论点可以概括为三点：

- **机器人是大模型可调用的又一种工具**，与计算器、网络搜索和整台电脑并列；云端模型像“操纵木偶的人”一样驱动机器人本体。
- **机器人本身不必改造**：不需要新的传感器、执行器或机载 GPU，一次软件更新暴露传感器与执行器接口即可，智能从云端下发。
- **最大的影响是扩散速度**：机器人智能目前大多按机型单独调试、部署缓慢，而云端模型的基础设施已经成熟，能力可能会比预期更快地扩散到整个机器人生态。

他同时承认，LLM 驱动的机器人在性能上仍远逊于专门方案，并且存在指令间延迟高、可靠性不如成熟机器人系统、开放接口后可能被攻击等问题。

在这篇随笔之前，斯坦福的 [VIA](https://arxiv.org/abs/2607.11119)（2026-07）已经把机器人控制改写成一个“操作可视化界面”的智能体任务（详见 [2.6 节](#via-bridge)）。“Computer Use 是 RUA 的起源”这个判断不只是类比，第 2 章会沿时间线把这条线索讲清楚。

## 1.2 与 VLA、WAM 的分工 {#rua-vs-vla}

RUA 与 VLA 并不是互相替代的关系，它们的能力来源和短板正好相反。[Toward Agentic Robotics](https://arxiv.org/abs/2611.34778) 对这种互补性的概括是：VLM 理解场景、能写策略代码，但预测 3D 夹爪位姿不准；VLA/WAM 在训练过的任务上执行又快又平滑，但遇到领域偏移、长程记忆或推理时容易失败。

| 维度 | VLA / WAM | RUA |
| :--- | :--- | :--- |
| 能力来源 | 机器人示范数据上训练或微调 | 通用多模态大模型，冻结权重，靠 Harness 接入 |
| 输出 | 高频动作块（关节或末端增量） | 工具调用、控制代码或下一步末端目标位姿 |
| 擅长 | 训练分布内的灵巧、平滑、快速执行 | 新指令、新场景、长程推理、记忆和失败恢复 |
| 短板 | 换任务、换场景后泛化差 | 3D 定位精度、推理延迟、token 成本 |
| 适配新机器人 | 通常需要新数据和再训练 | 写适配器和提示词（如 HexaShell 每个新平台 350 至 1,450 行适配代码） |

一个直观的例子来自 [PEAR](https://arxiv.org/abs/2611.18562)：在 LIBERO-Pro 上，给熟悉场景分配一个新任务时，示范微调的 π0.5 只有 0.75% 的回合成功，而他们用强化学习训练的 RUA 达到 57.4%。另一个例子来自苹果的 [AMP1](https://arxiv.org/abs/2611.09892)：把指令改得含糊之后，WAM 基线 FLUX 3 Action 从 42.9% 掉到 28.4%，π0.5 从 28.0% 掉到 15.2%，而 Gemini 4 Argon 驱动的 AMP1 只从 85.6% 变到 84.0%。

## 1.3 为什么是 2026 年 {#why-2026}

“让语言模型控制机器人”并不新鲜：SayCan（2022）让 LLM 从技能库里挑技能，Code as Policies（2022）让 LLM 写机器人控制代码（见 [2.5 节](#robotics-lineage)）。旧路线的共识是 LLM 适合做高层规划，不适合完整控制，理由包括延迟、空间智能弱和对物理因果理解不足。

2026 年的变化在于前沿模型的空间推理和工具使用能力跨过了某个门槛，而这些能力很大程度上是在 Computer Use 和编码智能体的训练里练出来的。时间线上的几个节点：

| 时间 | 事件 |
| :--- | :--- |
| 2026-07 | RoboDojo 基准与排行榜上线，首批收录 30 个学习型策略 |
| 2026-07 | VIA 把机器人控制改写为界面操作任务 |
| 2026-09-07 | Isola 发表随笔 Robot-Use Agents |
| 2026-09-16 | RoboDojo 官方加入 GPT-6 Astra 直接控制基线，Score 28.97 |
| 2026-10 | OpenRUA、HexaShell、PyRUA-Lean、RobotWorld、ORA 预览版等集中出现 |
| 2026-11 | Auriga、AMP1、JustRUA、Harness2、RegHarness 等系统与对照研究；ORA v0.1 开源 |
| 2026-11-14 | RoboDojo Agent 赛道发布正式规则，不合规条目加星号 |
| 2026-11 至 12 | 开源模型后训练（PEAR、CaPtain、Fast-RUA、RoboHarness-RL）与自我改进 Harness（Kinex、Robota-RSI、SnowBall）成为新焦点 |
| 2026-12 | 实时性工作出现：RoboLive 用潜空间定位做 20 Hz 控制，RUAcc-3D 做芯片与 Harness 协同设计 |

[Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) 把 GPT-6 Astra 的发布视为“智能体机器人”这一新范式出现的标志：几周之内，带 Harness 的前沿模型就在许多具身基准上追平或超过了任务专用策略。

# 2. 起源：Computer Use 的十年 {#computer-use-origin}

RUA 的大部分“零件”在 Computer Use 方向里都先出现过一次：截图加动作的闭环、把复杂操作封装成工具的 Harness、像素级视觉定位、可执行的成功检查器、公开排行榜，以及最后一步“用强化学习把 Harness 能力训进模型”。这一章按时间线回顾这条线，再看机器人领域自己的那条线，以及两条线在 2026 年如何汇合。

<figure class="rua-fig">
<div class="rua-scroll">
<div class="rua-tl">
<div class="year">2017</div>
<div class="year">2022</div>
<div class="year">2023–24</div>
<div class="year">2024-10 ~ 2025</div>
<div class="year now">2026-07 ~ 12</div>
<ul><li>World of Bits</li><li>MiniWoB</li></ul>
<ul><li>WebShop</li><li class="r">SayCan</li><li class="r">Code as Policies</li></ul>
<ul><li>WebArena / Mind2Web</li><li>OSWorld / SeeAct</li><li>Set-of-Mark / SeeClick</li><li>CogAgent</li></ul>
<ul><li>Claude Computer Use</li><li>OpenAI CUA / Operator</li><li>UI-TARS / OpenCUA</li><li>原生 CUA 模型 + RL</li></ul>
<ul><li>VIA：机器人即界面</li><li>OpenRUA / HexaShell</li><li>PEAR：用 RL 原生学会“使用机器人”</li></ul>
<div class="band gui b-gui">网页 / GUI 智能体</div>
<div class="band gui b-grd">视觉定位</div>
<div class="band gui b-com">商用与训练</div>
<div class="band merge b-mrg">汇合为 RUA</div>
<div class="band bot b-bot">机器人 LLM 线：规划 → 代码 → 价值图</div>
</div>
</div>
<div class="rua-legend"><span class="model">网页 / GUI 智能体线</span><span class="robot">机器人 LLM 线</span></div>
<figcaption>Computer Use 与机器人 LLM 两条线并行演进，2026 年下半年在 RUA 处汇合。绿色条目属于机器人线。</figcaption>
</figure>

## 2.1 前 LLM 时代：World of Bits 与 MiniWoB {#world-of-bits}

把“操作电脑”当成智能体任务，最早的系统性尝试是 OpenAI 的 [World of Bits](https://proceedings.mlr.press/v70/shi17a.html)（Shi 等，ICML 2017）。它让智能体只通过像素观察和键鼠动作完成网页任务，附带的 MiniWoB 是一组小型合成网页任务（点按钮、填表、选日期）。后来的 [MiniWoB++](https://arxiv.org/abs/1802.08802)（Liu 等，ICLR 2018）扩充了任务并引入“工作流引导探索”，用少量示范约束强化学习的探索空间。

这一阶段的智能体靠强化学习或行为克隆从零学，任务极小，泛化几乎为零。但它确立了后来一直沿用的问题形式：**观测是屏幕，动作是键鼠，奖励由环境里的程序判断。** RUA 的“观测是相机，动作是位姿，成功由仿真器判断”正是同一个形式。

## 2.2 LLM 网页智能体与可执行基准 {#llm-web-agents}

大语言模型出现后，网页智能体从“学会点按钮”变成“理解任务再操作”：

- [WebShop](https://arxiv.org/abs/2207.01206)（Yao 等，2022）搭了一个有 118 万件商品的模拟购物网站，要求智能体按自然语言需求搜索、比较、下单。
- [Mind2Web](https://arxiv.org/abs/2306.06070)（Deng 等，2023）收集了 137 个真实网站上的两千多个任务，强调跨网站泛化。
- [WebArena](https://arxiv.org/abs/2307.13854)（Zhou 等，2023）把电商、论坛、代码托管、地图等网站自部署成可复现环境，用**可执行的功能性检查**判断任务是否完成。发布时 GPT-4 智能体成功率约 14%，人类约 78%。
- [OSWorld](https://arxiv.org/abs/2404.07972)（Xie 等，2024）把范围从浏览器扩展到整台操作系统：369 个跨应用任务、真实虚拟机、每个任务配一段检查脚本。发布时最好的模型约 12%，人类约 72%。

这些基准后来成了 CUA 的“RoboDojo”。它们带来的两个经验在 RUA 里原样重现：一是**可执行检查器比人工打分可靠，但检查器本身会有漏洞**（RoboDojo 的谓词问题见 [9.2 节](#leaderboard-integrity)，OpenRUA 有 238 个失败回合可归因于检查器或机器行为未记录）；二是**分数提升很快，基准几年内就会饱和**（见 [9.4 节](#progress-rate)）。

## 2.3 视觉定位：从 DOM 到像素 {#gui-grounding}

早期网页智能体读的是 HTML 或无障碍树，这让它们只能用于结构化界面。转向“只看截图”的关键难题是**视觉定位（grounding）**：模型知道要点“提交”按钮，却说不准它在哪个像素。

- [Set-of-Mark](https://arxiv.org/abs/2310.11441)（Yang 等，2023）先用分割模型把图像切成区域，给每个区域打上数字标记，让 GPT-4V 回答“点第 7 号”，绕开了直接输出坐标。
- [SeeAct](https://arxiv.org/abs/2401.01614)（Zheng 等，2024）的标题就是结论：GPT-4V 是通用网页智能体，**前提是被正确定位**。规划对了，定位错了，任务照样失败。
- [CogAgent](https://arxiv.org/abs/2312.08914)（Hong 等，2023）与 [SeeClick](https://arxiv.org/abs/2401.10935)（Cheng 等，2024）专门训练 GUI 定位能力，后者提出了 ScreenSpot 定位基准。
- [OmniParser](https://arxiv.org/abs/2408.00203)（Lu 等，2024）把截图解析成带语义的可交互元素列表，作为通用模型的“感知工具”。

把这些工作和 RUA 对照，几乎一一对应：RUA 论文反复发现的“规划大多是对的，失败主要出在 3D 定位和执行上”（Auriga 的规划—执行鸿沟、K1 的空间失败），就是 SeeAct 结论在三维物理世界的翻版；K1、HexaShell 用 SAM 3 分割再测量，相当于三维版的 Set-of-Mark 与 OmniParser；RoboLive 训练一个小探针从模型注意力里读出目标位置，则对应 CogAgent、SeeClick 的“专门训练定位”思路。

## 2.4 商用 CUA 与原生智能体模型 {#commercial-cua}

2024 年 10 月 22 日，Anthropic 随新版 Claude 3.5 Sonnet 发布 [computer use](https://www.anthropic.com/news/3-5-models-and-computer-use) 测试功能：模型看截图、输出鼠标移动、点击和键盘输入，开发者在自己的虚拟机里执行。当时它在 OSWorld 纯截图设置下成功率 14.9%（允许更多步时 22.0%），远低于人类，但这是第一次有前沿模型把“操作整台电脑”作为通用能力公开提供。2025 年 1 月 23 日，OpenAI 发布 [Computer-Using Agent](https://openai.com/index/computer-using-agent/) 与 Operator 产品，报告 OSWorld 38.1%、WebArena 58.1%。此后分数快速上升，Claude Sonnet 4.5（2025-09）在 OSWorld 上报告 61.4%，逐步逼近人类水平。

同期出现了两类对 RUA 影响很大的路线：

- **智能体框架（Harness）**：[Agent S](https://arxiv.org/abs/2410.08164)（Agashe 等，2024）把经验检索、层次规划和专门的定位模块组合在一起，是“用 Harness 补模型短板”的代表。它对应 RUA 里 K1、Auriga 这一侧的厚 Harness。
- **原生智能体模型**：字节的 [UI-TARS](https://arxiv.org/abs/2501.12326)（Qin 等，2025）把感知、定位、推理和动作统一训练进一个模型，只看截图端到端输出动作，后续版本用多轮强化学习继续提升；[OpenCUA](https://arxiv.org/abs/2508.09123)（Wang 等，2025）开源了数据、工具链和模型。这条路线对应 RUA 里的 PEAR、CaPtain、Fast-RUA。

到 2025 年下半年，前沿模型的训练流程里已经常规地包含大量 Computer Use 与编码智能体数据。2026 年 RUA 能“零样本”起步，一个重要原因是这些模型在电脑上练出的看图、定位、调用工具、写代码、检查结果和从错误恢复的能力，可以直接搬到机器人上。PEAR 论文明确说自己是“仿照前沿模型学会 Computer Use 的方式”训练机器人使用能力（见 [11.12 节](#read-pear)）。

## 2.5 机器人这条线：从技能选择到写代码 {#robotics-lineage}

机器人领域自己也有一条“用语言模型控制机器人”的线，它和 Computer Use 线平行发展了三年：

| 工作 | 年份 | 语言模型的角色 | 留下的问题 |
| :--- | :--- | :--- | :--- |
| [SayCan](https://arxiv.org/abs/2204.01691) | 2022 | 从预训练技能库里挑下一步技能，用价值函数判断可行性 | 能力上限受技能库限制 |
| [Inner Monologue](https://arxiv.org/abs/2207.05608) | 2022 | 把成功检测、场景描述等反馈以文字形式送回模型，闭环重规划 | 反馈靠外部模块，粒度粗 |
| [Code as Policies](https://arxiv.org/abs/2209.07753) | 2022 | 写 Python 调用感知与控制 API，代码即策略 | 代码一次写完，执行中看不到场景 |
| [ProgPrompt](https://arxiv.org/abs/2209.11302) | 2022 | 用程序化提示生成任务计划 | 依赖预定义动作 |
| [VoxPoser](https://arxiv.org/abs/2307.05973) | 2023 | 写代码生成三维价值图，交给运动规划器 | 空间推理精度不足 |

这条线的共识是“LLM 做规划，底层交给专门模块”。RUA 与它的差别有两点：一是模型留在控制回路里，每一步都看新的观测再决定（AMP1 称之为 Agentic Manipulation Policy，区别于“选技能”和“一次写完代码”）；二是底层工具尽量通用，不再按任务预写技能。Auriga 的消融很能说明这个差别：同样的模型，把“程序在回路中、执行受检查”改成经典的 code-as-policy，成功从 30/30 降到 20/30，因为一次写完的程序在某段运动超出容差时仍然正常退出（见 [11.3 节](#read-auriga)）。

## 2.6 两条线的汇合：VIA {#via-bridge}

斯坦福的 [VIA](https://arxiv.org/abs/2607.11119)（Visual Interface Agent，2026-07）是把两条线接起来的那篇论文。它不训练任何模型，而是给现成的 Claude Code 与 Codex 搭了一个“机器人控制界面”：一个虚拟工作台，把一只半透明的目标夹爪渲染在真实场景上。智能体像用鼠标操作 3D 软件一样，用 hover（悬停看深度）、click（把目标夹爪移到点击位置附近）、translate、rotate 等 MCP 工具调整目标夹爪，满意之后调用 execute_waypoint，真实机械臂才移动过去。

<figure class="rua-fig rua-via">
<div class="rua-scroll">
<div>
<div class="outer">
<div class="rua-node robot"><b>观察</b><small>相机画面</small></div><div class="rua-arrow">→</div>
<div class="rua-node model"><b>规划下一个航点</b><small>在虚拟界面里调整</small></div><div class="rua-arrow">→</div>
<div class="rua-node harness"><b><code>execute_waypoint</code></b><small>确认后才提交</small></div><div class="rua-arrow">→</div>
<div class="rua-node robot"><b>机器人移动</b><small>真实机械臂</small></div><div class="rua-arrow">→</div>
<div class="rua-arrow">↺<small>回到观察</small></div>
</div>
<div class="hook"><span>↕ 展开这一步</span></div>
<div class="inner"><b>内层“虚拟”循环（机器人不动）</b><span class="tag">hover</span><span class="tag">click</span><span class="tag">translate</span><span class="tag">rotate</span><span class="rua-arrow">→</span>重新渲染半透明目标夹爪<span class="rua-arrow">→</span>再调整<span class="rua-arrow">↺</span></div>
</div>
</div>
<figcaption>VIA 的双层循环：外层每转一圈，机器人真实地动一次；内层只在虚拟界面里预览和修改，可以反复试而没有物理代价。</figcaption>
</figure>

这个设计的要点是内层循环：真实世界里一个动作的后果要等机器人动了才知道，而在虚拟界面里，模型可以反复预览和修改，就像 CUA 在点击前先把鼠标移过去看看。结果上，Codex 驱动 GPT-6 Astra 在六个 robosuite 任务上全部 100% 成功，真实 Stretch 移动操作机器人五个任务成功 24/25；模型越强收益越大，Claude Code 从 Sonnet 5 的 43.3% 升到 Fable 5 的 85.0%，Codex 从 Terra 5.6 的 38.3% 升到 Astra 6 的 100%。作者的结论是：编码或 Computer Use 智能体在某种意义上“已经是机器人控制智能体”，缺的是合适的界面。

Auriga 后来的“轨迹预览”、SnowBall 的 plan_motion 预览、ORA 的 dry_run 与 reach_check，本质上都是把 VIA 的“先在虚拟里试，再在物理里做”做成了 Harness 的标准部件。

## 2.7 RUA 继承了什么，又多了什么 {#cua-to-rua-mapping}

把两边放在同一张表里：

| 环节 | Computer Use | Robot Use | 2026 年 RUA 的对应做法 |
| :--- | :--- | :--- | :--- |
| 观测 | 截图、无障碍树、DOM | RGB(-D)、关节、夹爪、力、触觉 | 原始文件（OpenRUA）、感知工具（K1）、场景几何（JustRUA） |
| 定位 | 元素坐标、Set-of-Mark | 3D 位姿、抓取点 | SAM 3 + 深度测量、多视角三角化、注意力探针（RoboLive） |
| 动作 | click / type / 快捷键 / 脚本 | 末端位姿、夹爪、运动原语、ROS 2 程序 | 工具调用、代码单元、直接位姿 |
| 预览 | 鼠标悬停、确认对话框 | 轨迹预演、碰撞与可达检查 | VIA 虚拟夹爪、Auriga 预览、ORA dry_run |
| 验证 | 检查脚本、页面状态 | 部分可观测、接触状态不确定 | 执行期容差守卫、任务级验证仍是难点 |
| 可逆性 | 多数操作可撤销 | 多数动作不可撤销 | 准入网关、拒绝前置、带保护的原语 |
| 基准 | WebArena、OSWorld | LIBERO-PRO、RoboDojo、RoboLab | 都经历了快速刷分与检查器漏洞问题 |
| 原生化 | UI-TARS、OpenCUA、RL 训练 | PEAR、CaPtain、Fast-RUA | 仿真 RL 让开源模型直接学会使用机器人 |

[Multimodal Embodied Agents: From Computer-Use to Robot-Use](https://arxiv.org/abs/2610.30108)（Chen 等，2026-10）把这种对应抽象成一个共同的任务循环 PAPAV：**感知（Perceive）、预判（Anticipate）、规划（Plan）、执行（Act）、验证（Verify）**。它的核心论点是：电脑上的智能体可以依赖结构化状态和软件直接给出的反馈，传统机器人系统依赖为已知场景固定好的约束，而开放的物理交互把这两种支撑都拿走了，于是更多决策被推到交互过程本身。它列出物理世界的五个额外约束：

1. **部分可观测**：遮挡、反光、接触状态看不见。
2. **难以模拟**：动作后果无法像网页那样先在副本里试一次。
3. **不可逆**：打翻的杯子没有“撤销”。
4. **实时耦合**：模型思考时世界仍在变化，机器人要么停着等，要么带着过时的目标继续动。
5. **结果难以验证**：成功与否往往只能间接、延迟地判断，验证者还经常和执行者共用同一组传感器。

该文统计了 64 个基准，发现几乎所有基准都显式评测“执行”，但显式评测“预判”的只有 5 个（8%），显式评测“验证”的只有 3 个（5%）。这和第 3.4 节、第 10.2 节里多篇 RUA 论文观察到的“验证鸿沟”正好互相印证：RUA 从 CUA 继承了一套成熟的感知—动作接口，但物理世界里的预判和验证，基本还要从头做。

# 3. 系统构成 {#anatomy}

## 3.1 一个最小闭环 {#minimal-loop}

不同 RUA 的实现差别很大，但都可以拆成同一个闭环：模型读取观测，选择动作，Harness 把动作变成机器人能执行的指令，执行后再把结果返回给模型。

<figure class="rua-fig">
<div class="rua-scroll">
<div class="rua-loop">
<div class="rua-node model"><b>任务指令</b></div><div class="rua-arrow">→</div>
<div class="rua-node model"><b>多模态大模型</b><small>推理与决策；输出工具调用、代码或目标位姿</small></div><div class="rua-arrow">→</div>
<div class="rua-node harness"><b>Harness</b><small>解析、校验、调度</small></div><div class="rua-arrow">→</div>
<div class="rua-node robot"><b>运动规划与控制器</b><small>或 VLA 技能</small></div><div class="rua-arrow">→</div>
<div class="rua-node robot"><b>机器人</b><small>仿真或真机</small></div>
<div class="rua-arrow up">↑</div><div class="rua-arrow down">↓</div>
<div class="ret">← 测量结果与回执（经感知工具）<br>← 原始观测（直接回传）</div>
<div class="rua-node harness perc"><b>感知工具</b><small>分割、深度、几何</small></div><div class="rua-arrow from-right">←</div>
<div class="rua-node robot obs"><b>观测</b><small>相机图像、关节与夹爪状态</small></div>
</div>
</div>
<div class="rua-legend"><span class="model">模型侧</span><span class="harness">Harness 提供的接口与工具</span><span class="robot">机器人侧</span></div>
<figcaption>RUA 的最小闭环：上排是动作下行的路径，下排是观测回传的路径。各工作的差别集中在观测接口、动作接口和验证三处。</figcaption>
</figure>

蓝色是模型侧，黄色是 Harness 提供的接口与工具，绿色是机器人侧。各工作的差别主要落在三处：模型能看到什么（观测接口）、模型怎样表达动作（动作接口）、谁来判断动作是否真的成功（验证）。

## 3.2 观测接口 {#observation-interface}

最简单的观测是 RGB 图像加关节状态。问题在于，模型需要把 2D 图像转换成 3D 空间关系，而这正是前沿模型最弱的地方。各家做法大致分三档：

- **只给原始数据，让模型自己算。** [OpenRUA](https://arxiv.org/abs/2610.02459) 把感知变成文件读写，模型在 96.80% 的回合里会自发写程序处理原始传感器数据、推导出度量信息。
- **把感知做成可调用工具。** [Robo-Harness K1](https://arxiv.org/abs/2609.29389) 提供区域定位、标定深度与几何、持久视觉锚点和投影抓取候选；[HexaShell](https://arxiv.org/abs/2610.23479) 用 SAM 3 分割物体，再用 NumPy 与 OpenCV 从多相机轮廓或深度图算出位置、尺寸和抓取角；[Fast-RUA](https://arxiv.org/abs/2612.06021) 发现前沿模型会花大量推理做相机内外参与几何计算，于是直接给它专用的 3D 感知工具。
- **由 Harness 直接提供场景几何。** [JustRUA](https://arxiv.org/abs/2611.16009) 发现场景几何是收益最大的一项，即使深度只是从 RGB 预测出来的也有效。

观测并不是越多越好。[AMP1](https://arxiv.org/abs/2611.09892) 的传感器消融里，Opus 5.5 在 RoboLab-120 上只用 RGB 时为 75.8%，逐步加上相机参数、深度和触觉后升到 82.8%，模型调用次数从 53.5 降到 34.8；但把图像换成文字描述只剩 36.8%。[Kinex](https://arxiv.org/abs/2612.12448) 则发现，在中等推理强度下 RGB-D 比纯 RGB 好（65.5% 对 47.6%），推理强度调到最高后纯 RGB 反而最好（77.4%）。一种解释是：强模型会自己从多视角图像里算几何，额外的深度通道带来的噪声可能比信息多。

触觉是新加入的一类观测。[TouchMem](https://arxiv.org/abs/2612.01109) 把 GelSight 式触觉信号压缩成每个指尖七个物理特征通道，在自建的八任务触觉基准上，物理特征表示的成功率 86.3%，原始传感器图只有 12.5%，文字描述 20.0%，说明“怎样把触觉翻译给语言模型”比“有没有触觉”更关键。

[Uni-MapX](#read-uni-mapx) 让感知、规划和控制共享带尺度的点云。规划器询问插孔有多远时，运动控制器用同一份几何数据检查路径。每个点的测量精度和观测时间也随之保留，方便判断哪些位置需要重测。

## 3.3 动作接口 {#action-interface}

动作接口决定模型用什么“语言”指挥机器人。[RUIBench](https://arxiv.org/abs/2611.31115) 把这件事称为 Robot-Use Interface（RUI），并在统一的感知与控制下交叉了 6 种动作抽象和 2 种交互形式，得到 13 种接口。本文把已有工作归成五类：

| 动作接口 | 模型输出 | 代表工作 |
| :--- | :--- | :--- |
| 可视化界面 | 在虚拟工作台里点击像素、拖动末端目标 | VIA |
| 工具调用 | 每一步调用一个运动或感知工具 | Robo-Harness K1、Auriga（直接调用模式）、Robota-RSI 的原生技能 |
| 代码单元 | 一段 Python，组合多个原语并在本地检查、重试 | HexaShell、PyRUA-Lean、CaPtain、ORA 代码模式、Kinex 的 exec |
| 原生软件栈 | 在终端里直接用 ROS 2 写程序 | OpenRUA、Kinex（rclpy 异步接口） |
| 直接位姿 | 思维链之后输出下一个末端执行器位姿 | JustRUA、PEAR、RoboMME 上的 GPT-6-Astra 策略 |

代码单元正在成为主流。[ORA](https://fastrua.ai/blog/2026-11-code-mode/) 的对照最直接：同一个开源模型 DeepSeek-V4.1-Flash，在 59 个配对的 RoboDojo 案例上，工具调用模式解出 6 个，代码模式解出 20 个；代码模式每个行动回合平均执行 3.62 个机器人动作，工具调用只有 1.10 个。

还有一类混合接口把 VLA 当成可调用的技能：模型负责规划与检查，具体抓取交给 VLA 执行，详见 [4.5 节](#hybrid)。

## 3.4 验证与恢复 {#verification}

“动作执行完”不等于“任务完成”。多篇论文独立观察到同一类失败：

- [RobotWorld](https://arxiv.org/abs/2610.10409)：智能体到达了指令位姿却丢失了物体状态，没能纠正无效动作，恢复得太晚，或者把未完成的任务当成已完成。
- [Embodied Agent Arena](https://arxiv.org/abs/2610.00854)：智能体完成了早期子目标却失去对物体的控制，把动作绑定到错误的接收区域，或者在所需物理状态成立前就停下；代码修复可以恢复执行却完成不了任务，自我复查甚至会推翻原本正确的判断。
- [RUIBench](https://arxiv.org/abs/2611.31115)：智能体经常在可观测的失败面前宣布成功，作者称之为“验证鸿沟”，认为需要在单个动作之外做任务级验证。
- [RoboMME 上的 GPT-6-Astra 策略研究](https://arxiv.org/abs/2610.17350)：63 个失败回合里有 25 个是“过早宣布完成”。

对应的工程做法是让 Harness 承担一部分把关：[Auriga](https://arxiv.org/abs/2611.01112) 在运动前让模型检视暂停仿真下的轨迹预览，执行中检查声明的阶段容差和抓取范围，一旦偏离就停下并把测量到的偏差返回给模型原地恢复；[CaPtain](https://arxiv.org/abs/2610.40799) 每次调用后都返回一段文字回执，只暴露带保护的运动原语；[ORA](https://fastrua.ai/blog/2026-11-code-mode/) 在动作执行前就用命名错误码拒绝不可达或会碰撞的目标；[RoboMATCH](https://arxiv.org/abs/2611.40428) 让模型自己写可执行的监控条件（如“物体与夹爪距离变化超过阈值即视为打滑”），由本地监控器在每个控制步检查；[RegHarness](https://arxiv.org/abs/2611.33739) 则引入一个只读的 LLM 审计员，只有“执行无报错、验证器判成功、审计员同意”三者同时成立，这一步才被提交。

**空抓后先检查什么？** [Bayesian-RUA](https://arxiv.org/abs/2612.22791v1) 把深度标定误差和多种失败原因保留为概率分布。连续空抓时，它可以主动换腕部视角验证位置，再在局部搜索抓取点。在作者的 Hard-Drift 仿真中，Fast-RUA 27B-RL 的成功率从 45.8% 提高到 79.2%。

**什么时候接管？** [Glancer](#read-glancer) 从近期画面分别判断完成与异常。[ReSET](https://arxiv.org/abs/2612.24820v1) 则连续累积冻结 VLA 偏离正常执行的证据，达到阈值后触发 RUA 接管。比较监控器时，应同时报告误报率、提前量和报警后实际救回的回合数。

# 4. Harness 谱系 {#harness-spectrum}

按 Harness 替模型做了多少事，可以把现有工作排成一条谱系。这里的“薄”与“厚”只描述 Harness 的职责范围，不代表好坏。

| 位置 | 代表工作 | Harness 做什么 | 模型做什么 |
| :--- | :--- | :--- | :--- |
| 极薄 | OpenRUA、AMP1（基础版） | 只给 ROS 2 终端和文档，或只给观测、代码执行和直接臂控 | 自己写感知、运动客户端和闭环控制 |
| 薄 | VIA、RoboHarness、HexaShell、Kinex | 少量通用工具、统一循环或统一设备层 | 组合工具完成任务 |
| 中 | PyRUA-Lean、JustRUA、ORA | 精简交互循环，碰撞感知的运动工具，控制上下文与早停 | 在代码单元内检查、重试 |
| 厚 | Robo-Harness K1、Auriga、RUAcc-3D 工具层 | 标定感知、轨迹预览、执行期守卫、拒绝前置 | 基于测量结果做所有任务决策 |
| 混合 | X-Harness、GPT-6-Astra-JRT、Harness2、DynaHarness | 调度 VLA/WAM 技能或训练好的专用工具 | 规划、检查和兜底 |

## 4.1 薄 Harness：相信模型自己会组织工作 {#thin-harness}

[OpenRUA](https://arxiv.org/abs/2610.02459) 提出的问题很直接：既然机器人已经有工程师用了几十年的软件栈，额外的 Harness 工程真的必要吗？它的做法是“零抽象”：只给现成的编码智能体终端访问权限、ROS 2 文档和基础工具，不编排任何工作流。用 Claude Opus 5 驱动的 Claude Code，在 CaP-Bench 上成功率 99.0%，在 LIBERO-PRO 上 87.0%。在 95.87% 的回合里，智能体会自发构建运动控制客户端（例如夹爪控制），在 50.13% 的回合里会写出根据传感器反馈调整动作的闭环程序。

[RoboHarness](https://arxiv.org/abs/2610.14018) 主张的也是“最小编码 Harness”，额外的好处是不同本体、不同工具集的轨迹可以汇聚在一起训练，Harness 也能随模型一起演化。

[HexaShell](https://arxiv.org/abs/2610.23479) 的出发点是对“刷题式”系统的担忧：最强的一批系统靠多轮试错优化任务专用代码，容易过拟合基准、利用基准漏洞，也难迁移。它只设计了 14 个基础工具（4 个运动、5 个感知、5 个状态），智能体每轮在一个 Python 单元里调用；同一套代码跑在 3 个模拟器、4 个仿真基准和真机上。用 GPT-6-Astra、不给任何任务专用输入时，RoboDojo、RoboCasa365、LIBERO-PRO、RoboTwin 2.0 的成功率分别为 69.9%、59.3%、78.3%、82.2%；加上约一页的任务技能说明后升到 85.0%、85.6%、96.7%、96.8%。真机双臂 9 个任务成功 76/90。

苹果的 [AMP1](https://arxiv.org/abs/2611.09892) 把这一派推向了另一个极端：基础版不提供任何抓取、推、放之类的原语，模型每个回合自己用 SDK 写；单臂、双臂和移动操作用同一个 Harness，只换机器人描述和相机配置。Gemini 4 Argon 驱动时在 RoboLab-120 上 85.6%，真机 12 个任务 104/108。

佐治亚理工与哈佛的 [Kinex](https://arxiv.org/abs/2612.12448) 则把“薄”做成了基础设施：所有硬件、神经网络模型（SAM 3、VLA）和 ROS 2 软件包都包装成带类型的设备，智能体只有一个 exec 工具，用异步 Python 编排它们；仿真器通过一个 world 设备暴露统一时钟，同一段程序在仿真和真机上无需修改。RoboDojo 零样本 77.4%。

## 4.2 厚 Harness：用感知和执行守卫补模型的短板 {#thick-harness}

[Robo-Harness K1](https://arxiv.org/abs/2609.29389) 的判断是，VLM 作为 RUA 的主要困难是把 2D 观测转成运动所需的 3D 关系。K1 让模型先调用感知工具测量场景，再决定下一步动作，执行后再测一次。在 LIBERO-PRO 上，K1 把 Gemini 3.7 Flash 从 16.7% 提到 71.7%，把 GPT-6 Astra 从 63.3% 提到 93.3%，提升最大的是空间类任务；Gemini 智能体不经微调还能迁移到三种 RoboSuite 机械臂、RoboTwin 双臂任务和 RoboCasa 移动操作。

[Auriga](https://arxiv.org/abs/2611.01112) 先量化了 RoboDojo 上的“规划—执行鸿沟”：去掉机械臂执行环节后，GPT-6 Astra 在参考控制接口下的成功率从 22.5% 升到 76.2%，说明高层决策本身大多是对的，失败主要出在物理执行上。Auriga 让模型在显式的任务信念上做所有决策，Harness 提供标定的 3D 测量、以手指为参考的双臂控制和统一的机器人准入网关，再加上 3.4 节提到的轨迹预览与执行期容差检查，零样本弥合了 68.3% 的鸿沟。冻结后的 Auriga 在 RoboDojo 上成功率 57.7%（Score 64.0），是同模型参考 Harness 的两倍多；场景随机化下学习型策略最多下降 33.9%，Auriga 仍保持第一。

[RUAcc-3D](https://arxiv.org/abs/2612.11103) 的工具层是另一种“厚”：它在 ORA 之上加了三类无状态工具，直接算几何（部件分割与拉拔轴、受约束的抓取候选、双臂可达性）、在执行前拒绝不安全或不可达的指令并给出具体修正、以零 token 成本保证执行稳定（分段搬运、放手后后撤、按深度抬高）。只改工具层，RoboDojo 成功率从 11.1% 升到 29.4%；观察数据里，工具算出的抓取成功率 92%（541 次），模型自己算的 71%（322 次）。

## 4.3 精简交互循环：少调用模型，少传无用观测 {#lean-loop}

前沿模型每调用一次都有延迟和 token 成本。[PyRUA-Lean](https://arxiv.org/abs/2610.01939) 让智能体把机器人原语（包括 VLA 策略）组合进 Python 单元，在本地检查和重试，只返回它请求的图像和状态。在 LIBERO-PRO、RoboTwin 2.0、RoboCasa365 的 700 个仿真任务实例上，同样的 GPT-6 Astra 规划器和原语，成功率从工具调用方式的 63.1% 升到 71.7%，在两者都解出的实例上 LLM 调用减少 49%、输入 token 减少 65%。

[JustRUA](https://arxiv.org/abs/2611.16009) 从 RoboDojo 官方 L3 Harness 出发，逐项拆解 Harness、动作接口、经验复用和场景几何的作用。结论是：一个保留完整回合历史、每段运动提前停止的精简 Harness 就能走很远；经验复用会改变模型行为但不是免费的；场景几何帮助最大。只保留最重要的几项，没有学习型策略、自我改进循环或任务专用调参，RoboDojo Score 从 29.7 升到 50.3。

[Lento 1.0](#read-lento) 用消融来决定保留哪些接口。定位、靠近、相对移动、夹爪控制和结束任务足以表达很多桌面操作。删去运动后的反馈，即使动作集合保持不变，模型也难以纠正上一步的偏差。

## 4.4 开源 Harness：ORA {#ora}

UCSD 团队的 [ORA](https://github.com/hao-ai-lab/ORA)（Open Robot-Use Agents）是目前最完整的开源 RUA Harness，强调开源权重模型、零样本、不用 VLA、不做机器人训练、不带任务记忆。它的设计介于中厚之间：每个请求都根据深度相机重建 1 cm 体素的碰撞世界；所有运动只走一个 move_pose 工具，用 cuRobo 规划、TOPP-RA 与 Ruckig 做时间参数化；不可达、会碰撞、路径受阻等情况在运动前就以命名错误码拒绝；v0.1 加入了代码模式，每轮最多执行 12 个机器人动作。用 DeepSeek-V4.1-Flash 零样本，LIBERO-Pro 87.5%、RoboTwin 2.0 79.6%、RoboLab 79.2%、RoboDojo 39.9%（后者在步数限制内只有 10.6%）。

ORA 的价值更多在于它成了后续工作的公共底座：RUAcc-3D 在 ORA 上做芯片协同设计，RoboHarness-RL 在 ORA 的工具上做强化学习，PEAR 训练出的模型也放进 ORA 评测（Qwen3.8-27B 在 RoboLab-120 上单独 5.4%，进入 ORA 后 52.5%，经 PEAR 训练后 61.9%）。

## 4.5 VLM 与 VLA 混合 {#hybrid}

[Toward Agentic Robotics](https://arxiv.org/abs/2611.34778) 把 VLM 的推理与感知和 VLA/WAM 的精确控制组合在一个策略 Harness 里。它指出 Harness 的设计空间有几千种配置，同样的模型换配置能差几十个点，而测一种设计就要几千次 rollout。作者在 8 个仿真基准、6 个 VLM 和 15 个 VLA/WAM 检查点上跑了超过 47 万次 rollout，做了 7 组对照实验，结论是有效的 Harness 必须同时适配 VLM 和 VLA/WAM 的能力。参考配方 X-Harness 不更新任何权重，在记忆、推理和领域偏移任务上把基础策略最多提升 42.8 个点。

博客已精读的 [GPT-6-Astra-JRT](/Embodied-Agent-Papers/#gpt-6-astra-jrt) 也做过类似的控制框架消融：慢速、擅长推理的 GPT-6-Astra 作为 System 2，RoboDojo 微调的 π0.5 作为执行端，比较不同的协作方式与动作接口。

11 月以后出现了更精细的混合方式，核心问题从“要不要 VLA”变成“哪一段交给谁”：

- [Harness2](https://arxiv.org/abs/2611.41846)（清华、北大、银河通用等）针对毫米级的精细操作。它用一个编码智能体（外层 Harness）在仿真里自动把任务拆成阶段，用“接管探针”判断每个阶段是控制受限还是感知受限，再分别训练 VLA 技能或关键点定位器；部署时仍由冻结的 GPT-6 Astra 调度。在 RoboDojo 八个最难的精细任务上平均 69.0%，排行榜同期最好为 38.5%（见 [11.10 节](#read-harness2)）。
- [DynaHarness](https://arxiv.org/abs/2609.40306)（南洋理工）分快慢两脑：慢脑 Qwen3-VL-4B 只给出能力名称和符号参数，从不直接给位姿；快脑是确定性的调度器，以 22 Hz 做出继续、恢复、切换能力（包括调用冻结的 π0.5）或请求重规划的决定。LIBERO-Pro 四个难格子平均 74.25%，冻结 π0.5 为 16.2%。
- [Atomic Policy](https://arxiv.org/abs/2611.32813)（普渡）让 VLM 估计符号状态、用 PDDL 求解器排出阶段计划，每个阶段交给由 2D 点或语言引导的技能策略执行，再由 VLM 检查完成情况。真机填字游戏的分布外任务上，单独微调的 MolmoBot 与 π0.5 都是 0，加上 Atomic Policy 后分别为 72.5 和 60.0。

# 5. 设计规律 {#design-lessons}

JustRUA、Embo-Harness、RUIBench 和 X-Harness 四项研究都在做“固定模型、改 Harness”的对照实验，AMP1 与 Kinex 又补上了“固定 Harness、改模型”的一面。把它们放在一起，能看到几条相对一致的规律。

## 5.1 Harness 的影响和模型一样大 {#harness-matters}

| 研究 | 只改 Harness 或接口带来的变化 |
| :--- | :--- |
| [RUIBench](https://arxiv.org/abs/2611.31115) | 只换 RUI，前沿智能体成功率 45% → 81%，微调过的 4B 模型 13% → 47% |
| [JustRUA](https://arxiv.org/abs/2611.16009) | RoboDojo Score 29.7 → 50.3 |
| [Robo-Harness K1](https://arxiv.org/abs/2609.29389) | LIBERO-PRO 上 Gemini 3.7 Flash 16.7% → 71.7% |
| [Auriga](https://arxiv.org/abs/2611.01112) | 同模型下 RoboDojo 成功率为参考 Harness 的两倍多 |
| [X-Harness](https://arxiv.org/abs/2611.34778) | 不更新权重，基础策略最多提升 42.8 个点 |
| [uni-robot-agent](/Embodied-Agent-Papers/#uni-robot-agent) | 同一个开源模型，换成该 Harness 后比最强的比较 Harness 高 10.38 分 |
| [Robota-RSI](https://arxiv.org/abs/2612.13193) | Opus 5.5 在 27 个 RoboDojo 任务上从无 Harness 的 9.1% 到学到的 Harness 49.4% |
| [SO-101 Bench](https://arxiv.org/abs/2610.36420) | GPT-6.1 Sol 从直接工具调用 35% → PyRUA-Lean 67% → 加 VLA 抓取 85% |

直接的推论是：比较“哪个模型更适合做 RUA”时必须固定 Harness，否则比较的其实是 Harness。

## 5.2 但模型的差距同样巨大 {#model-matters}

反过来固定 Harness、换模型，差距一样惊人。AMP1 在同一个基础 Harness 下测了 13 个模型，RoboLab-120 成功率从 Qwen3.6-35B-A3B 的 12.8% 到 Gemini 4 Argon 的 85.6%；Claude 系列里 Opus 5.5 为 82.8%，Haiku 5.5 为 51.6%，Opus 4.5 为 35.2%；最好的开源模型 Qwen3.8-Flash-Next 为 64.9%。[LIBERO-10 前沿模型评测](https://arxiv.org/abs/2610.30051)也发现，同一个极简工具接口下，GPT-6 Astra 达到 44%，GPT-6 Luna 在所有推理强度下都是 0。

两组结果合起来看：Harness 决定了一个模型能发挥出几成，模型决定了上限在哪里。

## 5.3 空间目标比低层轨迹更关键 {#geometry}

[Embo-Harness](https://arxiv.org/abs/2611.31201) 研究了提示、规划、动作执行和工具使用四个组件，总结出六条经验发现，在 RoboLab-120 上成功率 83.3%，比最强的已报告基线高 26.2 个百分点，真机四项任务零样本成功 15/20。它的受控干预实验显示，所研究的模型更依赖准确的空间目标估计，而不是显式生成低层关节或轨迹。

这与 JustRUA（场景几何收益最大）、K1（空间任务提升最大）、Fast-RUA（给模型 3D 感知工具以减轻计算负担）、Harness2（关键点定位器把插入阶段从 3/32 提到 26/28）的观察一致：RUA 的瓶颈主要不在“怎么动”，而在“目标在哪里”。

## 5.4 强模型需要的辅助更少 {#less-is-more}

AMP1 做了一个很有启发的对照：在基础 Harness 上加入“辅助例程”（模型请求排好序的抓取与放置位姿，由运动规划器执行，抓取后自动检查并重试）。结果最强的四个模型反而最多掉了 7.5 个点，最弱的六个模型最多涨了 17.6 个点，中间三个没有变化。Kinex 的观测消融（高推理强度下纯 RGB 最好）也指向同一方向。

这条规律给“Harness 该厚还是该薄”提供了一个更细的答案：辅助工具的价值取决于模型强弱。对弱模型，厚 Harness 是拐杖；对强模型，过度封装会限制它自己组织工作的能力，就像给熟练司机装上了只能按固定路线开的导航。这也意味着今天为开源模型设计的厚 Harness，随着模型变强可能需要逐步拆掉。

## 5.5 少做无用决策，保留关键反馈 {#fewer-decisions}

RUIBench 的分析认为，有效的接口会减少不必要的决策，同时保留必要的反馈，收益大小还取决于智能体行为和物理不确定性。Embo-Harness 的配方也优先利用模型原生的视觉推理和工具使用能力，而不是手工设计的计划、技能或动作先验；它还给出了动作表示、动作分块、推理强度、视觉观测和短多动作序列的有效选择。

PyRUA-Lean 的代码单元把局部检查与重试留在本地，JustRUA 的早停把一段运动拆成可中断的片段，RoboMATCH 在长步和短步之间自适应切换，三者都是在压缩决策次数的同时不丢掉反馈。

## 5.6 研究之间的分歧 {#open-disagreements}

这些研究也并非处处一致，至少有三处值得注意：

- **Harness 该厚还是该薄？** OpenRUA、HexaShell 与 AMP1 认为通用工具加强模型就够了，厚重的定制层反而容易过拟合；Auriga、K1 与 RUAcc-3D 则认为标定感知、执行守卫和拒绝前置是弥合规划—执行鸿沟的关键。AMP1 的“辅助例程”实验提示答案可能取决于模型强弱，但同条件下的直接对比仍然不多。
- **要不要引入 VLA？** X-Harness、GPT-6-Astra-JRT、Harness2 和 DynaHarness 认为 VLM 与 VLA 应该分工；HexaShell、Auriga、Kinex 和 PyRUA-Lean 在 RoboDojo 上不用任何 VLA 也取得了高分。Harness2 的结果提示，在毫米级插入这类控制受限的阶段，训练出来的技能目前仍无法替代。
- **经验复用是否值得？** JustRUA 发现经验复用改变模型行为但不是免费午餐；AMP1、Kinex、SnowBall 却报告了大幅提升（第 6 章）；RoboDojo 排行榜则因提示词中混入任务专用攻略而开始给条目加星号（见 [9.2 节](#leaderboard-integrity)）。“可复用的经验”和“针对基准的作弊”之间的界线还需要更清楚的定义。

# 6. 自我改进与经验积累 {#self-improvement}

**导航中的跨回合复用。** [Nav-RUA](/Agentic-Navigation-Papers/#nav-rua) 通过 MCP 让建图、回忆、寻物与指令跟随共用 SQLite 场景图集。保留地图后，89 个后续回合中调用探索边界工具的回合从 55 减到 15。还需核实返回的旧照片能否代表物体当前的位置。

到 11 月，零样本 Harness 的提升开始放缓，研究重心转向“让智能体从经验里变好，但不更新权重”。这条线同样有 Computer Use 的影子（Agent S 的经验检索、编码智能体的技能库），区别在于机器人的经验来自物理交互，代价更高，也更依赖具体情境。

## 6.1 四种经验形态 {#experience-forms}

按“经验最终存成什么”，现有工作可以分成四类：

| 经验形态 | 代表工作 | 存什么 | 运行时还要不要 LLM |
| :--- | :--- | :--- | :--- |
| 笔记与代码库 | AMP1+ | 智能体自管的 Markdown 笔记与 Python 函数库 | 要 |
| 技能与工具库 | Kinex Code-as-Skill、Robota-RSI、TouchMem、RegHarness | 与任务无关的工具函数、SKILL.md、带检查与恢复的技能链 | 要，但调用次数更少 |
| 任务程序 | Kinex Code-as-Policy | 一份独立的任务程序 | 不要 |
| 条件化案例与知识 | SnowBall | 原始证据、带适用条件的案例、可复用知识三层 | 要 |
| 训练好的工具 | Harness2、DynaHarness | VLA 技能、关键点定位器、调好参数的能力 | 要（作为调度者） |

**什么时候应该忘记？** [When Should Robot-Use Agents Forget?](#read-rua-forget) 从相同物理状态提供新画面，只改变对话历史。在主策略上，清空对话使物体滑脱组成功率提高 44.3 个百分点，抓稳组下降 42.0 个百分点。两组等量混合后只差 1.15 个百分点，掩盖了相反的效果。

[Continual RUA](https://arxiv.org/abs/2612.31068v1) 将任务状态与证据保存在共享世界状态中。三个场景各连续下发八项任务，完整运行系统相对常规工具调用把完成率从 91.7% 提高到 99.2%，移动距离减少 27.5%。这包含调度和协调的贡献。要单独验证记忆，应固定调度方式，在滑脱后只撤销“仍然抓稳”的判断，保留目标位置和未完成步骤。

## 6.2 练习：AMP1+ 与 Kinex {#practice}

AMP1+ 给 Harness 加了一个没有格式要求的持久记忆文件夹。少样本模式下，每轮在 4 个练习布局上并行跑，一个反思智能体读所有回合的奖励和轨迹，改写下一版记忆，最多 48 个回合；评测时只用冻结的最终记忆。RoboDojo 上从零样本的 26.4% 升到 84.1%；持续模式下按随机顺序过一遍 42 个任务、只保留通用经验，也升到 57.6%。

Kinex 的自我改进由编排器发起多波并行练习，每次试验在隔离容器里跑，产出轨迹、图像和通过/失败判断，再由蒸馏智能体对比轨迹生成下一版。它有两种产物：Code-as-Skill 蒸馏出任务无关的工具库和技能指南，运行时仍由编码智能体调用；Code-as-Policy 蒸馏出单独的任务程序，运行时零 LLM 调用。RoboCasa 上十波练习把零样本成功率从 41% 提到 82%；真机上 Code-as-Policy 比 Kinex 基础版快约 3 倍。

## 6.3 预训练一个通用 Harness：Robota-RSI {#robota-rsi}

NVIDIA 的 [Robota-RSI](https://arxiv.org/abs/2612.13193) 把“改 Harness”类比成模型训练的三个阶段：**预训练**在 27 个 RoboDojo 任务上共同修订一份策略说明和可执行库；**巩固**把反复出现的工具序列打包成带检查与有限次恢复的原生技能，在不降成功率的前提下最小化执行成本；**后训练**为每个目标任务复制一份，只调整策略说明。Opus 5.5 从无 Harness 的 9.1% 升到 49.4%；同一份 Harness 直接迁移给 GPT-6.2 Astra，从 40.0% 升到 65.3%；迁移给 PEAR 训练的开源模型，从 2.1% 升到 24.4%。巩固阶段让每次决策的输出 token 从约 2,840 降到 325，端到端时间缩短 1.49 倍。

## 6.4 经验不是越多越好：SnowBall 与 RegHarness {#experience-governance}

蚂蚁集团等提出的 [SnowBall](https://arxiv.org/abs/2612.05284)（论文标题“Robots Should Not Start Over”）指出一个关键问题：过去成功的动作在抓取构型、接触几何或任务情境变化后可能失败，简单地复用记忆会注入错误动作。它把经验分三层存（原始证据、带适用条件的案例、可复用知识），执行时由模型主动查询，并允许引用经验 ID；执行后比较实际结果与所引用经验，补充支持或冲突证据、修订适用条件。三层结构比去掉案例层或只追加不修订都好，真机 Franka 四个任务 30/40，同模型的原生 Codex 为 17/40。

[RegHarness](https://arxiv.org/abs/2611.33739) 关注的是同一个问题的另一面：Code-as-Policy 智能体每次重试都会重跑整个程序，已经通过的步骤可能在重试中被改坏。它在试验内引入“重置并重放已提交步骤”的逐步测试，加上审计员与六条固定规则决定哪一步可以提交；在试验之间，让 Claude Code 读失败日志、以默认关闭的开关形式提出修复，再由作者决定启用哪些。LIBERO-PRO 上从基线 RATs 的 39.4% 升到 87.8%。值得注意的是作者对自身局限的坦白：开发用的初始状态占了配对试验的三分之一，技能收益可能偏高；试验间循环仍需人工把关。

## 6.5 用编码智能体去造工具：Harness2 {#tool-building}

Harness2 的思路最激进：精细操作缺的是精确感知和快速可靠的控制，这些靠改提示词、代码或技能库补不上，必须训练；但为每个任务手工训练又回到了老路。于是它让一个编码智能体（Claude Opus 5.5）在仿真里替人做这件事：拆阶段、做接管探针、训练特权教师再蒸馏出 π0.5 学生技能、训练关键点定位器、用配对对比决定是否接受修改。从零构建 plug_in_charger 约 7.1 小时达到 94.5%，期间只有一次人工干预。

这几篇合起来，自我改进的“学习对象”正从提示词和代码，扩展到小模型权重。它们仍然不更新主模型，但已经越来越像一个自动化的机器人工程团队。

## 6.6 无人值守的练习与迁移 {#unattended-practice}

[COHERE](#read-cohere) 让机器人自己恢复场景，后台从完整记录提炼技能。要检验这些技能能否用于新目标，可以借用 [RoboRSIBench](https://arxiv.org/abs/2612.25122v1) 的三组对照。从同一初始智能体出发，一组不练习，一组直接练目标任务，另一组只练目标依赖的前置技能。冻结经验后在保留场景中各考一次。第三组和第一组的差距，才反映前置练习能否迁移到新目标。

# 7. 开源模型与后训练 {#post-training}

## 7.1 为什么要摆脱闭源模型 {#why-open}

截至 2026 年 11 月，强 RUA 几乎都依赖 GPT-6 Astra、Claude Fable 5.2 这类闭源前沿模型。这带来三个问题：无法通过训练进一步改进模型本身；推理延迟高，[Fast-RUA](https://arxiv.org/abs/2612.06021) 指出单个任务可能耗时几十分钟；不能本地部署。

开源模型的起点很低。[Embodied Agent Arena](https://arxiv.org/abs/2610.00854) 用 1,000 个案例评测了 10 个 VLM 智能体，闭源模型在几何、空间推理、可供性、任务规划和操作五个领域全部领先，开源模型有一定空间推理能力，但规划和操作成功率明显更低。[EmbodyAgent](https://arxiv.org/abs/2611.26196) 也观察到，开箱即用的开源 VLM 在交互式工具协议上完全失败。CaPtain 报告 Qwen3.5-4B 在其 Harness 里 LIBERO 一个回合都解不出。

## 7.2 统一 Harness 下的开源基线 {#open-baselines}

[uni-robot-agent](https://arxiv.org/abs/2611.01560) 是第一份系统的开源模型 RUA 基线：不使用特权输入时，开箱即用的 Qwen3.8-Flash-Next 在 RoboDojo 上 Score 31.39，超过了已发表的 GPT-6 Astra-RoboProbe 结果 28.97 和许多 VLA/WAM 基线，并在 19 个真实任务上表现有竞争力。作者跨模型代际、家族和规模的分析把有效的机器人使用归结为四种通用能力，建议未来的 RUA 训练同时发展它们。博客的[精读](/Embodied-Agent-Papers/#uni-robot-agent)有更多细节。

[ORA](#ora) 把开源模型的零样本水平又推高一截：DeepSeek-V4.1-Flash 在 RoboDojo 上 39.9%。它在 39 个 RoboDojo 任务上比较了六个开源模型（代码模式）：DeepSeek-V4.1-Flash 48.7%、Qwen3.8-Flash-Next 35.9%、Inkling-2-Small 21.8%、Muse Spark Open 16.7%、Qwen3.8-27B 15.4%、Nemotron-3.5-Super-VL 5.1%。

## 7.3 SFT 加强化学习 {#sft-rl}

主流路线是先用前沿模型的成功轨迹做监督微调，教会小模型使用 Harness 的接口，再在仿真里做多轮强化学习。各工作的主要差别在信用分配和训练目标上：

| 工作 | 基础模型 | 关键设计 | 主要结果（作者自报） |
| :--- | :--- | :--- | :--- |
| [EmbodyAgent](https://arxiv.org/abs/2611.26196) | 9B 开源 VLM | 黑盒教师合成数据 → SFT → 组相对优势在线 RL，运行时错误惩罚 | LIBERO Spatial 留出状态 0/100 → 14/100（SFT）→ 84/100（RL） |
| [CaPtain](https://arxiv.org/abs/2610.40799) | Qwen3.5-4B | 读取仿真特权状态的物理 critic，为每次请求按成功概率变化分配信用，测试时移除 | 留出 LIBERO 73.8%（SFT 后 55.4%），LIBERO-PRO 78.5% |
| [AgenticRoboRL](https://arxiv.org/abs/2610.28589) | 9B 规划器 | 用 Harness 专属适配器把不同执行机制接入同一条 RL 流水线 | LIBERO-PRO 18.1% → 71.0% |
| [RoboHarness-RL](https://arxiv.org/abs/2611.32016) | Qwen3.5-9B | 基于 ORA 工具的 LiteHarness，分层记忆，多轮 GRPO，自适应任务调度 | LIBERO-PRO SFT 57.8% → RL 73.3%；RoboTwin 随机化 26.4% → 38.0% |
| [Fast-RUA](https://arxiv.org/abs/2612.06021) | Qwen3.8-27B | 3D 感知工具 + 简洁推理的专家轨迹 SFT + 仿真 RL | 单次决策不到 1 秒；LIBERO 约 10 小时 30 次 RL 更新后达 88.76% |
| [PyRUA-Lean Coder](https://arxiv.org/abs/2610.01939) | 4B | 在 45 个 LIBERO-PRO 实例上用 GRPO 训练 | 未见实例 18.8% → 44.1%，超过 Qwen3.5-27B 基础模型 |
| [Robo-Harness K1](https://arxiv.org/abs/2609.29389) | Qwen3.5-9B | 用 107 条前沿模型成功轨迹蒸馏 | 新初始状态 44.2%，同数据训练的 OpenVLA 为 30.2% |

三个值得记住的细节：CaPtain 去掉 critic 的信用分配会损失 7.1 个点，换成不用 critic 的 GRPO 会损失 22.9 个点，说明长交互回合里“哪一步做对了”的信用分配是关键；EmbodyAgent 发现对可执行代码做基于结果的 RL 会诱发一种自我强化的运行时错误模式，需要按失败类别监控并在采样端筛选数据；RoboHarness-RL 发现记忆设计对小模型影响极大，去掉历史后 LIBERO 子集从 75.4% 跌到 0，保留全部原始历史反而只有 54.2%。

## 7.4 不用 Harness 的仿真强化学习 {#rurl}

[PEAR](https://arxiv.org/abs/2611.18562)（Training Reasoning Models in Simulation to Natively Use Real Robots）走得更远：仿照前沿模型学会 Computer Use 的方式，模型观察环境、在思维链里推理、输出下一个末端执行器位姿，不经过任何 Harness，也不使用示范。作者搭建了 Post-training Engine for Agentic Robotics（PEAR），用机器人使用强化学习（RURL）在仿真里大规模训练一个 27B 开源推理模型。

- 在 LIBERO 和 RoboDojo 上训练后，真实双臂机器人上的试验成功率 60%，基础模型为 0。
- LIBERO 成功率从 1.6% 升到 74.4%，接近最高推理强度下的 GPT-6 Astra 与 GPT-6.1 Sol。
- 技能能迁移到未见过的机器人、真实世界和新指令。
- 在九个推理、编程和视觉基准上没有可测量的能力下降。

作者据此认为，机器人使用强化学习可以成为基础模型后训练的常规组成部分。这条路线如果成立，RUA 会从“外挂 Harness”变成基础模型的原生能力，就像 Computer Use 从 Agent S 式框架走向 UI-TARS 式原生模型那样。不过 Fast-RUA 的对比提示，“完全不要 Harness”可能不是最省的路：同样的 Qwen3.8-27B，只加上 Harness 就从 1.6% 起步到约 20%，再做 SFT 和 RL，用的算力约为 PEAR 的三十分之一。

[Datum](#read-datum) 沿用“不用 Harness、直接输出位姿”的设定，但换了起点：先教，再练。作者把 PEAR 的做法直接搬到 Qwen3.5-4B 上，1,952 次尝试只成功 4 次，凑不够一次参数更新。于是他们写脚本读取仿真器里的物体位置，同时生成推理文字和动作命令，拿来做 SFT，不需要人类示范，也不需要教师模型。

| 对比项 | PEAR（只训 LIBERO） | Datum-4B |
| :--- | :--- | :--- |
| 模型规模 | 27B | 4B |
| 起步方式 | 直接 RL，从易到难排课程 | 脚本示范 SFT，之后可选 RL |
| LIBERO 成功率 | 74.4% | SFT 74.3%，再加 RL 80.6% |
| 训练算力（H100 等效 GPU 小时） | 约 33,000（Datum 作者估算） | SFT 37.5，加 RL 共 130.1 |
| 推理开销（GPU 秒/回合） | 948 | SFT 86，加 RL 后 84 |

放在一起看，Fast-RUA 靠 Harness 抬高起点，Datum 靠脚本示范抬高起点，两者都省下了 RL 从零摸索的开销。所以“完全不要 Harness”也可以很省，前提是有人先把技能写成脚本。Datum 的训练和评测用的是同样的 40 个 LIBERO 任务；从示范里去掉拧旋钮之后，再做 20 次 RL 更新，开炉灶任务仍是 0/20。

## 7.5 模型每轮应该输出什么？ {#native-output}

[SPAR](#read-spar) 直接输出末端目标，几何控制知识主要来自训练。[Native-RUA](#read-native-rua) 写 Python 子目标，把多视角几何交给标定程序。[Lento](#read-lento) 则把生成范围限制在少量原语，利用动作回执纠错。比较模型规模时，还应列出模型之外承担定位和验证的模块。

[TurboRUA](https://arxiv.org/abs/2612.21840v1) 用教师、专家与学生轨迹做监督微调，再按任务进度和效率做在线强化学习。4B 无工具模型用 344 A100 GPU 小时训练，在论文的 LIBERO 设置下达到 74.7%。[PEAR-Go](#pear-go) 从拆分训练任务和裁剪上下文入手，分别降低训练和推理成本。

# 8. 实时性：延迟从哪里来，怎么压 {#real-time}

RUA 最常被诟病的是慢。AMP1 的作者直言机器人在等模型思考，因此还“不实用”；RoboLive 统计，先前的智能体系统每次成功要让机械臂空闲 47 到 345 秒。12 月出现了几篇专门解决这个问题的工作，分别从模型、Harness 和硬件三层入手。

## 8.1 时间花在哪里 {#where-time-goes}

[RUAcc-3D](https://arxiv.org/abs/2612.11103) 对 ORA 在 LIBERO-Pro 和 RoboDojo 上的 1,000 多条轨迹做了剖析：单流 token 解码分别占回合时间的 81% 和 79%，机器人分别有 96% 和 91% 的时间在等模型；前缀缓存覆盖了 92% 以上的输入 token，所以预填充不是瓶颈。换句话说，RUA 慢主要是因为模型“写得慢”，不是“读得慢”。

<figure class="rua-fig">
<div class="rua-bars">
<div class="grp">LIBERO-Pro</div>
<div class="k">token 解码</div><div class="track"><div class="fill" style="width:81%"></div></div><div class="v">81%</div>
<div class="k">机器人等待</div><div class="track"><div class="fill idle" style="width:96%"></div></div><div class="v">96%</div>
<div class="grp">RoboDojo</div>
<div class="k">token 解码</div><div class="track"><div class="fill" style="width:79%"></div></div><div class="v">79%</div>
<div class="k">机器人等待</div><div class="track"><div class="fill idle" style="width:91%"></div></div><div class="v">91%</div>
<div class="note">前缀缓存覆盖了 92% 以上的输入 token，预填充不是瓶颈：慢在“写”，不在“读”。</div>
</div>
<figcaption>一个 RUA 回合的时间构成，占回合时长的比例。数据来自 RUAcc-3D 对 ORA 1,000 多条轨迹的剖析。</figcaption>
</figure>

## 8.2 三层解法 {#latency-solutions}

| 层次 | 工作 | 做法 | 效果（作者自报） |
| :--- | :--- | :--- | :--- |
| 模型 | [Fast-RUA](https://arxiv.org/abs/2612.06021) | 非思考模式 SFT，每轮回复约 100 至 300 token | 每轮决策不到 1 秒，真机五个未见任务 70% |
| 模型 | [CaPtain](https://arxiv.org/abs/2610.40799) | 4B 小模型，量化与投机解码 | 两张消费级 GPU 上每次请求 1.2 秒 |
| Harness | [RoboMATCH](https://arxiv.org/abs/2611.40428) | 模型一次写出动作批次与监控条件，在长步与短步之间切换 | 动作批次减少 24.6%，单次插桩运行输入 token 减少 50.9% |
| Harness | [RoboLive](https://arxiv.org/abs/2612.15093) | 离散推理、潜空间定位、20 Hz 控制三个异步循环 | LIBERO-PRO 中位成功时间 11.7 秒，基线 68.7 至 356.5 秒 |
| Harness | [StreamRUA](#read-streamrua) | 逐行下发动作，执行前复核目标位置，必要时中断重规划 | Spatial-Swap 关闭额外推理时，平均任务耗时从 15.65 秒降至 9.42 秒，两组均成功 7/10 |
| Harness | [Kinex](https://arxiv.org/abs/2612.12448) | 一次 exec 跑完多步程序；蒸馏出零 LLM 调用的任务程序 | 平均墙钟时间降 32%，API 成本降 49% |
| 硬件 | [RUAcc-3D](https://arxiv.org/abs/2612.11103) | 双芯粒 3D 堆叠 NPU，为解码优化 | 每次成功的推理时间缩短约 19.5 倍（流片前模拟） |

RoboLive 的思路最值得展开。它观察到“目标在模型思考时会过期”：一个以每秒 3 cm 移动的物体，一秒的查询就漂移 3 cm。于是它把“看哪里”从文字解码中剥离出来：每个动作块（如“抓黑碗”）生成一句查询，只做一次预填充，从冻结 VLM 的注意力图里用一个 0.22M 参数的小探针读出目标像素，再用深度提升到 3D，每秒 4 到 5 次；控制器以 20 Hz 追踪最新目标。这样模型只需在动作块用完或失败时重新规划。在仿真器不暂停、按真实时间运行的 LIBERO-PRO 上，RoboLive 100 秒内成功 82.3%，CaPtain 为 46.3%；在传送带和转盘上的移动物体任务中，它是唯一能成功的智能体系统（32.3%）。

RoboLive 也揭示了一个评测问题：大多数 RUA 论文里仿真器会在模型思考时暂停（OpenRUA、HexaShell、SO-101 Bench 都是如此），这让“成功率”掩盖了延迟。OpenRUA（Gemini 4 Hydrogen）在不暂停的设置下 100 秒内成功率为 0，500 秒内 59.0%。今后报告 RUA 结果时，是否暂停仿真应当和成功率一起写明。

**先看计时起点和终点。** [SPAR](#read-spar) 的 92.0 ms 是单步控制决策，[Lento](#read-lento) 的 0.89 s 是排除网络的真机单轮延迟，[Glancer](#read-glancer) 的 29.0 ms 是连续监控中的一次判断。要回答“物体移动后还能抓住吗”，还要让仿真在推理期间继续运行。

# 9. 基准与评测 {#benchmarks}

## 9.1 主要基准 {#benchmark-list}

RUA 论文最常用的仍是为 VLA 设计的操作基准（LIBERO、LIBERO-PRO、RoboTwin 2.0、RoboCasa365、SimplerEnv、CaP-Bench、RoboLab-120），同时出现了几个专门面向智能体的基准：

| 基准 | 规模 | 特点 |
| :--- | :--- | :--- |
| [RoboDojo](https://arxiv.org/abs/2607.04434) | 42 项仿真任务、18 项真机任务 | 泛化、记忆、精度、长程、开放词汇五个维度；设独立的 Agent 赛道 |
| [RobotWorld](https://arxiv.org/abs/2610.10409) | 84 项任务 | 覆盖操作、移动操作、腿足运动、驾驶和飞行控制，带交互预算和可执行成功检查 |
| [Embodied Playground](https://arxiv.org/abs/2610.27039) | 410 个任务环境，精选 EP-100 | 长程任务，独立检查目标完成、任务规则遵守和物理有效性 |
| [Embodied Agent Arena](https://arxiv.org/abs/2610.00854) | 1,000 个案例 | 几何、空间推理、可供性、任务规划、操作五个领域，含 168 例 GeoProbe |
| [RUIBench](https://arxiv.org/abs/2611.31115) | 30 项操作任务、5 个套件 | 专门比较动作接口：世界知识、上下文学习、探索、动态交互、接触密集操作 |
| [SO-101 Bench](https://arxiv.org/abs/2610.36420) | 4 项任务、138 个物体、916 个评测回合 | 低成本 SO-101 机械臂的 Isaac Lab 数字孪生，验证仿真排名与真机排名一致 |
| [LIBERO-10 前沿模型评测](https://arxiv.org/abs/2610.30051) | 6 个模型 × 3 档推理强度，1,800 回合 | 极简 move_to 接口下的闭环控制能力，附每回合“事后反思”记录 |
| [TouchMem-Bench](https://arxiv.org/abs/2612.01109) | 8 项 Isaac Lab 任务 | 接触密集操作，评测触觉表示与触觉记忆 |
| [RUABench](https://arxiv.org/abs/2612.25287v1) | 73 种动态任务配置，4 种机器人构型 | 从离线到实时的 4 种计时模式，测量推理等待的代价 |
| [RoboRSIBench](https://arxiv.org/abs/2612.25122v1) | 30 项任务，每项练习预算 6,000 控制步 | 冻结经验，分别评测直接练习和前置技能迁移 |

几个新基准的发现值得单独提：

- RobotWorld 观察到不同模型的强项不同：Astra 在空间与受约束接触类目标上成功更多，Opus 5.5 在连续平衡与定时交互类目标上成功更多。
- SO-101 Bench 用同一套权重、不加真实数据，验证了五个策略的仿真排名与真机排名完全一致（Spearman ρ=1.00），但仿真会高估成功率 9 到 31 个点。在它的 PLAN 子集上，没有学习型策略超过 17%，RUA 达到 75%。
- LIBERO-10 评测记录了每个失败回合的事后反思，发现 move_to 实际位移平均只有指令的 64% 到 72%，模型会在反思里注意到“没到位”，却很少据此改变策略。这与 K1 精读里“测量了却不改策略”的失败模式一致。
- 哈佛的 [RoboMME 研究](https://arxiv.org/abs/2610.17350)把整个回合放进上下文、让冻结的 GPT-6-Astra 直接输出航点，在 16 个依赖记忆的任务上达到 92.1%，13 个任务达到或超过人类参考。作者坦言证据不能说明模型用了什么记忆机制。

[RUABench](https://arxiv.org/abs/2612.25287v1) 表 2 将成功率与子任务得分分开报告。GPT-6.2 Astra 的成功率从离线的 9.77% 降至实时的 1.46%，对应子任务得分从 23.45 降至 8.03。四种速度的平均成绩会掩盖这段落差。

## 9.2 刷榜与评测规则 {#leaderboard-integrity}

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

这张表要注意两点：一是合规第一与带星号第一相差四十多分，差距不能全部归因于规则，但足以说明不同提示词口径下的分数不能放在一起比较；二是论文中自报的 RoboDojo 数字（如 HexaShell 69.9%、Auriga 57.7%、PyRUA-Lean 51.6%、JustRUA Score 50.3、Kinex 77.4%、AMP1+ 84.1%、SnowBall 56.50%）与排行榜条目在评测时间、任务子集和是否合规上都可能不同，引用时应当分开说明。例如 Kinex 用 42 任务 × 2 布局共 84 回合，Robota-RSI 在物理审查后只保留了 27 个任务，Auriga 用 6,300 个案例，HexaShell 每任务 30 回合。

## 9.3 评测还应当报告什么 {#reporting}

综合本章和第 8 章，一份可比的 RUA 结果至少应写明：

1. **Harness 与模型**分别是什么，推理强度多少。
2. **仿真是否在模型思考时暂停**，以及墙钟时间、模型调用次数和 token 成本。
3. **提示词里有没有任务专用信息**（技能说明、攻略、坐标），经验库是否接触过测试任务。
4. **评测子集与回合数**，以及与官方协议的差异。
5. **验证者是谁**：是仿真谓词、模型自评还是外部审查，假阳性率多少（PAPAV 一文的建议）。

## 9.4 进展有多快 {#progress-rate}

[How Much Has Embodied AI Progressed?](https://arxiv.org/abs/2611.37509) 借用教育测量里的测验链接方法，把 2022 年 12 月到 2026 年 10 月发布的 44 个策略（VLA、WAM 和 LLM 智能体）在 LIBERO、SimplerEnv、RoboTwin 2.0 和 RoboDojo 上的结果放到同一个 Elo 尺度上，共 212 个测试案例、395,092 次试验。主要发现：

- 今天最好的策略能力约为 RT-1 的 18 倍；策略能力平均每 8.5 个月翻一番，而 2026 年 6 月以来，最好策略的进步速度约为之前的十倍。
- 新基准的难度每年增长约 8.5 倍；RoboDojo 的中位任务难度约为 LIBERO 的 1,200 倍。
- 发布时很难的基准会在 7 到 21 个月后饱和，除 RoboDojo 外的基准都已饱和。按 2026 年 6 月以来的速度，最好的策略将在 2027 年 9 月前后让 RoboDojo 饱和。

“2026 年 6 月以来”正好覆盖了 RUA 兴起的时期。作者建议下一代基准把重点放在随机化场景中的开放式任务上，因为这类任务至今仍然困难。这和 WebArena、OSWorld 在 Computer Use 领域走过的路一模一样：前沿模型能力一跃，旧基准迅速饱和，社区转向更开放、更难自动判分的任务。

# 10. 开放问题 {#open-problems}

## 10.1 延迟与成本 {#latency-cost}

RUA 每一步都可能调用一次大模型，耗时以秒计；[GPT-6-Astra-JRT](/Embodied-Agent-Papers/#gpt-6-astra-jrt) 记录的长程任务平均每回合耗费上百万 token，Auriga 的回合平均输入 563 万 token。第 8 章的工作从模型、Harness、硬件三层各推进了一步，但都有前提：RoboLive 的探针在仿真里训练，只覆盖六种动作块；RUAcc-3D 的结果来自流片前模拟；Fast-RUA 的简洁推理在复杂任务上是否够用还没验证。更现实的分工可能仍是 RUA 负责秒级决策，VLA 或传统控制器负责毫秒级执行。

## 10.2 可靠性与验证 {#reliability}

RobotWorld、Embodied Agent Arena、RUIBench 和 RoboMME 研究不约而同地指出，智能体会把未完成的任务当成完成。PAPAV 一文的统计显示，只有 5% 的基准显式评测验证能力。当前大多数 Harness 验证的是单个动作是否执行完毕，而不是任务是否真正达成。如何在部分可观测、接触状态不确定的条件下做任务级验证，可能是 RUA 能否走出基准的决定性问题。

## 10.3 安全与权限 {#safety}

Isola 在随笔中提到，让云端智能体直接驱动传感器与执行器需要用户授权，也可能被攻击。软件里的错误可以撤销，物理世界里的动作通常无法撤销。[Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) 把反应时间受限、机械极限、环境变化不可预测和后果不可逆列为物理智能体相对数字智能体的核心挑战。OpenRUA 明确承认自己没有内置保护，智能体写的力阈值和停止条件“不保证存在或正确”；AMP1 真机上的主要失败仍是与桌面、箱壁和自身的碰撞。准入网关（Auriga）、带保护的运动原语（CaPtain）、拒绝前置（ORA、RUAcc-3D）、确定性执行契约（DynaHarness）等工程措施还只是起点。

## 10.4 从单次任务到长期自主 {#long-term-autonomy}

现有评测几乎都是单回合任务。[Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) 提出用“具身 System 2”（基础模型加具身 Harness）作为智能体机器人的决策核心，并规划了一条通往持续自主的路线：从执行单个原语，到承担一个固定岗位。[Self-Improving Embodied Agents](https://arxiv.org/abs/2611.39809) 提出 EVA 框架，设想智能体在由简到繁、逐步逼近真实的环境中递归自我改进，最终进入真实世界并继续改进。第 6 章的 Kinex、Robota-RSI、SnowBall 已经在仿真和少量真机上展示了跨任务积累经验的雏形，但跨本体迁移仍然有限（SnowBall 把 Piper 上的经验迁到 UR 和 ARX，只从 11/20 到 14/20、7/20 到 9/20）。

# 11. 代表论文精读 {#paper-readings}

本章精读 24 篇代表论文，涵盖零样本 Harness、对照研究、自我改进、实时与精细操作及模型后训练。每篇包括精华、背景、方法、结果与局限。已在[《Embodied Agent 论文精读》](/Embodied-Agent-Papers/)收录的 uni-robot-agent 与 GPT-6-Astra-JRT 不再重复。

| 编号 | 论文 | 类别 | 一句话 |
| :--- | :--- | :--- | :--- |
| 11.1 | [OpenRUA](#read-openrua) | 极薄 Harness | 只给 ROS 2 终端，编码智能体自己写感知与控制 |
| 11.2 | [HexaShell](#read-hexashell) | 薄 Harness | 14 个通用工具 + 一页技能说明，四个基准和真机通吃 |
| 11.3 | [Auriga](#read-auriga) | 厚 Harness | 先预览、再执行、偏差即停，弥合规划—执行鸿沟 |
| 11.4 | [Robo-Harness K1](#read-k1) | 感知增强 | 把感知做成工具，先测量再行动 |
| 11.5 | [JustRUA](#read-justrua) | 对照研究 | 沿一条路径逐项拆解 Harness 设计 |
| 11.6 | [AMP1](#read-amp1) | 极薄 Harness + 记忆 | 不给原语，靠练习记忆把 RoboDojo 从 26% 推到 84% |
| 11.7 | [Kinex](#read-kinex) | 统一设备层 + 自我改进 | 一个 exec 工具驱动任何 ROS 2 机器人，仿真真机同一程序 |
| 11.8 | [Robota-RSI](#read-robota-rsi) | Harness 预训练 | 预训练、巩固、后训练三阶段改 Harness |
| 11.9 | [SnowBall](#read-snowball) | 经验治理 | 带适用条件的三层经验库，复用时先核对条件 |
| 11.10 | [Harness2](#read-harness2) | 混合 + 造工具 | 编码智能体在仿真里训练精细操作工具 |
| 11.11 | [RoboLive](#read-robolive) | 实时性 | 从注意力里读目标，20 Hz 控制 |
| 11.12 | [PEAR](#read-pear) | 无 Harness RL | 像学 Computer Use 一样用 RL 学会使用机器人 |
| 11.13 | [CaPtain](#read-captain) | SFT + RL | 物理 critic 为每次请求分配信用 |
| 11.14 | [Fast-RUA](#read-fast-rua) | 实时后训练 | Harness + 非思考 SFT + 少量 RL，秒级以内决策 |
| 11.15 | [ORA](#read-ora) | 开源 Harness | 开源模型零样本 RoboDojo 39.9% 的公共底座 |
| 11.16 | [StreamRUA](#read-streamrua) | 实时性 | 机械臂边接收指令边执行，下发前按目标位移决定修正坐标或重新规划 |
| 11.17 | [SPAR](#read-spar) | 原生位姿控制 | 训练时学习简短推理，部署时直接输出位姿 |
| 11.18 | [Native-RUA](#read-native-rua) | 代码与几何 | 用标定相机把图像点变成可以重复使用的 3D 锚点 |
| 11.19 | [Lento 1.0](#read-lento) | 接口设计 | 用五类原语测试接口要保留哪些能力 |
| 11.20 | [COHERE](#read-cohere) | 真机自我改进 | 让机器人复位场景，后台从整段记录提炼可共享的技能 |
| 11.21 | [Uni-MapX](#read-uni-mapx) | 共享空间状态 | 让规划器和控制器查询同一份有尺度的点云 |
| 11.22 | [Glancer](#read-glancer) | 在线监控 | 用同一个小模型判断子任务完成与执行异常 |
| 11.23 | [Datum](#read-datum) | 脚本示范 SFT | 用仿真脚本同时写出推理和动作，4B 模型只做 SFT 就追平 PEAR-27B |
| 11.24 | [When Should Robot-Use Agents Forget?](#read-rua-forget) | 抓取监测与对话记忆 | 牛奶盒滑脱后，机器人怎样及时停下并重新抓取？ |

## 11.1 OpenRUA (2026) {#read-openrua}

📄 **Paper**: [arXiv:2610.02459](https://arxiv.org/abs/2610.02459) · [Code](https://github.com/terminalworld/OpenRUA) · UCL、CMU

### 精华 {#openrua-takeaways}

1. **工作区就是 Harness**：不预设工作流、感知流程、技能库或验证器，只给 ROS 2 终端、机器描述文件和几个可改可弃的入门脚本。
2. **涌现行为可以量化**：96.80% 的回合自发写度量程序，95.87% 自建运动控制客户端，50.13% 写出带反馈的闭环程序，90% 以上的笛卡尔目标来自智能体自己算的坐标。
3. **失败多半不是智能体的错**：413 个失败回合里，58% 可归因于成功标准未说明、谓词与指令矛盾或机器行为未记录。

### 背景/问题 {#openrua-background}

LIBERO-PRO 上，OpenVLA 和 π0 在位置与任务扰动下成功率为 0，尽管它们在标准 LIBERO 上分数很高。已有的编码智能体机器人系统要么加入定制原语，要么把学习型策略包装成工具。作者想知道：这些额外的 Harness 工程到底有没有必要，一个足够强的编码智能体是不是只需要一个工作区？

### 方法 {#openrua-method}

<div align="center">
  <img src="/images/agent/OpenRUA-architecture.webp" width="45%" loading="lazy" decoding="async" alt="OpenRUA 的工作区即 Harness" />
<figcaption>OpenRUA 的“工作区即 Harness”：(a) 开场提示只交代任务；(b) 工作区目录树，实线分支是预置的文档与工具，虚线分支是智能体运行中自己生成的文件。图源：论文 Fig. 2</figcaption>
</div>

```
openrua_workspace/
├── README.md          # 入口：怎样认识这台机器
├── machine.yaml       # 传感器、控制接口、关节限位
├── docs/              # 机器人文档
├── tools/             # 入门脚本（可读、可改、可弃）
│   ├── cam_snap       # 存一帧 RGB(PNG) / 深度(.npy)
│   ├── px2world       # 像素反投影到世界坐标
│   ├── fjt_send       # FollowJointTrajectory
│   ├── gripper_cmd    # GripperCommand
│   ├── ik_move        # 调 IK 服务
│   └── base_goto      # 仅 RoboCasa365：基于里程计的底盘控制
└── snaps/ scripts/ work/   # 智能体自己的观测、程序和日志（超出上下文的持久记忆）
```

- **开场提示**只说明任务，并要求智能体先摸清机器、完成任务、再验证结果，开头一句是“你在一台机器人的车载电脑上工作”。
- **感知即文件读写**：订阅图像、相机参数、关节状态、力传感器、里程计和 tf2 变换话题，存到工作区再处理。
- **操作即写代码**：通过 ros2cli 或自写的 rclpy 客户端调用轨迹、IK、夹爪和速度接口。
- **预算**：最多 500 轮或 240 分钟活跃时间；模型思考时仿真暂停；评测器的判定不返回给智能体。

### 结果 {#openrua-results}

Claude Code + Claude Opus 5（high），共 2,000 回合：

| 基准 | OpenRUA | 对比 |
| :--- | :--- | :--- |
| CaP-Bench（7 项） | 99.0% | 人类专家 82.6%，ASPIRE 81.0%，CaP-Agent0 68.3% |
| LIBERO-PRO 八格平均 | 87.0% | Harness VLA (CC) 82.4%，π0.5 12.8%（六格），OpenVLA/π0 0.0% |
| RoboCasa365 | 39.4% | Harness VLA (Codex) 57.1%，用目标任务数据后训练的 GR00T N1.5 51.1% |

LIBERO-10 上换智能体：Sonnet 5 24.0%，Opus 5 72.5%，Fable 5.1 75.0%（每次成功成本 11.2 美元），GPT-6 Astra high 69.0%。Opus 5 从 100 轮放宽到 200 轮，成功率从 50% 升到 70%。

### 局限 {#openrua-limitations}

作者列出三点：模型思考时仿真暂停，没有测试真实延迟；仿真传感器没有真实噪声、缺失深度和标定误差；成功不等于安全，部分失败动作在真机上会撞桌子，部署需要独立的安全控制。全部实验在仿真中进行。RoboCasa365 上明显落后于混合方案，说明零抽象路线在移动操作与组合任务上仍有差距。

## 11.2 HexaShell (2026) {#read-hexashell}

📄 **Paper**: [arXiv:2610.23479](https://arxiv.org/abs/2610.23479)

### 精华 {#hexashell-takeaways}

1. **通用工具对抗过拟合**：早期版本 HexaShell-TaskTools 用 769 轮优化写出约 7.8 万行任务专用代码，冻结后只通过 36% 的开发回合；14 个通用工具不加技能就超过了它。
2. **技能说明是文字，不是代码**：205 份任务技能中只有 3 份含代码，中位长度 39 至 61 行，却让 RoboDojo 成功率从 69.9% 升到 85.0%。
3. **主要失败是打滑**：带技能时 1,020 个回合里 153 个出现打滑，这些回合只有 46% 最终成功，其余回合为 91%。

### 背景/问题 {#hexashell-background}

最强的一批 RUA 靠多轮试错优化任务专用代码，这类代码会过拟合基准、可能钻漏洞、迁移成本高。作者想知道只用通用工具能走多远，并识别出两个难点：空间定位（VLM 判断厘米级距离很差）和任务知识（成功条件、只能通过接触得知的参数、步骤顺序）。

### 方法 {#hexashell-method}

<div align="center">
  <img src="/images/agent/HexaShell-architecture.webp" width="100%" loading="lazy" decoding="async" alt="HexaShell 总览" />
<figcaption>HexaShell 总览：模型每轮写一个 Python 单元在沙箱中运行，robot.* 调用交给主机侧的感知（SAM 3 + 几何）与 Robot API，再经各平台的适配器驱动五种环境。图源：论文 Fig. 2</figcaption>
</div>

每轮一个 Python 单元，运行在受 Landlock 与 seccomp 限制的沙箱里（无网络、不能开新进程），机器人调用转发给宿主进程。工具只有 python(code) 和 finish(status, summary)，机器人 API 共 14 个：

| 类别 | API | 说明 |
| :--- | :--- | :--- |
| 运动（消耗步数） | goto、gripper、home、wait | goto 支持 dry_run 和 contact=True |
| 感知（不消耗步数） | look、find、measure、to_world、to_pixel | find 用 SAM 3；measure 返回 3D 中心、尺寸、抓取偏航与误差估计 |
| 状态 | task、state、things、image、camera | — |

- **几何**：RoboDojo 没有深度，measure 用多相机视觉外壳求交；有深度的基准则把掩码沿深度反投影。to_world 用已知高度、第二视角（偏差超过约 5 mm 报不一致）或平面扫描。
- **错误是带补救建议的异常**：如 NotExecuted 会给出一个可达的替代位姿，Dropped 表示物体掉了。
- **适配器**：RoboDojo 352 行、LIBERO-PRO 694 行、RoboCasa365 1,373 行、RoboTwin 1,449 行、真机 907 行。
- **任务技能**：每个任务一页 Markdown，五节（判定方式、流程、验证过的参数、常见失败与修复、典型步数），由分析智能体根据早期运行起草，人工审阅。

### 结果 {#hexashell-results}

全部使用 GPT-6-Astra：

| 基准 | 无技能 | 有技能 | 参照 |
| :--- | :--- | :--- | :--- |
| RoboDojo（42 任务，每任务 30 回合） | 69.92% | 85.00% | Q0-Preview 68.87%，GO-3 Nano Preview 56.42% |
| RoboCasa365（50 任务） | 59.3% | 85.6% | 榜单最好 64.4% |
| LIBERO-PRO（156 任务） | 78.3% | 96.7% | Harness VLA (CC) 八格 82.4% |
| RoboTwin 2.0 随机化（50 任务） | 82.2% | 96.8% | OmniBrain-0 90.4% |
| 真机 9 任务（3 台双臂 PiPER-X） | — | 76/90 | — |

配对比较：1,020 个 RoboDojo 回合中，234 个只在有技能时成功，37 个只在无技能时成功（p<0.001）；技能使轮数减少 17%，推理 token 减少 44%。工具使用中 goto 占 41% 至 43%，find 只占 2% 至 3%，约十分之一的回合会自己写图像处理代码。

### 局限 {#hexashell-limitations}

自评回合数少于官方协议，与排行榜不能精确对比；新任务需要先跑几次才能写技能，需要多少次没有测量；SAM 3 与几何模块没有做消融；真机不用 SAM 3、回合数也少。另外，带技能版本在排行榜上被标了星号（见 [9.2 节](#leaderboard-integrity)），“一页技能说明”与“任务专用攻略”之间的界线正是这次规则调整的焦点。

## 11.3 Auriga (2026) {#read-auriga}

📄 **Paper**: [arXiv:2611.01112](https://arxiv.org/abs/2611.01112) · [Code](https://github.com/lose4578/Auriga) · [Project](https://auriga.stelledge.com/)

### 精华 {#auriga-takeaways}

1. **先量化鸿沟再设计**：同一个 GPT-6 Astra，用特权动作直接搬物体成功 76.2%，通过参考接口驱动机械臂只有 22.5%，失败主要在执行而不在规划。
2. **预览—验证—恢复三件套**：整段动作先编译成轨迹给模型看，执行中偏差超过 10 mm 或 0.15 rad 就停住并报告，已完成的动作保留。
3. **没有任务专用的任何东西**：13 次迭代后冻结，RoboDojo Score 从 21.5 升到 64.0。

### 背景/问题 {#auriga-background}

作者定义了“零样本单回合操作”：不在目标任务上试跑、不用示范、不能重置。他们认为逐步调用的接口看不到完整运动路线，code-as-policy 则把执行交给看不见场景的脚本，两者都无法弥合规划与执行之间的差距。

### 方法 {#auriga-method}

<div align="center">
  <img src="/images/agent/Auriga-architecture.webp" width="100%" loading="lazy" decoding="async" alt="Auriga 总览" />
<figcaption>Auriga 总览：上半部分是 Cortex 的决策策略、任务信念与证据记录，以及“世界暂停”时的定位与预览、“世界推进”时的执行与回执；下半部分以 hang_mugs 任务走一遍完整流程。图源：论文 Fig. 4</figcaption>
</div>

<figure class="rua-fig">
<div class="rua-pipe">
<div class="rail"><span>回执：失败段、偏差量、未执行段、新视图</span></div>
<div class="rua-node model"><b>Cortex</b><small>每回合一个持久模型会话；任务信念：计划 / 关注项 / 前提账本</small></div>
<div class="rua-arrow">↓</div>
<div class="rua-node harness"><b>能力层</b><small>测量 · 执行 · 计算 · 回忆</small></div>
<div class="rua-arrow">↓</div>
<div class="rua-node harness"><b>准入网关 A</b><small>唯一能让机器人动的通道</small></div>
<div class="rua-arrow">↓</div>
<div class="rua-node harness"><b>预览</b><small>整段编译成轨迹：夹爪路径、臂构型、时序、间隙估计</small></div>
<div class="rua-arrow">↓</div>
<div class="rua-node robot"><b>执行 + 逐段验证</b><small>超出容差即停住</small></div>
</div>
<figcaption>Auriga 的执行链：所有物理动作都要经过准入网关和整段预览，执行后的回执沿左侧回到 Cortex。</figcaption>
</figure>

- **任务信念**：前提账本里每条前提标为待定、支持、矛盾或未知；提交信念之前不允许任何物理动作。
- **信息边界**：不读仿真深度、隐藏物体位姿、接触状态或评测器内部。
- **感知**：VGGT-Omega 预测逐像素深度，按已知桌面高度缩放；SAM 3.1 分割；用射线与平面求交或双视角三角化定位，并报告可靠性。
- **动作**：目标设在手指接触点而非手腕法兰；双臂共享一条时间线，可声明等待、速度和夹爪时机。
- **三层循环**：网关内的阶段循环、模型诊断回执的动作循环、根据矛盾证据修订前提的信念循环。

### 结果 {#auriga-results}

RoboDojo（6,300 个案例）：成功率 57.74%，Score 64.00；GO-3 Nano Preview 56.42/61.90，PyRUA-Lean 50.35/55.26，RoboProbe 22.48/28.97。记忆维度成功率 92.99%，精度维度 38.50%（GO-3 Nano Preview 在精度上领先，76.00%）。RoboCasa365 十个未见厨房 73.2%，组合任务比 RPent 高 19.4 个点。

消融（每格 50 个案例，程序一项 30 个）：

| 去掉的部件 | 成功（完整 → 去掉后） | 说明 |
| :--- | :--- | :--- |
| 几何工具 | 46/50 → 30/50 | 首次抓取保持率降到 65.3% |
| 轨迹预览 | 42/50 → 36/50 | 每回合 4.31 次未经审查的运动 |
| 手指参考目标（改为法兰） | 39/50 → 37/50 | 每回合 3.42 次规划失败 |
| 程序在回路中（改为 code-as-policy） | 30/30 → 20/30 | 程序在运动超差时仍以代码 0 退出 |

成本：平均每回合 47.5 次模型调用、563 万输入 token（85.4% 命中缓存）、18.8 分钟；失败回合平均 27.5 分钟。

### 局限 {#auriga-limitations}

正文没有专门的局限一节。结论提到未来要做连续力敏感操作、降低思考延迟和自动跨任务工具合成。失败案例显示，局部完成的动作常常累积不成整体进展，预算耗尽时任务仍未完成。13 次迭代都在 RoboDojo 上进行，虽然没有任务专用内容，但通用指引本身是否带有基准偏好，仍值得在其他基准上检验（RoboCasa365 的结果部分回答了这个问题）。

## 11.4 Robo-Harness K1 (2026) {#read-k1}

📄 **Paper**: [arXiv:2609.29389](https://arxiv.org/abs/2609.29389)

### 精华 {#k1-takeaways}

1. **弱模型的失败是空间失败**：同样的纯 RGB 接口，Gemini 3.7 Flash 在空间类任务上只有 5.0%，三分之一的失败回合会错误宣布完成。
2. **感知与反馈缺一不可**：两者都关只有 10%，只开感知 30%，只开反馈 13.3%，都开 70%。
3. **工具轨迹可以蒸馏**：107 条成功轨迹训练的 Qwen3.5-9B 在新初始状态上 44.2%，同数据训练的 OpenVLA 为 30.2%。

### 方法 {#k1-method}

<div align="center">
  <img src="/images/agent/Robo-Harness-K1-architecture.webp" width="100%" loading="lazy" decoding="async" alt="Robo-Harness K1 的智能体循环" />
<figcaption>Robo-Harness K1 的智能体循环：模型从 RGB 观测出发，按需调用区域定位、深度与几何、锚点跟踪、抓取候选等感知工具，再调用动作工具，由本体适配器转成原生控制。图源：论文 Fig. 2(A)</figcaption>
</div>

模型每次选一个工具和参数。查询工具只返回回执不动机器人，物理命令执行后返回回执和新观测。

| 工具族 | 代表工具 | 作用 |
| :--- | :--- | :--- |
| 区域定位 | find_regions、inspect_region、check_region_view | SAM 3 掩码带持久 ID，跨相机做深度一致性检查 |
| 深度与几何 | measure_depth、fit_geometry、region_relation | 像素反投影到标定世界点，拟合平面与主方向 |
| 锚点跟踪 | TAPNext++ | 图像点跨帧跟踪成世界坐标锚点 |
| 抓取候选 | GraspGen | 从点云生成平行夹爪位姿，模型自己选、自己执行接近 |
| 运动 | move_relative（每轴最多 3 cm）、move_to_pose、move_toward | 报告实际位移与残差 |
| 记忆 | search_history、read_history | 默认上下文只保留最近 8 轮文字和上一步图像 |

### 结果 {#k1-results}

LIBERO-PRO 60 个配对案例：Gemini 16.7% → 71.7%，Astra 63.3% → 93.3%（McNemar 检验 p 分别为 2.1×10⁻⁹ 和 1.2×10⁻⁴）。Gemini + K1 完整 180 回合平均 77.2%。冻结 Gemini 只换适配器：RoboSuite 上 Panda 90.0%、UR5e 88.8%、IIWA 86.2%；RoboTwin 简单 32.0%、困难 28.0%。真机 Piper 三个任务从 1/9 到 8/9。

工具使用统计（6,282 次响应）：运动 67.5%，感知 25.5%；感知请求中 64.6% 发生在初始帧之后，说明模型确实在执行中反复测量；跟踪工具从未被调用。

### 局限 {#k1-limitations}

作者指出精细接触、协调释放和恢复规划仍未解决，智能体不会把测量到的误差转化为策略修改。一个典型失败是：放盘子时后期修正只实现了指令位移的 26% 和 10%，6.7 cm 的对齐误差一直持续到超时，智能体却只是不断发出局部修正。依赖标定深度；消融每格 30 回合，部分差异在噪声范围内；Astra + K1 每回合平均 7.31 分钟，比纯 RGB 的 4.47 分钟更慢。

## 11.5 JustRUA (2026) {#read-justrua}

📄 **Paper**: [arXiv:2611.16009](https://arxiv.org/abs/2611.16009) · [Code](https://github.com/ZefanW/JustRUA) · [Project](https://zefanw.github.io/JustRUA)

### 精华 {#justrua-takeaways}

1. **一次只改一处**：从官方 L3 Harness 出发，沿 Harness、动作接口、经验复用、场景几何四条轴逐项试，只保留有效且不触碰测试任务的设计。
2. **最便宜的两项改动收益最大**：保留完整历史（29.7 → 34.7）和每段运动 20 步后停止（→ 38.0）。
3. **几何是最后也是最大的一跳**：代码解算像素到 3D 坐标把 Score 推到 50.3，但每回合成本升到 12.53 美元。

### 方法 {#justrua-method}

<div align="center">
  <img src="/images/agent/JustRUA-architecture.webp" width="90%" loading="lazy" decoding="async" alt="JustRUA 的实验台循环与四个研究轴" />
<figcaption>JustRUA 的实验台循环与四个研究轴：模型下达命令，保持不变的 CuRobo 规划器把它变成运动，仿真器返回下一帧观测。实线框是相对官方 L3 Harness 改动的部分，虚线框是研究中变化的维度。图源：论文 Fig. 2</figcaption>
</div>

起点是 RoboDojo 官方的 L3 Harness：三路 RGB、抓取点与关节状态，动作是 move_eef 或 give_up，只保留最近两次观测的图像。测试平台把同样的循环放进 Codex 会话（medium 推理强度），关闭内置工具，每次决策返回一个 JSON。评测集为 111 个回合：方差最大的 23 个任务各跑 4 个固定布局，其余 19 个各跑 1 个。另由 GPT-6.1 Sol 审查每个回合的日志和视频，统计空抓、掉落、视角调整、碰撞等行为。

### 结果 {#justrua-results}

| 设计 | Score | 成功率 | 每回合成本（美元） |
| :--- | :--- | :--- | :--- |
| 官方 L3 Harness | 29.7 | 22.5% | — |
| Codex + 完整历史 | 34.7 | 27.1% | 3.76 |
| + 每段运动 20 步截断 | 38.0 | 31.0% | 4.94 |
| 相对目标（未采用） | 33.9 | 27.1% | 4.60 |
| 语义操作（未采用） | 34.6 | 29.2% | 5.97 |
| 视觉示范复用（未采用） | 39.9 | 35.8% | 5.11 |
| 自建技能库（未采用） | 37.0 | 26.3% | 5.43 |
| 仿真深度（参考，不可上榜） | 46.0 | 38.3% | 7.26 |
| 预测深度（仅 RGB） | 42.4 | 35.4% | 7.74 |
| **JustRUA（代码解算坐标）** | **50.3** | **43.3%** | 12.53 |

行为统计里，相对目标让碰撞从 7 次增加到 20 次，语义操作让视角调整从 59 次增加到 211 次；深度图把首轮空抓从 41 次降到 16 次。

### 局限 {#justrua-limitations}

只在仿真、一个基准、一个模型上做；每种配置只跑一次；设计沿一条路径探索，不是完整析因实验；经验复用实验用到了被评分的任务；评测集是作者自己的，不是排行榜分数。作者也承认剩余失败大多是长尾问题，逐个修复就接近在测试任务上调参。

## 11.6 AMP1 (2026) {#read-amp1}

📄 **Paper**: [arXiv:2611.09892](https://arxiv.org/abs/2611.09892) · Apple

### 精华 {#amp1-takeaways}

1. **第三种范式**：区别于技能编排和一次性写代码，Agentic Manipulation Policy 让通用模型留在控制回路里直接指挥机械臂，并随任务进展修改动作。
2. **不给原语**：基础 Harness 没有抓、推、放技能，模型每回合自己写；单臂、双臂、移动操作用同一个 Harness。
3. **辅助对强模型有害**：最强的四个模型加辅助例程后最多掉 7.5 个点，最弱的六个最多涨 17.6 个点。
4. **练习的回报巨大**：RoboDojo 从零样本 26.4% 到练习后 84.1%，不更新任何权重。

### 方法 {#amp1-method}

<div align="center">
  <img src="/images/agent/AMP1-architecture.webp" width="70%" loading="lazy" decoding="async" alt="AMP1 的 Harness" />
<figcaption>AMP1 的 Harness：通用模型在持久的 Python 解释器里写代码控制机器人，在 Harness SDK（感知、传感、运动）之上自建技能，并通过记忆从经验中学习。图源：论文 Fig. 6</figcaption>
</div>

- **Harness 组成**：持久 Python 解释器里调用的 SDK、机器人服务器（返回图像、深度、状态，把点云分割成物体，检查并执行运动）、附在系统提示里的 SDK 文档。
- **观测**：指令、剩余步数、关节、TCP 位姿、夹爪，以及每路相机的 RGB、下采样深度、内外参。模型只有在代码显示图像时才看到图像，还能把 3D 元素投影到图像上或渲染虚拟视角。
- **动作**：带时间的 TCP 航点。位置与姿态分别用五次时间缩放插值，阻尼最小二乘 IK 求关节目标；位姿误差或关节速度超限的轨迹会被拒绝并给出原因。基础版不做碰撞检查。
- **错误恢复**：SDK 可以查询机械臂状态、清除 Franka 碰撞反射错误后重新规划。
- **AMP1+ 记忆**：一个没有格式要求的持久文件夹，实际中智能体会维护一份 Markdown 笔记和一个 Python 代码库。少样本模式每轮 4 个并行练习回合，反思智能体改写记忆，上限 48 回合，唯一反馈是二值奖励。

### 结果 {#amp1-results}

| 基准 | AMP1 | 对比 |
| :--- | :--- | :--- |
| RoboLab-120 | Gemini 4 Argon 85.6%，Opus 5.5 82.8% | SenseNova-RoboRSI 57.1%，BiMind v0.5 (VLA) 49.2%，FLUX 3 Action (WAM) 42.9% |
| LIBERO-PRO | 95.2% | HarnessPAI 96.5%，π0.5 34.9%，CaP-Agent0 18.2% |
| BEHAVIOR-1K | 96%（48/50） | CaP-Agent0 64%，人写程序 54% |
| RoboDojo（AMP1+ 练习） | 26.4% → 84.1% | Q0-Preview 68.9% |
| 真机 Franka，12 任务 × 9 次 | 104/108（不开错误恢复 94/108） | π0.5 27.8%，FLUX 45.4% |

失败分析发现，RoboLab-120 默认设置下很多失败来自基准本身（物体几何或质量不适合平行夹爪、验证器不稳定）；在不受影响的 95 个任务上，Gemini 4 Argon 达到 96.2%。

### 局限 {#amp1-limitations}

机器人要等模型推理，作者认为 AMP 还不实用；模型不能在轨迹执行中途修改，评测基本是准静态的；不适合关键任务场景；真机主要失败是与桌面、箱壁和自身的碰撞，因为运动规划依赖标定和简化几何。

## 11.7 Kinex (2026) {#read-kinex}

📄 **Paper**: [arXiv:2612.12448](https://arxiv.org/abs/2612.12448) · [Code](https://github.com/stacx-lab/kinex) · [Project](https://kinex-agent.org) · 佐治亚理工、哈佛

### 精华 {#kinex-takeaways}

1. **把一切包装成设备**：硬件、神经网络模型、ROS 2 软件包统一成十一类带类型的设备，可分布在不同主机上。
2. **仿真与真机同一段程序**：world 设备暴露 now、wait、rate 三个时间接口，仿真可选实时或步进模式，异步程序无需修改。
3. **智能体自己选执行边界**：从开环多步脚本到闭环例程都由一次 exec 完成，比逐步调用快得多、便宜得多。
4. **两种自我改进产物**：Code-as-Skill（通用工具库）与 Code-as-Policy（零 LLM 调用的任务程序）。

### 背景/问题 {#kinex-background}

作者认为 OpenRUA、ORA 等现有 Harness 依赖为任务或基准定制的封装，把感知、运动学和执行预先捆绑成固定 API；仿真基准用同步的 step(action) 循环，与异步硬件不一致；静态工具集限制了零样本能力，基于定制 API 的自我改进收益也有限。

### 方法 {#kinex-method}

<div align="center">
  <img src="/images/agent/Kinex-architecture.webp" width="100%" loading="lazy" decoding="async" alt="Kinex 总览" />
<figcaption>Kinex 总览：编码智能体通过 Skill / Execution / Device 三层运行时驱动真机与 Kinex-Sim，并以 Code-as-Policy 和 Code-as-Skill 两种方式自我改进。图源：论文 Fig. 1</figcaption>
</div>

<figure class="rua-fig">
<div class="rua-stack">
<div class="rua-node model"><b>Skill 层</b><small><code>.kinex/skills/*.md</code>；渐进披露，先只显示名称与描述</small></div>
<div class="rua-node harness"><b>Execution 层<br>唯一工具 <code>exec</code></b><small>内联 Python 或保存的脚本 → rclpy 异步接口（<code>asyncio.gather</code>、超时）→ <code>finish(JSON)</code><br>持久运行时：设备跨轮存活，tf2 树对齐到共享世界时钟</small></div>
<div class="rua-node robot"><b>Device 层<br>11 类设备</b><small><code>profile.yaml</code> 校验；service（一次性）· topic（流）· action（长时带反馈）<br>例：SAM3 / VLA / MoveIt 2</small></div>
<div class="foot">Kinex-Sim：8 个公开基准、14 种本体、892 个基础任务（MuJoCo / SAPIEN / Isaac）</div>
</div>
<figcaption>Kinex 的三层结构：模型只通过一个 exec 工具写代码，设备能力由 profile 描述，技能按需展开。</figcaption>
</figure>

新机器人接入由 /onboarding 技能根据工作区描述和厂商 URDF 生成设备定义，/calibrate 技能完成内参、手眼、安装和工具中心点标定。

### 结果 {#kinex-results}

RoboDojo 零样本（42 任务 × 2 布局）：

| 方法 | 推理强度 | 成功率 | 每回合 API 成本（美元） |
| :--- | :--- | :--- | :--- |
| OpenRUA | xhigh | 75.00% | 2.72 |
| uni-robot-agent | xhigh | 73.81% | 5.31 |
| ORA | xhigh | 53.57% | 2.15 |
| Kinex Basic | xhigh | 77.38% | 1.11 |
| Kinex Code-as-Skill | xhigh | 79.76% | 1.55 |

同一个瓶子转移任务，uni-robot-agent 用四次 move 调用，Kinex 一次 exec；84 个回合平均墙钟时间 6.6 分钟对 22.1 分钟。RoboCasa 上十波练习把成功率从 41% 提到 82%，冻结的工具库迁移给其他模型也有效（如 DeepSeek V4.1 Flash 从 4% 到 34%）。真机双臂 YAM 两个任务全部 3/3，Kinex Basic 比 OpenRUA 快约三成、API 成本约减半，Code-as-Policy 再快约 3 倍。

### 局限 {#kinex-limitations}

本文读到的版本未看到专门的局限一节。从实验看，真机只有两个任务各 3 个布局，样本很小；Code-as-Policy 产出的是任务专用程序，泛化能力与 Code-as-Skill 不同，适用于重复性高的固定岗位；RoboDojo 只用种子 0、84 回合，与其他论文的协议不同。

## 11.8 Robota-RSI (2026) {#read-robota-rsi}

📄 **Paper**: [arXiv:2612.13193](https://arxiv.org/abs/2612.13193) · [Project](https://robota-ai.github.io/robota-rsi/) · NVIDIA

### 精华 {#robota-rsi-takeaways}

1. **Harness = 策略说明 + 可执行库**：由编码智能体根据执行反馈修订，模型权重不变，回合记忆每次清空，但学到的说明和代码保留。
2. **借用训练流程的三阶段**：预训练（跨任务共同修订）、巩固（把常见工具序列打包成带检查与恢复的技能）、后训练（每个目标任务只改说明）。
3. **Harness 可以跨模型迁移**：Opus 5.5 上学到的 Harness 直接给 GPT-6.2 Astra 和 PEAR 训练的开源模型用，都有大幅提升。

### 方法 {#robota-rsi-method}

<div align="center">
  <img src="/images/agent/Robota-RSI-architecture.webp" width="100%" loading="lazy" decoding="async" alt="Robota-RSI 把模型训练的三个阶段搬到 Harness 上" />
<figcaption>Robota-RSI 把模型训练的三个阶段搬到 Harness 上：预训练在多个任务上得到一个共享 Harness，固化把反复出现的工具序列打包成原生工具，后训练再为每个目标任务单独适配。图源：论文 Fig. 2（上半部分）</figcaption>
</div>

- **预训练**：从无 Harness 基线出发，在 27 个 RoboDojo 任务上修订同一份说明和库；修订者把轨迹与更强的参考运行对比；包含任务名的说明会被拒绝，防止写入任务专用信息。
- **巩固**：一个技能是“原语 → 检查 → 有限次恢复”的阶段链，恢复失败就停止并返回失败阶段与原因；技能以 JSON schema 暴露为原生工具。目标是在成功率不低于预训练版本的前提下最小化执行成本（按未缓存输入、缓存输入和输出 token 加权）。
- **工具五族**：感知与几何、规划、操作、验证、局部恢复；规划会先做干跑 IK 与碰撞检查，不可行就在运动前返回 refused。
- **平台适配器**：只需实现 capture、state、move、grip、plan 五个操作。

### 结果 {#robota-rsi-results}

27 个任务、34 种配置、每种 10 回合，共 340 回合：

| 设置 | 成功率 |
| :--- | :--- |
| Opus 5.5 无 Harness | 9.1% |
| Opus 5.5 预训练 Harness | 38.5% |
| Opus 5.5 Robota-Harness（巩固后） | 49.4% |
| GPT-6.2 Astra 无 Harness → Robota-Harness | 40.0% → 65.3% |
| PEAR 模型 无 Harness → Robota-Harness | 2.1% → 24.4% |

巩固后在 101 个两者都解出的布局上，端到端时间从 10.12 分钟降到 6.81 分钟，估计成本降低 45.5%，每次决策输出 token 从约 2,840 降到 325（总 token 反而略增）。共享技能让 Make Kong 从 0/10 到 10/10，但 Build Tower 从 2/10 退到 0/10。真实场景的 RoboWild 十个 Mobile ALOHA 任务上，Robota-Harness 初始化的 30 步后训练比从零开始的平均进度高（0.488 对 0.293），但完全成功只有 6/40。

### 局限 {#robota-rsi-limitations}

没有单独的局限一节。从结果看：物理审查后只保留 27 个任务，与完整 RoboDojo 不可比；部分任务出现退化；真机只有定性演示；后训练的真实成功率仍很低。

## 11.9 SnowBall (2026) {#read-snowball}

📄 **Paper**: [arXiv:2612.05284](https://arxiv.org/abs/2612.05284)（Robots Should Not Start Over）· [Project](https://robbyant-research.github.io/Agentic-SnowBall/) · 南京大学、蚂蚁集团、浙大等

### 精华 {#snowball-takeaways}

1. **经验的价值在于知道何时适用**：同一个成功动作，抓取构型或接触几何一变就可能失败，所以每条经验都要带适用条件。
2. **三层结构**：原始证据、条件化案例、可复用知识，并保留彼此的链接。
3. **引用即可问责**：动作可以引用经验 ID，执行后比较结果与所引经验，补充支持或冲突证据。

### 方法 {#snowball-method}

<div align="center">
  <img src="/images/agent/SnowBall-architecture.webp" width="100%" loading="lazy" decoding="async" alt="SnowBall 总览" />
<figcaption>SnowBall 总览：冻结的 VLM 通过动作原生的 Harness 控制机器人（左上），记忆覆盖本体关系与外部交互（右上），经验按原始证据 → 条件化案例 → 可复用知识三层组织（下）。图源：论文 Fig. 1</figcaption>
</div>

<figure class="rua-fig">
<div class="rua-lib"><b>经验库 L = (E, C, K)</b>
<div class="tiers">
<div class="rua-node robot"><b>E 原始证据</b><small>图像、测量、执行记录</small></div>
<div class="rua-arrow">←<small>链接</small></div>
<div class="rua-node harness"><b>C 条件化案例</b><small>条件 + 动作 + 响应</small></div>
<div class="rua-arrow">←<small>链接</small></div>
<div class="rua-node model"><b>K 可复用知识</b><small>物理关系或流程 + 适用条件</small></div>
</div>
</div>
<div class="rua-phases">
<div class="rua-node"><b>执行前</b><small>记忆智能体挑选上下文</small></div>
<div class="rua-node"><b>执行中</b><small>VLM 主动调用 <code>query_experience</code></small></div>
<div class="rua-node"><b>执行后</b><small>比较结果与所引经验 → 增补证据或修订条件（需通过来源与一致性检查）</small></div>
</div>
<figcaption>SnowBall 的经验库：越往右越抽象，每一层都能追溯到下一层的证据；执行前、中、后三个时机读写这座库。</figcaption>
</figure>

执行接口是“动作原生”的：VLM 输出末端位姿与夹爪指令；单段运动用 move_eef，分阶段运动用 plan_motion 先拿到预览，再用 execute_plan 批准执行到下一个观察点；有标定 RGB-D 时可以不动机器人查询图像点的 3D 位置。

### 结果 {#snowball-results}

- RoboDojo（50 轮、每轮重置经验库）：Score 62.91，成功率 56.50%。
- 留出布局：空经验库 27.3% → 任务经验库 35.5%。
- 接口消融：去掉几何工具从 52.4% 降到 29.4%，只允许单步运动降到 48.4%。
- 表示消融：完整三层 34.7%，去掉案例层 32.3%，只追加不修订 31.3%。
- 真机 Franka 四任务：30/40，同模型原生 Codex 17/40；从第 1 次到第 10 次成功，决策次数下降约四成，总 token 下降 52% 至 63%。
- 跨本体（Piper 经验只读迁移）：UR 11/20 → 14/20，ARX 7/20 → 9/20。

### 局限 {#snowball-limitations}

本文读到的版本未看到专门的局限一节。表示消融的差距只有 2 至 3 个点；跨本体迁移收益有限；RoboDojo 表中 GO-3 Nano Preview 的 Score（61.90）与 SnowBall 接近，排名结论依赖于选择哪个指标。

## 11.10 Harness2 (2026) {#read-harness2}

📄 **Paper**: [arXiv:2611.41846](https://arxiv.org/abs/2611.41846) · [Project](https://galaxygeneralrobotics.github.io/Harness-2/) · 清华、北大、北航、上交、南开、银河通用

> 注意与 Google 的同名工作 [Harness²（arXiv:2610.14224）](/Embodied-Agent-Papers/#harness2)区分，后者面向通用 Agent 的配置改进。

### 精华 {#harness2-takeaways}

1. **精细操作缺的东西改不出来，只能训练**：毫米级对准与稳定接触需要精确感知和快速控制。
2. **两层 Harness**：内层是冻结 VLM 加路由器和工具，负责部署；外层是一个编码智能体，在仿真里造这些工具。
3. **接管探针决定分工**：让学生替换老师执行某一阶段，链条仍成功就是控制受限（训练 VLA 技能），失败就是感知受限（训练定位器）。

### 方法 {#harness2-method}

<div align="center">
  <img src="/images/agent/Harness2-framework.webp" width="100%" loading="lazy" decoding="async" alt="Harness² 的双层递归" />
<figcaption>Harness² 的双层递归：任务内由编辑器提出通用与领域两类候选，实际执行后交给组合器形成配置；任务结束后，反思器把可复用配置和有证据支持的经验存入改进库。图源：论文 Fig. 3</figcaption>
</div>

任务被看作阶段链，成功概率相乘，最弱的阶段决定上限。外层编码智能体（Claude Opus 5.5）循环执行：估计每阶段成功率 → 找到第一个低于门限的阶段 → 归因为覆盖、程序、接口或分配问题 → 修改 → 在相同布局上配对比较，提升才接受。

- **VLA 技能**：特权状态教师（分块 TD3）→ DAgger 式蒸馏到 π0.5 学生，三路 RGB + 本体感受，关节空间动作块。
- **视觉定位器**：KPNet（约 1,150 万参数的 ResNet-18 编解码器）预测关键点热图，用 PnP 对齐 CAD 模型求位姿；选关键点而不选掩码，是因为接触附近遮挡会让掩码偏移。定位器只返回度量读数和有效标志，不动机器人。
- **脚本**：带保护的视觉伺服，只在漏斗内下降。
- **部署时 VLM 仍是决策者**：工具只返回观测，不返回成功判断；技能卡列出每个工具的功能、前提、成本和实测可靠性。

### 结果 {#harness2-results}

RoboDojo 八个精细任务（五个榜单最难 + 三个插入任务）：

| 方法 | 总体 | 最难五个 | 插入三个 |
| :--- | :--- | :--- | :--- |
| 榜单最好（2026-11-02） | 38.5% | 22.8% | 64.7% |
| Astra 直接控制 | 0.0% | 0.0% | 0.0% |
| Auriga | 13.2% | — | — |
| PyRUA-Lean | 14.8% | — | — |
| **Harness2** | **69.0%** | **52.8%** | **96.0%** |

工具消融（Plug / Key / Tubes）：完整 96.4 / 95.2 / 95.2；去掉 VLA 技能 9.1 / 0.0；去掉定位器 20.0 / 3.6 / 0.0。KPNet 在近距离帧上 78.7% 误差在 3 mm 以内，PyRUA-Lean 的腕部定位为 51.1%，Auriga 为 25.8%。真机零真实示范：插充电器 9/10、插钥匙 9/10、填蛋托 5/10，用 100 条遥操作示范训练的 π0.5 分别为 2/10、0/10、5/10；相比 VLM 直接控制快 8.1 至 14.8 倍。

### 局限 {#harness2-limitations}

需要任务仿真器和物体 CAD 模型来训练专用定位器，只适用于几何已知的任务；异步推理仍未解决；尚未在不同本体上验证。

## 11.11 RoboLive (2026) {#read-robolive}

📄 **Paper**: [arXiv:2612.15093](https://arxiv.org/abs/2612.15093) · [Project](https://robolive-latent2target.github.io/) · UIUC

### 精华 {#robolive-takeaways}

1. **思考时机器人不该停**：离散任务推理、连续目标定位、20 Hz 控制三个循环异步运行。
2. **从注意力里读目标**：一次预填充、不解码 token、不调外部检测器，0.22M 参数的探针把注意力图映射成目标像素，0.19 秒一次。
3. **查询以动作为条件**：“把夹爪移到黑碗”和“放到盘子上”需要不同的位置，所以查询句由当前动作块生成。

### 方法 {#robolive-method}

<div align="center">
  <img src="/images/agent/RoboLive-architecture.webp" width="100%" loading="lazy" decoding="async" alt="RoboLive 总览" />
<figcaption>RoboLive 总览：① 事件触发时，冻结的 VLM 组合一小段动作块计划；② 每秒 4 到 5 次，用同一个 VLM 的一次预填充加探针把目标定位到 3D；③ 20 Hz 的控制器伺服到最新目标并检查结果。图源：论文 Fig. 2</figcaption>
</div>

<figure class="rua-fig">
<div class="rua-rates">
<div class="hz">按需<small>事件驱动</small></div><div class="rua-node model"><b>VLM → 最多 5 个动作块 JSON</b><small>如 <code>[{"grasp":"black bowl"},{"place":"plate"}]</code>；受约束解码，≤80 token；块用完或失败时重新请求</small></div>
<div class="link">↓ 当前块 → 查询句 “Move the gripper to the black bowl”</div>
<div class="hz">4–5 Hz<small>目标定位</small></div><div class="rua-node harness"><b>冻结 VLM 一次预填充 → 探针 → 3D 目标</b><small>取 12 个全注意力层、最后 8 个位置的注意力图（每视角 2,304 张 16×16 图）→ 探针 <code>g_θ</code> → 目标像素 → 深度 → 3D 目标</small></div>
<div class="link">↓ 最新目标</div>
<div class="hz">20 Hz<small>控制</small></div><div class="rua-node robot"><b>控制器伺服</b><small>参考点逼近目标并伺服；动作块用夹爪开度与深度检查结果</small></div>
</div>
<figcaption>RoboLive 的三种节拍：慢的 VLM 只在需要时规划动作块，中速的注意力探针持续刷新目标，快的控制器负责跟踪。</figcaption>
</figure>

探针由 1×1 卷积把 2,304 张图混成 64 通道，加视角嵌入和两个残差 3×3 卷积，每个格子输出一个 logit 和偏移；只用 LIBERO 仿真读数训练，不用真机数据。

### 结果 {#robolive-results}

LIBERO-PRO，300 回合，仿真按真实时钟 20 Hz 运行、从不暂停：

| 方法 | 20 秒 | 100 秒 | 500 秒 | 中位成功时间 |
| :--- | :--- | :--- | :--- | :--- |
| **RoboLive** | 69.0% | 82.3% | 84.1% | 11.7 s |
| CaPtain | 0.0% | 46.3% | 78.0% | 68.7 s |
| AgenticRoboRL | 0.0% | 5.3% | 52.3% | 202.6 s |
| OpenRUA (Gemini 4 Hydrogen) | 0.0% | 0.0% | 59.0% | 356.5 s |

定位精度（300 帧留出）：探针中位误差 21 mm、90% 在 4 cm 内、0.19 秒；让 VLM 以文字输出框为 36 mm、3.3 秒；VLM 辅助的 SAM 3 为 37 mm 但 198 次读数找不到掩码。移动物体任务平均 32.3%，所有智能体基线和 DynamicVLA 均为 0。零样本迁移 RoboLab 八个组合任务 6/8。真机 xArm6 五个任务 24/25，比最快基线快 2.7 至 8.0 倍。

### 局限 {#robolive-limitations}

本文读到的版本未看到专门的局限一节。从方法看：动作块只有六种，复杂操作的表达能力有限；探针绑定特定 VLM 的注意力结构，换模型需重训；移动物体成功率仍只有三成。

## 11.12 PEAR (2026) {#read-pear}

📄 **Paper**: [arXiv:2611.18562](https://arxiv.org/abs/2611.18562)（Training Reasoning Models in Simulation to Natively Use Real Robots）· [Code](https://github.com/mit-han-lab/pear) · MIT、UC Berkeley、UCSD、NVIDIA、Inco AI（通讯作者 Song Han）

### 精华 {#pear-takeaways}

1. **像学 Computer Use 一样学 Robot Use**：不用 Harness、不用示范、不做 SFT，只用二值成功奖励做强化学习。
2. **课程是起步的关键**：基础模型在 LIBERO 前三个套件上只有约 2% 成功，LIBERO-Long 只有 0.4%；二值奖励下全失败的组没有梯度，只能从易到难排课程。
3. **读指令而不是背动作**：LIBERO-Pro 换任务后，模仿示范的 π0.5 从 96.9% 掉到 0.75%，PEAR 从 74.4% 掉到 57.4%。
4. **不伤通用能力**：九个通用基准平均变化 -0.15 分，所有配对置信区间都包含零。
5. **代价是慢和贵**：xhigh 推理强度下每轮约 3.2k 思考 token、约 4.3 秒；训练约 3 万 H100 等效 GPU 小时。

### 动机 {#pear-motivation}

Computer Use 的路线是：看截图，推理，输出一次点击或按键，再用强化学习把这套能力训进原生模型。PEAR 把同一套搬到机器人上：看相机画面和机械臂状态，推理，输出下一个末端位姿（论文称为 Robot-Use RL，RURL）。

作者刻意不加 Harness，理由是 SAM 3、技能库、运动原语这类组件会限制动作空间。也不做 SFT：一是缺少高质量的同分布数据，二是担心 SFT 损害通用能力。他们认为机器人数据更适合放进预训练或中期训练，而不是后训练的 SFT。

### 方法 {#pear-method}

<div align="center">
  <img src="/images/agent/PEAR-architecture.webp" width="100%" loading="lazy" decoding="async" alt="PEAR 的机器人使用强化学习（RURL）" />
<figcaption>PEAR 的机器人使用强化学习（RURL）：智能体像 CUA 一样观察、推理并输出末端位姿动作，在多种仿真器中用 RL 训练，再零样本迁移到真机。图源：论文 Fig. 1（上半部分）</figcaption>
</div>

**接口**

- **模型**：Qwen3.8-27B 推理模型。
- **观测**：每轮先用 JSON 按部件给出每个命名量的当前值，再附相机图像；各量的含义只靠名字传达。系统提示由通用协议（OBSERVATION、ACTION、EXECUTION、RESPONSE FORMAT）、环境说明（相机、坐标系、夹爪初始朝向）和任务组成，历史轮次保留在上下文中。
- **动作**：与观测同结构的 JSON，给出每个量的变化，长度用厘米、角度用弧度，0 表示不动。回复必须以且只以一个 JSON 动作代码块结尾。没有感知工具、规划器或技能库。
- **执行**：LIBERO 用 Franka 的操作空间控制器，RoboDojo 用双臂 ARX 的 IK 跟随笛卡尔路点，真机用自带的 IK 与控制器。控制器一直执行到所有目标到位并静止，或被挡住为止。IK 无解时模型重试，重试也算一轮。
- **终止**：仿真判定成功、达到步数上限或上下文预算、回复中没有合法动作，三者之一即结束。

**强化学习**

- **奖励与优势**：成功为 1，否则为 0。同一任务、同一初始状态的回合为一组，做组归一化优势；同一回合里所有生成 token（各轮的推理和动作）共享这个优势，损失按 token 平均。
- **损失**：以组均值为基线的 REINFORCE，不做 PPO 裁剪。
- **过滤**：全成功或全失败的组优势为零，直接丢弃并补采（DAPO 式）。
- **异步修正**：rollout 和参数更新完全异步，rollout 策略会落后一到两个版本。损失里加了一项“分数中心化”：从每个 token 的得分函数中减去它在 rollout 策略下一 token 分布下的期望（方法出自 Marek & Ryabinin 2026），单独使用，不加截断重要性采样。
- **超参**：每步过滤后 128 组 × 8 条 rollout，AdamW 学习率 1e-6，无 KL、无熵项，温度 1.0；训练全程使用 xhigh 推理强度，除上下文预算外不限制思维链长度。

**课程**

| 阶段 | 训练步 | 任务 |
| :--- | :--- | :--- |
| 1 | 1–148 | LIBERO Goal、Spatial、Object |
| 2 | 149–225 | 加入 LIBERO-Long（第 225 步即“只训 LIBERO”版本） |
| 3 | 226–340 | RoboDojo 的 general_pickup 与 align_blocks |

**基础设施**

- 基于 verl 与 LMCache（前缀 KV 缓存卸载到 CPU），完全异步；训练上下文 LIBERO 为 256k、RoboDojo 为 160k，前缀缓存命中率约 95% 以上。
- rollout 用模型自带的 MTP 层做投机解码（训练中冻结，平均接受长度 2.4），每节点约 1.1 万 token/s。LIBERO 在 rollout 节点的 CPU 上渲染，RoboDojo 在单独 GPU 节点的 Isaac 容器中运行。
- 一个回合平均约 9.4 万 token、19.7 轮、39 至 59 张图像；训练过程中从 11.9 万 token / 19.9 轮降到 8.2 万 token / 18.5 轮。
- 早期版本约 5 万、当前版本估计约 3 万 H100 等效 GPU 小时。

### 结果 {#pear-results}

**LIBERO**（每个任务 50 回合，共 2,000 回合；论文 Table 2）

| 模型 | Spatial | Object | Goal | Long | 平均 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Qwen3.8-27B 基础模型（xhigh） | 1.2 | 1.8 | 2.8 | 0.4 | 1.6 |
| **PEAR，只训 LIBERO（xhigh）** | 85.8 | 97.0 | 61.4 | 53.2 | **74.4** |
| PEAR，只训 LIBERO（low） | 30.4 | 35.9 | 18.9 | 2.5 | 21.9 |
| GPT-6 Astra（max） | 82.6 | 82.2 | 80.2 | 77.4 | 80.6 |
| GPT-6 Astra（medium） | 26.0 | 67.0 | 59.4 | 44.6 | 49.3 |
| GPT-6.1 Sol（max） | 78.8 | 83.4 | 76.8 | 65.8 | 76.2 |
| π0.5（在 LIBERO 上 SFT） | 98.8 | 98.2 | 98.0 | 92.4 | 96.9 |

训练曲线：第 148 步 64.0%，第 184 步 69.5%，第 225 步 74.4%。LIBERO-Long 在加入训练前（第 148 步）零样本已有 39.0%。Goal 和 Long 分别有 19% 和 33% 的回合因上下文用满 256k 而结束。

**LIBERO-Pro 扰动**（论文 Table 3）

| 模型 | 换任务 | 换位置 | 改写指令 | 换物体外观 | 平均 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| π0.5 | 0.75 | 20.8 | 95.8 | 96.0 | 53.3 |
| PEAR（只训 LIBERO） | 57.4 | 57.5 | 73.3 | 60.2 | 62.1 |

π0.5 在改写指令和换外观上更强，但同一场景换一个任务时几乎全错，因为它模仿示范、仍做原来的动作；PEAR 会读新指令并照做。LIBERO-Plus 上两者下降幅度相近（π0.5 降 11.2 分，PEAR 降 12.2 分），机器人初始状态扰动对 PEAR 影响最大（-36.5 分）。

**RoboLab-120 零样本**（共 120 个任务，最终结果取两次运行平均；论文 Table 5）

| 模型 | 全部 | 简单（64） | 中等（39） | 复杂（17） | Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 基础模型 | 5.4 | 5.2 | 7.7 | 1.2 | 12.1 |
| PEAR 只训 LIBERO | 22.1 | 28.6 | 19.5 | 3.5 | 35.0 |
| **PEAR 最终版** | **37.3** | **44.6** | **35.8** | 13.2 | 51.3 |
| Cosmos3-Nano-Policy | 36.8 | 40.6 | 35.4 | **25.3** | **51.9** |
| π0.5（DROID） | 28.0 | 29.7 | 31.5 | 13.5 | 43.4 |
| DreamZero | 25.7 | 26.1 | 30.0 | 14.1 | 39.8 |
| GR00T N1.6 | 7.2 | 8.8 | 7.9 | 0.0 | 17.1 |

PEAR 在全部、简单、中等三列领先，但复杂任务明显落后 Cosmos3-Nano-Policy，官方 Score 也略低。

**RoboDojo**（双臂 ARX）

- 只训 LIBERO 的版本零样本：general_pickup 39.9%（基础 10.7%），align_blocks 17.0%（基础 13.0%）。
- 第三阶段 115 步 RL 后：general_pickup 71.2%，align_blocks 78.8%。
- 完整基准 42 个任务、54 种设置 × 10 回合：基础模型 1/540，最终版 21/540（general_pickup 8/10、align_blocks 7/10、match_and_pick_from_conveyor 3/10、solve_equation 3/10）；540 回合中有 370 个（68.5%）因 256k 上下文用尽而失败。

**真机双臂 YAM**（无任何真机数据，每个模型 30 次；单回合超过 25 轮或单轮推理超过 32k token 判失败）

| 模型 | align blocks（5 个场景 × 2） | general pickup（10 种物体 × 2） | 合计 |
| :--- | :--- | :--- | :--- |
| 基础模型 | — | — | 0/30 |
| 只训 LIBERO | 1/10 | 6/20 | 7/30（23%） |
| **最终版** | 6/10 | 12/20 | **18/30（60%）** |

最终版 12 次失败中，轮数用尽 6 次、未对齐 3 次、物体倾倒 2 次、球滚走 1 次；打气筒在所有模型的 6 次尝试中全部倾倒。成功回合用了 7 至 24 轮、2.3 万至 13.2 万上下文 token。论文还展示了两个推理型任务（在白板上画线稿版《星月夜》、在酚酞、碘和乙醇中选出检验碱性的试剂），但没有给出成功次数。

**通用能力**（思考模式，配对 bootstrap 95% 置信区间；论文 Table 6）：AIME 2026 +0.2、GPQA Diamond +0.1、IFBench -0.3、LiveCodeBench v6 +0.4、RealWorldQA -0.4、ERQA -2.0、MMMU val +0.3、MMMU-Pro standard +0.3、MMMU-Pro vision +0.1；九项平均从 81.64 到 81.49。下降最多的是具身推理 ERQA（68.5 到 66.5）。

**推理强度与速度**：LIBERO 上每轮思考 token，xhigh 为 3.23k、low 为 0.86k，成功率对应 74.4% 与 21.9%（训练只用了 xhigh）。单张 GB300 解码约 747 token/s 时，每轮约 4.3 秒（xhigh）或 1.1 秒（low）；单张 RTX 5090 约 221 token/s，M5 Max 约 52 token/s。

### 局限 {#pear-limitations}

作者列出的问题：

- **规模**：受 GPU 限制，RoboDojo 只训了两个任务；只用两个仿真器，从 27B 基础模型起步。完整 RoboDojo 的失败大多是上下文耗尽，作者认为更强、上下文更长的基础模型，或能管理上下文的 Harness，可能提高成功率。
- **慢**：xhigh 下每轮约 4.3 秒，个别思维链长达 32k token（单步超过半分钟）；训练没有长度惩罚，缩短思维链留作未来工作。
- **依赖提示词**：27B 模型缺少具身知识，较难的任务需要在提示中详细描述机器人本体和任务。
- **动作粒度**：每轮只输出一个末端位姿而非动作块，精度依赖控制器，复杂动作需要很多轮。

阅读时还要注意：论文没有“不用课程”的对照实验，课程的必要性只有间接证据；真机只有 30 次试验，唯一的无 RL 对照是基础模型；RoboDojo 的 71.2% / 78.8%（每任务 163 至 200 回合）和完整基准的 8/10、7/10（每设置 10 回合）是两套不同规模的评测。

Fast-RUA 正是针对其中的算力、延迟和起点过低问题提出的。

### 后续工作 PEAR-Go {#pear-go}

[PEAR-Go](https://arxiv.org/abs/2612.29072v1) 把示范拆成短小且能单独验证的任务，让完成一部分的尝试也能产生训练信号。成功回合只有超出每轮推理额度的部分才被扣分。推理时，已完成子任务的图像和思考记录可以移出上下文。

作者报告 LIBERO 成功率从 73.4% 升到 76.5%，训练成本降低超过 80%，推理 token 成本降低 78%。零样本 RoboLab 成功率从 20.4% 升到 26.8%。这里的 token 节省不能直接换算成机械臂的运动时间。

## 11.13 CaPtain (2026) {#read-captain}

📄 **Paper**: [arXiv:2610.40799](https://arxiv.org/abs/2610.40799) · [Code](https://github.com/waltstephen/CaPtain) · [Project](https://waltstephen.github.io/captain/) · 港中文 MMLab

### 精华 {#captain-takeaways}

1. **小模型自己做每个决定**：Harness 里没有抓取、放置或 VLA 技能，每个抓取位姿、接近方向和夹爪指令都由 4B 策略算出。
2. **物理 critic 只在训练时存在**：读取 36 维仿真特权状态，按“这次请求让预测成功率变了多少”分配信用。
3. **比较同一请求序号上的变化**：避免“拖时间”也被算作进展。

### 方法 {#captain-method}

<div align="center">
  <img src="/images/agent/CaPtain-architecture.webp" width="100%" loading="lazy" decoding="async" alt="CaPtain 总览" />
<figcaption>CaPtain 总览：上半部分是 CaPtain-Harness 中的一次推理，策略针对低层 API 写 Python 单元并收到文本回执；下半部分是 SFT 加物理评论家强化学习的两阶段训练，以及测试环境。图源：论文 Fig. 2</figcaption>
</div>

- **Harness**：ReAct 循环，动作是持久沙箱里的 Python；22 项能力加 finish()，包括感知（SAM 3、Molmo2 指点）、测量（只返回几何，从不返回抓取位姿）、运动（move_to、hold、recover、release）、检查和状态查询；每次调用返回不超过 300 字的文字回执。
- **SFT**：约 2.6 万条前沿模型（主要是 GPT-6 Astra）合成轨迹、8.6 亿 token，三分之一是视觉问答；只对智能体 token 计损失，屏蔽重复失败的轮次。
- **RL**：流式单遍更新，每个起始状态 4 条 rollout，KL 系数 0.002；奖励为成功并调用 finish() 得 1，成功未调用得 0.25，错误宣布完成扣 0.3。
- **critic**：五个 MLP 的集成，不包含策略自身行为计数（如感知调用次数），在线与策略共同训练；预测成功率连续五次低于 0.02 时提前终止。
- **算力**：RL 约 1,290 H100 小时，SFT 约 120 H100 小时。

### 结果 {#captain-results}

留出 LIBERO：基础 0%，SFT 55.4%，CaPtain-4B 73.8%；错误宣布完成从 7.1% 降到 2.1%。LIBERO-PRO（3 套件）78.5%，同 Harness 下的 GPT-6 Astra 为 68.5%。只在 LIBERO 上训练，零样本迁移 SimplerEnv WidowX 83.3%、CaP-Bench 75.0%，但 RoboDojo 只有 0.8%。真机 SO-101 四个任务 80% 至 100%。

消融（以第 128 轮 72.5% 为参照）：去掉 critic 信用 -7.1，去掉提前终止 -9.6，用策略自带价值头 -72.5（完全失败），不用 critic 的 GRPO -22.9。

### 局限 {#captain-limitations}

没有专门一节。文中提到：RL 后期出现“过度验证”；RoboDojo 失败集中在双臂运动和可达性；RL 只跑了单个种子；LIBERO 任务 5 的谓词会拒绝正确的平放。从结果看，只在单臂 LIBERO 上训练的小模型很难迁移到双臂长程任务。

## 11.14 Fast-RUA (2026) {#read-fast-rua}

📄 **Paper**: [arXiv:2612.06021](https://arxiv.org/abs/2612.06021) · [Code](https://github.com/roboterax/Fast-RUA) · [Project](https://roboterax.github.io/Fast-RUA) · 清华、港科大（广州）、北大、上海交大、星动纪元（RobotEra）；项目负责人 Yanjiang Guo，导师 Jianyu Chen

### 精华 {#fast-rua-takeaways}

1. **Harness 先把起点抬高**：同一个 Qwen3.8-27B，RoboLab-120 从 PEAR 报告的 5.4% 升到 20.0%；LIBERO 第 0 步从约 1.6% 升到约 20%。
2. **几何计算交给工具**：前沿模型常常自己写代码算相机矩阵、双相机三角化和射线—平面求交，Fast-RUA 把这些直接做成工具，模型只需做简短规划。
3. **不思考也能做得好**：非思考模式 SFT，每轮回复 100 至 300 token，决策不到 1 秒。
4. **先 SFT 再 RL**：SFT 后 30 次 RL 更新即收敛；跳过 SFT 直接 RL，回复越来越长，RoboLab-120 只有 45.0%（SFT+RL 为 50.8%）。
5. **省算力**：30 次 RL 更新约 650 GPU 小时，论文称约为 PEAR 的三十分之一。

### 动机 {#fast-rua-motivation}

作者认为 RUA 落地有两个障碍：强表现依赖需要付费 API 的闭源前沿模型；长推理带来高延迟，一个桌面任务可能耗时几十分钟。

PEAR 证明了开源模型可以通过仿真 RL 学会使用机器人，但代价很高：约 3 万 H100 等效 GPU 小时，每轮推理几千 token、耗时数秒；把推理强度调低，LIBERO 成功率就从 74.4% 掉到 21.9%。

作者还观察到，前沿模型在 RUA 任务里花了大量推理去恢复空间信息：写代码算相机内外参、双相机三角化、射线—平面求交。Fast-RUA 的思路是把几何计算交给工具，把规划方式交给专家示范来教，RL 只负责最后一段提升。

### 方法 {#fast-rua-method}

<div align="center">
  <img src="/images/agent/Fast-RUA-architecture.webp" width="100%" loading="lazy" decoding="async" alt="Fast-RUA 的后训练与部署" />
<figcaption>Fast-RUA 的后训练与部署：在仿真中收集专家轨迹，与视觉问答数据一起做 SFT，再用强化学习训练，最后在本地实时部署到真机。图源：论文 Fig. 3</figcaption>
</div>

**Harness**

- **动作空间**：仿照 CodeAct，每轮先写一段简短计划，再写一个或多个可执行的 Python 调用，按顺序执行。反馈可以是打印输出、最后一个表达式的值、执行错误或请求的相机画面。
- **会话**：每个回合开一个新的 Python 会话，变量和函数跨轮保留，后续调用可以按名字复用之前测得的位姿。
- **工具**：goto、look、find、measure 等通用运动与感知工具。find 按文字描述或图像位置返回候选掩码；measure 根据掩码或图像位置估计物体中心与尺寸，有深度时用深度点，只有 RGB 时用轮廓和相机几何。智能体还能读取夹爪位姿、检查候选位姿是否可达、在夹爪确认夹住后再抬起，以及向外部或腕部 RGB-D 相机请求新画面。3D 计算支持深度估计、双相机三角化和射线—平面求交（论文未给出这些工具的函数签名）。
- **上下文**：每轮按顺序追加到上下文，以便复用 KV 缓存。采集示范时保留初始画面，图像超出预算后把最早的后续图像替换为文字占位，代码和文字结果保留。回合在环境终止或预算用完时结束。

**专家数据**

教师模型是使用同一 Harness 的 GPT-6 Astra，并被要求在每段代码前给出简洁推理。只保留仿真判定成功的轨迹，并从交互历史中删去判定信息；每一轮构成一个训练样本。

| 仿真器 | 任务设置 | 轨迹 | 决策步 |
| :--- | :--- | :--- | :--- |
| RoboDojo | 50 | 594 | 11,803 |
| LIBERO-PRO | 155 | 1,240 | 8,929 |
| RoboTwin 2.0 | 50 | 482 | 4,341 |
| RoboCasa | 51 | 477 | 8,859 |
| **合计** | **306** | **2,793** | **33,932** |

**SFT**

- **非思考模式**：只监督空思考块之后的 token，即简短推理加可执行代码。
- **视觉问答共训**：问答数据来自 FineVision 和 LLaVA-OneVision-1.5，覆盖空间关系、示意图和图表；目标是基础 Qwen 模型自己开思考、在不同推理强度下给出的完整回答，用来保持通用能力。
- **混合方式**：每次更新中机器人数据和问答数据样本数相同，两类各自按 token 归一化后等权相加。论文没有报告 SFT 的学习率、轮数和算力。

**RL**

- 从 SFT 检查点开始，在 LIBERO 四个套件上关闭思考训练。
- 二值终止奖励，完成任务为 1，否则为 0。
- GRPO：每个任务与初始状态采 8 条 rollout；优势只作用于策略生成的 token，工具输出和观测只作上下文。
- 只保留成败混合的组；8 条全部成功的初始状态，之后降低采样概率。
- 30 次更新约 650 GPU 小时，墙钟约 10 小时。
- **长度惩罚试验**：回复超过 400 token 后线性降低奖励，超出 1,200 token 时降到底。回复确实变短，但要 80 次更新才收敛；只加 Harness 的直接 RL 需 50 次，Fast-RUA 只需 30 次。

### 结果 {#fast-rua-results}

| 评测 | 结果 | 参照 |
| :--- | :--- | :--- |
| LIBERO（训练曲线） | 88.76%（30 次更新，约 10 小时） | GPT-6 Astra max 80.6%，PEAR 74.4% |
| RoboLab-120 零样本（120 个任务 × 2 个种子） | 基础 + Harness 20.0% → SFT 42.1% → SFT+RL 50.8% | 直接 RL 不做 SFT 45.0%；PEAR 只训 LIBERO 22.1%，最终版 37.3% |
| RoboDojo General Pickup | SFT 后 90.0%（45/50；SFT 未见过的 40 种布局上 36/40） | PEAR 71.2% |
| 真机 Franka 五个未见任务 | 70%（35/50） | 基础模型 + Harness 18%（9/50） |

**Harness 本身的作用**：同样用 xhigh 推理强度直接 RL，到第 30 次更新时，PEAR 的模型配上 Fast-RUA 的 Harness 约 65%，用 PEAR 原接口不到 20%。

**模型规模**（SFT 后、不做 RL，RoboLab-120）：Qwen3.5-4B 18.3%，Qwen3.5-9B 30.8%，Qwen3.8-27B 42.1%。9B 不做 RL 已超过 π0.5（28.0%）和只训 LIBERO 的 PEAR（22.1%）。

**真机**（Franka，零样本，每个任务 10 次；论文 Table 2）

| 任务 | 基础模型 + Harness | Fast-RUA |
| :--- | :--- | :--- |
| 按颜色匹配抽屉 | 0% | 50% |
| 按管帽颜色分拣试管 | 30% | 80% |
| 把记号笔放进杯子 | 20% | 70% |
| 递交小树模型 | 30% | 70% |
| 用数字方块拼算式 | 10% | 80% |
| **合计** | **18%（9/50）** | **70%（35/50）** |

另有两个只做定性展示的任务：读手写方程后用记号笔写出答案；三盘汉诺塔，7 步约 3.5 分钟完成。用自然语言提示（如“抓抽屉把手时俯仰角取 60°”）可以纠正 IK 失败，说明简短推理的智能体仍然容易被人指挥。

**通用能力**（论文 Table 1）

| 模型 | MMMU | RealWorldQA | ERQA |
| :--- | :--- | :--- | :--- |
| Qwen3.8-27B | 80.70 | 84.10 | 68.50 |
| PEAR | 81.00 | 83.70 | 66.50 |
| Fast-RUA（SFT 检查点） | 80.78 | 81.83 | 64.25 |

**延迟**：每轮决策（从提交观测到收到完整工具调用）不到 1 秒，回复约 100 至 300 token。各基线的每轮延迟和四种配置的 GPU 小时只画在 Fig. 5 中，正文没有给出数值。

### 局限 {#fast-rua-limitations}

作者提到三点：

- **推理与延迟的平衡**：非思考模式可能限制困难规划和失败恢复，未来打算做逐轮自适应推理，只在需要时分配思考 token。
- **高频控制**：离散的 Python 工具调用不适合连续力控和灵巧或柔性物体操作，未来可把学到的低层视觉运动策略封装成可调用技能。
- **依赖 3D 感知**：对 RGB-D 噪声、严重遮挡、反光表面和标定漂移敏感，未来可加入视觉校验和主动选视角。

阅读时还要注意：

- 88.76% 是 RL 训练曲线上的成功率，不是留出评测；论文没有 LIBERO 的留出结果，也没有分套件数字。
- LIBERO-PRO、RoboTwin 2.0、RoboCasa 只作为 SFT 数据来源，论文没有报告这三个基准上的评测结果。
- 通用能力表报告的是 SFT 检查点，而非 SFT+RL；ERQA 下降 4.25 分，略高于正文所说的“不到 3%”。
- “约为 PEAR 的三十分之一”按论文自己的数字算（30,000 / 650）约为 46 倍，且 PEAR 用的是 H100 等效 GPU 小时，Fast-RUA 未说明 GPU 型号，两者口径可能不同。
- 真机所用检查点的 SFT 额外加入了 RoboLab 仿真轨迹（仍无真机数据）；论文对真机型号的写法前后不一（Franka Research 3 与 DROID 配置的 Franka Panda）。
- 模型规模对比混用了 Qwen3.5 与 Qwen3.8 两代模型。

## 11.15 ORA (2026) {#read-ora}

📄 **Project**: [GitHub](https://github.com/hao-ai-lab/ORA) · [Blog: ORA v0.1](https://fastrua.ai/blog/2026-11-code-mode/) · UC San Diego · Apache-2.0

### 精华 {#ora-takeaways}

1. **为开源模型设计的 Harness**：零样本、不用 VLA、不训练、不带任务记忆。
2. **代码模式是 v0.1 的关键升级**：RoboDojo 从预览版的 5.2% 升到 39.9%。
3. **拒绝前置、回执明确**：不可达、碰撞、路径受阻等在运动前以命名错误码拒绝，执行后返回到达或未到达及原因。

### 方法 {#ora-method}

- **循环**：每轮一个工具调用（工具模式）或一段 Python（代码模式）；机器人位于信任边界之后，每个动作经过监督器，成功由基准自身检查决定；请求、动作和回执封存以便回放。
- **感知**：每次请求根据深度相机重建 1 cm 体素碰撞世界；SAM 3 分割、Contact-GraspNet 抓取。
- **运动**：唯一的 move_pose 工具，cuRobo 规划，TOPP-RA 与 Ruckig 做时间参数化；可选交互类型（自由空间、精密、接触接近）和速度模式；辅助工具 dry_run、reach_check、expect_contact、recover_pose。
- **代码模式**：持久工作区里调用同样的工具，每轮最多 12 次机器人运动，逐个放行；无网络沙箱。727 个 RoboDojo 回合里，模型共写了 34,327 个辅助函数。

### 结果 {#ora-results}

DeepSeek-V4.1-Flash，零样本，代码模式：LIBERO-Pro 87.5%、RoboTwin 2.0 79.6%、RoboLab 79.2%、RoboDojo 39.9%（步数限制内 10.6%）。同模型下，RoboDojo 官方排行榜条目 1.9%，uni-robot-agent 27.8%。代码模式让碰撞停止的运动在 RoboDojo 上从 14.1% 降到 7.0%。中位每回合模型调用 58 次，uni-robot-agent 为 462 次。

### 局限 {#ora-limitations}

README 未列局限。博客提到：轻接触尚未解决，RoboDojo 长程任务得分为 0，开源模型有很多程序因错误丢失。另外，RoboDojo 的 39.9% 大部分来自步数限制之外的成功，按严格步数只有 10.6%；不同来源（README 与博客）的 RoboLab 数字略有出入（79.2%/500 案例与 78.3%/300 案例）。

## 11.16 StreamRUA (2026) {#read-streamrua}

机械臂还在靠近，碗已经移了位，下一条抓取指令还能用吗？

📄 **Paper**: [arXiv:2612.26902](https://arxiv.org/abs/2612.26902) · [Code](https://github.com/synsis/StreamRUA)

### 精华 {#streamrua-takeaways}

**让模型提前选好要抓的碗，等到下发动作前再计算夹爪该伸向哪里。** StreamRUA 让视觉语言模型（VLM）逐行写计划，机械臂执行第一行时，后面的指令已经可以排队。轮到某一行时，系统用最新观测复核目标，位移在该动作容差内就修正坐标，超出容差就撤销计划。人临时改口时，持续监听缩短了接收新指令的等待，关闭额外推理又缩短了生成新动作的时间。

### 背景 {#streamrua-background}

通用模型可以像调用工具一样，让机械臂抓取、抬升和放置物体，这类系统称为 Robot-Use Agent（RUA）。以往系统要等整份计划生成完才启动机械臂，而在论文关闭额外推理的示例中，模型约 0.3 秒就能写完几行指令，机械臂执行第一行却要 1.5–3.5 秒。作者把这种快慢关系称为**时间尺度倒置**（time-scale inversion），这段等待足以让原本正确的抓取坐标失效。

### 方法 {#streamrua-method}

<div align="center">
  <img src="/images/agent/StreamRUA-architecture.webp" alt="从双相机观测、逐行规划到动作检查与两条执行路径的架构图" width="100%" loading="lazy" decoding="async" />
  <figcaption>图 1　StreamRUA 架构。上半部展示指令如何从场景表流向机械臂，下半部展示新指令或故障如何打断当前计划。</figcaption>
</div>

感知模块维护物体的位置和身份，规划器持续写入指令，调度器逐行核验后交给几何控制器或已有的机器人策略。这里的**全双工**指接收计划、执行动作和监听变化可以同时进行，任一时刻只有一个执行器能向机械臂写入控制量。

#### 场景表怎样识别同一只碗？ {#streamrua-scene}

系统用 SAM3 从 RGB-D 图像中分割物体，把掩码内的像素投影成三维点云，再把中心、边沿、高度、可见性和测量时间记进场景表。主相机画面上用黄色编号标出每个物体（Set-of-Mark，SoM），规划器同时看到腕部图像、场景表、夹爪状态和近期动作反馈。整个过程不读取模拟器里的物体真值。

每条记录都有编号和版本。例如 `o3:1` 表示第 3 个目标的第 1 版。若同一目标在相邻两次扫描间跳动超过 6 cm，且仍能匹配原轨迹，版本就变成 `o3:2`。**20 Hz 是控制器读取缓存和更新自身状态的频率**，SAM3 只在初始化、主动查询、技能结束等时机重新扫描，连续漂移实验中每 5 步刷新一次。

#### 轮到这一行时，能否沿用原计划？ {#streamrua-admission}

规划器通过服务器发送事件（SSE）逐行输出短指令，每轮最多 6 条。例如收到 `reach o3:1 pregrasp` 的换行符后，调度器就能检查这条靠近指令，后面的 `reach o3:1 grasp` 仍在生成。每条动作指令都关联本轮计划编号和当时的场景快照，这就是**逐行三维证据契约**（Per-Line 3D Evidence Contract）。

带目标的 `reach` 和 `skill` 在交给执行器前，先检查目标是否可见、版本是否一致、最近测量是否在 120 秒内，再比较当前三维中心与规划时中心的距离。在论文式（1）中，指令 $c_j$ 的动作类型决定了可接受的最大位移。

$$
d = \lVert c_{\mathrm{live}} - c_{\mathrm{plan}} \rVert_2
\leq \delta_{\mathrm{rebind}}(c_j).
$$

> **同一只碗向右移了 4 cm**，假设它仍可见，版本没变，其他检查也通过。若下一行是靠近碗的上方（`pregrasp`），4 cm 在 6 cm 容差内，控制器直接重算目标位姿，无需再问模型。若下一行是下探抓取（`grasp`），4 cm 已超过 3.5 cm 容差，调度器会清空队列，请模型重新规划。**物体身份没变，旧的抓取计划仍可能失效。**

| 下发前检查的指令 | 位移容差 | 通过后如何执行 |
|---|---:|---|
| 靠近物体上方、接近把手 | 6.0 cm | 用最新几何信息重算位姿 |
| 下探抓取 | 3.5 cm | 重算抓取点和夹爪朝向 |
| 移到放置点上方、下降到支撑面 | 5.5 cm | 用当前支撑位置和抓取偏移修正落点 |
| 引用物体的 `skill` | 6.0 cm | 仅判断目标是否仍有效，策略自行看图执行 |

这种在下发前修正位姿的做法称为**即时重绑定**（JIT re-binding）。动作开始后，只有 `pregrasp` 和 `grasp` 持续轮询场景表，同一版本的目标每次刷新移动不超过 6 cm 时，控制器可以就地更新航点和朝向。这里比较的是相邻更新，表中比较的是最新位置与规划快照。

#### 动作怎样执行，又怎样被打断？ {#streamrua-execution}

**几何控制（Lane A）** 根据物体形状把文字指令换成目标位姿，交给原有的 `OSC_POSE` 控制器。抓实心物体时对准中心，抓空心碗时对准碗沿。夹住碗后，系统记下夹爪相对碗心的水平偏移，放置时把偏移的 85% 加到目标位置，每个方向最多补偿 8 cm。

> **为什么放碗时要偏一点？** 假设夹爪捏在碗心右侧 4 cm，平移过程中朝向不变。若夹爪直接对准盘心，碗心就会偏左 4 cm。按论文的补偿规则，夹爪应瞄准盘心右侧 3.4 cm，理想刚性条件下只剩 0.6 cm 的偏差。

**学习策略（Lane B）** 负责开抽屉等需要连续接触的子任务。冻结的视觉语言动作模型（VLA）π0.5 接收图像、机器人自身状态和文字目标，每次执行一组 5 步动作，每步检查是否越界或收到取消信号。技能结束后重新扫描，更新手中物体的记录，把控制权交回规划器。两条路径沿用 [FlashRUA](https://arxiv.org/abs/2612.13580) 的感知和执行基础，StreamRUA 无需重新训练策略，也没有新增损失函数。

**中断与重规划。** 监控器每 50 ms 检查是否有人改口、目标大幅跳动，控制循环也逐步检查空抓、滑落和卡住等异常。触发后系统撤销本轮计划，关闭仍在传输的指令流，清空队列并中断当前动作，再带着故障信息重新规划。若正等待 π0.5 的网络请求返回，中断仍需等待该请求结束。

**松爪前再检查一次。** 带物体编号的 `close` 和 `open` 只核对可见性和版本，不套用上表的位移容差。夹持物体时，若夹爪末端高出指定支撑面超过 8.5 cm，或水平偏差超过 14 cm，系统会拒绝 `open`，保持夹紧，清空余下指令并要求先下降。

#### 哪些轮次值得多想？ {#streamrua-thinking}

主实验用 DeepSeek-V4.1-Flash-1214 规划。自适应推理（Adaptive Thinking）在首轮启用低强度推理（`low`），遇到故障、中断或安全检查拒绝时重新启用，完成松爪或主动复查后的下一轮也会启用。同一阶段顺利推进时关闭额外推理（`off`），把时间留给辨认相似物体、切换任务和纠错。

### 结果 {#streamrua-results}

<div align="center">
  <img src="/images/agent/StreamRUA-latency.webp" alt="连续漂移、人工改指令与分阶段延迟的对照实验" width="100%" loading="lazy" decoding="async" />
  <figcaption>图 2　左图比较漂移时的队列失效次数，中图展示人类改口后等待新动作的时间，右图对比首行和后续行的排队延迟。</figcaption>
</div>

**后续指令等在哪里？** 论文分别记录观测、生成、调度、控制器响应、动作执行和反馈这六段时间，部分区间重叠，不能直接相加。按真实时间以 20 Hz 推进仿真、关闭额外推理时，首行从写完到交给控制器的中位数仅 **0.3 ms**，后续行却要等 **3,241 ms**。这正是下发前必须重新核验坐标的原因。

**碗移动与人类改口需要不同的处理。** 表 3 在 LIBERO-PRO Spatial-Swap 上分别测试了两类变化。

- 在 20 Hz 实时仿真中，目标连续漂移 2.9 cm。整队作废和逐行检查两组均使用 `low`，各成功 5/10。改用逐行检查后，队列失效总数从 **22 次降到 0 次**，平均规划轮数从 6.6 降到 3.3，平均耗时从 31.94 秒降到 26.61 秒。
- 目标突然移动 8.7 cm 时，在等待模型期间暂停物理仿真的小样本实验里，开环执行成功 0/5，允许中断重规划后成功 3/5。
- 机械臂运动时，人临时更改目标。下表记录 20 Hz 实时仿真中从注入新指令到下发首个新动作的延迟，每组 10 次。**持续监听消除了大部分等待**，关闭推理进一步缩短了重规划时间，但比流式 `low` 少成功一次。

| 下发方式 | 持续监听 | 推理 | 改口到新动作 | 成功次数 |
|---|---|---|---:|---:|
| 等整份计划 | 否 | `low` | 8.09 秒 | 6/10 |
| 等整份计划 | 是 | `low` | 1.17 秒 | 7/10 |
| 逐行下发 | 是 | `low` | 1.26 秒 | 7/10 |
| 逐行下发 | 是 | `off` | **0.41 秒** | 6/10 |

<div align="center">
  <img src="/images/agent/StreamRUA-benchmarks.webp" alt="LIBERO-PRO 成功率与耗时、RoboSuite 迁移和组件消融结果" width="100%" loading="lazy" decoding="async" />
  <figcaption>图 3　从左到右依次为 LIBERO-PRO 的成功率与耗时、仅用几何控制的 RoboSuite 表现，以及 Spatial-Swap 上的推理和感知消融。</figcaption>
</div>

**单看流式下发能省多少时间？** 表 6 在同一套代码上固定 `off`，Spatial-Swap 两组都成功 7/10。逐行下发把每个任务的平均耗时从 15.65 秒缩短到 9.42 秒（1.66 倍加速），首个动作的平均下发延迟（TTFM）只从 295.3 ms 降到 **290.9 ms**。TTFM 从首次 SAM3 扫描结束后开始计时，该扫描另耗时约 1.41 秒（中位数）。改用自适应推理后成功 8/10，平均耗时 9.73 秒。

| 仿真基准 | StreamRUA 成功率 | 平均耗时 | 对照与条件 |
|---|---:|---:|---|
| LIBERO-PRO | **63.8%**（51/80） | 25.7 秒 | 同一规划模型下，[Fast-RUA](#read-fast-rua) 为 60.0%，耗时 460.7 秒 |
| 标准 LIBERO | **62.5%**（25/40） | 29.9 秒 | 本文用初始状态 0，外部参考用状态 1，不能直接排名 |
| RoboSuite 1.5 | **92.0%**（23/25） | 58.4 秒 | 仅用几何控制，5 项任务各 5 个种子，同种子的 [Robo-Harness K1](#read-k1) 为 56.0% |

与作者先前的 FlashRUA 相比，StreamRUA 在 LIBERO-PRO 上把平均耗时从 188 秒降至 25.7 秒，成功率也从 70.0% 降至 63.8%。FlashRUA 使用更高的推理预算和额外的视觉检查模型，这组差异反映的是整套系统的取舍。

**学习策略的收益集中在 Goal。** 在 LIBERO-PRO 上移除 π0.5，Goal 成功率从 65% 降到 50%，Long-10 仍为 30%。Spatial 和 Object 两组共 40 个任务都没有调用 π0.5。

**拦下松爪后还要能恢复。** 在 Spatial-Swap 的压力测试中，两组均关闭额外推理，并去掉提示词里“先下降”的提醒。开启松爪检查后，系统拦下 9 次空中释放尝试，未发生超过 8.5 cm 的高处释放，但任务成功数从 6/10 降至 5/10。

### 局限 {#streamrua-limitations}

全部结果来自仿真，动态实验每组只有 5–10 次，同步视觉扫描、网络抖动和真实接触对响应时间的影响仍需实机验证。松爪检查用夹爪末端估算离支撑面的高度，无法精确反映物体底部的位置，也不覆盖 π0.5 技能内部的松爪动作。



## 11.17 SPAR (2026) {#read-spar}

📄 **Paper**: [arXiv:2612.22941v1](https://arxiv.org/abs/2612.22941v1) · [Code](https://github.com/manyuan97/spar)

### 精华 {#spar-takeaways}

**训练时学会解释动作，部署时可以省去解释。** SPAR 把末端目标位姿写成模型能读写的普通文本。模型每步直接给出下一次运动目标，底层控制器负责跟踪。

### 背景 {#spar-background}

一次抓取要反复观察和修正。如果每一步都先写一段场景描述，机械臂很容易错过运动中的目标。直接删掉推理文字，又可能让只学过长推理的模型失去定位能力。

### 方法 {#spar-method}

<div align="center">
  <img src="/images/agent/SPAR-overview.webp" alt="原论文图 1。真实轨迹转成对话后，模型依次学习空间控制、多轮交互与在线纠错。" width="100%" loading="lazy" decoding="async" />
  <figcaption>原论文图 1。真实轨迹转成对话后，模型依次学习空间控制、多轮交互与在线纠错。</figcaption>
</div>

**把示范变成控制问题。** 数据管线从 7 种硬件平台约 500,000 条真实轨迹中提取末端目标，配上相机观测和机器人状态。它把连续运动切成多轮对话，通过回放检验动作能否复现示范。模型仍用原来的词表生成坐标和夹爪指令。

**训练两种回答方式。** 持续预训练让模型熟悉空间关系和动作数值。联合监督微调混合通用视觉问答和操作轨迹，同一模型学习简短描述运动方向以及直接给出目标两种格式。控制变量实验中，每轮约 22 个 token 的运动描述比约 70 个 token 的场景描述更有用，完全删去训练中的推理也会损失性能。

**奖励真正的进展。** 在线强化学习记录本回合达到过的最高进度。按照式（3），进度超过旧纪录才给正奖励，倒退会扣分。例如抓住杯子、掉落、再次抓住，第二次抓住只恢复了旧纪录，接下来把杯子放上托盘才有新的进度奖励。这样就避免了反复抓放刷分。

### 结果 {#spar-results}

| SPAR-9B 测试条件 | 成功率 |
|---|---:|
| LIBERO，直接回答 | 99.55% |
| LIBERO，显式推理 | 99.15% |
| LIBERO-Pro，直接回答 | 80.25% |

单张 RTX 5090D 上，直接回答配合量化和专用推理引擎，平均每步 92.0 ms。两种回答方式在 LIBERO 上只差 0.40 个百分点。对部署更有用的发现是，省掉逐步解释后仍能维持高成功率。

### 局限 {#spar-limitations}

论文在完整 RoboDojo 双臂评测上报告的 9B 成功率只有 12.27%。单步生成快，仍可能在双臂协调和长程任务中失败。

## 11.18 Native-RUA (2026) {#read-native-rua}

📄 **Paper**: [arXiv:2612.28879v1](https://arxiv.org/abs/2612.28879v1)

### 精华 {#native-rua-takeaways}

**记住目标坐标的同时，也要记住它何时失效。** Native-RUA 让视觉语言模型写一段可执行的 Python 代码，运行环境把定位结果、运动状态和异常返回给下一轮。

### 背景 {#native-rua-background}

把红块叠到蓝块上时，抓取改变了红块的位置，蓝块可能还在原地。每轮都重新测量两个物体很浪费，沿用全部旧坐标又会让机械臂伸向空处。

### 方法 {#native-rua-method}

<div align="center">
  <img src="/images/agent/Native-RUA-overview.webp" alt="原论文图 2。上方为代码执行与反馈，下方为轨迹筛选、训练和迭代改进。" width="100%" loading="lazy" decoding="async" />
  <figcaption>原论文图 2。上方为代码执行与反馈，下方为轨迹筛选、训练和迭代改进。</figcaption>
</div>

**从像素到锚点。** 模型在标定过的 RGB 视图中指出同一个目标。一个像素只确定一条从相机出发的射线。换一个视角就多一条射线。两条射线有测量误差，程序按式（1）寻找离各条射线的平方距离之和最小的三维点，后续代码可以相对这个点计算抓取位置。

**执行有边界。** 模型在保留变量的环境里依次编写靠近、闭爪、抬升等子目标。运动异常会提前交还控制权。下一轮能读到新图像和结构化回执，例如夹爪里是否有物体。场景变化后，带版本的记忆会标记需要重新确认的观测。

**把失败变成训练数据。** 持续预训练补充定位和代码能力，监督微调学习完整动作及恢复轨迹。在线强化学习之后，系统再用筛选出的自身轨迹做监督微调，巩固有效的操作。

### 结果 {#native-rua-results}

| RoboDojo，9B 模型，原论文表 2 | 成功率 | 分级得分 |
|---|---:|---:|
| 排除开放任务 | 52.9% | 61.7 |
| 包含开放任务，共 42 项 | 51.3% | 59.8 |

另一个迁移测试只用 RoboTwin 2.0 干净场景训练，随机化场景成功率为 55.6%。这个结果衡量场景变化后的迁移，不能用来估算真机成功率。

### 局限 {#native-rua-limitations}

三维定位依赖相机标定和跨视角对应。真机部分展示了双臂系统如何运行，尚不足以估计遇到标定漂移时的可靠性。

## 11.19 Lento 1.0 (2026) {#read-lento}

📄 **Paper**: [arXiv:2612.18627v2](https://arxiv.org/abs/2612.18627v2) · [Project](https://lento-1.github.io)

### 精华 {#lento-takeaways}

**先测试删去哪个动作会让任务做不成，再决定要教模型多少接口。** Lento 用少量原语覆盖目标定位、相对移动和根据反馈纠错。

### 背景 {#lento-background}

给模型两个功能重叠的移动函数，同一动作就有多种写法，有限的示范会分散在不同写法上。反过来，删掉沿夹爪方向微调的能力，模型就可能看得出偏差却无法修正。

### 方法 {#lento-method}

<div align="center">
  <img src="/images/agent/Lento-overview.webp" alt="原论文图 4。左侧是五类操作，右侧是依据执行回执选择下一步的代码。" width="100%" loading="lazy" decoding="async" />
  <figcaption>原论文图 4。左侧是五类操作，右侧是依据执行回执选择下一步的代码。</figcaption>
</div>

**用消融确定接口。** 作者让 GPT-6 Astra 逐步试用不同接口。图 3 中，最小完备接口在三个仿真基准的加权成功率为 61.3%，自由编程为 63.5%。同一精简接口交给未经训练的 Qwen 只有 3.3%，接口和模型能力需要分开考察。

**以一次偏离目标的抓取为例。** `ground` 定位物体，`move_pose` 靠近目标，冻结的 MolmoPoint 参与解析视觉指向。机械臂停在物体左侧时，模型可依据图像和执行回执调用 `move_delta` 向右微调，再用 `set_gripper` 闭爪。确认完成后才调用 `finish`。

**训练与部署。** Qwen3.8-27B 用 6,600 条仿真轨迹做闭环监督微调，训练中没有使用真机数据或强化学习。部署时复用已有上下文，让机械臂运动和部分观测处理同时进行。

### 结果 {#lento-results}

| Franka 四组任务，原论文表 3 | 成功率 | 单轮延迟，排除网络 | 回合耗时 |
|---|---:|---:|---:|
| Base Qwen | 30.0% | 2.53 s | 83.4 s |
| Lento | 82.5% | 0.89 s | 70.8 s |
| GPT-6 Astra | 97.5% | 11.10 s | 165.9 s |

每组 10 次。Lento 在多物体任务上成功 10/10，改变光照后只成功 7/10。部署时应同时看速度和对现场变化的适应能力。

### 局限 {#lento-limitations}

五类原语针对平行夹爪设计，双臂同步和移动底盘仍需扩展接口。0.89 s 排除了网络时间，远程部署要另计通信开销。

## 11.20 COHERE (2026) {#read-cohere}

📄 **Paper**: [arXiv:2612.27471v1](https://arxiv.org/abs/2612.27471v1)

### 精华 {#cohere-takeaways}

**把复位也当成一次练习。** COHERE 给完成任务和恢复场景各安排一个规划器，复用同一个执行器。机器人准备下一轮时，后台还在分析上一轮的失败。

### 背景 {#cohere-background}

实验室里一次成功的演示很容易掩盖人工成本。谁来重新摆放物体？谁来检查昨天改过的工具是否仍然可用？两件事都靠人，练习次数就受人的值守时间限制。

### 方法 {#cohere-method}

<div align="center">
  <img src="/images/agent/COHERE-overview.webp" alt="原论文图 2。每台机器人交替执行任务与复位，后台维护共享技能库和工具库。" width="100%" loading="lazy" decoding="async" />
  <figcaption>原论文图 2。每台机器人交替执行任务与复位，后台维护共享技能库和工具库。</figcaption>
</div>

**轮流交接。** 执行规划器把任务拆成子目标。复位规划器从上一轮留下的状态开始，安排下一轮所需的场景。两者交给同一个底层智能体执行，后者看到匿名的子目标，能复用相同的几何工具和操作经验。

**异步复盘。** Writer 读取完整记录，查找反复出现的错误和冗余操作，提出文字技能或可执行工具。Reviewer 检查提案，再把通过的版本放入共享库。机器人不必停下来等整轮分析。

**怎样迁移？** 练习打单结时积累的技能讲的是把绳头穿过绳圈。打蝴蝶结要留下两个自由端，规划器改为让夹爪把折叠的绳段穿过去。可复用的是穿绳的方法，具体夹取位置仍要结合当前观测决定。

### 结果 {#cohere-results}

| 真机运行记录 | 观察结果 |
|---|---|
| 5 台双臂机器人 | 累计 200.6 机器人小时，311 回合 |
| 其他构型的智能体查阅过的技能 | 44/51 |
| 其他构型的智能体执行过的工具 | 29/33 |

查阅文字和实际运行程序是两种不同的复用证据。作者还冻结了技能库，在没有任务专属示范的条件下演示打蝴蝶结。

### 局限 {#cohere-limitations}

200.6 小时是多机累计时长，311 回合包含不同任务。跨构型的调用次数无法单独证明每项工具带来的成功率提升。

## 11.21 Uni-MapX (2026) {#read-uni-mapx}

📄 **Paper**: [arXiv:2612.22483v3](https://arxiv.org/abs/2612.22483v3)

### 精华 {#uni-mapx-takeaways}

**规划器看过的插孔，应该和控制器准备靠近的插孔在同一套坐标里。** Uni-MapX 把 RGB 图像与关节位置合成一份以真实长度为单位的三维点云。

### 背景 {#uni-mapx-background}

插头在图像里对齐插孔时，还可能离面板有一段距离。若模型靠图片猜深度，控制器再单独估计障碍物，两边的误差很难一起检查。

### 方法 {#uni-mapx-method}

<div align="center">
  <img src="/images/agent/Uni-MapX-overview.webp" alt="原论文图 2。腕部相机移动形成视差，规划和运动控制共享更新后的点云。" width="100%" loading="lazy" decoding="async" />
  <figcaption>原论文图 2。腕部相机移动形成视差，规划和运动控制共享更新后的点云。</figcaption>
</div>

**移动手腕测深度。** 机器人知道关节角，也就能算出腕部相机两次拍摄的位置。比较同一点在两张图里的位移，就能从已知基线和视差估算距离。视差太小时，轻微的像素偏差会带来很大的深度误差。

**保留每次测量的可信度。** 点云记录精度与最近观测时间，融合时给精度高的点更大权重。新视线穿过旧表面，就有理由删除旧点。单纯被遮挡则不能证明物体已经移开。机械臂抓取后还要清除受操作影响的旧几何。

**谁来读地图？** 规划器可以查询距离和指定视角的投影，控制器用同一份数据预览路径与夹持物体的运动。插接前，两边都能依据更新后的孔位检查偏差。

### 结果 {#uni-mapx-results}

| RoboDojo Agent，排除开放任务 | 精细操作得分 | 综合得分 |
|---|---:|---:|
| GPT-6.3 Astra | 95.00 | 98.58 |
| Gemini 4 Neon | 97.50 | 92.36 |

原论文表 1 固定感知与控制，每个规划器在 46 项任务上各取前 5 个有效布局，共 230 回合。GPT-6.3 Astra 的二元成功率为 98.7%，与分级得分 98.58 的计算方式不同。

### 局限 {#uni-mapx-limitations}

布局取样有限，结果属于作者本地评测。两个规划器共用地图，这组对照只能说明规划器仍有影响，无法单独测出点云的贡献。

## 11.22 Glancer (2026) {#read-glancer}

📄 **Paper**: [arXiv:2612.24607v1](https://arxiv.org/abs/2612.24607v1)

### 精华 {#glancer-takeaways}

**把“做完了吗”和“出错了吗”分开问。** Glancer 用同一个 4B 模型回答两个问题，让高层规划器在需要选下一个目标或恢复时介入。

### 背景 {#glancer-background}

夹爪还没有把积木放稳，可能只是动作尚未结束，也可能是积木已经滑落。只检查是否完成会把两种情况混在一起，规划器也就不知道该等待还是接管。

### 方法 {#glancer-method}

<div align="center">
  <img src="/images/agent/Glancer-overview.webp" alt="原论文图 2。左边检查子任务是否完成，右边检查堆叠物体是否倒塌。" width="100%" loading="lazy" decoding="async" />
  <figcaption>原论文图 2。左边检查子任务是否完成，右边检查堆叠物体是否倒塌。</figcaption>
</div>

**只看当前时刻以前的画面。** 模型读取最近几帧 RGB 图像和问题，给出肯定回答的概率。训练数据包括约 2.8M 条子任务完成查询和超过 50,000 个带时间标注的失败事件。成功轨迹也参与训练，防止模型把正常运动误判为故障。

**报警之后怎么办？** 在 CaP-X 实验中，监控器每隔一个仿真秒检查最近 1.75 秒的 8 帧画面。报警会暂停程序，由 GPT-6 Astra 判断是否重写后续动作，最多重规划 5 次。判断、报警和成功恢复是三个不同环节。

### 结果 {#glancer-results}

| CaP-X 仿真，原论文表 7 | Stack 成功 | Restack 成功 |
|---|---:|---:|
| 开环执行 | 75/100 | 0/100 |
| Glancer，阈值 0.8 | 86/100 | 22/100 |

单张 A800 独立查询耗时 52.4 ms，连续处理时复用相邻窗口的计算，降到 29.0 ms/次。真机另用连续两次超过 0.95 的报警规则，检出 27 次严重异常中的 24 次，也在 126 条无故障轨迹中误报了 18 条（表 6）。

### 局限 {#glancer-limitations}

监控器可以发现失败，却无法保证规划器能修好它。现场部署还要衡量漏报、误停和重新规划的代价。

## 11.23 Datum (2026) {#read-datum}

📄 **Paper**: [arXiv:2612.35146v1](https://arxiv.org/abs/2612.35146v1)（Datum: A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents）· [Code](https://github.com/bennidict23/Datum-4B) · [Project](https://bennidict23.github.io/Datum-4B/) · 香港大学、南洋理工大学、北京大学、A\*STAR、中山大学（通讯作者 Lingkai Kong）

### 精华 {#datum-takeaways}

1. **让仿真器出例题**：脚本知道物体的真实位置，每一步同时写出“为什么这样动”和“动多少”，4B 模型照着学。
2. **只做 SFT 就追平 PEAR-27B**：LIBERO 74.3% 对 74.4%，SFT 用了 37.5 个 H100 等效 GPU 小时。
3. **RL 能练熟，但没有教会新技能**：40 次更新后升到 80.6%；示范里没有拧旋钮，20 次更新后仍然不会开炉灶。
4. **换着说法教同一个动作**：训练时变换坐标系和字段名，模型才会读提示词里的规则，而不是死记图像到命令的对应关系。

### 背景 {#datum-background}

PEAR 只靠“成功或失败”的奖励学习，需要同一初始状态下既有成功又有失败，才能比较出哪种做法更好。27B 模型偶尔能碰对，4B 模型几乎碰不到：244 组尝试里有 240 组全部失败，花掉 47.9 个 H200 小时，仍凑不够一次更新。

SFT 可以绕开这个冷启动问题，难处在于示范从哪里来。人工采集费时间，蒸馏又需要一个已经会做的教师模型。Datum 的办法是让仿真器自己出题并给出解答。

### 方法 {#datum-method}

<figure class="rua-fig">
<div class="rua-compare">
<div class="head">脚本（只在生成数据时使用）</div><div></div><div class="head">4B 模型（训练与部署）</div>
<div class="rua-node harness">仿真器真值：物体位姿、接触状态</div><div class="lab">看到什么</div><div class="rua-node model">外部与腕部图像、夹爪位姿、手指间距、任务指令</div>
<div class="rua-node harness">按任务阶段选动作，把测量值填进推理模板</div><div class="lab">做什么</div><div class="rua-node model">从图像推断同样的偏移，再写出命令</div>
<div class="rua-node robot shared"><b>同一份监督目标：推理 + 命令</b><small>抓取点偏移 (9.8, −1.6, −23.3) cm，停在其上方 12 cm，因此 Δz = 12 − 23.3 = −11.3 cm<br>命令：x = 9.8，y = −1.6，z = −11.3，夹爪保持不变</small></div>
</div>
<div class="rua-legend"><span class="harness">脚本侧</span><span class="model">模型侧</span><span class="robot">训练目标</span></div>
<figcaption>Datum 的数据生成方式：脚本用真值算出答案，模型只能看图像和机体状态，要学会得出同样的答案。本文根据论文 3.2 节绘制，数字取自论文图 3 的例子。</figcaption>
</figure>

**接口。** 模型每步只看当前观测和指令，不带历史，先写推理，再输出一条 JSON 位姿命令。没有感知工具，也没有运动规划器，命令交给控制器执行。每步约生成 280 个 token，PEAR-27B 约为 3,300 个。

**脚本示范。** 六种技能脚本（抓放、开抽屉、关抽屉、关门、拧旋钮、推）覆盖 40 个 LIBERO 任务和 2,543 个训练布局。与评测布局过于接近的会被剔除。

**两种增强。**

- **动作表示**：图像和真实动作不变，随机改变原点、坐标轴方向、角度单位、字段名，或改用绝对目标，推理和命令随之改写。75% 的机器人样本经过这类变换或提示词改写。
- **纠错示范**：故意让夹爪抓偏、提前闭合或中途放下，再由脚本说明哪里出错、怎样补救。只有脚本能从出错状态继续完成任务，这条样本才保留。

**混入通用问答。** 训练记录中 70% 是机器人样本（98,832 条，来自 69,177 条不同样本），30% 是通用问题加上模型训练前自己的回答，用来减少遗忘。SFT 用 LoRA 训练 13,383 步。

**在线 RL。** 与 PEAR 一样用二值成功奖励和组内比较，每次更新用 16 组、每组 8 次尝试，共 40 次更新。

### 结果 {#datum-results}

**LIBERO**（每个任务 50 回合，共 2,000 回合；论文表 2 与表 10，基线数字引自 PEAR 论文）

| 模型 | Spatial | Object | Goal | Long | 平均 | 训练算力（H100 等效 GPU 小时） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PEAR-27B（只训 LIBERO） | 85.8 | 97.0 | 61.4 | 53.2 | 74.4 | 约 33,000（估算） |
| **Datum-4B，SFT** | 84.0 | 97.0 | 73.6 | 42.4 | **74.3** | 37.5 |
| **Datum-4B，SFT + RL** | 89.0 | 99.4 | 78.6 | 55.4 | **80.6** | 130.1 |
| GPT-6 Astra（max） | 82.6 | 82.2 | 80.2 | 77.4 | 80.6 | — |
| π0.5（在 LIBERO 上 SFT） | 98.8 | 98.2 | 98.0 | 92.4 | 96.9 | — |

平均分相同，强项不同：SFT 版在 Goal 上高出 PEAR 12.2 分，在多阶段的 Long 上低 10.8 分。RL 对 Long 的提升最大，增加 13 分。

**扰动测试**（每种条件 112 回合；论文表 11）

| 模型 | 换任务 | 换位置 | 改写指令 | 换物体外观 | LIBERO-Pro 平均 | LIBERO-Plus |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PEAR-27B | 53.6 | 60.7 | 74.1 | 58.9 | 61.8 | 60.3 |
| Datum-4B，SFT | 65.2 | 67.9 | 73.2 | 47.3 | 63.4 | 63.6 |
| Datum-4B，SFT + RL | 61.6 | 74.1 | 75.0 | 62.5 | 68.3 | 73.2 |

这里的 PEAR 由 Datum 作者重新测试，与 [11.12](#read-pear) 引用的 PEAR 自报数字略有出入。只做 SFT 的版本在更换物体外观时明显弱于 PEAR。

**RL 到底教了什么？**（各 20 个留出布局，20 次更新；论文表 13）

| 开炉灶任务 | SFT 后 | SFT + RL 后 |
| :--- | ---: | ---: |
| 示范中有拧旋钮 | 8/20 | 16/20 |
| 示范中去掉拧旋钮 | 0/20 | 0/20 |

其余 38 个任务上，两组 RL 后分别完成 606 和 605 次（共 760 次），差别只出现在缺示范的技能上。如果同一状态下的尝试全部失败，组内就没有差别可比，RL 也就得不到信号。

**数据设计的作用。**

- **变换动作表示**：平移坐标原点后，固定表示训练的模型只成功 11/100，变换表示训练的模型成功 86/100；标准 LIBERO 上两者接近（585 与 595/800）。
- **加入纠错示范**：LIBERO 从 72.8% 升到 74.3%，LIBERO-Plus 从 59.6% 升到 63.6%。作者说明，尚不清楚其中多少来自恢复能力。
- **混入通用问答**：在四分之一训练预算下，通用基准平均从 57.1% 升到 67.3%，LIBERO 成绩没有下降。

**真机零样本。** 只在仿真 Franka 上训练，换到另一种结构的真实机械臂后，抓放任务的 SFT 版与 RL 版都是 15/20，基础模型为 0/20。需要自己找出同色积木和篮子时，SFT 版成功 2/10，RL 版 4/10。

**通用能力。** 四项基准平均从 70.4% 变为 SFT 后的 69.5%，RL 后为 67.9%。

### 局限 {#datum-limitations}

作者列出三个开放问题：怎样按技能的掌握程度分配 SFT 与 RL；二值奖励不给部分进展计分，样本效率低；真机只测了一台机械臂上的两种抓放任务，长程任务能否迁移还不清楚。

阅读时还要注意：

- **1/880 只算 SFT。** 分母是作者按更新次数从 PEAR 原始版本约 5 万小时中折算的，加上 RL 后比例为 1/254。PEAR 用新版软件估计总量约 3 万小时，按同样方法折算，SFT 的比例约为 1/530（本文换算）。脚本开发的人力和探索性实验都没有计入。
- **训练与评测任务相同。** 40 个任务都有对应脚本，留出的只是物体布局。它证明的是“写得出脚本的任务可以很便宜地学会”，不能说明模型会做没有示范的技能。
- **80.6% 的 RL 直接从评测初始状态采样。** 作者另做了留出测试：20 次更新后，800 个未参与 RL 的回合从 74.4% 升到 80.3%，说明提升不只来自熟悉评测布局。
- **仍有死记的痕迹。** 把夹爪命令改成“超过 ±5 才生效”后，SFT 版 0/100，RL 版 1/100，PEAR 为 90/100；在提示词里加一个七步示例后，SFT 版升到 91/100。
- **每个模型只训练了一次，也没有测 RoboDojo。** 代码仓库还注明，发布版代码尚未完整重跑过 GPU 流程。

## 11.24 When Should Robot-Use Agents Forget? (2026) {#read-rua-forget}

📄 **Paper**: [arXiv:2612.41181v1](https://arxiv.org/abs/2612.41181v1) · [Code](https://github.com/yikise/RUA-Forget) · Yi Zhang, Linseng Zhang, Xiqiao Xiong, Xiang Fan, Hongwei Du

### 精华 {#rua-forget-takeaways}

机器人刚确认“已抓住牛奶盒”，盒子就滑回了桌面。相机拍到了变化，它却继续把空夹爪送向篮子。论文把这条过时的抓取记录单独拿出来检验，发现同一段对话能帮机器人完成放置，也能让它错过重新抓取的机会。关键在于**什么时候该中断动作、重新看一眼**。

### 背景 {#rua-forget-background}

抓取成功后，保留对话能告诉模型下一步该搬运和放置。如果工具没有报告滑脱，旧记录就会与新画面冲突。每轮都清空历史也有代价，模型可能把已经完成的抓取再做一遍，先张开夹爪，反而把东西掉了。

<div align="center">
  <img src="/images/agent/RUA-Forget-grasp.webp" alt="图 1　牛奶盒还在夹爪中时，清空对话让机器人松手。盒子已滑落时，清空对话让它重新抓取。" width="100%" loading="lazy" decoding="async" />
<figcaption>图 1　牛奶盒还在夹爪中时，清空对话让机器人松手。盒子已滑落时，清空对话让它重新抓取。</figcaption>
</div>

### 方法 {#rua-forget-method}

**先把“该不该忘”和“能不能发现滑脱”分开测。** 作者在 LIBERO 仿真中保存确认抓取后的执行状态，分别构造抓稳和滑脱两种情况。在每种情况下，从同一个状态分出两条轨迹，一条保留对话，另一条清空中间交互历史。两条轨迹都拿到刷新后的外部和腕部画面，系统提示、任务、执行环境和剩余步数保持一致。这样能比较同一物理状态下换掉历史的影响。

**为什么不直接问模型“手里还有东西吗”？** 表 6 用同一批双视角画面做二选一判断。Fast-RUA 4B-RL 读到原对话时，滑脱检出率为 0%；换成等长的中性历史后升到 94.3%。完全移除历史时检出率达到 95.7%，却也把 62.9% 的抓稳样本误判为空手。因此，单看检出率会高估这种自检方法。

<div align="center">
  <img src="/images/agent/RUA-Forget-monitor.webp" alt="图 3　抓稳时记录参照分数，移动中检查夹爪。检测到滑脱后，先停下、刷新双视角，再清空对话并重新规划。" width="100%" loading="lazy" decoding="async" />
<figcaption>图 3　抓稳时记录参照分数，移动中检查夹爪。检测到滑脱后，先停下、刷新双视角，再清空对话并重新规划。</figcaption>
</div>

**让独立的视觉模块决定何时打断动作。** Anchor Preemption 在确认抓稳时，用冻结的视觉编码器和训练好的线性分类头记下夹爪为空的分数。机械臂移动期间，每隔 12 个控制步重新打分。图 3 的视觉触发器同时检查两件事。

1. **相对变化够大吗？** 与刚抓稳时的分数比较。夹着细小物体时，夹爪本来就很像空手，用这次抓取自己的画面作参照，可以减少误报。
2. **当前真的像空手吗？** 如果起始分数特别低，即使分数上升很多，物体也可能还在手中。当前分数还要超过最低门槛。

触发后，控制器中断正在执行的动作，刷新两个视角，清空旧对话，再让原策略重新规划。默认版另有机器人状态信号兜底，纯视觉版只用上述视觉判据。两者都无需重新训练动作策略。这里的选择发生在**何时清空**，论文没有让控制器逐句挑选该删的记忆。

### 结果 {#rua-forget-results}

**平均只差 1.15 个百分点，分组后方向相反。** 表 1B 在运动中通过物理仿真制造滑脱，Fast-RUA 4B-RL 有 131 组配对样本。下表是任务成功率，变化为清空减去保留。

| 抓取状态 | 保留对话 | 清空对话 | 变化（百分点） |
|---|---:|---:|---:|
| 物体滑脱 | 18.3% | 62.6% | +44.3 |
| 仍然抓稳 | 86.3% | 44.3% | −42.0 |

把两种状态各按一半计权，平均变化只有（44.3 − 42.0）÷ 2 = 1.15 个百分点。若实际任务中滑脱很少，频繁清空就可能伤害多数正常任务。这个效应还取决于策略，同表的 CAPTAIN-4B 在抓稳组清空后反而提高了 2.4 个百分点。

**晚发现会消耗补救时间。** 表 8 另用 140 个标准滑脱样本。立即清空时成功率为 62.1%，等 30 个控制步再清空只剩 39.3%。把消耗掉的 30 步补回来，成功率回到 60.7%。这说明在该实验里，剩余时间能解释大部分损失。

<div align="center">
  <img src="/images/agent/RUA-Forget-recovery.webp" alt="图 7　第一组在第 88 步滑脱。蓝色轨迹在第 100 步中断动作，第 259 步放好罐头。橙色轨迹到第 260 步才重新提起罐头，随后超时。" width="100%" loading="lazy" decoding="async" />
<figcaption>图 7　第一组在第 88 步滑脱。蓝色轨迹在第 100 步中断动作，第 259 步放好罐头。橙色轨迹到第 260 步才重新提起罐头，随后超时。</figcaption>
</div>

**让系统自己决定何时清空。** 表 10 在各控制器都实际发生滑脱的 131 条轨迹上比较恢复成功率，另用 300 条对照轨迹统计清空频率。两列分母不同。

| 控制方式 | 滑脱后任务成功率 | 对照组触发清空的比例 |
|---|---:|---:|
| 只监测，不干预 | 9.2% | 0.0% |
| 仅在策略回合交界处检查 | 26.7% | 6.7% |
| 移动中检查，单帧判别 | 61.8% | 19.3% |
| Anchor Preemption 默认版 | 64.9% | 8.0% |
| Anchor Preemption 纯视觉版 | 66.4% | 3.7% |

单帧判断也能救回许多滑脱任务，但在正常对照中更常打断动作。评测这类系统时，除了问“掉了能不能捡回来”，还要问“没掉时会不会被打断”。

### 局限 {#rua-forget-limitations}

主要证据来自仿真中的已确认抓取，真机上的遮挡、相机延迟和自然滑脱频率都可能改变触发效果。论文验证了抓取状态失效后的恢复，其他任务事实能否用同一套判据更新仍待验证。

# 12. 结语 {#conclusion}

RUA 的核心主张是：机器人控制所需的大部分能力（理解指令、空间推理、写代码、从失败中恢复）已经存在于通用大模型里，缺的是一个合适的接口。回头看，这个主张在 Computer Use 领域已经验证过一次：从 World of Bits 到 OSWorld，再到 Claude computer use、OpenAI CUA 和 UI-TARS，“看截图、点按钮”从研究玩具变成了前沿模型的常规能力。2026 年下半年的 RUA 工作基本证实了前半句，也暴露出后半句远比想象中复杂：同一个模型换个 Harness 能差几十分，同一份榜单上合规与不合规条目的分数相差四十多分，物理世界的不可逆、难验证和实时性也没有对应的“撤销键”。

接下来值得关注的有四条线：Harness 设计能否从经验配方收敛成可复用的接口标准（Kinex、ORA 正在往这个方向走）；自我改进能否在不过拟合基准的前提下跨任务、跨本体积累经验；开源模型的仿真强化学习能否把“机器人使用”变成基础模型的原生能力，就像 Computer Use 走过的路；以及评测能否从单回合成功率转向任务级验证、真实时间和长期可靠性。

# 参考文献 {#references}

**Computer Use 与机器人 LLM 前史**

1. Shi, T., Karpathy, A., Fan, L., Hernandez, J., Liang, P. "World of Bits: An Open-Domain Platform for Web-Based Agents." ICML, 2017. [Link](https://proceedings.mlr.press/v70/shi17a.html)
2. Liu, E. Z., et al. "Reinforcement Learning on Web Interfaces Using Workflow-Guided Exploration." ICLR, 2018. [Link](https://arxiv.org/abs/1802.08802)
3. Ahn, M., et al. "Do As I Can, Not As I Say: Grounding Language in Robotic Affordances." arXiv:2204.01691, 2022. [Link](https://arxiv.org/abs/2204.01691)
4. Yao, S., et al. "WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents." NeurIPS, 2022. [Link](https://arxiv.org/abs/2207.01206)
5. Huang, W., et al. "Inner Monologue: Embodied Reasoning through Planning with Language Models." CoRL, 2022. [Link](https://arxiv.org/abs/2207.05608)
6. Liang, J., et al. "Code as Policies: Language Model Programs for Embodied Control." ICRA, 2023. [Link](https://arxiv.org/abs/2209.07753)
7. Singh, I., et al. "ProgPrompt: Generating Situated Robot Task Plans using Large Language Models." ICRA, 2023. [Link](https://arxiv.org/abs/2209.11302)
8. Deng, X., et al. "Mind2Web: Towards a Generalist Agent for the Web." NeurIPS, 2023. [Link](https://arxiv.org/abs/2306.06070)
9. Huang, W., et al. "VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models." CoRL, 2023. [Link](https://arxiv.org/abs/2307.05973)
10. Zhou, S., et al. "WebArena: A Realistic Web Environment for Building Autonomous Agents." ICLR, 2024. [Link](https://arxiv.org/abs/2307.13854)
11. Yang, J., et al. "Set-of-Mark Prompting Unleashes Extraordinary Visual Grounding in GPT-4V." arXiv:2310.11441, 2023. [Link](https://arxiv.org/abs/2310.11441)
12. Hong, W., et al. "CogAgent: A Visual Language Model for GUI Agents." CVPR, 2024. [Link](https://arxiv.org/abs/2312.08914)
13. Zheng, B., et al. "GPT-4V(ision) is a Generalist Web Agent, if Grounded." ICML, 2024. [Link](https://arxiv.org/abs/2401.01614)
14. Cheng, K., et al. "SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents." ACL, 2024. [Link](https://arxiv.org/abs/2401.10935)
15. Xie, T., et al. "OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments." NeurIPS, 2024. [Link](https://arxiv.org/abs/2404.07972)
16. Lu, Y., et al. "OmniParser for Pure Vision Based GUI Agent." arXiv:2408.00203, 2024. [Link](https://arxiv.org/abs/2408.00203)
17. Agashe, S., et al. "Agent S: An Open Agentic Framework that Uses Computers Like a Human." arXiv:2410.08164, 2024. [Link](https://arxiv.org/abs/2410.08164)
18. Anthropic. "Introducing computer use, a new Claude 3.5 Sonnet, and Claude 3.5 Haiku." 2024-10-22. [Link](https://www.anthropic.com/news/3-5-models-and-computer-use)
19. OpenAI. "Computer-Using Agent." 2025-01-23. [Link](https://openai.com/index/computer-using-agent/)
20. Qin, Y., et al. "UI-TARS: Pioneering Automated GUI Interaction with Native Agents." arXiv:2501.12326, 2025. [Link](https://arxiv.org/abs/2501.12326)
21. Wang, X., et al. "OpenCUA: Open Foundations for Computer-Use Agents." arXiv:2508.09123, 2025. [Link](https://arxiv.org/abs/2508.09123)

**Robot-Use Agent（2026）**

22. Isola, P. "Robot-Use Agents." Blog post, 2026-09-07. [Link](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html)
23. Hu, H., et al. "VIA: Visual Interface Agent for Robot Control." arXiv:2607.11119, 2026. [Link](https://arxiv.org/abs/2607.11119)
24. Chen, T., et al. "RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies." arXiv:2607.04434, 2026. [Link](https://arxiv.org/abs/2607.04434)
25. Li, Z., et al. "Robo-Harness K1: Harnessing Robot-Use Agents via Perception Augmentation." arXiv:2609.29389, 2026. [Link](https://arxiv.org/abs/2609.29389)
26. Deng, H., et al. "DynaHarness: A Dynamic Physical Harness for Self-Evolving Robot Agents." arXiv:2609.40306, 2026. [Link](https://arxiv.org/abs/2609.40306)
27. Chu, Z., et al. "OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies." arXiv:2610.02459, 2026. [Link](https://arxiv.org/abs/2610.02459)
28. Si, R., et al. "Fewer Tokens, Better Action: GPT-6 Astra Robot Agents with 14% Higher Success Rate but 65% Fewer Tokens." arXiv:2610.01939, 2026. [Link](https://arxiv.org/abs/2610.01939)
29. Huang, H., et al. "Are Frontier VLM Agents Ready to Be Robot Generalists? An Empirical Study with the Embodied Agent Arena." arXiv:2610.00854, 2026. [Link](https://arxiv.org/abs/2610.00854)
30. Yang, Z., et al. "RobotWorld: Benchmarking Multimodal Agents for Robot Use Across Diverse Tasks and Embodiments." arXiv:2610.10409, 2026. [Link](https://arxiv.org/abs/2610.10409)
31. Qu, B., et al. "RoboHarness: Minimal Coding Harness, General Robot Agents." arXiv:2610.14018, 2026. [Link](https://arxiv.org/abs/2610.14018)
32. Jedlicki, J. B., et al. "Can a Frontier VLM Serve as a Robot Policy for Memory-Dependent Manipulation?" arXiv:2610.17350, 2026. [Link](https://arxiv.org/abs/2610.17350)
33. Qin, C., et al. "Towards Agentic Robots: Model, Data, Environment, and Harness." arXiv:2610.20442, 2026. [Link](https://arxiv.org/abs/2610.20442)
34. Gao, H., et al. "HexaShell: A Universal Harness for Robot Coding Agents in Simulation and the Real World." arXiv:2610.23479, 2026. [Link](https://arxiv.org/abs/2610.23479)
35. Chen, F., et al. "Embodied Playground: A Long-Horizon Agentic Robotics Benchmark for Physical, Strategic, and Spatial Reasoning." arXiv:2610.27039, 2026. [Link](https://arxiv.org/abs/2610.27039)
36. Liu, X., et al. "AgenticRoboRL: Bringing Coding-Agent Post-Training to Agentic Robotics." arXiv:2610.28589, 2026. [Link](https://arxiv.org/abs/2610.28589)
37. Espinola, M., Zhang, Q., Xiang, Y. "From Reasoning to Action: Benchmarking Frontier AI Models on LIBERO-10 Robot Manipulation Tasks." arXiv:2610.30051, 2026. [Link](https://arxiv.org/abs/2610.30051)
38. Chen, Y., et al. "Multimodal Embodied Agents: A Unified Capability-centric Perspective from Computer-Use to Robot-Use." arXiv:2610.30108, 2026. [Link](https://arxiv.org/abs/2610.30108)
39. Hickok, T. "SO-101 Bench: Accessible Spatial Manipulation." arXiv:2610.36420, 2026. [Link](https://arxiv.org/abs/2610.36420)
40. Fan, Y., et al. "CaPtain: Post-Training Open Robot-Use Agents with a Physics Critic." arXiv:2610.40799, 2026. [Link](https://arxiv.org/abs/2610.40799)
41. Wang, C., et al. "Auriga Technical Report: A Task-Agnostic Agent Harness for Zero-Shot Embodied Manipulation." arXiv:2611.01112, 2026. [Link](https://arxiv.org/abs/2611.01112)
42. Yuan, J., et al. "Democratizing Robot-Use Agents: A Unified Harness with Open Models." arXiv:2611.01560, 2026. [Link](https://arxiv.org/abs/2611.01560)
43. Chen, C., et al. "On Agentic Manipulation Policies." arXiv:2611.09892, 2026. [Link](https://arxiv.org/abs/2611.09892)
44. Wang, Z., et al. "JustRUA: A Controlled Study of GPT-6 Robot-Use Agents." arXiv:2611.16009, 2026. [Link](https://arxiv.org/abs/2611.16009)
45. Grid Robotics, et al. "Envisioning Agentic Robotics: A New Era of Robotic Systems." arXiv:2611.18359, 2026. [Link](https://arxiv.org/abs/2611.18359)
46. Tang, J., et al. "Training Reasoning Models in Simulation to Natively Use Real Robots." arXiv:2611.18562, 2026. [Link](https://arxiv.org/abs/2611.18562)
47. Dai, W., et al. "EmbodyAgent: Post-Training Embodied VLM Agents via Distillation, SFT, and RL." arXiv:2611.26196, 2026. [Link](https://arxiv.org/abs/2611.26196)
48. Chen, Y., et al. "RUIBench: What Makes a Good Robot-Use Interface?" arXiv:2611.31115, 2026. [Link](https://arxiv.org/abs/2611.31115)
49. Wu, X.-M., et al. "Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness." arXiv:2611.31201, 2026. [Link](https://arxiv.org/abs/2611.31201)
50. Li, L., et al. "RoboHarness-RL: Agentic Reinforcement Learning for VLM-Based Robot Manipulation." arXiv:2611.32016, 2026. [Link](https://arxiv.org/abs/2611.32016)
51. Zhang, K., et al. "Atomic Policy: Composing Atomic Manipulation Skills with Agentic Reasoning." arXiv:2611.32813, 2026. [Link](https://arxiv.org/abs/2611.32813)
52. Liu, S., et al. "RegHarness: Regulating What Code-as-Policy Agents Keep from Steps to Skills." arXiv:2611.33739, 2026. [Link](https://arxiv.org/abs/2611.33739)
53. Lai, Y., et al. "Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents." arXiv:2611.34778, 2026. [Link](https://arxiv.org/abs/2611.34778)
54. Yang, G., et al. "How Much Has Embodied AI Progressed? A Meta-Analysis on Robot Manipulation Benchmarks vs. VLA, WAM, and LLM Agents." arXiv:2611.37509, 2026. [Link](https://arxiv.org/abs/2611.37509)
55. Dong, C., et al. "Self-Improving Embodied Agents: Making the Leap from Virtual to Real Worlds." arXiv:2611.39809, 2026. [Link](https://arxiv.org/abs/2611.39809)
56. Yang, Z., et al. "RoboMATCH: Monitoring-Augmented Task and Control Hierarchy for Adaptive Multi-Timescale Coordination in Generalist Robot Manipulation." arXiv:2611.40428, 2026. [Link](https://arxiv.org/abs/2611.40428)
57. Li, Z., et al. "Harness2: Building Robotic Harnesses with a VLM Harness for Fine-Grained Manipulation." arXiv:2611.41846, 2026. [Link](https://arxiv.org/abs/2611.41846)
58. Li, J., et al. "TouchMem: Improving Embodied Coding Agents with Tactile Memory." arXiv:2612.01109, 2026. [Link](https://arxiv.org/abs/2612.01109)
59. Lou, Z., et al. "Robots Should Not Start Over." arXiv:2612.05284, 2026. [Link](https://arxiv.org/abs/2612.05284)
60. Guo, Y., et al. "Fast-RUA: Post-Training a Real-Time Robot-Use Agent." arXiv:2612.06021, 2026. [Link](https://arxiv.org/abs/2612.06021)
61. Zhou, D., et al. "RUAcc-3D: Toward Practical Robot-Use Agents via Chip and Harness Co-Design." arXiv:2612.11103, 2026. [Link](https://arxiv.org/abs/2612.11103)
62. Gao, C., et al. "Kinex: One Self-Improving Agent for Every Robot." arXiv:2612.12448, 2026. [Link](https://arxiv.org/abs/2612.12448)
63. Liu, Y., et al. "Robota-RSI: Toward Unified Harness Pre-Training, Consolidation, and Post-Training for Robot-Use Agents." arXiv:2612.13193, 2026. [Link](https://arxiv.org/abs/2612.13193)
64. Li, B., et al. "RoboLive: Real-Time Robot Manipulation with Vision Language Models through Latent Grounding." arXiv:2612.15093, 2026. [Link](https://arxiv.org/abs/2612.15093)
65. Yang, Y., et al. "ORA v0.1: Robot-use agents now write code, move smoothly, and reach 40% on RoboDojo." Blog post, 2026-11. [Link](https://fastrua.ai/blog/2026-11-code-mode/) · [Code](https://github.com/hao-ai-lab/ORA)
66. RoboDojo Team. RoboDojo Leaderboard, snapshot 2026-12-09. [Link](https://robodojo-benchmark.com/leaderboard)
67. Yao, L., et al. "StreamRUA: Full-Duplex Streaming Robot-Use Agents." arXiv:2612.26902, 2026. [Link](https://arxiv.org/abs/2612.26902) · [Code](https://github.com/synsis/StreamRUA)
68. Zhang, M., et al. "Scaling Native Robot Control in Foundation Models from Pre-Training to Real-Time Deployment." arXiv:2612.22941v1, 2026. [Link](https://arxiv.org/abs/2612.22941v1)
69. Wang, Z., et al. "Native-RUA: Learning to Use Robots Beyond Action Policies." arXiv:2612.28879v1, 2026. [Link](https://arxiv.org/abs/2612.28879v1)
70. Zhang, Y., et al. "Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces." arXiv:2612.18627v2, 2026. [Link](https://arxiv.org/abs/2612.18627v2)
71. Mao, T., et al. "Scaling Unattended Evolution of Robot-Use Agents in the Real World." arXiv:2612.27471v1, 2026. [Link](https://arxiv.org/abs/2612.27471v1)
72. Sun, Z., et al. "Uni-MapX: Metric Point Clouds as Shared State for Robot-Use Agents." arXiv:2612.22483v3, 2026. [Link](https://arxiv.org/abs/2612.22483v3)
73. Li, X., et al. "Done or Gone Wrong, at a Glance: An Online Judge for Closed-Loop Embodied Agents." arXiv:2612.24607v1, 2026. [Link](https://arxiv.org/abs/2612.24607v1)
74. Chen, Z., et al. "PEAR-Go: Learning to Use Robots Efficiently." arXiv:2612.29072v1, 2026. [Link](https://arxiv.org/abs/2612.29072v1)
75. Zhang, D., et al. "Think Faster, Act Better: Scaling Down Tool-Free Robot-Use Agents." arXiv:2612.21840v1, 2026. [Link](https://arxiv.org/abs/2612.21840v1)
76. Wu, X., et al. "Bayesian-RUA: Posterior-Guided Epistemic Control Across Robot-Use Agents." arXiv:2612.22791v1, 2026. [Link](https://arxiv.org/abs/2612.22791v1)
77. Wu, G., et al. "Smoke Before Fire: Sequential VLA Failure Detection for Timely Robot-Use Agent Intervention." arXiv:2612.24820v1, 2026. [Link](https://arxiv.org/abs/2612.24820v1)
78. RUABench Team. "RUABench: A Real-Time Dynamic Manipulation Benchmark for Robot-Use Agents." arXiv:2612.25287v1, 2026. [Link](https://arxiv.org/abs/2612.25287v1)
79. Hu, W., et al. "RoboRSIBench: Benchmarking Recursive Self-Improvement in Embodied Agents." arXiv:2612.25122v1, 2026. [Link](https://arxiv.org/abs/2612.25122v1)
80. Zhang, C., et al. "Datum: A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents." arXiv:2612.35146v1, 2026. [Link](https://arxiv.org/abs/2612.35146v1) · [Code](https://github.com/bennidict23/Datum-4B)
81. Zhang, Y., et al. "When Should Robot-Use Agents Forget?" arXiv:2612.41181v1, 2026. [Link](https://arxiv.org/abs/2612.41181v1) · [Code](https://github.com/yikise/RUA-Forget)
