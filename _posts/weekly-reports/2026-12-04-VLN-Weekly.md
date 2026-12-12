---
layout: post
lang: zh-CN
translation_id: vln-weekly-2026-12-04
title: "具身导航周报 · 第 16 期"
date: 2026-12-04
last_modified_at: 2026-12-12
issue_number: 16
period_start: 2026-11-28
period_end: 2026-12-03
permalink: /vln-weekly-2026-12-04/
tags: [VLN, VLA, Embodied Navigation, Weekly Digest, arXiv]
categories: weekly
comments: true
author: Tingde Liu
toc: true
excerpt: "同一骨干下，ANCHOR 的到达率上升，路线吻合度却下降。ScoutNav 将一次决策拆为本地取证和远端选动作，单回合 API 调用从 20.7 次降至 11.0 次。"
---

> **本期数字**：205 项独立工作 · 主线：VLN 12 篇 / 具身 Agentic 导航 13 篇 · 其他方向 180 篇 · 公众号 0 条

## 一、本期要点
{: id="key-points"}

- **同一份地图该把细节留在哪里？** 固定节点数时，覆盖全局和细化局部可以同时做。对照单尺度地图，能看出分辨率分配的作用。[CoReMem](#coremem)
- **一次导航决策有两笔账。** 查深度、翻历史的远端调用可以单独计费；动作是否符合指令，则要看终点之外的整段轨迹。[ScoutNav](#scoutnav) · [ANCHOR](#anchor)
- **走到门口之后，任务还剩多少？** 交互导航单列成功率，能让开门、取物等要求进入最终完成条件。[HarnessNav-0](#harnessnav)
- **机器人何时该求助？** 在 R2R-CE 上，同一个外部模型按策略请求介入时，导航成功率高于随机求助。[NavBrain-VLN](#navbrain-vln)

## 二、精读
{: id="deep-reads"}

### 1. CoReMem
{: id="coremem"}

**走过的房间越来越多，地图仍能保留路口细节。**

**[论文](https://arxiv.org/abs/2612.01187v1)** · 主线：VLN · 长程指令跟随 · R2R-CE / RxR-CE

**问题。** 机器人回到走过的路口时，历史帧越积越多。固定范围的局部地图又容易丢掉早先经过的房间。

**方法。** 将 RGB-D 观测对齐到同一坐标系。先用粗节点保留已探索区域，再把有限节点分配给需要细分的位置。物体与所属区域一起编码，供冻结的导航策略读取。

<div align="center">
<img src="/images/vln/weekly-20261204-coremem.webp" alt="CoReMem 架构与信息流" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。地图先保留覆盖范围，再分配节点细化几何，并将物体关联到区域。 <a href="https://arxiv.org/html/2612.01187v1#S2.F2">论文原图</a></figcaption>
</div>

**证据。** 论文在连续环境未见场景验证集报告，R2R-CE 成功率（SR）为 63.8%，路径长度加权成功率（SPL）为 57.6%。RxR-CE 两项分别为 61.8% 和 53.5%。同一 R2R-CE 消融中，单尺度地图的 SR 为 60.9%。

**判断。** 单尺度对照更能说明节点分配的价值。上真机前，还要知道位姿漂移会不会把相邻门口合进同一区域。

**下一步。** 复现。固定节点数与策略，按路线长度和是否重访路口比较两种地图的 SR 与 SPL。

### 2. ScoutNav
{: id="scoutnav"}

**把沿途取证交给本地模型，远端模型仍决定何时走、何时停。**

**[论文](https://arxiv.org/abs/2611.41535v1)** · 主线：具身 Agentic 导航 · 零样本指令跟随 · R2R-CE Rand100

**问题。** 查一次深度、翻一帧历史都调用远端模型，会让一次移动累积多轮费用。哪些调用可以交给本地模型？

**方法。** 本地 Scout 检索历史观测、查询深度，将证据和场景草图交给 Decider。后者可以追问，再决定移动或停止。航点不可达时，系统只在所选方向附近寻找替代点。

<div align="center">
<img src="/images/vln/weekly-20261204-scoutnav.webp" alt="ScoutNav 架构与信息流" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。本地取证、远端决策和航点检查各自承担一次移动中的不同步骤。 <a href="https://arxiv.org/html/2611.41535v1#S3.F2">论文原图</a></figcaption>
</div>

**证据。** 论文在连续 R2R-CE val-unseen 的 Rand100 子集报告，使用 GPT-6-Astra 时，纯 API 对照与 ScoutNav 的 SR 分别为 82% 和 86%，每回合 API 调用从 20.7 次降至 11.0 次，按标价计算的 API 费用降至对照的 46.5%。

**判断。** 这组对照适合估算远端调用预算。样本仅有 100 个回合，实际部署还要计入本地推理耗时和能耗。

**下一步。** 复现。在同一批回合同时记录云端费用、本地耗时和端到端延迟。

### 3. ANCHOR
{: id="anchor"}

**执行前核验能提高到达率，路线与指令的吻合度仍需单独看。**

**[论文](https://arxiv.org/abs/2612.02981v1)** · 主线：具身 Agentic 导航 · 零样本导航 · R2R-CE 未见场景 100 回合

**问题。** 模型在图像上指对了物体，也可能把底盘送到不可达的位置。多步任务里一次错误落点会改变后续整张任务清单。

**方法。** 规划模型每轮提交带类型的动作。运行时将图像或地图坐标转换为度量目标，先核验目标再移动，随后用执行结果更新空间记忆和任务清单。

<div align="center">
<img src="/images/vln/weekly-20261204-anchor.webp" alt="ANCHOR 架构与信息流" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。从动作提议到实际运动，几何适配、执行前检查和事后核验均由运行时处理。 <a href="https://arxiv.org/html/2612.02981v1#S3.F2">论文原图</a></figcaption>
</div>

**证据。** 论文在连续 R2R-CE val-unseen 的 100 回合子集报告，同用 Qwen3.8-27B，AgenticNav 与 ANCHOR 的 SR 分别为 48% 和 63%，归一化动态时间规整得分（nDTW）分别为 61.58 和 56.40。ANCHOR 另用 MolmoPoint-8B 指点。

**判断。** 到达目标与沿指定路线行走在这里给出了不同信号。整体对照也同时改变了指点组件，无法据此把提升全部归给执行前检查。

**下一步。** 复现。固定指点模块，开关动作核验，同时记录 SR、nDTW 和拒绝后的恢复率。

### 4. HarnessNav-0
{: id="harnessnav"}

**把开门等交互纳入任务后，可以单独测量整段任务的完成率。**

**[论文](https://arxiv.org/abs/2612.01281v1)** · 主线：具身 Agentic 导航 · 交互式导航 · MolmoSpaces-MuJoCo

**问题。** 当指令要求先改变物体状态、再去下一处时，机器人到达目标附近只完成了任务的一部分。

**方法。** Agent 层维护语义拓扑图，按执行进度拆解任务并重规划。技能层组合导航与交互动作，机器人层将技能调用转换为具体平台的控制指令。

<div align="center">
<img src="/images/vln/weekly-20261204-harnessnav.webp" alt="HarnessNav-0 架构与信息流" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。三层接口让任务规划能根据底层技能的执行结果调整下一步。 <a href="https://arxiv.org/html/2612.01281v1#S3.F2">论文原图</a></figcaption>
</div>

**证据。** 论文在 MolmoSpaces-MuJoCo 基准报告，纯导航任务的 SR 为 34.1%，交互导航任务为 22.73%。论文另展示真机实验，这两项成功率均来自仿真。

**判断。** 两组任务难度不同，不能把差值直接算作交互技能的失败率。地面部署更需要知道失败发生在抵达、接触还是状态确认。

**下一步。** 跟踪。在同一组门口任务记录抵达、交互成功和最终完成三个事件。

### 5. NavBrain-VLN
{: id="navbrain-vln"}

**在岔路口，导航策略能学会何时请通用视觉语言模型复核。**

**[论文](https://arxiv.org/abs/2612.05398v1)** · 主线：具身 Agentic 导航 · 连续环境指令跟随 · R2R-CE / RxR-CE

**问题。** 两个候选落点可能通向同一条走廊，也可能分属不同岔路。哪些分歧值得停下来求助？

**方法。** 策略先按难度学习示范，再从仿真执行中找出偏航点并纠错。在线强化学习按实际路径给候选落点分组，重点训练路线分歧大且优劣明显的决策。推理时，策略可发出 CALL，请通用模型确认原提议，或最多接管三次高层决策。

<div align="center">
<img src="/images/vln/weekly-20261204-navbrain-vln.webp" alt="NavBrain-VLN 的三阶段训练、按需复核和真机导航序列" width="100%" loading="lazy" decoding="async" />
<figcaption>图 1。上方展示训练流程及仿真结果，下方红点标出真机策略在前视图中选择的目标。 <a href="https://arxiv.org/pdf/2612.05398v1#page=1">论文原图</a></figcaption>
</div>

**证据。** 论文表 6、7 显示，在 R2R-CE 未见场景验证集上，全景策略独立运行的成功率为 79.3%，随机请求 Astra high 复核时为 78.8%，自主选择求助时机时为 82.5%。在 RxR-CE 未见场景验证集上，协同推理将成功率从 83.8% 提至 87.7%，路径长度加权成功率却从 75.9% 降至 74.7%。

**判断。** 求助时机值得单独评测。协同推理仅在仿真中验证。真机采用单前视策略，在一台四足机器人上离线执行六项任务，30 次试验成功 26 次，全程未调用外部模型。

**下一步。** 复现。固定路线与求助次数，对比随机和自主求助，记录纠错成功率、额外路程和等待时间。

## 三、也值得一看
{: id="also-worth"}

- <span id="note-2612-05553"></span>**[3DWorld-Nav](https://arxiv.org/abs/2612.05553v1)** · 让智能体从虚拟视点检查已重建空间，再选移动目标。
- <span id="note-2612-01567"></span>**[ArbiterVLN](https://arxiv.org/abs/2612.01567v1)** · 让两个评估器在策略提议和少量替代动作间选择。
- <span id="note-2611-39028"></span>**[O-STaR](https://arxiv.org/abs/2611.39028v1)** · 在家具场景图上更新可能的藏物位置。
- <span id="note-2612-06297"></span>**[RoboLINE](https://arxiv.org/abs/2612.06297v1)** · 走向目的地时，还要及时转向正在说话的人。

## 四、趋势与行动
{: id="trends-and-actions"}

**趋势**

- [CoReMem](#coremem) 限制地图节点，[ScoutNav](#scoutnav) 限制远端调用。两种预算可以在同一条路线分别计量，长路线最适合观察哪一种先成为瓶颈。

- [ANCHOR](#anchor) 的轨迹得分与到达率走势不同，[HarnessNav-0](#harnessnav) 又区分抵达与交互完成。把路径、终点、物体状态分别打分，能区分抄近路和真正完成指令。

**研究空白**

- 在目标可见但需要绕行到指定一侧才能操作时，地图细节、决策调用预算和任务成功之间如何权衡？

**下一步**

- **高 · 评测** 在同一扇门设置“走到门前”和“绕到另一侧并开门”两种指令，共用起点。逐回合记录停靠侧、门状态和费用。

- **中 · 复现** 对长短路线分别画出地图节点数、远端调用次数与任务完成率的关系，找出增加预算仍有收益的区间。

## 五、全部工作索引
{: id="full-index"}

按任务浏览两条导航主线（A）、可迁移方法（B）和相邻方向（C）。

<details markdown="1">
<summary>VLN 与语义导航 · 12 篇</summary>

- [Mobile VLA Navigation Benchmark](https://arxiv.org/abs/2611.38808v1) · 分开评测速度控制、语义目标和感知缺失。
- [ReCoNav](https://arxiv.org/abs/2611.39103v1) · 按动作不确定度触发量化模型的额外计算。
- [Nav3R](https://arxiv.org/abs/2611.39285v1) · 用深度和置信度筛选送入导航策略的重建信息。
- [RANGER](https://arxiv.org/abs/2611.41562v1) · 从人与机器人交互中学习多种社会导航行为。
- [RecWM](https://arxiv.org/abs/2611.41827v1) · 让预测画面反过来修正同一步的规划动作。
- [ReGeoVLN](https://arxiv.org/abs/2612.01147v1) · 按观测可靠度学习动作引起的几何状态变化。
- [CoReMem](#coremem) · 见精读。
- [BioAVNav](https://arxiv.org/abs/2612.01439v1) · 根据目标身份和空间一致性排除干扰声源。
- [ArbiterVLN](#note-2612-01567) · 见短评。
- [From Symbols to Scenes](https://arxiv.org/abs/2612.04066v1) · 在符号环境训练策略，对齐视觉特征后评测 ObjectNav。
- [NaviX-WAM](https://arxiv.org/abs/2612.05977v1) · 训练航点动作与预测画面对应同一次物理变化。
- [RoboLINE](#note-2612-06297) · 见短评。

</details>

<details markdown="1">
<summary>具身 Agentic 导航 · 13 篇</summary>

- [BeliefNav](https://arxiv.org/abs/2611.38857v1) · 保留当前指令阶段和可能走错的路口。
- [MaRSNav](https://arxiv.org/abs/2611.38940v1) · 按当前任务检索历史，并允许回改子任务进度。
- [O-STaR](#note-2611-39028) · 见短评。
- [RecurNav](https://arxiv.org/abs/2611.39306v1) · 区分本次路线记忆与历次失败提炼的经验。
- [EmbodiedBrain](https://arxiv.org/abs/2611.39655v1) · 在俯视图上选择目标，并让模型管理任务记忆。
- [Frontier-as-Token](https://arxiv.org/abs/2611.40343v1) · 给前沿分配持久标识，累积多次观测后决定停止。
- [RetrACER](https://arxiv.org/abs/2611.40911v1) · 按地点检索跨次巡视的记录，比较场景变化。
- [ScoutNav](#scoutnav) · 见精读。
- [NavCWM](https://arxiv.org/abs/2611.41729v3) · 用观测核验三维场景程序，再向语义目标规划路径。
- [HarnessNav-0](#harnessnav) · 见精读。
- [ANCHOR](#anchor) · 见精读。
- [NavBrain-VLN](#navbrain-vln) · 见精读。
- [3DWorld-Nav](#note-2612-05553) · 见短评。

</details>

<details markdown="1">
<summary>可迁移方法 · 10 篇</summary>

- [LoGo](https://arxiv.org/abs/2611.39475v1) · 借鉴足式机器人的主动观察，测试路口转头策略。
- [MicroDuck](https://arxiv.org/abs/2611.39991v1) · 分层检验语音速度指令、双足步态与迷宫策略。
- [MURIS](https://arxiv.org/abs/2611.41423v1) · 通过室内地图问答检查楼层图的空间推理。
- [PuzzleMixEscape](https://arxiv.org/abs/2612.00725v1) · 密室基准可区分找不到线索与找到后执行失败。
- [Temporal Hierarchical Diffusion](https://arxiv.org/abs/2612.00910v1) · 先定稀疏航点、再细化眼前一段，可测长路线的规划延迟。
- [RETAIN](https://arxiv.org/abs/2612.00920v1) · 固定容量的物体记忆可用于查回沿途目标。
- [UAV-ON 2.0](https://arxiv.org/abs/2612.01021v1) · 空中目标搜索基准可用于设计跨视角找物评测。
- [OnQue](https://arxiv.org/abs/2612.01380v1) · 按查询构建空间关系图，可用于历史地标定位。
- [NavOCR](https://arxiv.org/abs/2612.03322v1) · 区分路牌、楼层号与无关文字，可用于指令地标识别。
- [EviPilot](https://arxiv.org/abs/2612.05163v1) · 保留工具计算的中间结果，便于追查规划依据。

</details>

<details markdown="1">
<summary>相邻方向 · 170 篇</summary>

- **驾驶策略与评测 (12)** · [Patronus](https://arxiv.org/abs/2611.38400v1)、[InterScenes](https://arxiv.org/abs/2611.38619v1)、[GWMDriveVLA](https://arxiv.org/abs/2611.40897v1)、[CoMeT-VLA](https://arxiv.org/abs/2612.01352v1)、[Trailblazer](https://arxiv.org/abs/2612.01806v1)、[Learning from Failures via Privileged…](https://arxiv.org/abs/2612.02720v1)、[You Better Be Sure](https://arxiv.org/abs/2612.02825v1)、[Loop2Scenic](https://arxiv.org/abs/2612.02878v1)、[SafeRoute-MoE](https://arxiv.org/abs/2612.03080v1)、[Look or Wait](https://arxiv.org/abs/2612.04672v1)、[Coarse-to-Refine](https://arxiv.org/abs/2612.04922v1)、[DriveZip](https://arxiv.org/abs/2612.06007v1)
- **空中导航与感知 (10)** · [PAWN](https://arxiv.org/abs/2611.38696v1)、[UAV-CinePilot](https://arxiv.org/abs/2611.39384v1)、[FaB-Fly](https://arxiv.org/abs/2612.01211v1)、[AeroVLA+](https://arxiv.org/abs/2612.03001v1)、[When Vision Falters](https://arxiv.org/abs/2612.03092v1)、[WAVE-Nav](https://arxiv.org/abs/2612.03100v1)、[AeroChrono](https://arxiv.org/abs/2612.03337v2)、[SURE](https://arxiv.org/abs/2612.03878v1)、[SpatioSight](https://arxiv.org/abs/2612.04110v1)、[PalmEV](https://arxiv.org/abs/2612.05193v1)
- **地图、定位与运动规划 (8)** · [Enhanced Magnetic-Inertial Odometry…](https://arxiv.org/abs/2611.38539v1)、[Short--Long Memory Cooperation for…](https://arxiv.org/abs/2611.38765v1)、[Lateral Reciprocal Collision Avoidance](https://arxiv.org/abs/2611.39744v1)、[LP-LIL](https://arxiv.org/abs/2611.41363v1)、[Complete3D](https://arxiv.org/abs/2612.03578v1)、[Safe Multi-Robot Planning under…](https://arxiv.org/abs/2612.04167v1)、[Learning Visual Navigation Policies…](https://arxiv.org/abs/2612.04842v1)、[In4Graph](https://arxiv.org/abs/2612.04994v1)
- **机器人感知与世界模型 (22)** · [ATLAS](https://arxiv.org/abs/2611.39194v1)、[Demo2Skill](https://arxiv.org/abs/2611.39453v1)、[AWAM-0](https://arxiv.org/abs/2611.39553v1)、[Self-Improving Embodied Agents](https://arxiv.org/abs/2611.39809v2)、[WorldAug](https://arxiv.org/abs/2611.40282v1)、[FreeAct](https://arxiv.org/abs/2611.40406v1)、[PhysiOmniDuplex-Bench](https://arxiv.org/abs/2611.40424v1)、[VLA3](https://arxiv.org/abs/2611.40705v1)、[Code2RSI](https://arxiv.org/abs/2611.40749v1)、[PhysQ2QBench](https://arxiv.org/abs/2611.40807v1)、[ReCal-VLA](https://arxiv.org/abs/2611.41252v1)、[RAPID](https://arxiv.org/abs/2611.41658v1)、[Physical AI through Touch](https://arxiv.org/abs/2612.00636v1)、[Anticipating Physical Consequences](https://arxiv.org/abs/2612.01845v1)、[World-as-Prompt](https://arxiv.org/abs/2612.03472v2)、[EPGS-World](https://arxiv.org/abs/2612.03496v1)、[Look Back, Look Ahead, Act Now](https://arxiv.org/abs/2612.04141v1)、[EgoWearGen](https://arxiv.org/abs/2612.05088v1)、[WBench-Long](https://arxiv.org/abs/2612.05396v1)、[EditableWorlds](https://arxiv.org/abs/2612.05581v1)、[Learning Task Completion](https://arxiv.org/abs/2612.05789v1)、[Next-WAM](https://arxiv.org/abs/2612.05971v1)
- **推理效率与模型压缩 (16)** · [Parameter-Efficient Multi-Task…](https://arxiv.org/abs/2611.39685v1)、[PruneCheck](https://arxiv.org/abs/2611.40453v1)、[MOSAIC-VLA](https://arxiv.org/abs/2611.40787v1)、[Two Bits per Weight, One Demo per Task](https://arxiv.org/abs/2611.41603v2)、[RONDO](https://arxiv.org/abs/2612.00673v1)、[Residual Ordered Action Tokenization](https://arxiv.org/abs/2612.00919v1)、[Resource-Efficient Cloud-Assisted VLA…](https://arxiv.org/abs/2612.00984v1)、[CUE-VLA](https://arxiv.org/abs/2612.01383v1)、[Scaling Gain Estimator](https://arxiv.org/abs/2612.02941v1)、[Language-Guided Vision-Token…](https://arxiv.org/abs/2612.03186v1)、[SnapAct](https://arxiv.org/abs/2612.03522v1)、[System-Level Pipeline Architectures…](https://arxiv.org/abs/2612.04953v1)、[Lower Cost, Better Actions](https://arxiv.org/abs/2612.05002v1)、[PEACH](https://arxiv.org/abs/2612.05027v1)、[JPT-Pruner](https://arxiv.org/abs/2612.05108v1)、[StriPE](https://arxiv.org/abs/2612.05221v1)
- **任务评测与数据 (24)** · [ReflexMem](https://arxiv.org/abs/2611.38435v1)、[Success Rates Are Not Model Properties](https://arxiv.org/abs/2611.38676v2)、[Rewarding Success as Risk](https://arxiv.org/abs/2611.39445v1)、[Robo-EMG](https://arxiv.org/abs/2611.39508v1)、[AIRoA MoMa](https://arxiv.org/abs/2611.40310v1)、[RoboVerify](https://arxiv.org/abs/2611.40769v1)、[HUMANO](https://arxiv.org/abs/2611.41337v1)、[Look Before You Jump In](https://arxiv.org/abs/2611.41406v1)、[A Dataset and Benchmark for…](https://arxiv.org/abs/2611.41449v1)、[Zetta-RSR](https://arxiv.org/abs/2611.41455v2)、[Robot-to-Robot Transfer of Public VLA…](https://arxiv.org/abs/2611.41730v1)、[iCub-LeRobot](https://arxiv.org/abs/2612.00389v1)、[Can VLMs Reason When to Stop for…](https://arxiv.org/abs/2612.00917v1)、[SAGE-LabBench](https://arxiv.org/abs/2612.01851v1)、[Can the General Public Teach Robots…](https://arxiv.org/abs/2612.02385v1)、[Noise-Space Safety Corrector for…](https://arxiv.org/abs/2612.03665v1)、[RoboIntervene](https://arxiv.org/abs/2612.05133v1)、[Act with Sight, Verify by Touch](https://arxiv.org/abs/2612.05625v1)、[What Transfers to Action](https://arxiv.org/abs/2612.05699v1)、[ARISE](https://arxiv.org/abs/2612.05720v1)、[Beyond Motion Execution](https://arxiv.org/abs/2612.05836v1)、[Scaling Neural Network Verification…](https://arxiv.org/abs/2612.06067v1)、[Agentic Data Curation](https://arxiv.org/abs/2612.06252v1)、[Introspective Features for Failure…](https://arxiv.org/abs/2612.06308v1)
- **记忆、规划与纠错 (19)** · [RoboRAM](https://arxiv.org/abs/2611.39179v1)、[T4CT](https://arxiv.org/abs/2611.40505v1)、[Towards Agentic Embodied Intelligence](https://arxiv.org/abs/2611.40518v1)、[Heed](https://arxiv.org/abs/2611.41246v1)、[MIKASA-Robo-MMM](https://arxiv.org/abs/2611.41642v1)、[RAAG](https://arxiv.org/abs/2611.41672v1)、[MIKU](https://arxiv.org/abs/2612.00519v1)、[AlignVLA](https://arxiv.org/abs/2612.01027v1)、[PRISM](https://arxiv.org/abs/2612.01586v1)、[Agentic AI for Long-Horizon Robotic…](https://arxiv.org/abs/2612.01746v1)、[ReViSE](https://arxiv.org/abs/2612.01887v1)、[EmbodiEvo](https://arxiv.org/abs/2612.03276v1)、[LongContextVLA](https://arxiv.org/abs/2612.03534v1)、[Where Should VLA Policies Take Over?…](https://arxiv.org/abs/2612.03777v1)、[PACE](https://arxiv.org/abs/2612.04051v1)、[CARE-VLA](https://arxiv.org/abs/2612.05148v1)、[Dual-Channel Human Intervention…](https://arxiv.org/abs/2612.05206v1)、[Pass-Critic](https://arxiv.org/abs/2612.05317v1)、[S2Mem](https://arxiv.org/abs/2612.06133v1)
- **操作技能与策略学习 (50)** · [Compatibility-Conditioned Policy…](https://arxiv.org/abs/2611.38725v1)、[Unlocking Hidden Skills of Generalist…](https://arxiv.org/abs/2611.39249v1)、[Lifted Bellman Linear Programming…](https://arxiv.org/abs/2611.39337v1)、[GenVLA](https://arxiv.org/abs/2611.39395v2)、[Decodable Targets but Incorrect Actions](https://arxiv.org/abs/2611.39429v1)、[SimVLA 2.0](https://arxiv.org/abs/2611.39682v2)、[Flow2Act](https://arxiv.org/abs/2611.39834v1)、[QuadArm-VLA](https://arxiv.org/abs/2611.40244v1)、[Eq.Bot](https://arxiv.org/abs/2611.40348v2)、[CaAP](https://arxiv.org/abs/2611.40563v1)、[GRAF-VLA](https://arxiv.org/abs/2611.40869v2)、[Abstractions for Scaling…](https://arxiv.org/abs/2611.41000v1)、[Act on the Low Frequencies](https://arxiv.org/abs/2611.41170v1)、[SPINDLE](https://arxiv.org/abs/2611.41225v1)、[Venture](https://arxiv.org/abs/2611.41235v1)、[SkilledVLA](https://arxiv.org/abs/2611.41634v1)、[Says Left, Reaches Right](https://arxiv.org/abs/2611.41640v1)、[Adapting Vision-Language-Action…](https://arxiv.org/abs/2611.41679v1)、[SpikeFlowVLA](https://arxiv.org/abs/2612.00997v1)、[Regularized Online Residual RL for…](https://arxiv.org/abs/2612.01035v1)、[GESTO](https://arxiv.org/abs/2612.01063v1)、[When Attribute Cues Bypass Prohibitions](https://arxiv.org/abs/2612.01192v1)、[SCAR](https://arxiv.org/abs/2612.01225v1)、[Consecutive Action Chunks Generation…](https://arxiv.org/abs/2612.01298v1)、[LATCH-VLA](https://arxiv.org/abs/2612.01416v1)、[PONIX](https://arxiv.org/abs/2612.01467v1)、[ProLA](https://arxiv.org/abs/2612.01526v1)、[Steering Policies with Emergent…](https://arxiv.org/abs/2612.01958v1)、[SageVLA-D0](https://arxiv.org/abs/2612.02556v1)、[InterTrojan](https://arxiv.org/abs/2612.03110v1)、[AUC-CoT](https://arxiv.org/abs/2612.03209v1)、[Not Where You Think](https://arxiv.org/abs/2612.03212v1)、[Situated Learning](https://arxiv.org/abs/2612.03264v1)、[MetricBridge](https://arxiv.org/abs/2612.03290v1)、[RCVA](https://arxiv.org/abs/2612.03293v1)、[Beyond Text Coordinates](https://arxiv.org/abs/2612.03325v1)、[Robot Control Does Not Make Agents…](https://arxiv.org/abs/2612.03452v1)、[DuAG](https://arxiv.org/abs/2612.03855v1)、[Beyond Static Policies](https://arxiv.org/abs/2612.03897v2)、[Denoising-Time Heterogeneity in VLA…](https://arxiv.org/abs/2612.03961v1)、[Actor-Critic Neural Control Barrier…](https://arxiv.org/abs/2612.04327v1)、[Repair2Skill](https://arxiv.org/abs/2612.04796v1)、[PAT](https://arxiv.org/abs/2612.04896v1)、[CrossWAM](https://arxiv.org/abs/2612.05268v1)、[When Action History Overrides Vision](https://arxiv.org/abs/2612.05412v1)、[Imitation Policies Fail Between…](https://arxiv.org/abs/2612.05635v1)、[When Does a Small VLA Pay Off? A…](https://arxiv.org/abs/2612.05650v1)、[Thor2](https://arxiv.org/abs/2612.05666v1)、[Think Less, Act Better](https://arxiv.org/abs/2612.05733v1)、[DemoPrior](https://arxiv.org/abs/2612.06043v1)
- **相邻研究 (9)** · [SuperDyn](https://arxiv.org/abs/2611.39972v1)、[Deploying Embodied Model with Online…](https://arxiv.org/abs/2611.40852v1)、[HoloMotion-2 Technical Report](https://arxiv.org/abs/2611.41643v1)、[Can Small Language Models Be…](https://arxiv.org/abs/2611.41807v1)、[Vision in the Era of Agents](https://arxiv.org/abs/2611.41879v1)、[WASD](https://arxiv.org/abs/2612.02446v1)、[Words to Masks](https://arxiv.org/abs/2612.02971v1)、[EgoCo](https://arxiv.org/abs/2612.04361v1)、[Exploration through Splicing](https://arxiv.org/abs/2612.06076v1)

</details>
