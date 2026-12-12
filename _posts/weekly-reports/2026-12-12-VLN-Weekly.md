---
layout: post
lang: zh-CN
translation_id: vln-weekly-2026-12-12
title: "具身导航周报 · 第 17 期"
date: 2026-12-12
last_modified_at: 2026-12-12
issue_number: 17
period_start: 2026-12-04
period_end: 2026-12-11
permalink: /vln-weekly-2026-12-12/
tags: [VLN, VLA, Embodied Navigation, Weekly Digest, arXiv]
categories: weekly
comments: true
author: Tingde Liu
toc: true
excerpt: "CityLoop 把城市导航评测推进到请求到抵达的闭环，STEMFly 报告公里级室外 UAV-VLN 改进。LoopVLN 与 PRUDENT-Nav 展示了执行反馈、记忆和验证如何进入导航 Agent 的运行时。"
---

> **本期数字**：196 项独立工作 · 主线：VLN 32 篇 / 具身 Agentic 导航 6 篇 · 其他方向 158 篇 · 公众号 0 条

## 一、本期要点
{: id="key-points"}

- **城市级导航开始从单点能力走向完整路线评测。** CityLoop 把导航指引、第一视角视觉、连续动作与抵达核验放进同一闭环，定位误差下仍保留了可量化的对照。[CityLoop](#cityloop)
- **室外 UAV-VLN 开始覆盖公里级长指令。** STEMFly 在 OpenUAV 的未见目标测试中提升成功率与路径效率，并发布了修订后的评测协议。[STEMFly](#stemfly)
- **导航 Agent 的执行回路正在变得可测。** LoopVLN 在 R2R-CE 报告成功率与高层模型调用数，PRUDENT-Nav 则把到达核验失败反馈回后续搜索。[LoopVLN](#loopvln) · [PRUDENT-Nav](#prudent-nav) · 上期补读 [NavBrain-VLN 的按需求助](/vln-weekly-2026-12-04/#navbrain-vln)
- **RUA 本周出现多种提速路径。** 代码动作表示、连续轨迹生成、投机执行与动作队列都在尝试降低实体交互的端到端延迟，适合继续跟踪其可迁移到导航 Agent 的运行时机制。

## 二、精读
{: id="deep-reads"}

### 1. CityLoop
{: id="cityloop"}

**城市导航评测开始贯通请求、路线和实际抵达。**

**[论文](https://arxiv.org/abs/2612.09755v1)** · 主线：VLN · 城市级室外导航 · 在线地图、2DGS 仿真与真实机器人

**问题。** 城市导航常把地图指引、第一视角识别和机器人执行分开测试，难以看到定位偏差与长路线误差如何叠加。

**方法。** CityLoop 用共同策略接口连接在线导航、2D 高斯溅射仿真与实体机器人，并可控注入定位误差。RouteGround 分阶段训练路线理解、视觉定位、指引与视觉冲突处理和整段路线执行。

<div align="center">
<img src="/images/vln/weekly-20261212-cityloop.webp" alt="CityLoop 请求到抵达的城市导航闭环" width="100%" loading="lazy" decoding="async" />
<figcaption>图 1。CityLoop 将请求解析、路线指引、连续执行与抵达反馈接入统一接口。<a href="https://arxiv.org/html/2612.09755v1#S0.F1">论文原图</a></figcaption>
</div>

**证据。** 摘要报告，RouteGround 的关键点决策准确率在定位准确时从 47.6% 升至 78.4%，中等定位误差时从 26.0% 升至 59.0%。完整 2DGS 路线成功率分别为 46.0% 和 32.0%；零样本真机初测为 20 次中的 6 次成功。

**判断。** 城市路线任务把全局地图、街景视觉和执行闭环放在同一评测链条，适合补足室内基准的场景缺口。真机样本仍小，且 2DGS 仿真中等误差下的成功率显示定位鲁棒性仍是瓶颈。

**下一步。** 跟踪。检查代码库是否提供可复用的地图、轨迹与 2DGS 场景，再按路线长度和定位扰动复现实验。

### 2. STEMFly
{: id="stemfly"}

**公里级航线需要把传感器、时间信息和情景记忆一起用。**

**[论文](https://arxiv.org/abs/2612.11683v1)** · 主线：VLN · 公里级室外 UAV 指令导航 · OpenUAV

**问题。** 既有 UAV-VLN 多依赖 RGB 和稀疏关键帧，长距离飞行中容易丢失运动变化与历史地标，也缺少可靠的终止判断。

**方法。** STEMFly 将 IMU、深度等传感信号接入语言提示，按视觉差异选择时间上更有信息量的观测，再用情景记忆核验导航结果与是否抵达。

<div align="center">
<img src="/images/vln/weekly-20261212-stemfly.webp" alt="STEMFly 传感器接地、时序观测与情景记忆流程" width="100%" loading="lazy" decoding="async" />
<figcaption>图 1。STEMFly 组合多传感器提示、时间多样性观测与情景记忆。<a href="https://arxiv.org/html/2612.11683v1#S3.F1">论文原图</a></figcaption>
</div>

**证据。** 论文在 OpenUAV 原始 Test Unseen Object split 报告，成功率绝对提升 7.89 个百分点，SPL 提升 6.32 个百分点，导航误差减少 9.25 米；作者还发布修订后的基准协议并报告一致改进。

**判断。** 该工作把导航尺度从室内房间推到长距离室外航线，并提供新的协议版本以处理标注不一致。UAV 的感知高度、运动约束与地面机器人不同，迁移到城市地面导航前需单独验证。

**下一步。** 跟踪。对照原始与修订协议的测试划分及航线长度，确认增益来自方法而非评测修订。

### 3. LoopVLN
{: id="loopvln"}

**把局部动作交给低层策略后，高层推理可以减少调用。**

**[论文](https://arxiv.org/abs/2612.08956v1)** · 主线：具身 Agentic 导航 · 连续环境指令跟随 · OpenNav-100、R2R-CE、RxR-CE

**问题。** 若同一个高层视觉语言模型既做路线推理又逐步输出原子动作，简单的门口通过也会触发频繁调用，增加延迟与费用。

**方法。** 外层模型分配局部子目标，内层小型 VLA 在连续观测中闭环输出短动作块。运行时监控完成、中断或预算耗尽，再把执行报告交回外层重规划。

<div align="center">
<img src="/images/vln/weekly-20261212-loopvln.webp" alt="LoopVLN 高层推理与低层动作执行双环架构" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。外层 VLM 选择子目标，内层 VLA 闭环执行并把状态报告送回重规划器。<a href="https://arxiv.org/html/2612.08956v1#S3.F2">论文原图</a></figcaption>
</div>

**证据。** OpenNav-100 上成功率为 77.7%，比最强基线高 6.0 个百分点，高层 VLM 调用减少 69.2%，回合中位耗时缩短 8.9 倍。R2R-CE val-unseen 成功率为 74.3%，RxR-CE 零样本成功率为 72.1%；Unitree G1 真机三类场景共 30 次均完成。

**判断。** 分开路线级推理与局部执行可以把调用开销变成可报告指标。论文同时改变了动作执行策略和训练数据，比较不同组件时仍需要消融结果与真实部署时延。

**下一步。** 复现。固定同一高层模型与任务集，分别记录调用数、端到端时延、路径偏离和恢复成功率。

### 4. PRUDENT-Nav
{: id="prudent-nav"}

**核验失败能更新搜索状态，避免智能体重复相信旧候选。**

**[论文](https://arxiv.org/abs/2612.14496v1)** · 主线：具身 Agentic 导航 · 长程 ObjectNav · GOAT-Bench、HM3D

**问题。** 从场景记忆中找到一个看似合理的目标，不代表当前视角能确认物体或任务已完成；失败若不进入记忆，后续搜索容易重复尝试。

**方法。** 验证门控决策环协调候选评估、目标视角定位和抵达核验。拒绝结果会更新候选资格，双视角情景记忆分别保存确认过的请求—停靠对应关系与候选核验记录。

<div align="center">
<img src="/images/vln/weekly-20261212-prudent-nav.webp" alt="PRUDENT-Nav 核验门控决策与情景记忆架构" width="100%" loading="lazy" decoding="async" />
<figcaption>图 3。PRUDENT-Nav 将候选评估、视角定位、抵达核验和失败后的搜索状态更新接入一条闭环。<a href="https://arxiv.org/html/2612.14496v1#S3.F3">论文原图</a></figcaption>
</div>

**证据。** GOAT-Bench 上成功率为 81.65%，SPL 为 55.50%；在更严格的 0.25 米成功条件下，论文报告相对最佳对照的成功率和 SPL 分别提升 13.89% 和 10.67%。HM3D-v2 与 HM3D-OVON 上成功率分别为 81.10% 和 63.35%。

**判断。** 结果支持把失败核验作为后续探索的状态更新。增益来自验证、情景记忆和成本感知探索多个组件，仍应通过消融区分各自贡献。

**下一步。** 复现。单独关闭失败反馈、记忆与成本项，统计重复候选率、探索距离和任务成功率。

## 三、也值得一看
{: id="also-worth"}

### 开放数据、基准与仿真环境
{: id="open-data"}

- **FireNav。** 室内火灾搜救基准提供 36 个场景、1,623 个 ObjectNav 与 PersonNav 回合，论文明确提供数据、代码和演示。[项目与下载入口](https://firenav.github.io/)
- **CityLoop。** 城市级导航沙盒提供在线地图、2DGS 模拟与真机共用的策略接口，代码已公开；论文未明确说明完整地图/轨迹数据是否可下载。[代码库](https://github.com/lalayang123456-ctrl/cityloop)
- **OpenUAV / STEMFly。** 室外长距离 UAV-VLN 基准提供修订评测协议，作者代码库已公开。[项目与协议](https://github.com/iLearn-Lab/NeurIPS26-STEMFly)
- **Robot Daily Exam。** RUA 连续工作基准覆盖 6 种场所、每种连续 10 个工作日，测试跨日记忆与自我改进，代码仓库公开。[项目与基准](https://github.com/tapeo-ai/robot-daily-exam)

### Robot Use Agent 动向
{: id="rua-developments"}

- **低延迟与动作表示。** [PyRUA-Coder](https://arxiv.org/abs/2612.17172v1) 以代码表达动作并报告单轮约 1 秒推理，[Unified-RUA](https://arxiv.org/abs/2612.16356v1) 将连续轨迹与工具调用合并输出，[FlashRUA](https://arxiv.org/abs/2612.13580v3) 使用可抢占动作队列，[SpecRUA](https://arxiv.org/abs/2612.14929v1) 在推理与机器人执行期间并行准备工具调用。
- **RUAcc-3D。** 芯片与 harness 协同设计聚焦解码瓶颈，摘要报告 RoboDojo 与 LIBERO-Pro 的任务时延改善。[论文](https://arxiv.org/abs/2612.11103v1)
- **LoNG。** 人形机器人把步态、注视与导航合到单一策略，仿真粗糙地形目标到达率为 80.9%，并在真机到达 20 米外目标。[论文](https://arxiv.org/abs/2612.15247v1)
- **SpatialRT。** 与 SpatialWorld 配套的仿真系统声称支持城市级室内外连续场景，论文报告大规模并行速度提升，适合作为室外具身训练基础设施候选。[论文](https://arxiv.org/abs/2612.14607v2)

## 四、趋势与行动
{: id="trends-and-actions"}

**趋势**

- CityLoop 与 STEMFly 分别把评测推进到城市整段路线与公里级航线，室外导航的关键证据开始包含定位扰动、长程成功率与实机运行。
- LoopVLN 与 PRUDENT-Nav 都把执行反馈送回高层规划。前者优化动作回路的调用与时延，后者关注抵达核验失败后的搜索状态更新。
- RUA 多篇工作集中处理动作输出与运行时延。队列执行、轨迹 token 和工具调用并行的共同问题，是如何在加速时保持物理状态变化后的安全核验。

**研究空白**

- 当前城市级和公里级室外导航结果来自不同任务与平台。尚缺可复用的地面机器人城市/乡村长路线数据、定位扰动协议和统一的路径完成度指标。

**下一步**

- **高 · 数据核查** 下载并复现 FireNav 与 OpenUAV 的数据和协议，记录许可、场景覆盖、路线长度及训练/测试划分。
- **高 · 评测** 为地面机器人设计城市与乡村长路线测试，统一报告成功率、路线偏差、定位扰动和端到端时延。
- **中 · 机制迁移** 将 LoopVLN 的局部动作队列和 PRUDENT-Nav 的失败候选冷却接入同一导航 harness，分别测量调用数与重复搜索率。
- **中 · 跟踪** 对 PyRUA-Coder、Unified-RUA 和 FlashRUA 记录单步推理、闭环时延和动作中断后的恢复能力，再判断哪些机制适合移动导航。

## 五、全部工作索引
{: id="full-index"}

按 VLN、具身 Agentic 导航、Robot Use Agent、操作类工作和其他方向浏览本期独立工作。

<details markdown="1">
<summary>VLN、ObjectNav 与其他导航 · 32 篇</summary>

- [Risk-Constrained RL](https://arxiv.org/abs/2612.07728v1)
- [EgoNavFlow](https://arxiv.org/abs/2612.07645v1)
- [How Far Can We Compress?](https://arxiv.org/abs/2612.06975v1)
- [Tracing AI-Assisted Codes to Multim…](https://arxiv.org/abs/2612.07051v1)
- [SpatialNav](https://arxiv.org/abs/2612.08660v1)
- [TRACE-J](https://arxiv.org/abs/2612.08977v1)
- [AeroPilot](https://arxiv.org/abs/2612.09613v1)
- [Infrastructure-Independent Nav Stack](https://arxiv.org/abs/2612.09286v1)
- [HumanWay](https://arxiv.org/abs/2612.09913v1)
- [ACUC-FM](https://arxiv.org/abs/2612.11458v1)
- [Camera-Agnostic Robot Navigation vi…](https://arxiv.org/abs/2612.10789v1)
- [FireNav](https://arxiv.org/abs/2612.12106v2)
- [GEAR-Nav](https://arxiv.org/abs/2612.11564v1)
- [GUAVA](https://arxiv.org/abs/2612.10961v1)
- [PAGen](https://arxiv.org/abs/2612.10313v1)
- [STEMFly](#stemfly)
- [AeroWAM](https://arxiv.org/abs/2612.12981v1)
- [HU2NUT](https://arxiv.org/abs/2612.12609v1)
- [Height-Aware World Modeling for Con…](https://arxiv.org/abs/2612.13264v1)
- [MOCNav](https://arxiv.org/abs/2612.12386v1)
- [ParticleNavigation](https://arxiv.org/abs/2612.12269v1)
- [FAWN](https://arxiv.org/abs/2612.14854v1)
- [GromBorg](https://arxiv.org/abs/2612.14641v1)
- [Improving Obstacle Avoidance in NoMaD](https://arxiv.org/abs/2612.14329v1)
- [LoNG](https://arxiv.org/abs/2612.15247v1)
- [Predictive Initialization of Finite…](https://arxiv.org/abs/2612.15300v1)
- [SpatialRT](https://arxiv.org/abs/2612.14607v2)
- [Wait and Go](https://arxiv.org/abs/2612.14572v1)
- [Adaptive Fast-Slow UAV Navigation w…](https://arxiv.org/abs/2612.16456v1)
- [Interactive Navigation for Open-Voc…](https://arxiv.org/abs/2612.16268v1)
- [Learning Vacancy Flow Fields for Cl…](https://arxiv.org/abs/2612.16977v1)
- [SOPAN](https://arxiv.org/abs/2612.16723v1)

</details>

<details markdown="1">
<summary>具身 Agentic 导航 · 6 篇</summary>

- [EleNav](https://arxiv.org/abs/2612.07016v1)
- [LoopVLN](#loopvln)
- [CityLoop](#cityloop)
- [NeuroSafeNav](https://arxiv.org/abs/2612.10030v1)
- [NavRelay](https://arxiv.org/abs/2612.10984v1)
- [PRUDENT-Nav](#prudent-nav)

</details>

<details markdown="1">
<summary>Robot Use Agent 与其他具身 Agent · 26 篇</summary>

- [Cléo](https://arxiv.org/abs/2612.07934v1)
- [Harnessing MLLMs through Stateful A…](https://arxiv.org/abs/2612.07823v2)
- [SpecMotion](https://arxiv.org/abs/2612.06860v1)
- [What Carries Forward After Failure?…](https://arxiv.org/abs/2612.08379v1)
- [ESM-VLA](https://arxiv.org/abs/2612.08651v1)
- [Remember Where It Was](https://arxiv.org/abs/2612.08462v1)
- [SEER](https://arxiv.org/abs/2612.09158v1)
- [Decoupling Spatial Memory in Naviga…](https://arxiv.org/abs/2612.09794v1)
- [CrossSeg3D](https://arxiv.org/abs/2612.10305v1)
- [HALO](https://arxiv.org/abs/2612.10967v1)
- [Listen, Speak, and Move](https://arxiv.org/abs/2612.12202v1)
- [RUAcc-3D](https://arxiv.org/abs/2612.11103v1)
- [FlashRUA](https://arxiv.org/abs/2612.13580v3)
- [From Prompt Engineering to Context…](https://arxiv.org/abs/2612.12444v1)
- [RAEM](https://arxiv.org/abs/2612.12668v1)
- [UpBeat](https://arxiv.org/abs/2612.12298v1)
- [Adaptive Sensing for Cooperative Mu…](https://arxiv.org/abs/2612.14359v1)
- [Loss Goes Down, the Robot Picks the…](https://arxiv.org/abs/2612.14682v1)
- [Phycoder](https://arxiv.org/abs/2612.15470v1)
- [Robot Daily Exam](https://arxiv.org/abs/2612.15352v1)
- [SpecRUA](https://arxiv.org/abs/2612.14929v1)
- [Preserving Open-Vocabulary Semantic…](https://arxiv.org/abs/2612.16873v1)
- [PyRUA-Coder 1.0](https://arxiv.org/abs/2612.17172v1)
- [Spatially-Grounded Lifelong Memory…](https://arxiv.org/abs/2612.16165v1)
- [Training-Free Agent-Object Interact…](https://arxiv.org/abs/2612.16660v1)
- [Unified-RUA](https://arxiv.org/abs/2612.16356v1)

</details>

<details markdown="1">
<summary>VLA 与机器人操作 · 123 篇</summary>

- [AM-TEC](https://arxiv.org/abs/2612.07450v1)
- [Clutch](https://arxiv.org/abs/2612.06901v1)
- [CoRGI](https://arxiv.org/abs/2612.06850v1)
- [Denoising Predictive Coding](https://arxiv.org/abs/2612.07941v1)
- [DrillMem](https://arxiv.org/abs/2612.06747v1)
- [EgoHome](https://arxiv.org/abs/2612.08218v1)
- [From Expert Paths to Task Failure](https://arxiv.org/abs/2612.07000v1)
- [From a Few Demos to the Whole Table](https://arxiv.org/abs/2612.08215v1)
- [GRACE-VLA](https://arxiv.org/abs/2612.06802v2)
- [LiteVA](https://arxiv.org/abs/2612.07734v1)
- [Rigid 3D Object Alignment](https://arxiv.org/abs/2612.08181v1)
- [Sight-RLT](https://arxiv.org/abs/2612.07033v2)
- [TRACE](https://arxiv.org/abs/2612.06941v1)
- [TempoLAM](https://arxiv.org/abs/2612.07906v1)
- [DETOX](https://arxiv.org/abs/2612.08621v1)
- [DemoShift-Bench](https://arxiv.org/abs/2612.08887v1)
- [EdgeWAM](https://arxiv.org/abs/2612.08581v2)
- [GrowMoE](https://arxiv.org/abs/2612.08445v1)
- [Mixed-Initiative Hierarchical Robot…](https://arxiv.org/abs/2612.08595v1)
- [One Look Is All You Need](https://arxiv.org/abs/2612.08663v1)
- [PowerVLA](https://arxiv.org/abs/2612.09076v1)
- [RoVLA](https://arxiv.org/abs/2612.08606v1)
- [RoboMOPD](https://arxiv.org/abs/2612.09185v1)
- [System 0.5](https://arxiv.org/abs/2612.08624v1)
- [THING](https://arxiv.org/abs/2612.09138v1)
- [TopoDex](https://arxiv.org/abs/2612.08770v1)
- [BO-VLA](https://arxiv.org/abs/2612.09814v1)
- [Between Policy and Controller](https://arxiv.org/abs/2612.09961v1)
- [BranchBenchV2 for Agentic Data Work…](https://arxiv.org/abs/2612.09305v1)
- [Closing the Replay-Policy Loop](https://arxiv.org/abs/2612.09383v1)
- [ConAct](https://arxiv.org/abs/2612.09925v1)
- [Credit Where Credit Is Due](https://arxiv.org/abs/2612.09598v1)
- [Fully autonomous long-horizon robot…](https://arxiv.org/abs/2612.09684v1)
- [PhysicalHarm](https://arxiv.org/abs/2612.10080v1)
- [Robo3DSG](https://arxiv.org/abs/2612.09378v1)
- [RoboShadow](https://arxiv.org/abs/2612.09980v1)
- [TouchWAM](https://arxiv.org/abs/2612.09653v1)
- [ActionTTT](https://arxiv.org/abs/2612.11112v1)
- [AnyContrast](https://arxiv.org/abs/2612.11604v1)
- [AnyWM](https://arxiv.org/abs/2612.11135v1)
- [Behavior-Aligned Embodied Visual Re…](https://arxiv.org/abs/2612.10315v1)
- [Bridge-WAM](https://arxiv.org/abs/2612.10340v1)
- [Compositional Scene-Task Transfer f…](https://arxiv.org/abs/2612.10306v1)
- [DiscoFlow](https://arxiv.org/abs/2612.10500v1)
- [End-Edge-Cloud Split Computing for…](https://arxiv.org/abs/2612.10434v1)
- [From Hesitation to Decision](https://arxiv.org/abs/2612.11385v1)
- [Fully On-Board](https://arxiv.org/abs/2612.12066v1)
- [Game Agents Are Zero-Shot Robot Agents](https://arxiv.org/abs/2612.10228v1)
- [Humanoid World](https://arxiv.org/abs/2612.11498v1)
- [KPE-AC](https://arxiv.org/abs/2612.10401v1)
- [Patch, Don't Retrain](https://arxiv.org/abs/2612.10458v1)
- [PhysQuant](https://arxiv.org/abs/2612.11964v1)
- [RoboCodeVerse](https://arxiv.org/abs/2612.10470v2)
- [Sisyphus Never Stops](https://arxiv.org/abs/2612.10240v1)
- [SpaVLA](https://arxiv.org/abs/2612.11628v2)
- [VM-VLA](https://arxiv.org/abs/2612.10381v1)
- [W-MoE](https://arxiv.org/abs/2612.11015v1)
- [WorldBind](https://arxiv.org/abs/2612.10297v1)
- [WrenchVLA](https://arxiv.org/abs/2612.12116v1)
- [Agentic Progress Estimation for Rob…](https://arxiv.org/abs/2612.13848v1)
- [Asking Only When Necessary](https://arxiv.org/abs/2612.14004v1)
- [Bridging the Near-Field Blind Spot](https://arxiv.org/abs/2612.12606v1)
- [CoEvoDAgger](https://arxiv.org/abs/2612.13474v1)
- [Controlling Robot Behavior at Infer…](https://arxiv.org/abs/2612.13645v1)
- [Embodied Veto for Vision-Language-A…](https://arxiv.org/abs/2612.12911v1)
- [GPS-VLA](https://arxiv.org/abs/2612.14078v1)
- [GraphGit](https://arxiv.org/abs/2612.13192v1)
- [Knowing Where It Matters](https://arxiv.org/abs/2612.13296v1)
- [Locking and Unlocking Modules](https://arxiv.org/abs/2612.14069v1)
- [Never Stop Learning](https://arxiv.org/abs/2612.12304v1)
- [Observation-Guided Coordination of…](https://arxiv.org/abs/2612.12633v1)
- [PhaseTex](https://arxiv.org/abs/2612.12638v1)
- [PhysGuide](https://arxiv.org/abs/2612.13239v1)
- [PreFlight](https://arxiv.org/abs/2612.12919v1)
- [PrototypeBench](https://arxiv.org/abs/2612.13404v1)
- [ProxyPilot](https://arxiv.org/abs/2612.12375v1)
- [Ranking Is Not Deciding](https://arxiv.org/abs/2612.13815v1)
- [RoboAct-WorldVLA](https://arxiv.org/abs/2612.12818v1)
- [Structured Experience Distillation…](https://arxiv.org/abs/2612.12927v1)
- [Task-Level Compute Energy of Asynch…](https://arxiv.org/abs/2612.12567v1)
- [VAGA](https://arxiv.org/abs/2612.13611v1)
- [VLA-HIL](https://arxiv.org/abs/2612.13613v1)
- [WorldAA](https://arxiv.org/abs/2612.13258v1)
- [vla-hip](https://arxiv.org/abs/2612.13120v2)
- [Bind-and-Reconstruct Post-Training…](https://arxiv.org/abs/2612.14355v1)
- [Dynamics-Supervised Continuous Acti…](https://arxiv.org/abs/2612.14443v1)
- [EXSM](https://arxiv.org/abs/2612.14455v2)
- [Efficient Real-World RL Post-Traini…](https://arxiv.org/abs/2612.15351v1)
- [FairACT](https://arxiv.org/abs/2612.14847v1)
- [FlashVLA](https://arxiv.org/abs/2612.14717v1)
- [FoosBench](https://arxiv.org/abs/2612.15836v1)
- [Gaia-VLA](https://arxiv.org/abs/2612.14139v1)
- [GeoAct](https://arxiv.org/abs/2612.14599v1)
- [GeoAuto](https://arxiv.org/abs/2612.15210v1)
- [Hybrid Episodic-Recurrent Memory-Au…](https://arxiv.org/abs/2612.14495v1)
- [MobileRUA](https://arxiv.org/abs/2612.14377v1)
- [PRESAGE](https://arxiv.org/abs/2612.14886v1)
- [Physical-Action Distillation](https://arxiv.org/abs/2612.14407v1)
- [RayWrist](https://arxiv.org/abs/2612.14342v1)
- [RoboLive](https://arxiv.org/abs/2612.15093v1)
- [RoboMemo](https://arxiv.org/abs/2612.14388v1)
- [Showing Its Hand](https://arxiv.org/abs/2612.15873v1)
- [Steer-S1](https://arxiv.org/abs/2612.15277v1)
- [Steering Frozen Vision-Language-Act…](https://arxiv.org/abs/2612.14234v1)
- [ViewLA](https://arxiv.org/abs/2612.14488v1)
- [WorldScape 3.0](https://arxiv.org/abs/2612.15307v1)
- [Brain-VPA](https://arxiv.org/abs/2612.16461v1)
- [DexReach](https://arxiv.org/abs/2612.17331v1)
- [DoS-VLA](https://arxiv.org/abs/2612.17024v1)
- [Edge-Expert VLA](https://arxiv.org/abs/2612.15996v1)
- [FedVLA](https://arxiv.org/abs/2612.16070v1)
- [FocalRoute](https://arxiv.org/abs/2612.16444v1)
- [From My Robot to Yours](https://arxiv.org/abs/2612.17072v1)
- [GeoRefiner](https://arxiv.org/abs/2612.16438v1)
- [How Far Next](https://arxiv.org/abs/2612.16123v1)
- [Learn, Then Edit](https://arxiv.org/abs/2612.16706v1)
- [MiDiVLA](https://arxiv.org/abs/2612.16918v1)
- [PhAIL](https://arxiv.org/abs/2612.16633v1)
- [REUSE](https://arxiv.org/abs/2612.16579v1)
- [Real-Time VLAs with World Model For…](https://arxiv.org/abs/2612.17132v1)
- [SAVER](https://arxiv.org/abs/2612.16278v1)
- [Visual State-Attention Stagnation f…](https://arxiv.org/abs/2612.16143v1)
- [Warp Your View, Rethink Your Action](https://arxiv.org/abs/2612.17206v1)

</details>

<details markdown="1">
<summary>自动驾驶与其他 · 9 篇</summary>

- [Room-Mapping Robot](https://arxiv.org/abs/2612.08579v1)
- [SwarmEQA](https://arxiv.org/abs/2612.08833v1)
- [A Differentiable Algebraic Connecti…](https://arxiv.org/abs/2612.09600v1)
- [Decentralized Planning-Coordination…](https://arxiv.org/abs/2612.11549v1)
- [Glance to Update, One Pass to Decide](https://arxiv.org/abs/2612.12009v1)
- [Rethinking LLM-based Web Vulnerabil…](https://arxiv.org/abs/2612.13578v1)
- [Chord](https://arxiv.org/abs/2612.15166v1)
- [Follow the BEEP](https://arxiv.org/abs/2612.14252v1)
- [InteractVLA](https://arxiv.org/abs/2612.14504v1)

</details>
