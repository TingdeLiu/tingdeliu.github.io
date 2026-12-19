---
layout: post
lang: zh-CN
translation_id: vln-weekly-2026-12-19
title: "具身导航周报 · 第 18 期"
date: 2026-12-19
last_modified_at: 2026-12-19
issue_number: 18
period_start: 2026-12-12
period_end: 2026-12-18
permalink: /vln-weekly-2026-12-19/
tags: [VLN, VLA, Embodied Navigation, Weekly Digest, arXiv]
categories: weekly
comments: true
author: Tingde Liu
toc: true
excerpt: "TERN 与 ATHENA 用极简免训练工具将 R2R-CE 推至 86%–88%，Nav-RUA 引入 MCP 与 SQLite 持久场景图集统一四类室内导航。RAC-Nav 与 HeadFreeVLN 则直面实时人流与物理底盘碰撞差距。"
---

> **本期数字**：168 项独立工作 · 主线：VLN 33 篇 / 具身 Agentic 导航 8 篇 · 其他方向 127 篇 · 公众号 0 条

## 一、本期要点
{: id="key-points"}

- **极简免训练导航 Agent 将 R2R-CE 推升至 86%–88%。** TERN 与 ATHENA 用极简感知/移动工具把前沿 VLM 直接接入连续导航，同时揭示评测配置差异可达 12 个百分点。[TERN](#tern) · [ATHENA](#athena)
- **实时人群与物理底盘暴露静默仿真盲区。** RAC-Nav 显示放开实时时钟后安全到达率骤降，而 HeadFreeVLN 通过中途绕障与虚拟航向将真机无碰撞成功率从 0% 提至 80%。[RAC-Nav](#rac-nav) · [HeadFreeVLN](#headfreevln)
- **导航 RUA 开始走向跨任务持久记忆。** Nav-RUA 将建图、回忆、ObjectNav 与 VLN 统一到同一 MCP 工具服务与 SQLite 持久场景图集，跨回合复用空间记忆。[Nav-RUA](#nav-rua)
- **RUA 本周集中攻坚毫秒级执行与在线监控。** SPAR、Lento 1.0、StreamRUA 将推理时延压向亚秒级，Glancer 提供 29 ms 完成/失败在线判别，为长程导航提供可迁移运行时组件。

## 二、精读
{: id="deep-reads"}

### 1. RAC-Nav
{: id="rac-nav"}

**实时人群与空间合规约束会击穿静态到达率。**

**[论文](https://arxiv.org/abs/2612.28726v1)** · 主线：VLN · 室内/室外/过渡场景社交导航 · RAC-NavBench（PointGoal / VLN）

**问题。** 现有导航评测多只看目标到达率且在模型推理时暂停仿真，掩盖了真实人流中等待决策导致的碰撞与违规通行。

**方法。** RAC-NavBench 在 UnrealZoo 构建 32 个室内、室外与混合场景（15.8 km、三档人流），同步评测到达、避人与合规。免训练层 RAC-Harness 结合异步航点缓冲与 10 Hz 预测护栏，在云端推理间保持安全移动。

<div align="center">
<img src="/images/vln/weekly-20261219-rac-nav.webp" alt="RAC-Nav 室内室外社交导航基准与实时安全护栏效果" width="100%" loading="lazy" decoding="async" />
<figcaption>图 1。RAC-NavBench 覆盖 32 个室内外动态场景，RAC-Harness 在实时时钟下大幅拉升安全到达率。<a href="https://arxiv.org/pdf/2612.28726v1#page=1">论文原图</a></figcaption>
</div>

**证据。** 配对子集上，前沿 LLM 加局部规划器在中度人流达 78.1% PointGoal / 61.7% VLN 到达率，但无碰撞安全到达率（SafeSR）仅 21.1% / 12.5%。阻塞执行下 GPT-6.2 Astra 的 SafeSR 从暂停时 17.2% 跌至实时 6.3%；接入 RAC-Harness 后升 5.2 倍至 32.8%（VLN 28.1%，追平人类），并部署至四足与人形真机。

**判断。** 该工作把室外/过渡场景、空间合规和墙钟延迟纳入同一闭环，对地面部署极具警示意义。但真机部分摘要未给出定量样本数与碰撞率，仍需看完整实验细节。

**下一步。** 跟踪。关注论文发表后释放的基准配置与 10 Hz 预测护栏代码，在城市与校园室外路线复现实时时钟对照。

### 2. HeadFreeVLN
{: id="headfreevln"}

**合成中途绕障与虚拟航向显著缩小全景 VLN 真机碰撞差距。**

**[论文](https://arxiv.org/abs/2612.18017v1)** · 主线：VLN · 连续环境全景 VLN 与真机避障 · R2R-CE、RxR-CE

**问题。** 全景 VLN 策略在静态仿真精度高，但训练数据缺乏中途突发障碍绕行，且真机原地旋转在执行噪声下极易漂移撞墙。

**方法。** 论文在导航网格上程序化放置中途障碍，合成历史一致的绕障轨迹对策略做轻量后训练；部署时引入虚拟航向（VH）接口，通过循环平移 360° 全景图将策略朝向与底盘偏航解耦，实现零旋转直线移动。

<div align="center">
<img src="/images/vln/weekly-20261219-headfreevln.webp" alt="HeadFreeVLN 几何绕障后训练与虚拟航向解耦架构" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。左侧基于导航网格合成中途绕障监督，右侧用虚拟航向平移全景图消除底盘原地旋转。<a href="https://arxiv.org/html/2612.18017v1#S3.F2">论文原图</a></figcaption>
</div>

**证据。** 在未见障碍测试中，后训练将无碰撞成功率（CFS）从 39.6% 提至 60.6%；有执行噪声时，VH 相比底盘旋转将 CFS 提升 11.0 个百分点，并将噪声 R2R-CE 与 RxR-CE 的撞墙步数分别减少 58% 和 56%。四轮转向真机上 CFS 从 0% 升至 80%，车身旋转减少 97.0%。

**判断。** 不改模型结构即显著改善物理避障与执行漂移，工程性价比很高。但虚拟航向依赖全向或四轮转向底盘及 360° 感知，迁移到差速轮与单目平台会受运动学约束。

**下一步。** 复现。评估其中途绕障数据合成管线在常见差速底盘上的增益，并核对无障碍标准 R2R-CE 是否存在精度回退。

### 3. TERN
{: id="tern"}

**图像选点加几何执行让单 VLM 在 R2R-CE 达到 87.8%。**

**[论文](https://arxiv.org/abs/2612.18284v2)** · 主线：具身 Agentic 导航 · 免训练连续环境指令导航 · R2R-CE、RxR-CE

**问题。** 免训练 Agentic 导航常需频繁交互把语义决策翻译为低层动作，既消耗大量上下文 token，又依赖额外的检测、分割或航点预测网络。

**方法。** TERN 将语义推理与几何执行彻底解耦：单个通用 VLM 通过四视角观测（observe4）一次获取环视语境，直接在图像像素上指定可见目的地（goto_pixel）；低层执行器结合深度与代价地图以 A* 走出长段路径，VLM 只掌控观测时机、选点、微调与停止。

<div align="center">
<img src="/images/vln/weekly-20261219-tern.webp" alt="TERN 多视角图像选点工具与交互调用对比" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。TERN 用四视角观测与像素选点驱动 A* 长步移动，大幅压缩模型调用次数。<a href="https://arxiv.org/html/2612.18284v2#S3.F2">论文原图</a></figcaption>
</div>

**证据。** 在完整 R2R-CE 与 RxR-CE val-unseen 上，TERN 分别取得 87.8% 和 93.9% 成功率，超过最强基线 6.3 与 3.5 个百分点。在 R2R-CE rand100 控制消融中，完整工具接口将成功率从 77% 升至 88%，同时将工具调用减少 62%、输入 token 减少 43%。

**判断。** 该结果说明前沿 VLM 的视觉空间定位已足以绕过专用航点预测器，且“少调用、长步走”在连续仿真中效率极高。但其完全依赖精确深度与几何建图，尚未验证动态障碍与真机噪声。

**下一步。** 精读。核查论文使用的底座模型、调用耗时及真实路径效率（SPL），对比其与端到端训练策略的时延成本。

### 4. ATHENA
{: id="athena"}

**极简双工具 harness 横扫六基准，并证实评测配置影响巨大。**

**[论文](https://arxiv.org/abs/2612.27944v1)** · 主线：具身 Agentic 导航 · 多任务通用导航 harness · R2R-CE 等 6 基准

**问题。** 现有 Agentic 导航框架常为单一任务硬编码固定工作流或专用模块，难以在指令跟随、寻物与图像目标导航间通用，且附加模块的实际收益缺乏严格消融。

**方法。** ATHENA 设计了任务无关的极简 harness，仅在深度自动构建的俯视地图上提供感知与移动两类工具，由 VLM 自主决定何时环视/检测、何时用高层工具移动以及何时执行原语动作，不加固定流程编排。

<div align="center">
<img src="/images/vln/weekly-20261219-athena.webp" alt="ATHENA 任务无关双工具导航 harness 总览" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。ATHENA 用同一套感知与移动工具在俯视地图上统一处理指令、目标物体、图像与多目标导航。<a href="https://arxiv.org/html/2612.27944v1#S1.F2">论文原图</a></figcaption>
</div>

**证据。** 无需额外训练，ATHENA 在四类任务、六个基准上均优于既往带真实移动的 Agentic harness，搭配 GPT-6-Astra 在 R2R-CE 达到 86.0% 成功率，并部署到 Unitree G1 完成多房间探索。分析表明：仅评测配置差异就能让成功率波动 12 个百分点；物体搜索的主瓶颈在感知而非移动；增加停止核验或回溯未带来一致增益。

**判断。** 对社区最有价值的不仅是 86.0% 的成绩，更是“评测口径差 12 个点”与“额外编排组件未必有效”的实证反例。真机部分摘要未提供量化成功率，部署稳定性待进一步核查。

**下一步。** 复现。对照论文代码核实 R2R-CE 的评测配置差异，作为后续评测自家导航 harness 的统一对照基线。

### 5. Nav-RUA
{: id="nav-rua"}

**用 MCP 工具服务与 SQLite 持久场景图集统一四类室内导航。**

**[论文](https://arxiv.org/abs/2612.20497v1)** · 主线：具身 Agentic 导航 · 跨任务持久化室内导航 · R2R-CE、MP3D ObjectNav

**问题。** 家庭服务机器人需连续处理建图、回忆旧物体、搜寻新目标与指令导航，但现有导航管线多按任务隔离且跨回合清空地图，空间经验无法复用。

**方法。** Nav-RUA 用单个冻结 VLM（DeepSeek-V4.1-Flash）与统一 MCP 工具服务，将空间记忆存入 SQLite 持久场景图集：并行维护度量-拓扑层（占据栅格与 GVD 前沿）及异步 VLM 标注的 4D 哈希 RGB-D 关键帧层。

<div align="center">
<img src="/images/vln/weekly-20261219-nav-rua.webp" alt="Nav-RUA 统一 MCP 工具服务与持久场景图集架构" width="100%" loading="lazy" decoding="async" />
<figcaption>图 1。冻结 VLM 经统一 harness 与 MCP 工具层访问 SQLite 持久场景图集，实现四类任务记忆复用。<a href="https://arxiv.org/html/2612.20497v1#S0.F1">论文原图</a></figcaption>
</div>

**证据。** 每回合清图零样本评测下，同一 harness 在 R2R-CE OpenNav-100 达 63.0% SR / 40.2 SPL（NE 3.84 m），在 100 条 MP3D ObjectNav 子集达 58.0% SR / 24.8 SPL。连续 ObjectNav 中，系统在全部 89 个含图回合查询图集，81 回合调取了关键帧。

**判断。** 把 MCP 协议与可重载 SQLite 场景库引入导航 RUA 非常贴近真实家庭长期服役形态。但其 R2R-CE 与 ObjectNav 均为百条子集且仅在仿真评测，与全量基线不可直接对比。

**下一步。** 精读。审阅其开源代码中的 MCP 工具契约与异步关键帧索引设计，评估向室外或动态场景扩展的可行性。

## 三、也值得一看
{: id="also-worth"}

### 开放数据、基准与仿真环境
{: id="open-data"}

- **RAC-NavBench。** 32 个室内/室外/过渡场景、15.8 km 路线与三档动态人群；项目页已列代码与数据入口，论文称发表时完整发布。[项目页](https://rac-nav.github.io/)
- **CoEgoGuide。** 欧洲三城 9.79 小时、20.7 km 室外真实导盲犬数据集（四足+人类胸前手机双视角），含 CoEgoNav 与 CoEgoQA。[项目页](https://ruipingl.github.io/CoEgoGuide/)
- **NavMoments。** 开放世界步级导航基准，含超 1 万题与 2 万帧带可通行性/遮挡分层掩码的真景帧，揭示 16 个 VLM 推理需 6–110 秒。[论文](https://arxiv.org/abs/2612.25045v1)
- **IndoorUAV-v2 / Nav2Manip-Bench。** 前者构建 10,000 个 2DGS 室内场景与 270 万 UAV-VLN 任务（计划开源，[项目页](https://valyentinee.github.io/IndoorUAV-v2/)）；后者构建跨房间导航到物理抓取 VLNM 基准（计划开源）。
- **Alpaca / CapabilityBench / RUABench。** Alpaca 开源社交导航移动平台硬件与 ROS 2 栈（[项目页](https://alpacarobot2026.github.io)）；CapabilityBench 公开 23 个跨天持久生活场景（[代码库](https://github.com/CognitiveAISystems/CapabilityBench)）；RUABench 绑定墙钟时延评测实时操作（[项目页](https://ruabench.github.io/)）。

### 导航亮点与 Robot Use Agent 动向
{: id="rua-developments"}

- **LoopNav。** 终身目标导航闭环全局空间记忆，在 OGN/OVON/GOAT-Bench 最高提点 13.5 个百分点，震荡失败降至 7.8%，真机 63/75 成功。[论文](https://arxiv.org/abs/2612.28129v1)
- **导航 Agent 审计与多机协作。** [starRoboEval](https://arxiv.org/abs/2612.17522v1) 测得无定制 GPT-6-Astra 在 VLN-CE 达 84.2%（314/373），其余多数基准骤降；[RAMP](https://arxiv.org/abs/2612.25795v1) 用风险记忆将违规清零；[FRAME](https://arxiv.org/abs/2612.22655v1) 让边缘 4B 模型在协作搜索超越 32B 基线。
- **判别式规划与潜空间世界模型。** [DiscVLN](https://arxiv.org/abs/2612.22428v1) 单次前向评分 121 条动作块（R2R-CE 55.8% / RxR-CE 52.6%）；[LARO](https://arxiv.org/abs/2612.26008v1) 实现 10 Hz 板载图目标导航；SCOUT 用 5 Hz 感知间隙门槛检验边缘检测器部署。
- **RUA 亚秒级实时运行时。** [SPAR](https://arxiv.org/abs/2612.22941v1) 将 9B 原生 RUA 压至 92 ms/步（>10 Hz），[Lento 1.0](https://arxiv.org/abs/2612.18627v2) 以极简完备接口做到 0.89 s 真机时延，[StreamRUA](https://arxiv.org/abs/2612.26902v1) 通过提交时 3D 校验将重规划中断延迟从 8.09 s 降至 0.41 s。
- **RUA 在线监控与无人值守演化。** [Glancer](https://arxiv.org/abs/2612.24607v1) 以 4B 模型做到 29 ms 完成/失败双判别，ReSET 做顺序变点早警；[COHERE](https://arxiv.org/abs/2612.27471v1) 实现 200+ 机器人小时无人值守演化，这些高频监控与异步反思可直接迁移到导航 Agent。

## 四、趋势与行动
{: id="trends-and-actions"}

**趋势**

- **免训练极简 Agentic 导航正在重塑 VLN 上限。** [TERN](#tern)、[ATHENA](#athena) 与 starRoboEval 共同表明，前沿 VLM 只需极简感知与几何移动工具即可在 R2R-CE 达 84%–88%，重型专用管线与复杂提示工程的边际收益正在收窄。
- **“墙钟时延 + 动态实体”成为检验真部署能力的分水岭。** [RAC-Nav](#rac-nav)、NavMoments、RUABench 与 StreamRUA 从不同角度证明，暂停仿真的离线分数无法预测真实世界表现，高频低层护栏与异步流式执行正在成为标配。
- **持久空间记忆与在线轻量判别器开始合流。** [Nav-RUA](#nav-rua)、LoopNav、RAMP 与 Glancer 显示，长程具身 Agent 正在把“可检索记忆”和“20–30 ms 级状态/异常监控”拆分为独立常驻服务，而非全部塞进慢思考主模型。

**研究空白**

- **极简 Agentic 导航尚未经受动态人群与真实墙钟时延的双重压力测试。** TERN 与 ATHENA 在静态室内 R2R-CE 刷新高分，但在 RAC-Nav 这类室外动态人流与实机延迟约束下，长步长 A* 与多秒云端调用能否安全闭环仍缺乏直接数据。
- **跨评测口径对齐缺失。** ATHENA 指出仅配置细节就造成 12 个百分点波动，而 Nav-RUA、TERN 与 starRoboEval 分别采用 OpenNav-100、rand100/全量与 373 路线子集，社区亟需统一协议与成本口径。

**下一步**

- **高 · 评测对齐** 复现 [ATHENA](#athena) 与 starRoboEval 的 R2R-CE 配置脚本，建立固定子集、墙钟时延、调用次数与碰撞率并报的本地评测模板。
- **高 · 机制迁移** 参考 [RAC-Nav](#rac-nav) 的 10 Hz 预测护栏与 Glancer 的高速状态判别器，为现有双系统 VLN 加入推理期间的局部避障与异常中断层。
- **中 · 架构参考** 研读 [Nav-RUA](#nav-rua) 的 MCP 工具接口与 SQLite 场景图集代码，评估将其改造为支持跨会话多房间检索的地面导航底座。
- **中 · 数据跟踪** 跟进 RAC-NavBench 与 CoEgoGuide 的完整数据释放，优先用于补充室外城市、人机混行及非静态遮挡场景测试。

## 五、全部工作索引
{: id="full-index"}

以下按 VLN、具身 Agentic 导航、Robot Use Agent、VLA 操作与其他方向收录本期全部 168 项独立工作（精读论文以锚点回链）。

<details markdown="1">
<summary>VLN、ObjectNav 与其他导航 · 33 篇</summary>

- [Alpaca](https://arxiv.org/abs/2612.17737v1)
- [CBF Integration in RL Safe Navigation](https://arxiv.org/abs/2612.17736v2)
- [MACMAT (Mapless Hetero-Team MARL)](https://arxiv.org/abs/2612.17761v1)
- [CoEgoGuide](https://arxiv.org/abs/2612.19403v1)
- [HeadFreeVLN](#headfreevln)
- [Navigate By Abstraction (NBA)](https://arxiv.org/abs/2612.19473v1)
- [RPGNav](https://arxiv.org/abs/2612.18229v1)
- [SAFARI](https://arxiv.org/abs/2612.18237v2)
- [SCOUT](https://arxiv.org/abs/2612.18078v1)
- [ST2Nav](https://arxiv.org/abs/2612.18219v1)
- [ViewFly](https://arxiv.org/abs/2612.17877v1)
- [IndoorUAV-v2](https://arxiv.org/abs/2612.20084v1)
- [Contact-Guided Blind Humanoid Nav](https://arxiv.org/abs/2612.20769v1)
- [Nav2Manip](https://arxiv.org/abs/2612.20732v1)
- [AirInspect / ActUAV](https://arxiv.org/abs/2612.22279v1)
- [DiscVLN](https://arxiv.org/abs/2612.22428v1)
- [Incremental Search-based Test…](https://arxiv.org/abs/2612.22404v1)
- [PIVOT](https://arxiv.org/abs/2612.22486v1)
- [STREAM-Nav](https://arxiv.org/abs/2612.21739v1)
- [Spatial Learning for Visually Impaired](https://arxiv.org/abs/2612.21798v1)
- [Knowing Where to Go (Video Tour)](https://arxiv.org/abs/2612.24470v1)
- [NavDATA](https://arxiv.org/abs/2612.24029v1)
- [NavMoments](https://arxiv.org/abs/2612.25045v1)
- [Plann3r](https://arxiv.org/abs/2612.24826v1)
- [Stereo Visual Nav (GNSS-Denied)](https://arxiv.org/abs/2612.25559v1)
- [TTT-E2E (ObjectNav TTT)](https://arxiv.org/abs/2612.27496v1)
- [Explicit/Implicit Command Indoor Nav](https://arxiv.org/abs/2612.27440v1)
- [LARO](https://arxiv.org/abs/2612.26008v1)
- [MITE](https://arxiv.org/abs/2612.25667v1)
- [FedHVLN](https://arxiv.org/abs/2612.28974v1)
- [RAC-Nav](#rac-nav)
- [LoopNav](https://arxiv.org/abs/2612.28129v1)
- [TO-MPPI (Timestep Sampling)](https://arxiv.org/abs/2612.28852v1)

</details>

<details markdown="1">
<summary>具身 Agentic 导航 · 8 篇</summary>

- [starRoboEval (GPT-6-Astra Audit)](https://arxiv.org/abs/2612.17522v1)
- [TERN](#tern)
- [VENOM](https://arxiv.org/abs/2612.18131v1)
- [Nav-RUA](#nav-rua)
- [RAI (Sustained Mobile Manipulation)](https://arxiv.org/abs/2612.21816v1)
- [FRAME](https://arxiv.org/abs/2612.22655v1)
- [RAMP](https://arxiv.org/abs/2612.25795v1)
- [ATHENA](#athena)

</details>

<details markdown="1">
<summary>Robot Use Agent 与其他具身 Agent · 42 篇</summary>

- [EmbodiChain](https://arxiv.org/abs/2612.18550v1)
- [Lento 1.0](https://arxiv.org/abs/2612.18627v2)
- [LiveSpace](https://arxiv.org/abs/2612.18693v1)
- [ObsOcc](https://arxiv.org/abs/2612.18211v1)
- [iKUN (One More Look / ERA)](https://arxiv.org/abs/2612.18240v2)
- [PLAMI](https://arxiv.org/abs/2612.19034v1)
- [Thinker-RSI](https://arxiv.org/abs/2612.18668v3)
- [Self-Shot (ICL for RUAs)](https://arxiv.org/abs/2612.20074v1)
- [APXInf-RACE](https://arxiv.org/abs/2612.20788v1)
- [ArtiLogic](https://arxiv.org/abs/2612.20635v1)
- [StreamST-WM (Fast Object World Model)](https://arxiv.org/abs/2612.20875v1)
- [FleetAlign](https://arxiv.org/abs/2612.23083v1)
- [TRRA (Trust-Region Residual Alignment)](https://arxiv.org/abs/2612.20734v1)
- [AtomHarness](https://arxiv.org/abs/2612.22959v1)
- [Bayesian-RUA](https://arxiv.org/abs/2612.22791v1)
- [CapabilityBench](https://arxiv.org/abs/2612.23203v1)
- [Emerge-Harness](https://arxiv.org/abs/2612.22178v1)
- [Emerge-ICL](https://arxiv.org/abs/2612.22199v1)
- [PRIORA](https://arxiv.org/abs/2612.22936v1)
- [Policy-Conditioned Agentic Teaching](https://arxiv.org/abs/2612.21809v1)
- [Q-HOP](https://arxiv.org/abs/2612.21414v1)
- [SPAR (Native Robot Control)](https://arxiv.org/abs/2612.22941v1)
- [TurboRUA (Scaling Down Tool-Free RUA)](https://arxiv.org/abs/2612.21840v1)
- [Uni-MapX](https://arxiv.org/abs/2612.22483v3)
- [Context Conditioning in Planner-VLA](https://arxiv.org/abs/2612.23105v1)
- [Glancer (Online Embodied Judge)](https://arxiv.org/abs/2612.24607v1)
- [RUABench](https://arxiv.org/abs/2612.25287v1)
- [RoboRSIBench](https://arxiv.org/abs/2612.25122v1)
- [SkillGEM](https://arxiv.org/abs/2612.25417v1)
- [ReSET (Smoke Before Fire)](https://arxiv.org/abs/2612.24820v1)
- [Think, SteerACT, and Verify](https://arxiv.org/abs/2612.24688v2)
- [Motion-Agent for XR](https://arxiv.org/abs/2612.24210v1)
- [BlueprintAgent v2](https://arxiv.org/abs/2612.26617v1)
- [COOK-E](https://arxiv.org/abs/2612.27404v1)
- [Self-Evolving Harness for RoboMME](https://arxiv.org/abs/2612.26742v1)
- [COHERE (Unattended RUA Evolution)](https://arxiv.org/abs/2612.27471v1)
- [StreamRUA](https://arxiv.org/abs/2612.26902v1)
- [ARC-AGI-3D](https://arxiv.org/abs/2612.28817v1)
- [GrimoDex](https://arxiv.org/abs/2612.28344v1)
- [Lessons, Not Gradients](https://arxiv.org/abs/2612.27860v1)
- [Native-RUA](https://arxiv.org/abs/2612.28879v1)
- [PEAR-Go](https://arxiv.org/abs/2612.29072v1)

</details>

<details markdown="1">
<summary>VLA 与机器人操作 · 72 篇</summary>

- [Rethinking Exploration in Online RL…](https://arxiv.org/abs/2612.17766v1)
- [A Generalist via Latent Actions for…](https://arxiv.org/abs/2612.18079v2)
- [Beyond Task Success in…](https://arxiv.org/abs/2612.18169v1)
- [Gesture-in-the-Loop](https://arxiv.org/abs/2612.17870v1)
- [Man in the Middle of the Robot](https://arxiv.org/abs/2612.17963v2)
- [Phoenix](https://arxiv.org/abs/2612.19468v1)
- [Residual Velocity Steering](https://arxiv.org/abs/2612.18383v1)
- [Robotic Reward-R1](https://arxiv.org/abs/2612.19314v2)
- [Visual Thought Action Model](https://arxiv.org/abs/2612.19032v2)
- [EASE](https://arxiv.org/abs/2612.19715v1)
- [Ego-MINT](https://arxiv.org/abs/2612.19892v2)
- [Knowing When to Stop](https://arxiv.org/abs/2612.19947v1)
- [Learning Where to Look](https://arxiv.org/abs/2612.19612v1)
- [Multi-agent Quadruped Cooperation](https://arxiv.org/abs/2612.19599v1)
- [Reshaping Action Flow](https://arxiv.org/abs/2612.19798v1)
- ["Subtask Is All You Need" (and some…](https://arxiv.org/abs/2612.20742v2)
- [MemoryDP](https://arxiv.org/abs/2612.20459v1)
- [One Set, Every Step](https://arxiv.org/abs/2612.21026v1)
- [SemAct-VLA](https://arxiv.org/abs/2612.21044v1)
- [Stage-Wise Deterministic Inference…](https://arxiv.org/abs/2612.20552v1)
- [Which VLAs Learn a Grasp That…](https://arxiv.org/abs/2612.21161v1)
- [ActAlign](https://arxiv.org/abs/2612.21677v1)
- [Beyond Force History](https://arxiv.org/abs/2612.21396v1)
- [BitVLA on an Edge FPGA](https://arxiv.org/abs/2612.23092v1)
- [CAPE-VLA](https://arxiv.org/abs/2612.21666v1)
- [CP-VLA](https://arxiv.org/abs/2612.22363v1)
- [Can an Optimizer Agent Replace a…](https://arxiv.org/abs/2612.22083v1)
- [Collective Robot Learning through…](https://arxiv.org/abs/2612.22644v1)
- [Don't Retrain, Re-Frame](https://arxiv.org/abs/2612.22954v1)
- [InSpatio-R2S2R](https://arxiv.org/abs/2612.21930v1)
- [KA-VLA](https://arxiv.org/abs/2612.22208v1)
- [Progress-aware Visual Token Pruning…](https://arxiv.org/abs/2612.22290v1)
- [Reasoning, Planning, Action](https://arxiv.org/abs/2612.21448v1)
- [Turning Actions Against Policies](https://arxiv.org/abs/2612.21649v1)
- [Vision-Grounded Metric Primitives…](https://arxiv.org/abs/2612.21781v1)
- [Sigma-0 (Humanoid Loco-Manipulation)](https://arxiv.org/abs/2612.23701v1)
- [A Few Minutes of Robot Motion Make…](https://arxiv.org/abs/2612.23524v1)
- [CHIMERA](https://arxiv.org/abs/2612.24612v1)
- [Camera is All You Need](https://arxiv.org/abs/2612.24864v1)
- [From Visual Priors to Actions](https://arxiv.org/abs/2612.24082v1)
- [GazeSafe](https://arxiv.org/abs/2612.23479v1)
- [Hierarchical Policy Learning for…](https://arxiv.org/abs/2612.24999v2)
- [Internalizing Sensorimotor…](https://arxiv.org/abs/2612.24257v1)
- [Learning What Not to See](https://arxiv.org/abs/2612.24176v1)
- [Lumo-2-PT](https://arxiv.org/abs/2612.23741v2)
- [Orderbench](https://arxiv.org/abs/2612.24283v1)
- [PHASE](https://arxiv.org/abs/2612.24579v1)
- [Predicting Semantic Latents for…](https://arxiv.org/abs/2612.24777v1)
- [Realtime-VLA TURBO](https://arxiv.org/abs/2612.24127v1)
- [SIFT-VLA](https://arxiv.org/abs/2612.23894v1)
- [STAR](https://arxiv.org/abs/2612.23995v1)
- [ADAPT-M](https://arxiv.org/abs/2612.25728v1)
- [Demonstration-Free VLA Adaptation…](https://arxiv.org/abs/2612.25949v1)
- [EffectVLA](https://arxiv.org/abs/2612.25986v1)
- [Improving Generalist Policies via…](https://arxiv.org/abs/2612.27445v1)
- [Kernel-Guided Optimal Transport for…](https://arxiv.org/abs/2612.26459v1)
- [LIBERO-Belt](https://arxiv.org/abs/2612.25945v1)
- [Leaping Beyond the Teacher via…](https://arxiv.org/abs/2612.26675v1)
- [Rethinking High-Fidelity View…](https://arxiv.org/abs/2612.25825v1)
- [Toy Challenge](https://arxiv.org/abs/2612.26079v1)
- [ToyBlocks](https://arxiv.org/abs/2612.27334v1)
- [Web-VLA](https://arxiv.org/abs/2612.25745v1)
- [Where Does Cluttered Manipulation…](https://arxiv.org/abs/2612.25782v1)
- [Beyond Stage Isolation](https://arxiv.org/abs/2612.28239v1)
- [Dependency-guided Partitioning and…](https://arxiv.org/abs/2612.28082v1)
- [DirectAct](https://arxiv.org/abs/2612.29037v1)
- [EgoCraft](https://arxiv.org/abs/2612.29351v1)
- [ForceLab](https://arxiv.org/abs/2612.28978v1)
- [Graph2Act-VLA](https://arxiv.org/abs/2612.28606v1)
- [One Space, Dynamically Many…](https://arxiv.org/abs/2612.28459v1)
- [Outcome or Process? Rethinking…](https://arxiv.org/abs/2612.27871v1)
- [SwiftWAM](https://arxiv.org/abs/2612.29342v1)

</details>

<details markdown="1">
<summary>自动驾驶与其他 · 13 篇</summary>

- [Query-Aware Compression for 3D-VLMs](https://arxiv.org/abs/2612.18487v1)
- [LLMs Monitor but Avoid Epistemic Unc.](https://arxiv.org/abs/2612.18362v1)
- [LesionCompass](https://arxiv.org/abs/2612.18862v2)
- [MCL-VLA](https://arxiv.org/abs/2612.17896v1)
- [CrackConcord](https://arxiv.org/abs/2612.22325v1)
- [DriveDistill](https://arxiv.org/abs/2612.21380v1)
- [Agent-Guided Ensemble Planning](https://arxiv.org/abs/2612.24279v1)
- [Object-Grounded Microservice Diagnosis](https://arxiv.org/abs/2612.24256v1)
- [SeamPrune](https://arxiv.org/abs/2612.25979v1)
- [CircuPlan](https://arxiv.org/abs/2612.27786v1)
- [KART](https://arxiv.org/abs/2612.28003v1)
- [MA-BPTT](https://arxiv.org/abs/2612.29267v1)
- [Teaching AI via Physical Path Planning](https://arxiv.org/abs/2612.28887v1)

</details>
