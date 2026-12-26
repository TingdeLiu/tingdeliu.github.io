---
layout: post
lang: zh-CN
translation_id: vln-weekly-2026-12-26
title: "具身导航周报 · 第 19 期"
date: 2026-12-26
last_modified_at: 2026-12-26
issue_number: 19
period_start: 2026-12-17
period_end: 2026-12-24
permalink: /vln-weekly-2026-12-26/
tags: [VLN, VLA, Embodied Navigation, Weekly Digest, arXiv]
categories: weekly
comments: true
author: Tingde Liu
toc: true
excerpt: "Canvas-VLN 先选关键帧，再把走过的路线写回画面，RxR-CE 未见场景成功率达到 60.56%。CoCo 在 500 条城市路线上的安全成功率为 33.60%，OpenXNav 则记录了 16 次真机出行中的人工协助。"
---

> **本期数字**：新增 197 篇 · 主线：VLN 17 篇 / 具身 Agentic 导航 12 篇 · 其他方向 168 篇 · 公众号 0 条

## 一、本期要点
{: id="key-points"}

- **记住走过的路，先要选对画面。** [Canvas-VLN](#canvas-vln) 在连续环境中用关键帧替换最近八帧，带来的成功率增益大于后续补画轨迹和标注转向的增益。
- **跨任务记忆要能回查。** [Etak](#etak) 用语义区域拼接不同任务走过的路，遇到文字记录说不清的细节，再调出原始画面。
- **城市导航有两种不同的考验。** [CoCo](#coco) 在持续运行的交通中测安全到达，[OpenXNav](#openxnav) 则记录真机怎样换乘、认路，以及哪些环节还需要人帮忙。

- **导航失败可以追到具体一步。** [GRONav](#gronav) 分开报告路线进度和到达率，[SCOPE](#scope) 则在走错门的那一步给提示，检验哪种线索能挽回任务。

## 二、精读
{: id="deep-reads"}

### 1. Canvas-VLN
{: id="canvas-vln"}

**挑出有用的历史视角，比在画面上多画一条线更关键。**

**[论文](https://arxiv.org/abs/2612.29957v1)** · 主线：VLN · 连续环境指令跟随 · R2R-CE / RxR-CE

**问题。** 机器人计划右转，却可能只走到路口。下一次决策怎样知道它实际走到了哪里？

**方法。** 模型在当前画面上画出预期路线，控制器只走开头一段。系统按可见性、航点预算与转向选择历史画面，把实际经过的点投回画面，并用文字连接转向前后的视角。

<div align="center">
<img src="/images/vln/weekly-20261226-canvas-vln.webp" alt="Canvas-VLN · 图 2。 实际走过的航点写回历史画面，供下一次规划使用。" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。 实际走过的航点写回历史画面，供下一次规划使用。 <a href="https://arxiv.org/pdf/2612.29957v1#page=6">论文原图</a></figcaption>
</div>

**证据。** 论文表 4 报告，依次使用最近八帧、筛选后的原始关键帧、完整记忆时，R2R-CE Val-Unseen 成功率为 41.98%、52.09%、53.83%，RxR-CE Val-Unseen 为 51.62%、58.95%、60.56%。训练仅用两套任务的官方示范。

**判断。** 两套任务上最大的提升都来自关键帧选择。表 3 中仅加转向文字的 R2R-CE 成功率还达到 54.75%，说明轨迹线的收益取决于任务。

**下一步。** 复现。用[公开代码](https://github.com/Haidarshow/Canvas-VLN)按转弯次数分组，统计重复进门率。

### 2. Etak
{: id="etak"}

**两段旧路能拼出新路线，接头处也可能认错。**

**[论文](https://arxiv.org/abs/2612.30218v2)** · 主线：具身 Agentic 导航 · 室内跨任务导航 · HM3D-OVON / MMI-Nav

**问题。** 机器人分别走过卧室到厨房、厨房到客厅，能否第一次就从卧室找到客厅？

**方法。** 系统按语义区域关联轨迹片段，保留原始帧和任务结果。视觉语言模型查阅记忆并分配局部目标，导航模型执行，验证器分别检查动作、进度和任务完成情况。

<div align="center">
<img src="/images/vln/weekly-20261226-etak.webp" alt="Etak · 图 2。 推理器通过记忆查找旧路线，执行器和验证器逐段反馈。" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。 推理器通过记忆查找旧路线，执行器和验证器逐段反馈。 <a href="https://arxiv.org/pdf/2612.30218v2#page=4">论文原图</a></figcaption>
</div>

**证据。** 论文报告，相比各基准最强对照，HM3D-OVON 寻物成功率提高 25.0 个百分点，MMI-Nav 多模态指令导航成功率提高 31.8 至 37.7 个百分点。

**判断。** 相似厨房可能把两条路错误拼接。作者列出的[代码](https://github.com/I-ESC/Etak)和[数据](https://huggingface.co/datasets/iesc/MMI-Nav)本次均未能公开访问，复现条件尚待确认。

**下一步。** 跟踪。用同层相似房间测试错误关联能否在下一次任务中纠正。

### 3. CoCo
{: id="coco"}

**把推理移到出发前，仍得解决路口等到超时的问题。**

**[论文](https://arxiv.org/abs/2612.38342v1)** · 主线：具身 Agentic 导航 · 城市人行道 · CityNav

**问题。** 模型思考时，行人和车辆仍在移动。等它算完，刚才的空隙还在吗？

**方法。** 编程智能体离线修改通行规则。部署时，规则按优先级检查地面支撑、通行空隙和信号灯，限制连续规划器可选的轨迹，全程无需在线调用语言模型。

<div align="center">
<img src="/images/vln/weekly-20261226-coco.webp" alt="CoCo · 图 2。 让行与绕行规则会排除不同的候选轨迹。" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。 让行与绕行规则会排除不同的候选轨迹。 <a href="https://arxiv.org/pdf/2612.38342v1#page=5">论文原图</a></figcaption>
</div>

**证据。** 论文表 3 报告，CityNav 的 500 条测试路线中，安全成功率为 33.60%，超时率为 34.40%。原生街区的安全成功率仅 5.34%，合成街区为 43.63%。

**判断。** 总体结果掩盖了街区差异。仅凭分组均值还不能判断差距有多少来自几何复杂度、交通密度或路线难度。

**下一步。** 复现。用[公开评测代码](https://github.com/SII-ESILab/CoCo)匹配路口数和人流量，再比较碰撞与超时。

### 4. OpenXNav
{: id="openxnav"}

**真机能自己走完全程，途中仍可能需要人帮忙。**

**[论文](https://arxiv.org/abs/2612.39195v1)** · 主线：具身 Agentic 导航 · 室内外连续通行 · 真机

**问题。** 从地铁站走到校园，机器人该在何时看站内指示牌，何时查数字地图？

**方法。** 基础模型结合全景历史和位姿，自主查询地图或在图像上选点。快速控制系统将目标点投到三维空间并规划局部路线，推理与行走可同时进行。

<div align="center">
<img src="/images/vln/weekly-20261226-openxnav.webp" alt="OpenXNav · 图 1。 慢速推理选择工具和目标，快速系统负责落脚与局部通行。" width="100%" loading="lazy" decoding="async" />
<figcaption>图 1。 慢速推理选择工具和目标，快速系统负责落脚与局部通行。 <a href="https://arxiv.org/pdf/2612.39195v1#page=3">论文原图</a></figcaption>
</div>

**证据。** 论文第 2.1 节记录 16 次真机试验，共 5.270 公里，含一次 1.723 公里的送餐往返。全程无人接管运动，但有 3 次试验需要人协助操作电梯、通过门禁或放餐。

**判断。** 这组记录展示了跨场景通行能力，无法据此估计随机路线上的独立任务成功率。[项目仓库](https://github.com/ZYT-AIM/OpenXNav)目前只有说明和素材。

**下一步。** 跟踪。复测同一路线的昼夜版本，分别记录问路、物理协助和运动接管。

### 5. GRONav
{: id="gronav"}

**走过大半条路，仍可能认错最后一个路口。**

**[论文](https://arxiv.org/abs/2612.36646v1)** · 主线：VLN · 长距离语言导航 · CARLA 与四足真机

**问题。** 沿路有两栋外观相似的楼，指令说的是右转后经过的那栋。压缩地图时，怎样保留区分它们的线索？

**方法。** GRONav 先把地标和转向顺序一起用于检索，再按场景中物体的组合选择关键帧。局部策略从单目深度中学习几何关系，沿拓扑路线逐段行走。

<div align="center">
<img src="/images/vln/weekly-20261226-gronav.webp" alt="GRONav · 检索、选帧和局部行走分别使用动作、语义和几何线索。" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。检索、选帧和局部行走分别使用动作、语义和几何线索。 <a href="https://arxiv.org/pdf/2612.36646v1#page=4">论文原图</a></figcaption>
</div>

**证据。** 论文表 6 中，四足机器人在 12 条长 60–200 米的路线上各跑 3 次。室内成功率为 66.7%，室外为 44.4%，室外平均路线进度为 74.2%。

**判断。** 室外路线平均更长，不能把成功率差距全归给环境。平均进度也无法说明失败是否集中在终点附近。

**下一步。** 复现。匹配路线长度和转弯数，逐段标出第一次选错路的位置。

### 6. NaviWAM
{: id="naviwam"}

**没有航点标注的视频也能教机器人跟随指令。**

**[论文](https://arxiv.org/abs/2612.30565v1)** · 主线：VLN · 连续环境指令跟随 · RxR-CE

**问题。** 现成的路线视频记录了沿途画面，却很少告诉机器人每一步该往哪里走。怎样让这类视频参与策略训练？

**方法。** 训练时，轨迹预测和下一帧特征预测分开调用，共享参数。有航点的数据同时教两项任务，只有视频和指令的数据只教后者。部署时只预测轨迹。

<div align="center">
<img src="/images/vln/weekly-20261226-naviwam.webp" alt="NaviWAM · 两条预测路径共享网络，视频监督可以更新导航时使用的参数。" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。两条预测路径共享网络，视频监督可以更新导航时使用的参数。 <a href="https://arxiv.org/pdf/2612.30565v1#page=3">论文原图</a></figcaption>
</div>

**证据。** 论文报告，在匹配数据和优化预算的对照中，下一帧监督使 RxR-CE 成功率和路径长度加权成功率分别提高 1.5 和 2.2 个百分点。补充视频后又提高 3.2 和 2.4 个百分点，最终为 63.6% 和 52.5%。

**判断。** 这两步对照分开了训练目标与额外数据的贡献。与只用官方示范的 [Canvas-VLN](#canvas-vln) 比较时，也应对齐视频用量。

**下一步。** 复现。固定视频时长，比较重复路线与陌生路线对未见场景的帮助。

### 7. SCOPE
{: id="scope"}

**知道厨房在哪，不代表能从眼前的几扇门里选对出口。**

**[论文](https://arxiv.org/abs/2612.37020v1)** · 主线：具身 Agentic 导航 · 室内导航记忆诊断 · HM3D 与真机

**问题。** 机器人刚从卧室走到走廊，明明知道厨房在走廊旁边，却又折回卧室。它漏记了什么，还是没认出来路？

**方法。** 研究者固定策略和执行方式，改变可用记忆，再在出错的那一步提供针对性纠正或对照提示。由此设计的 ESM 保留来路上的关键位置，帮助机器人把当前视野与走过的路线对应起来。

<div align="center">
<img src="/images/vln/weekly-20261226-scope.webp" alt="SCOPE · 同一套闭环评测在不同场景记忆与回合记忆条件下运行。" width="100%" loading="lazy" decoding="async" />
<figcaption>图 2。同一套闭环评测在不同场景记忆与回合记忆条件下运行。 <a href="https://arxiv.org/pdf/2612.37020v1#page=4">论文原图</a></figcaption>
</div>

**证据。** 论文报告，64 个 HM3D 场景的 128 项任务中，给出真实场景知识后仍有 35 项失败，其中 24 项涉及定位或匹配。单次针对性纠正挽回 15 项，对照提示挽回 5 项。真机上 ESM 完成 20 项中的 12 项，结构化回合记忆完成 8 项。

**判断。** 逐步纠正能检验哪次决策改变了结果。真机样本较少，还需验证换一栋楼后能否保留收益。

**下一步。** 复现。在相似门口分别提供房间名称和来路方向，比较误返率。

## 三、也值得一看
{: id="also-worth"}

**导航记忆与实时执行**

- **[ResetGuard](https://arxiv.org/abs/2612.38133v1)** · 在 800 毫秒决策周期下，提前重建上下文将迟到率从 55.4% 降至 4.1%。
- **[RING-Nav](https://arxiv.org/abs/2612.34244v1)** · 用工具调用的结果指导下一回合的选择，无需更新模型权重。

**室外实测与空中评测**

- **[RTK-GNSS](https://arxiv.org/abs/2612.35759v1)** · 棉田地面车用横向偏差修正循行路线，摘要未列开放数据。
- **[ConRobo-Nav](https://arxiv.org/abs/2612.33888v1)** · 在崎岖工地分开训练步态与避障，摘要未列代码入口。
- **[TriNav-UAV](https://arxiv.org/abs/2612.32189v1)** · 室内无人机从相同起点分别找类别、找实例和跟路线，代码与数据计划开源。
- **[EDT-Bench](https://arxiv.org/abs/2612.31889v1)** · 在 UnrealZoo 中测试遮挡与高度变化，摘要未列下载入口。

**机器人使用智能体（RUA）**

- **[When Should Robot-Use Agents Forget?](https://arxiv.org/abs/2612.41181v1)** · 清空对话后，滑脱组成功率增加 44.3 个百分点，抓稳组下降 42.0 个百分点。
- **[InfiniRUA](https://arxiv.org/abs/2612.32891v1)** · 一边执行新任务一边压缩旧上下文，减少等待。
- **[Continual RUA](https://arxiv.org/abs/2612.31068v1)** · 跨任务保留物理状态，并在 HabitatGS 多目标终身导航中初测迁移。

## 四、趋势与行动
{: id="trends-and-actions"}

**趋势**

- **记忆有保质期。** [Canvas-VLN](#canvas-vln) 保留已经走过的证据，[Etak](#etak) 用新任务修订旧连接。RUA 的滑脱实验提醒我们，导航中也应在门被关上、物体被移走时重新核实旧记录。
- **推理耗时会改变可执行的动作。** [CoCo](#coco) 把规则生成移到离线，[OpenXNav](#openxnav) 让规划和移动并行。比较两者时，应测从观察到执行期间行人移动了多远。

**研究空白**

- 旧路线被临时封闭时，机器人能否只撤销失效的一段，同时保留仍然可用的路标？

**下一步**

- **高 · 复现** 在同一条走廊随机关闭一道门，比较保留全部历史、清空历史与只更新局部三种策略的绕行距离。
- **中 · 评测** 固定交通回放，逐级增加决策延迟，记录错过空隙、碰撞和超时的次数。
- **低 · 跟踪** 补充乡村和野外复测，分开记录定位漂移与语义误判。

## 五、全部工作索引
{: id="full-index"}

A 为两条导航主线，B 为可迁移工作与相关评测，C 按主题归组。含 12 月 17 日补录的 3 篇。

<details markdown="1">
<summary>A · VLN 与语义导航 · 17 篇</summary>

- [SPM-Nav](https://arxiv.org/abs/2612.39390v1) · 按房间和通道保存搜索进度
- [Propose, then Execute](https://arxiv.org/abs/2612.38127v1) · 用格点规划器绕开移动行人
- [Fast-CogNav](https://arxiv.org/abs/2612.38771v1) · 减少寻物时重复的视觉推理
- [GRONav](#gronav) · 见精读
- [Diffusion navigation](https://arxiv.org/abs/2612.36216v1) · 从机载观测生成连续轨迹
- [Quarry](https://arxiv.org/abs/2612.38041v1) · 把语言约束映射到三维区域
- [STORM](https://arxiv.org/abs/2612.35226v1) · 在视角改变后重新识别目标
- [Lifelong navigation](https://arxiv.org/abs/2612.35901v1) · 利用区域上下文搜索连续目标
- [Reactive Control](https://arxiv.org/abs/2612.35640v1) · 用低层控制器修正离散动作执行
- [Let Tokens Compete](https://arxiv.org/abs/2612.33969v1) · 跨帧选择值得保留的视觉证据
- [ConfluxNav](https://arxiv.org/abs/2612.34907v1) · 将多项任务的专家策略蒸馏到同一模型
- [FLARE-Nav](https://arxiv.org/abs/2612.34667v1) · 结合频域学习与动作修正
- [NavCompose](https://arxiv.org/abs/2612.32110v1) · 学习可组合的图像目标导航表示
- [NaviWAM](#naviwam) · 见精读
- [D2AVN](https://arxiv.org/abs/2612.30171v1) · 在多声源干扰中定位目标声音
- [Canvas-VLN](#canvas-vln) · 见精读
- [Alpamayo2 vs. Nav2](https://arxiv.org/abs/2612.31680v1) · 闭环比较视觉策略与模块化导航

</details>

<details markdown="1">
<summary>A · 具身 Agentic 导航 · 12 篇</summary>

- [MAC-Nav](https://arxiv.org/abs/2612.40565v1) · 从推理记录提取多机共享信息
- [ResetGuard](https://arxiv.org/abs/2612.38133v1) · 提前安排流式导航的上下文重建
- [OpenXNav](#openxnav) · 见精读
- [CoCo](#coco) · 见精读
- [SCOPE](#scope) · 见精读
- [NavInOne](https://arxiv.org/abs/2612.37792v1) · 联合学习寻物顺序、行动与完成判定
- [OrbitVLN](https://arxiv.org/abs/2612.34840v2) · 在全景观测上调度导航技能
- [FS-Nav](https://arxiv.org/abs/2612.34800v1) · 协调快慢两套零样本寻物系统
- [RING-Nav](https://arxiv.org/abs/2612.34244v1) · 按历史工具调用结果选择下一步
- [WorldWalker](https://arxiv.org/abs/2612.30215v1) · 给通用智能体加入导航工具和闭环训练
- [LociNav](https://arxiv.org/abs/2612.30051v1) · 按位姿复用连续寻物的视觉特征
- [Etak](#etak) · 见精读

</details>

<details markdown="1">
<summary>B · 相关方法与评测 · 13 篇</summary>

- [When Should Robot-Use Agents Forget?](https://arxiv.org/abs/2612.41181v1) · 抓取滑脱后检验旧对话的影响
- [SkyWard](https://arxiv.org/abs/2612.36200v1) · 评估局部几何失效时的前方风险
- [MemSeek](https://arxiv.org/abs/2612.36166v1) · 结合主动搜索和记忆引导的返回
- [HomeBody](https://arxiv.org/abs/2612.36163v1) · 跨任务复用自主探索获得的场景信息
- [Embodied Agent Harnesses](https://arxiv.org/abs/2612.33998v1) · 梳理具身智能体与环境的交互结构
- [RTK-GNSS](https://arxiv.org/abs/2612.35759v1) · 棉田行间导航的实地测试
- [ConRobo-Nav](https://arxiv.org/abs/2612.33888v1) · 在崎岖工地分层控制四足机器人
- [InfiniRUA](https://arxiv.org/abs/2612.32891v1) · 预测上下文增长并异步压缩
- [TriNav-UAV](https://arxiv.org/abs/2612.32189v1) · 对齐室内飞行任务的场景和起点
- [MFDI](https://arxiv.org/abs/2612.31806v1) · 分别诊断移动服务机器人的适应能力
- [EDT-Bench](https://arxiv.org/abs/2612.31889v1) · 测试无人机在遮挡后的跟踪表现
- [Continual RUA](https://arxiv.org/abs/2612.31068v1) · 跨移动操作任务保存环境状态
- [AeroDive](https://arxiv.org/abs/2612.30655v1) · 结合多视角和运动反馈选择下降点

</details>

<details markdown="1">
<summary>C · 其他方向 · 155 篇</summary>

- **机器人使用智能体与工具 (21)** · [η₀](https://arxiv.org/abs/2612.40976v1)、[STARS∗](https://arxiv.org/abs/2612.40330v1)、[RUA-R1](https://arxiv.org/abs/2612.41437v1)、[Obs2Act](https://arxiv.org/abs/2612.40783v1)、[LoopRUA](https://arxiv.org/abs/2612.40549v1)、[GroundedRUA](https://arxiv.org/abs/2612.41331v1)、[WorldRUA](https://arxiv.org/abs/2612.38306v1)、[JevBot](https://arxiv.org/abs/2612.38446v1)、[VSAP](https://arxiv.org/abs/2612.36946v1)、[StreamingRUA](https://arxiv.org/abs/2612.37232v1)、[RUA-Arena](https://arxiv.org/abs/2612.37516v2)、[LongRua-Mech](https://arxiv.org/abs/2612.36158v1)、[ForceDuplex](https://arxiv.org/abs/2612.36391v1)、[LiveRUA](https://arxiv.org/abs/2612.34811v1)、[Keep Moving, Robot](https://arxiv.org/abs/2612.35234v1)、[HoloAgent-1 Technical Report](https://arxiv.org/abs/2612.35204v1)、[Datum](https://arxiv.org/abs/2612.35146v1)、[Free-RUA](https://arxiv.org/abs/2612.32974v1)、[Embodied Studio](https://arxiv.org/abs/2612.33569v1)、[Robot Design-and-Use Agent](https://arxiv.org/abs/2612.30328v1)、[AuroRUA](https://arxiv.org/abs/2612.31345v1)
- **驾驶与道路决策 (10)** · [Self-Evolving Agentic Verification of…](https://arxiv.org/abs/2612.41273v1)、[Polarity-Aware Interactive Routing for…](https://arxiv.org/abs/2612.40282v1)、[Driving-OPD](https://arxiv.org/abs/2612.38396v2)、[Knowing Is Not Doing](https://arxiv.org/abs/2612.36909v1)、[RT-Glance](https://arxiv.org/abs/2612.35707v1)、[PhiDrive](https://arxiv.org/abs/2612.32028v1)、[Does Reasoning Autonomously Drive?…](https://arxiv.org/abs/2612.31971v1)、[R²-VLA](https://arxiv.org/abs/2612.30211v1)、[Harnessing Frontier Models for…](https://arxiv.org/abs/2612.30158v1)、[Measuring the Model, Not the Drive](https://arxiv.org/abs/2612.29585v1)
- **移动平台与运动控制 (13)** · [Mobility General Intelligence](https://arxiv.org/abs/2612.40144v1)、[TrackMotif](https://arxiv.org/abs/2612.38358v1)、[RoboChief](https://arxiv.org/abs/2612.38854v1)、[PiP-X revisited](https://arxiv.org/abs/2612.40079v1)、[Intent-Aware UAV Communications for…](https://arxiv.org/abs/2612.38678v1)、[Whole-Body Coordination in Mobile…](https://arxiv.org/abs/2612.37522v1)、[Learning Symbolic Control Barrier…](https://arxiv.org/abs/2612.36621v1)、[FLEX](https://arxiv.org/abs/2612.36295v1)、[Tell Me What You See](https://arxiv.org/abs/2612.33957v1)、[A Cross-Embodiment Agent for Humanoid…](https://arxiv.org/abs/2612.35138v1)、[WBC-Agent](https://arxiv.org/abs/2612.32725v1)、[Density-Aware Policy Adaptation for…](https://arxiv.org/abs/2612.32859v1)、[Learning-Based Cost Functions for…](https://arxiv.org/abs/2612.31010v1)
- **空间感知与场景建模 (12)** · [SplatWorlds](https://arxiv.org/abs/2612.40948v1)、[Rethinking Scene Graphs in the…](https://arxiv.org/abs/2612.41457v1)、[Re3D](https://arxiv.org/abs/2612.39166v1)、[Memor](https://arxiv.org/abs/2612.38632v1)、[Learning Embodied Spatial Hearing in…](https://arxiv.org/abs/2612.38003v1)、[WeaveMem](https://arxiv.org/abs/2612.34096v1)、[ReSegMap](https://arxiv.org/abs/2612.34265v1)、[ViT4CD](https://arxiv.org/abs/2612.32889v1)、[ScenePress](https://arxiv.org/abs/2612.33100v1)、[Spatial Intelligence](https://arxiv.org/abs/2612.31362v1)、[FLaME](https://arxiv.org/abs/2612.31692v1)、[Beyond Scene Geometry](https://arxiv.org/abs/2612.30012v1)
- **世界模型与记忆 (14)** · [WAM Beats VLA on Most Tasks in a…](https://arxiv.org/abs/2612.41454v1)、[R3M-WAM](https://arxiv.org/abs/2612.40741v1)、[Selection, Not Compression](https://arxiv.org/abs/2612.39037v1)、[Minecraft-CoT](https://arxiv.org/abs/2612.36183v1)、[TreeHarness](https://arxiv.org/abs/2612.34417v2)、[StateVLA](https://arxiv.org/abs/2612.34336v2)、[Scaling Reinforcement Learning in…](https://arxiv.org/abs/2612.35592v2)、[Rehearsal](https://arxiv.org/abs/2612.34257v1)、[PLATO](https://arxiv.org/abs/2612.34276v1)、[DR-JEPA](https://arxiv.org/abs/2612.35193v1)、[Action Error Is Not Consequence](https://arxiv.org/abs/2612.35054v1)、[NoteVLA](https://arxiv.org/abs/2612.33253v1)、[CrossMemVLA](https://arxiv.org/abs/2612.30283v1)、[STAGE-WAM](https://arxiv.org/abs/2612.29539v1)
- **触觉、抓取与灵巧操作 (14)** · [SuTaR](https://arxiv.org/abs/2612.40558v1)、[GRAM](https://arxiv.org/abs/2612.40603v1)、[EquiKey](https://arxiv.org/abs/2612.40587v1)、[Virtual Hand](https://arxiv.org/abs/2612.40013v1)、[TouchICL](https://arxiv.org/abs/2612.37035v1)、[PER](https://arxiv.org/abs/2612.37531v1)、[ForceSteer](https://arxiv.org/abs/2612.37085v1)、[DexWLA](https://arxiv.org/abs/2612.35449v1)、[TARGET-VLA](https://arxiv.org/abs/2612.32937v2)、[MatVLA](https://arxiv.org/abs/2612.33271v1)、[The Teachable Robot](https://arxiv.org/abs/2612.30564v2)、[TacFRS](https://arxiv.org/abs/2612.30045v1)、[DexPrism](https://arxiv.org/abs/2612.29869v1)、[Hyper-Dynamic Robot Manipulation](https://arxiv.org/abs/2612.29536v1)
- **推理效率与动作生成 (19)** · [MF-OPD](https://arxiv.org/abs/2612.41128v1)、[Trust Region Q-Adjoint Matching on…](https://arxiv.org/abs/2612.38580v1)、[NUDGE](https://arxiv.org/abs/2612.38437v1)、[MARLIN-VLA](https://arxiv.org/abs/2612.39048v1)、[PlanSpan](https://arxiv.org/abs/2612.36206v1)、[PipeKV](https://arxiv.org/abs/2612.37657v1)、[Parallelizing Flows for One-Pass…](https://arxiv.org/abs/2612.37079v1)、[Ordered Action Transport for…](https://arxiv.org/abs/2612.37738v1)、[InfoGainVLA](https://arxiv.org/abs/2612.37219v1)、[Where Low-Bit VLA Policies Fail](https://arxiv.org/abs/2612.35884v1)、[VLA-PIM](https://arxiv.org/abs/2612.34230v1)、[DyFlow](https://arxiv.org/abs/2612.35065v1)、[CPAR](https://arxiv.org/abs/2612.35237v1)、[WeavePace](https://arxiv.org/abs/2612.33332v1)、[Intent-Aware Selective Correction for…](https://arxiv.org/abs/2612.32977v1)、[Same Objective, Different Moments](https://arxiv.org/abs/2612.32184v1)、[One Advantage, Many Denoising Steps](https://arxiv.org/abs/2612.30083v1)、[Flow-GRO](https://arxiv.org/abs/2612.30686v1)、[EventVLA](https://arxiv.org/abs/2612.29910v1)
- **评测、可靠性与安全 (24)** · [ForeGuard](https://arxiv.org/abs/2612.41074v1)、[Predicting What Matters](https://arxiv.org/abs/2612.38688v1)、[Vision-Language-Action Models are…](https://arxiv.org/abs/2612.36153v1)、[Raiden](https://arxiv.org/abs/2612.36361v1)、[PIVOT](https://arxiv.org/abs/2612.36440v1)、[CHIRP](https://arxiv.org/abs/2612.36473v1)、[When Visual Signals Fade](https://arxiv.org/abs/2612.35168v1)、[When Does Looking Help? Measuring…](https://arxiv.org/abs/2612.34519v1)、[Vision-Language Judges Prevent Reward…](https://arxiv.org/abs/2612.33811v1)、[Scaling by Structure](https://arxiv.org/abs/2612.35965v1)、[QH Align](https://arxiv.org/abs/2612.34418v1)、[Project MoMaInf](https://arxiv.org/abs/2612.35350v1)、[Observing and Steering Affordance in…](https://arxiv.org/abs/2612.35018v1)、[HATSUNE](https://arxiv.org/abs/2612.34118v1)、[EmoSafe](https://arxiv.org/abs/2612.33970v1)、[Counterfactual Ground Truth for Credit…](https://arxiv.org/abs/2612.35807v1)、[Which Embodied Reasoning Fields…](https://arxiv.org/abs/2612.32213v1)、[Instruction Following or Behavior…](https://arxiv.org/abs/2612.32277v1)、[EgoChem](https://arxiv.org/abs/2612.32243v1)、[Counterfactual Recoverability of…](https://arxiv.org/abs/2612.32650v1)、[A2-VLA](https://arxiv.org/abs/2612.32655v1)、[Hidden in Plain Pieces](https://arxiv.org/abs/2612.29963v1)、[Executable but Not Composable](https://arxiv.org/abs/2612.30380v1)、[CHARM](https://arxiv.org/abs/2612.30271v1)
- **策略学习与泛化 (18)** · [WSP4VLA](https://arxiv.org/abs/2612.41035v1)、[ORIGIN-0](https://arxiv.org/abs/2612.40796v1)、[Auriga-Atom](https://arxiv.org/abs/2612.40608v1)、[What Should We Collect Next?…](https://arxiv.org/abs/2612.39999v1)、[MARPLE](https://arxiv.org/abs/2612.39169v1)、[Agent-Guided Reinforcement Learning…](https://arxiv.org/abs/2612.38679v1)、[Learning to Generalize across Visual…](https://arxiv.org/abs/2612.37227v1)、[Alignment-Keyed Replay](https://arxiv.org/abs/2612.36454v1)、[Same Policy, Better View](https://arxiv.org/abs/2612.34207v1)、[PARIS](https://arxiv.org/abs/2612.34830v1)、[Experience Prompting](https://arxiv.org/abs/2612.34022v1)、[Boosting Compositional Generalization…](https://arxiv.org/abs/2612.33834v1)、[AfterImage](https://arxiv.org/abs/2612.34384v1)、[No Single Recipe](https://arxiv.org/abs/2612.33472v1)、[An Empirical Study of Nonparametric…](https://arxiv.org/abs/2612.33305v1)、[Ego-LAM](https://arxiv.org/abs/2612.32128v1)、[RoLT](https://arxiv.org/abs/2612.30082v1)、[ReCo](https://arxiv.org/abs/2612.30528v1)
- **其他跨领域工作 (10)** · [FlexVLMs](https://arxiv.org/abs/2612.40807v1)、[Speak, Plan, Switch](https://arxiv.org/abs/2612.37610v2)、[From Semblions to Language in the…](https://arxiv.org/abs/2612.37634v1)、[Exploring Simple Emergent Intelligence…](https://arxiv.org/abs/2612.37237v1)、[EvolveSPI](https://arxiv.org/abs/2612.36417v1)、[From AI/machine learning to governed…](https://arxiv.org/abs/2612.35342v1)、[A Mobility-Centered Survey of…](https://arxiv.org/abs/2612.34170v1)、[NeSyKC](https://arxiv.org/abs/2612.32773v1)、[Can Multi-Agent Systems Synthesize…](https://arxiv.org/abs/2612.30367v1)、[ACTS](https://arxiv.org/abs/2612.30580v1)

</details>
