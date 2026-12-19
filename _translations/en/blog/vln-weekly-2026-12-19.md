---
layout: post
lang: en
translation_id: vln-weekly-2026-12-19
permalink: /en/vln-weekly-2026-12-19/
source_path: _posts/weekly-reports/2026-12-19-VLN-Weekly.md
source_url: /vln-weekly-2026-12-19/
source_revision_date: 2026-12-19
translation_updated: 2026-12-19
title: "Embodied Navigation Weekly · Issue 18"
date: 2026-12-19
last_modified_at: 2026-12-19
period_start: 2026-12-12
period_end: 2026-12-18
issue_number: 18
tags: [VLN, VLA, Embodied Navigation, Weekly Digest, arXiv]
categories: weekly
comments: false
author: Tingde Liu
toc: true
excerpt: "TERN and ATHENA push R2R-CE to 86%–88% with minimal training-free tools, while Nav-RUA unifies four indoor navigation tasks over an MCP server and persistent SQLite atlas. RAC-Nav and HeadFreeVLN target real-time crowd safety and physical chassis collisions."
---

> **This issue** covers 168 distinct works · VLN 33 · embodied agentic navigation 8 · other directions 127 · WeChat 0

## Key findings
{: id="key-points"}

- **Minimal training-free navigation agents push R2R-CE to 86%–88%.** TERN and ATHENA plug frontier VLMs directly into continuous navigation with minimal perception and movement tools, while showing that evaluation configuration differences alone can shift success by 12 percentage points. [TERN](#tern) · [ATHENA](#athena)
- **Real-time crowds and physical chassis expose static simulation blind spots.** RAC-Nav shows safe arrivals collapse once the simulation clock keeps running during inference, while HeadFreeVLN raises real-robot collision-free success from 0% to 80% via synthetic detours and virtual heading. [RAC-Nav](#rac-nav) · [HeadFreeVLN](#headfreevln)
- **Navigation robot-use agents are adopting persistent cross-task memory.** Nav-RUA unifies mapping, object recall, ObjectNav, and VLN over one MCP tool server and a reloadable SQLite Persistent Scene Atlas, reusing spatial memory across episodes. [Nav-RUA](#nav-rua)
- **Robot-use agents focused on sub-second execution and online monitoring this week.** SPAR, Lento 1.0, and StreamRUA drive runtime latency toward real time, while Glancer provides 29 ms completion and failure checks that transfer directly to long-horizon navigation agents.

## Deep reads
{: id="deep-reads"}

### 1. RAC-Nav
{: id="rac-nav"}

**Real-time crowds and spatial compliance collapse static arrival metrics.**

**[Paper](https://arxiv.org/abs/2612.28726v1)** · Track: VLN · Indoor, outdoor, and mixed social navigation · RAC-NavBench (PointGoal / VLN)

**Problem.** Standard navigation evaluations focus on goal arrival while pausing simulation during model inference, hiding pedestrian collisions and spatial rule violations caused by waiting in live crowds.

**Method.** RAC-NavBench builds 32 indoor, outdoor, and transitional scenes in UnrealZoo (15.8 km of routes, three nested crowd densities) that jointly score arrival, pedestrian avoidance, and surface compliance. Its training-free RAC-Harness pairs asynchronous waypoint buffering with a 10 Hz predictive guard to keep local motion safe between cloud calls.

<div align="center">
<img src="/images/vln/weekly-20261219-rac-nav.webp" alt="RAC-Nav indoor-outdoor social navigation benchmark and real-time safety guard results" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 1. RAC-NavBench spans 32 dynamic indoor and outdoor scenes, while RAC-Harness substantially improves safe arrivals under a running clock. <a href="https://arxiv.org/pdf/2612.28726v1#page=1">Original paper figure</a></figcaption>
</div>

**Evidence.** On the paired subset, frontier LLMs with a local planner average 78.1% PointGoal and 61.7% VLN arrival in moderate crowds, yet collision-free SafeSR drops to 21.1% and 12.5%. Under blocking execution, GPT-6.2 Astra pooled SafeSR falls from 17.2% paused to 6.3% in real time; RAC-Harness raises it 5.2x to 32.8% (28.1% on VLN, matching human teleoperation) and deploys on quadruped and humanoid robots.

**Assessment.** Bringing outdoor/transitional scenes, surface compliance, and wall-clock latency into one closed loop is a critical stress test for ground deployment. Quantitative real-robot trial counts and contact rates are not stated in the abstract and merit checking in the full text.

**Next step.** Track. Watch for the post-publication release of the benchmark routes and 10 Hz predictive guard code to replicate real-time clock baselines outdoors.

### 2. HeadFreeVLN
{: id="headfreevln"}

**Synthetic detours and virtual heading cut real-robot panoramic VLN collisions.**

**[Paper](https://arxiv.org/abs/2612.18017v1)** · Track: VLN · Continuous panoramic VLN and physical obstacle avoidance · R2R-CE, RxR-CE

**Problem.** Panoramic VLN policies perform well in static simulation, but training data rarely include mid-route obstacle detours, and rotating a physical chassis in place under actuation noise causes drift and wall collisions.

**Method.** HeadFreeVLN places procedural obstacles along navigation meshes, synthesizes history-consistent detours for lightweight policy post-training, and introduces a virtual heading (VH) interface that cyclically shifts 360-degree panoramas to decouple policy heading from chassis yaw for zero-rotation linear motion.

<div align="center">
<img src="/images/vln/weekly-20261219-headfreevln.webp" alt="HeadFreeVLN geometry-built detour post-training and virtual heading architecture" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. Left: mesh-based mid-route obstacle detour supervision. Right: cyclic panorama shifting decouples virtual heading from chassis rotation. <a href="https://arxiv.org/html/2612.18017v1#S3.F2">Original paper figure</a></figcaption>
</div>

**Evidence.** On held-out obstacles, post-training raises collision-free success (CFS) from 39.6% to 60.6%. Under actuation noise, VH lifts CFS by 11.0 percentage points over body rotation and cuts wall-collision steps by 58% on noisy R2R-CE and 56% on noisy RxR-CE. On a four-wheel-steered real robot, CFS rises from 0% to 80% while body rotation drops by 97.0%.

**Assessment.** Delivering large physical collision reductions without architectural changes is high-leverage engineering. However, virtual heading assumes omnidirectional or four-wheel-steered mobility and 360-degree sensing, so transfer to differential-drive or monocular platforms faces kinematic limits.

**Next step.** Reproduce. Evaluate the detour synthesis pipeline on standard differential-drive robots and verify whether clean R2R-CE accuracy regresses.

### 3. TERN
{: id="tern"}

**Direct pixel selection plus geometric execution lifts a single VLM to 87.8% on R2R-CE.**

**[Paper](https://arxiv.org/abs/2612.18284v2)** · Track: Embodied Agentic Navigation · Training-free continuous instruction navigation · R2R-CE, RxR-CE

**Problem.** Training-free agentic navigation often requires frequent model-environment turns to turn semantic plans into low-level motion, inflating token costs and relying on auxiliary detection, segmentation, or waypoint networks.

**Method.** TERN separates semantic reasoning from geometric execution: one general-purpose VLM gathers surrounding context in one turn (`observe4`) and picks visible floor targets in image space (`goto_pixel`), while a geometric executor grounds the pixel with depth and runs A* over a costmap. The VLM retains control over sensing timing, target selection, small adjustments, and stopping.

<div align="center">
<img src="/images/vln/weekly-20261219-tern.webp" alt="TERN multi-view pixel selection tools and call-count comparison" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. TERN combines four-view observation and pixel targeting with A* execution, sharply reducing model calls per episode. <a href="https://arxiv.org/html/2612.18284v2#S3.F2">Original paper figure</a></figcaption>
</div>

**Evidence.** On full R2R-CE and RxR-CE val-unseen splits, TERN reaches 87.8% and 93.9% success rates, exceeding the strongest baseline by 6.3 and 3.5 percentage points. In controlled R2R-CE rand100 ablations, the full interface lifts success from 77% to 88% while cutting tool calls by 62% and input tokens by 43%.

**Assessment.** Frontier VLMs can now ground walkable targets directly in pixels without dedicated waypoint predictors, and long A* strides are highly efficient in static simulation. Reliance on clean depth and geometric mapping still leaves dynamic obstacles and real-robot noise untested.

**Next step.** Read closely. Check the base VLM, wall-clock inference time, and path efficiency (SPL) to compare latency cost against trained policies.

### 4. ATHENA
{: id="athena"}

**A minimal two-tool harness tops six benchmarks and confirms high config sensitivity.**

**[Paper](https://arxiv.org/abs/2612.27944v1)** · Track: Embodied Agentic Navigation · Task-agnostic navigation harness · 6 benchmarks including R2R-CE

**Problem.** Existing agentic navigation harnesses often hard-code fixed workflows or task-specific modules, limiting reuse across instruction following, object search, and image-goal tasks while leaving extra components poorly ablated.

**Method.** ATHENA provides a minimal, task-agnostic harness with only two tool categories—perception and movement—over a top-down map built automatically from depth. The VLM freely chooses when to perceive, move via high-level tools, or invoke primitive actions without fixed orchestration.

<div align="center">
<img src="/images/vln/weekly-20261219-athena.webp" alt="ATHENA minimal two-tool task-agnostic navigation harness overview" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. ATHENA handles instruction, object-goal, image-goal, and multi-goal navigation with one shared set of perception and movement tools. <a href="https://arxiv.org/html/2612.27944v1#S1.F2">Original paper figure</a></figcaption>
</div>

**Evidence.** Without extra training, ATHENA outperforms prior agentic harnesses with real movement across six benchmarks and four task families, reaching 86.0% SR on R2R-CE with GPT-6-Astra, and deploys on a Unitree G1 for multi-room exploration. Its analysis shows evaluation configuration alone shifts SR by 12 points, perception bottlenecks object search more than movement, and stop verification or backtracking gives no consistent gains.

**Assessment.** Beyond the 86.0% score, the empirical warning that evaluation settings swing results by 12 points—and that extra scaffolding may not help—is crucial for benchmarking discipline. Quantitative real-robot success rates are not reported in the abstract.

**Next step.** Reproduce. Inspect the released R2R-CE evaluation configuration and adopt it as a standardized control harness for future ablations.

### 5. Nav-RUA
{: id="nav-rua"}

**An MCP tool server and SQLite Persistent Scene Atlas unify four indoor navigation tasks.**

**[Paper](https://arxiv.org/abs/2612.20497v1)** · Track: Embodied Agentic Navigation · Cross-task persistent indoor navigation · R2R-CE, MP3D ObjectNav

**Problem.** Domestic service robots must map spaces, recall seen objects, search for new targets, and follow route instructions over time, yet existing pipelines isolate tasks and discard maps after each episode.

**Method.** Nav-RUA runs one frozen VLM (DeepSeek-V4.1-Flash) over a shared MCP tool server backed by a reloadable SQLite Persistent Scene Atlas. The atlas maintains two parallel layers: a metric-topological layer (log-odds occupancy grid and GVD frontiers) and a 4D spatially hashed RGB-D keyframe layer annotated asynchronously by a FIFO VLM worker.

<div align="center">
<img src="/images/vln/weekly-20261219-nav-rua.webp" alt="Nav-RUA unified MCP tool server and persistent scene atlas architecture" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 1. A frozen VLM accesses a persistent SQLite Scene Atlas through a unified harness and MCP server to reuse spatial memory across four tasks. <a href="https://arxiv.org/html/2612.20497v1#S0.F1">Original paper figure</a></figcaption>
</div>

**Evidence.** Evaluated zero-shot with cleared maps per episode, the same harness reaches 63.0% SR / 40.2 SPL (3.84 m geodesic NE) on R2R-CE OpenNav-100 and 58.0% SR / 24.8 SPL on 100 MP3D ObjectNav episodes. In sequential ObjectNav, the agent queried the retained atlas in all 89 episodes with prior maps and inspected stored keyframes in 81 of them.

**Assessment.** Pairing MCP tool contracts with a reloadable SQLite scene database closely fits long-lived home robots. Because its R2R-CE and ObjectNav evaluations use hundred-episode subsets in simulation only, scores are not directly comparable to full-split baselines.

**Next step.** Read closely. Review the open-source MCP tool schema and asynchronous keyframe indexing to assess extensions to dynamic or outdoor spaces.

## Also worth reading
{: id="also-worth"}

### Open data, benchmarks, and simulation environments
{: id="open-data"}

- **RAC-NavBench.** 32 indoor, outdoor, and mixed scenes covering 15.8 km of routes and three crowd loads; project page lists code and dataset links, with full release planned upon publication. [Project page](https://rac-nav.github.io/)
- **CoEgoGuide.** 9.79 hours and 20.7 km of real outdoor guide-dog footage across three European cities pairing quadruped and human chest-camera views, with CoEgoNav and CoEgoQA. [Project page](https://ruipingl.github.io/CoEgoGuide/)
- **NavMoments.** Open-world step-level VLM navigation benchmark with over 10,000 questions and 20,000 real frames annotated with layered traversability and occlusion masks, showing 6–110 s decision times across 16 VLMs. [Paper](https://arxiv.org/abs/2612.25045v1)
- **IndoorUAV-v2 / Nav2Manip-Bench.** The former builds 10,000 2DGS indoor scenes and 2.7 million UAV-VLN tasks (release planned, [Project page](https://valyentinee.github.io/IndoorUAV-v2/)); the latter benchmarks cross-room navigation to physical grasping for VLNM (release planned).
- **Alpaca / CapabilityBench / RUABench.** Alpaca open-sources a social navigation mobile platform and ROS 2 stack ([Project page](https://alpacarobot2026.github.io)); CapabilityBench releases 23 multi-day household scenarios ([Codebase](https://github.com/CognitiveAISystems/CapabilityBench)); RUABench binds physics simulation to wall-clock inference latency ([Project page](https://ruabench.github.io/)).

### Navigation highlights and Robot Use Agent developments
{: id="rua-developments"}

- **LoopNav.** Closed-loop global spatial memory for lifelong ObjectNav reduces decision oscillation to 7.8%, gains up to 13.5 pp across OGN/OVON/GOAT-Bench, and succeeds in 63/75 real-world trials. [Paper](https://arxiv.org/abs/2612.28129v1)
- **Navigation-agent audits and multi-robot search.** [starRoboEval](https://arxiv.org/abs/2612.17522v1) finds untailored GPT-6-Astra reaches 84.2% (314/373) on VLN-CE while dropping sharply on most other benchmarks; [RAMP](https://arxiv.org/abs/2612.25795v1) eliminates violations via risk memory; [FRAME](https://arxiv.org/abs/2612.22655v1) lets edge 4B VLMs beat 32B baselines in collaborative search.
- **Discriminative planning and latent world models.** [DiscVLN](https://arxiv.org/abs/2612.22428v1) scores 121 action chunks in one pass (55.8% R2R-CE / 52.6% RxR-CE); [LARO](https://arxiv.org/abs/2612.26008v1) runs 10 Hz onboard image-goal navigation; SCOUT sets a 5 Hz perception-gap gate for edge open-vocabulary detectors.
- **Sub-second RUA runtimes.** [SPAR](https://arxiv.org/abs/2612.22941v1) reaches 92 ms/step (>10 Hz) with a 9B native RUA, [Lento 1.0](https://arxiv.org/abs/2612.18627v2) hits 0.89 s real-world latency via a minimal-complete interface, and [StreamRUA](https://arxiv.org/abs/2612.26902v1) cuts override latency from 8.09 s to 0.41 s via commit-time 3D checks.
- **Online monitoring and unattended RUA evolution.** [Glancer](https://arxiv.org/abs/2612.24607v1) runs a 4B online completion/failure judge at 29 ms, ReSET detects sequential failure change points, and [COHERE](https://arxiv.org/abs/2612.27471v1) runs 200+ unattended robot-hours; these monitors and async reflection loops transfer well to navigation agents.

## Trends and actions
{: id="trends-and-actions"}

**Trends**

- **Minimal training-free agentic navigation is resetting the VLN ceiling.** [TERN](#tern), [ATHENA](#athena), and starRoboEval show frontier VLMs reach 84%–88% on R2R-CE with minimal perception and geometric movement tools, narrowing the marginal gain of heavy task-specific pipelines.
- **Wall-clock latency plus dynamic agents has become the deployment divide.** [RAC-Nav](#rac-nav), NavMoments, RUABench, and StreamRUA show from multiple angles that paused-clock scores fail to predict real-world safety, making high-frequency local guards and asynchronous execution essential.
- **Persistent spatial memory and fast online monitors are converging.** [Nav-RUA](#nav-rua), LoopNav, RAMP, and Glancer point toward splitting long-horizon embodied agents into persistent queryable memory plus 20–30 ms status/anomaly judges rather than overloading a slow reasoning model.

**Research gaps**

- **Minimal agentic navigation remains untested under live crowds and wall-clock latency.** TERN and ATHENA set highs on static indoor R2R-CE, yet direct evidence is missing on whether long A* strides and multi-second cloud calls stay safe under outdoor crowd dynamics like RAC-Nav.
- **Evaluation protocols lack alignment.** ATHENA shows configuration choices alone shift SR by 12 points, while Nav-RUA, TERN, and starRoboEval evaluate on OpenNav-100, rand100/full splits, and 373-route subsets respectively, underscoring the need for shared protocol and cost reporting.

**Next steps**

- **High · Evaluation alignment** Reproduce the R2R-CE configurations from [ATHENA](#athena) and starRoboEval to build a local template reporting fixed splits, wall-clock latency, tool calls, and collision rates together.
- **High · Mechanism transfer** Adapt the 10 Hz predictive guard from [RAC-Nav](#rac-nav) and fast online judging from Glancer to add local avoidance and anomaly interruption between slow VLN planning steps.
- **Medium · Architecture reference** Inspect the MCP tool contracts and SQLite Scene Atlas implementation in [Nav-RUA](#nav-rua) to evaluate a cross-session multi-room ground navigation backbone.
- **Medium · Dataset tracking** Track full releases of RAC-NavBench and CoEgoGuide to expand testing across urban outdoor routes, mixed pedestrian traffic, and partial occlusions.

## Full index of works
{: id="full-index"}

All 168 distinct works in this issue are grouped below by VLN, embodied agentic navigation, Robot Use Agents, VLA manipulation, and other areas (deep-read papers link back via anchors).

<details markdown="1">
<summary>VLN, ObjectNav, and other navigation · 33 papers</summary>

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
<summary>Embodied agentic navigation · 8 papers</summary>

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
<summary>Robot Use Agents and other embodied agents · 42 papers</summary>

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
<summary>VLA and robot manipulation · 72 papers</summary>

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
<summary>Autonomous driving and other · 13 papers</summary>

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
