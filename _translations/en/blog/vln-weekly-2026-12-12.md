---
layout: post
lang: en
translation_id: vln-weekly-2026-12-12
permalink: /en/vln-weekly-2026-12-12/
source_path: _posts/weekly-reports/2026-12-12-VLN-Weekly.md
source_url: /vln-weekly-2026-12-12/
source_revision_date: 2026-12-12
translation_updated: 2026-12-12
title: "Embodied Navigation Weekly · Issue 17"
date: 2026-12-12
last_modified_at: 2026-12-12
period_start: 2026-12-04
period_end: 2026-12-11
issue_number: 17
tags: [VLN, VLA, Embodied Navigation, Weekly Digest, arXiv]
categories: weekly
comments: false
author: Tingde Liu
toc: true
excerpt: "CityLoop evaluates urban navigation from request to arrival, while STEMFly reports gains on kilometer-scale outdoor UAV-VLN. LoopVLN and PRUDENT-Nav bring execution feedback, memory, and verification into navigation-agent runtimes."
---

> **This issue** covers 196 distinct works · VLN 32 · embodied agentic navigation 6 · other directions 158 · WeChat 0

## Key findings
{: id="key-points"}

- **Urban navigation is moving from isolated capabilities to full-route evaluation.** CityLoop connects navigation guidance, egocentric vision, continuous actions, and arrival verification, with measurable results under localization errors. [CityLoop](#cityloop)
- **Outdoor UAV-VLN now covers kilometer-scale instructions.** STEMFly improves success and path efficiency on the unseen-object test of OpenUAV and releases a revised evaluation protocol. [STEMFly](#stemfly)
- **Navigation-agent execution loops are becoming measurable.** LoopVLN reports success and high-level model calls on R2R-CE, while PRUDENT-Nav feeds failed arrival verification back into later search. [LoopVLN](#loopvln) · [PRUDENT-Nav](#prudent-nav) · [When NavBrain-VLN asks for help (previous issue)](/en/vln-weekly-2026-12-04/#navbrain-vln)
- **Robot-use agents explored several ways to reduce latency this week.** Code-based action representations, continuous trajectory generation, speculative execution, and action queues target end-to-end delay during physical interaction. Their runtime mechanisms merit follow-up for navigation agents.

## Deep reads
{: id="deep-reads"}

### 1. CityLoop
{: id="cityloop"}

**Urban navigation evaluation now connects requests, routes, and arrival.**

**[Paper](https://arxiv.org/abs/2612.09755v1)** · Track: VLN · City-scale outdoor navigation · Online maps, 2DGS simulation, and a physical robot

**Problem.** Urban navigation often evaluates map guidance, egocentric recognition, and robot execution separately, obscuring how localization errors compound over long routes.

**Method.** CityLoop connects online navigation, 2D Gaussian Splatting simulation, and a physical robot through a shared policy interface, with controllable localization errors. RouteGround trains route understanding, visual grounding, conflict handling between guidance and vision, and full-route execution in stages.

<div align="center">
<img src="/images/vln/weekly-20261212-cityloop.webp" alt="CityLoop urban navigation loop from request to arrival" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 1. CityLoop connects request parsing, route guidance, continuous execution, and arrival feedback through one interface. <a href="https://arxiv.org/html/2612.09755v1#S0.F1">Original paper figure</a></figcaption>
</div>

**Evidence.** The abstract reports that RouteGround raises keypoint decision accuracy from 47.6% to 78.4% with accurate localization and from 26.0% to 59.0% with medium localization error. Complete 2DGS route success is 46.0% and 32.0%, respectively. The preliminary zero-shot robot evaluation succeeds in 6 of 20 trials.

**Assessment.** A complete urban route links global maps, street-level vision, and closed-loop execution, adding a setting that indoor benchmarks do not cover. The physical sample remains small, and the 2DGS result under medium error shows localization robustness remains a bottleneck.

**Next step.** Track. Check whether the repository provides reusable maps, routes, and 2DGS scenes, then reproduce the evaluation across route lengths and localization perturbations.

### 2. STEMFly
{: id="stemfly"}

**Kilometer-scale routes require sensors, temporal context, and episodic memory together.**

**[Paper](https://arxiv.org/abs/2612.11683v1)** · Track: VLN · Kilometer-scale outdoor UAV instruction following · OpenUAV

**Problem.** Existing UAV-VLN methods often rely on RGB and sparse keyframes. Long flights can lose motion cues and historical landmarks, while termination decisions remain unreliable.

**Method.** STEMFly adds IMU and depth signals to language prompts, selects observations with greater visual diversity over time, and uses episodic memory to verify navigation results and arrival.

<div align="center">
<img src="/images/vln/weekly-20261212-stemfly.webp" alt="STEMFly sensor grounding, temporal observations, and episodic memory" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 1. STEMFly combines multimodal prompts, temporally diverse observations, and episodic memory. <a href="https://arxiv.org/html/2612.11683v1#S3.F1">Original paper figure</a></figcaption>
</div>

**Evidence.** On the original OpenUAV Test Unseen Object split, the paper reports an absolute Success Rate gain of 7.89 percentage points, a 6.32-point gain in Success weighted by Path Length, and a 9.25-meter reduction in navigation error. The authors also release a revised benchmark protocol and report consistent gains on it.

**Assessment.** This work extends navigation from indoor rooms to long outdoor routes and provides a revised protocol to address annotation inconsistencies. UAV altitude and motion constraints differ from those of ground robots, so transfer to urban ground navigation requires separate validation.

**Next step.** Track. Compare the original and revised protocol splits and route lengths to determine whether the gains come from the method rather than the evaluation revision.

### 3. LoopVLN
{: id="loopvln"}

**Delegating local actions to a low-level policy reduces high-level calls.**

**[Paper](https://arxiv.org/abs/2612.08956v1)** · Track: embodied agentic navigation · Continuous-environment instruction following · OpenNav-100, R2R-CE, RxR-CE

**Problem.** When the same high-level vision-language model handles route reasoning and emits primitive actions step by step, even routine doorway traversal can trigger frequent calls and increase latency and cost.

**Method.** The outer model assigns local subgoals. A compact inner VLA closes the loop by predicting short action chunks from continuous observations. The runtime monitors completion, interruption, or budget exhaustion, then returns an execution report for high-level replanning.

<div align="center">
<img src="/images/vln/weekly-20261212-loopvln.webp" alt="LoopVLN dual-loop architecture for high-level reasoning and low-level action execution" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. The outer VLM selects subgoals while the inner VLA executes closed-loop actions and reports state for replanning. <a href="https://arxiv.org/html/2612.08956v1#S3.F2">Original paper figure</a></figcaption>
</div>

**Evidence.** On OpenNav-100, success is 77.7%, 6.0 percentage points above the strongest baseline. High-level VLM calls fall by 69.2%, and median episode time is 8.9 times shorter. Success is 74.3% on R2R-CE val-unseen and zero-shot success is 72.1% on RxR-CE. The Unitree G1 completes all 30 trials across three real-world scenes.

**Assessment.** Separating route-level reasoning from local execution makes model-call costs measurable. The work also changes the action policy and training data, so component ablations and end-to-end deployment latency remain important.

**Next step.** Reproduce. Hold the high-level model and task set fixed, then record calls, end-to-end latency, route deviation, and recovery success.

### 4. PRUDENT-Nav
{: id="prudent-nav"}

**Verification failures update search state instead of trusting stale candidates again.**

**[Paper](https://arxiv.org/abs/2612.14496v1)** · Track: embodied agentic navigation · Lifelong ObjectNav · GOAT-Bench, HM3D

**Problem.** Retrieving a plausible target from scene memory does not guarantee that the current viewpoint can confirm the object or task completion. If failures are not retained, later searches may repeat the same attempt.

**Method.** A verification-gated decision loop coordinates candidate assessment, goal-conditioned viewpoint grounding, and arrival validation. Rejections update candidate eligibility. Dual-perspective episodic memory separately stores confirmed request-stop associations and candidate-specific verification findings.

<div align="center">
<img src="/images/vln/weekly-20261212-prudent-nav.webp" alt="PRUDENT-Nav verification-gated decisions and episodic memory architecture" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 3. PRUDENT-Nav connects candidate assessment, viewpoint grounding, arrival checks, and search-state updates after failure. <a href="https://arxiv.org/html/2612.14496v1#S3.F3">Original paper figure</a></figcaption>
</div>

**Evidence.** On GOAT-Bench, Success Rate is 81.65% and SPL is 55.50%. Under the stricter 0.25-meter success criterion, the paper reports gains of 13.89% in Success Rate and 10.67% in SPL over the best comparison. Success Rate is 81.10% on HM3D-v2 and 63.35% on HM3D-OVON.

**Assessment.** The results support using failed verification to update later exploration. Gains combine verification, episodic memory, and cost-aware exploration, so ablations are needed to isolate their contributions.

**Next step.** Reproduce. Disable failure feedback, memory, and cost terms independently, then measure repeated candidates, exploration distance, and task success.

## Also worth a look
{: id="also-worth"}

### Open data, benchmarks, and simulation environments
{: id="open-data"}

- **FireNav.** An indoor-fire search-and-rescue benchmark with 36 scenes and 1,623 ObjectNav and PersonNav episodes. The paper provides data, code, and demonstrations. [Project and downloads](https://firenav.github.io/)
- **CityLoop.** A city-scale navigation sandbox connects online maps, 2DGS simulation, and physical robots through a shared policy interface. Code is public. The paper does not confirm whether complete map and route data are downloadable. [Code repository](https://github.com/lalayang123456-ctrl/cityloop)
- **OpenUAV / STEMFly.** The outdoor long-range UAV-VLN benchmark has a revised evaluation protocol, and the authors have published the code. [Project and protocol](https://github.com/iLearn-Lab/NeurIPS26-STEMFly)
- **Robot Daily Exam.** A continuous-work benchmark for RUAs covers 6 workplace types over 10 consecutive workdays each, testing cross-day memory and self-improvement. The code repository is public. [Project and benchmark](https://github.com/tapeo-ai/robot-daily-exam)

### Robot-use agent developments
{: id="rua-developments"}

- **Lower latency and action representations.** [PyRUA-Coder](https://arxiv.org/abs/2612.17172v1) uses code-based actions and reports about 1 second per inference turn. [Unified-RUA](https://arxiv.org/abs/2612.16356v1) combines continuous trajectories with tool calls, [FlashRUA](https://arxiv.org/abs/2612.13580v3) uses preemptible action queues, and [SpecRUA](https://arxiv.org/abs/2612.14929v1) prepares tool calls in parallel with reasoning and robot execution.
- **RUAcc-3D.** Chip and harness co-design targets decode bottlenecks and reports lower task latency on RoboDojo and LIBERO-Pro. [Paper](https://arxiv.org/abs/2612.11103v1)
- **LoNG.** A humanoid combines locomotion, gaze, and navigation in one policy. Goal-reaching is 80.9% on rough-terrain simulation, and the real robot reaches goals beyond 20 meters. [Paper](https://arxiv.org/abs/2612.15247v1)
- **SpatialRT.** The simulation system and SpatialWorld aim to provide continuous city-scale scenes across indoor and outdoor spaces. The paper reports large-scale parallel speedups, making it a candidate infrastructure for outdoor embodied training. [Paper](https://arxiv.org/abs/2612.14607v2)

## Trends and actions
{: id="trends-and-actions"}

**Trends**

- CityLoop and STEMFly extend evaluation to complete urban routes and kilometer-scale flight. Outdoor navigation evidence increasingly includes localization perturbations, long-range success, and physical-robot runs.
- LoopVLN and PRUDENT-Nav both feed execution feedback back into high-level planning. The first optimizes action-loop calls and latency, while the second updates search state after failed arrival verification.
- Several robot-use papers target action representation and runtime latency. Their shared question is how to preserve safety checks after physical state changes while using queued actions, trajectory tokens, or parallel tool calls.

**Research gap**

- City-scale and kilometer-scale outdoor results use different tasks and platforms. Reusable long-route data for ground robots in urban, rural, and field environments remains limited, as do localization-perturbation protocols and a shared path-completion metric.

**Next steps**

- **High · Data review** Reproduce FireNav and OpenUAV data and protocols, recording licenses, scene coverage, route lengths, and train/test splits.
- **High · Evaluation** Build urban and rural long-route tests for ground robots, reporting success, route deviation, localization perturbation, and end-to-end latency consistently.
- **Medium · Mechanism transfer** Combine LoopVLN's local action queue with PRUDENT-Nav's cooling of failed candidates in one navigation harness, measuring calls and repeated searches separately.
- **Medium · Track** Record per-step inference, closed-loop latency, and recovery after interruption for PyRUA-Coder, Unified-RUA, and FlashRUA before assessing transfer to mobile navigation.

## Full index
{: id="full-index"}

Browse this issue's distinct works across VLN, embodied agentic navigation, robot-use agents, manipulation, and adjacent areas.

<details markdown="1">
<summary>VLN, ObjectNav, and other navigation · 32 works</summary>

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
<summary>Embodied agentic navigation · 6 works</summary>

- [EleNav](https://arxiv.org/abs/2612.07016v1)
- [LoopVLN](#loopvln)
- [CityLoop](#cityloop)
- [NeuroSafeNav](https://arxiv.org/abs/2612.10030v1)
- [NavRelay](https://arxiv.org/abs/2612.10984v1)
- [PRUDENT-Nav](#prudent-nav)

</details>

<details markdown="1">
<summary>Robot-use agents and other embodied agents · 26 works</summary>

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
<summary>VLA and robotic manipulation · 123 works</summary>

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
<summary>Autonomous driving and other topics · 9 works</summary>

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


