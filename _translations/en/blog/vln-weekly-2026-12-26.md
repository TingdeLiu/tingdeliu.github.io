---
layout: post
lang: en
translation_id: vln-weekly-2026-12-26
permalink: /en/vln-weekly-2026-12-26/
source_path: _posts/weekly-reports/2026-12-26-VLN-Weekly.md
source_url: /vln-weekly-2026-12-26/
source_revision_date: 2026-12-26
translation_updated: 2026-12-26
title: "Embodied Navigation Weekly · Issue 19"
date: 2026-12-26
last_modified_at: 2026-12-26
period_start: 2026-12-17
period_end: 2026-12-24
issue_number: 19
tags: [VLN, VLA, Embodied Navigation, Weekly Digest, arXiv]
categories: weekly
comments: false
author: Tingde Liu
toc: true
excerpt: "Canvas-VLN selects key views and adds executed paths, reaching 60.56% success on RxR-CE Val-Unseen. CoCo achieves 33.60% safe success on 500 urban routes, while OpenXNav documents human assistance across 16 field trials."
---

> **This issue** covers 197 new works · VLN 17 · embodied agentic navigation 12 · other directions 168 · WeChat 0

## Key findings
{: id="key-points"}

- **Frame selection matters most for route memory.** In continuous navigation, [Canvas-VLN](#canvas-vln) gains more from replacing the last eight frames with selected views than from adding path overlays and turn descriptions afterward.
- **Cross-task memory needs a way to check details.** [Etak](#etak) links routes through semantic regions and retrieves original views when text leaves a question unanswered.
- **Urban navigation poses two distinct tests.** [CoCo](#coco) measures safe arrival as traffic keeps moving. [OpenXNav](#openxnav) documents how a robot finds its way across transport modes and where people still help.

- **A wrong turn can be tested directly.** [GRONav](#gronav) separates route progress from arrival. [SCOPE](#scope) tests which cues rescue a task at the decision where the robot picks the wrong door.

## Deep reads
{: id="deep-reads"}

### 1. Canvas-VLN
{: id="canvas-vln"}

**Selecting useful views matters more than drawing a path on them.**

**[Paper](https://arxiv.org/abs/2612.29957v1)** · Track · VLN · Continuous instruction following · R2R-CE / RxR-CE

**Problem.** A robot may plan a right turn but only reach the junction. How can the next decision account for where it actually went?

**Method.** The model draws a path on the current view and executes a short prefix. Visibility, waypoint limits and turns govern which views it keeps. It projects traversed points back onto those views and describes turns between them.

<div align="center">
<img src="/images/vln/weekly-20261226-canvas-vln.webp" alt="Canvas-VLN · Figure 2. Executed waypoints go back onto earlier views for the next plan." width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. Executed waypoints go back onto earlier views for the next plan. <a href="https://arxiv.org/pdf/2612.29957v1#page=6">Source figure</a></figcaption>
</div>

**Evidence.** Table 4 compares the last eight frames, selected raw anchors and full memory. Val-Unseen success rates reach 41.98%, 52.09% and 53.83% on R2R-CE and 51.62%, 58.95% and 60.56% on RxR-CE. Training uses only official demonstrations from both tasks.

**Assessment.** Anchor selection accounts for the largest gain on both tasks. In Table 3, transition text alone reaches 54.75% on R2R-CE, so the value of overlays depends on the task.

**Next step.** Reproduce with the [public code](https://github.com/Haidarshow/Canvas-VLN) and measure repeated doorway entries by turn count.

### 2. Etak
{: id="etak"}

**Two familiar paths can form a new route if their junction really matches.**

**[Paper](https://arxiv.org/abs/2612.30218v2)** · Track · Embodied agentic navigation · Cross-task indoor navigation · HM3D-OVON / MMI-Nav

**Problem.** After separate bedroom-to-kitchen and kitchen-to-lounge trips, can a robot connect the bedroom to the lounge on its first attempt?

**Method.** Etak links trajectory fragments by semantic region and keeps raw frames and outcomes. A vision-language model consults memory and assigns local goals to a navigation model. Verifiers check motion, progress and task completion.

<div align="center">
<img src="/images/vln/weekly-20261226-etak.webp" alt="Etak · Figure 2. The reasoner retrieves routes while the executor and verifier report progress." width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. The reasoner retrieves routes while the executor and verifier report progress. <a href="https://arxiv.org/pdf/2612.30218v2#page=4">Source figure</a></figcaption>
</div>

**Evidence.** The paper reports absolute success gains over the strongest baseline on each benchmark of 25.0 percentage points on HM3D-OVON object search and 31.8 to 37.7 points on MMI-Nav multimodal instruction following.

**Assessment.** Similar kitchens could create false connections. The authors’ [code](https://github.com/I-ESC/Etak) and [data](https://huggingface.co/datasets/iesc/MMI-Nav) were inaccessible without credentials during this check, leaving reproducibility uncertain.

**Next step.** Follow up by testing whether the next task corrects false links between similar rooms on one floor.

### 3. CoCo
{: id="coco"}

**Offline reasoning still leaves robots waiting too long at crossings.**

**[Paper](https://arxiv.org/abs/2612.38342v1)** · Track · Embodied agentic navigation · Urban sidewalks · CityNav

**Problem.** Pedestrians and vehicles keep moving during inference. Will a gap still be open when the model finishes?

**Method.** A coding agent revises rules offline. At runtime, ordered checks for ground support, gaps and signals constrain the continuous planner without live language model calls.

<div align="center">
<img src="/images/vln/weekly-20261226-coco.webp" alt="CoCo · Figure 2. Yielding and passing rules exclude different candidate paths." width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. Yielding and passing rules exclude different candidate paths. <a href="https://arxiv.org/pdf/2612.38342v1#page=5">Source figure</a></figcaption>
</div>

**Evidence.** Table 3 reports 33.60% safe success and 34.40% timeouts across 500 CityNav test routes. Safe success reaches only 5.34% in native districts versus 43.63% in synthetic districts.

**Assessment.** The aggregate hides a district gap. Group averages cannot separate geometry, traffic density and route difficulty.

**Next step.** Reproduce with the [public evaluation code](https://github.com/SII-ESILab/CoCo), matching intersection counts and pedestrian density before comparing collisions and timeouts.

### 4. OpenXNav
{: id="openxnav"}

**A robot can control every step and still need help along the way.**

**[Paper](https://arxiv.org/abs/2612.39195v1)** · Track · Embodied agentic navigation · Indoor–outdoor travel · physical robot

**Problem.** On the way from a metro station to campus, when should the robot read signs and when should it consult a map?

**Method.** A foundation model uses panoramic history and poses to query maps or select a pixel. A fast controller projects the goal into three dimensions and plans locally while reasoning continues.

<div align="center">
<img src="/images/vln/weekly-20261226-openxnav.webp" alt="OpenXNav · Figure 1. Slow reasoning selects tools and goals while fast control handles local movement." width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 1. Slow reasoning selects tools and goals while fast control handles local movement. <a href="https://arxiv.org/pdf/2612.39195v1#page=3">Source figure</a></figcaption>
</div>

**Evidence.** The paper (§2.1) documents 16 trials covering 5.270 km, including a 1.723 km meal delivery round trip. Nobody took over motion control, but 3 trials required help with lift controls, gate access or loading food.

**Assessment.** The trials demonstrate travel across settings but cannot estimate unaided success on randomly sampled routes. The [repository](https://github.com/ZYT-AIM/OpenXNav) currently contains a README and assets only.

**Next step.** Repeat each route by day and night, logging requests for directions, physical assistance and motion takeovers separately.

### 5. GRONav
{: id="gronav"}

**A robot can cover most of a route and still miss the final turn.**

**[Paper](https://arxiv.org/abs/2612.36646v1)** · Track · VLN · Long-range language navigation · CARLA and a physical quadruped

**Problem.** Two buildings look alike, but the instruction refers to the one after a right turn. Which clues must survive map compression?

**Method.** GRONav matches landmarks together with the sequence of turns and selects keyframes by the combination of objects in view. A local policy learns geometry from monocular depth to follow each segment of the topological route.

<div align="center">
<img src="/images/vln/weekly-20261226-gronav.webp" alt="GRONav · Retrieval, frame selection and local navigation use action, semantic and geometric cues respectively." width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. Retrieval, frame selection and local navigation use action, semantic and geometric cues respectively. <a href="https://arxiv.org/pdf/2612.36646v1#page=4">Source figure</a></figcaption>
</div>

**Evidence.** In Table 6, the quadruped attempts each of 12 routes spanning 60–200 m 3 times. Success reaches 66.7% indoors and 44.4% outdoors. Mean outdoor route progress reaches 74.2%.

**Assessment.** Outdoor routes were longer on average, so the gap cannot be attributed entirely to the environment. Mean progress alone cannot locate failures near the goal.

**Next step.** Match route length and turn count, then mark the first wrong turn on each run.

### 6. NaviWAM
{: id="naviwam"}

**Video without waypoint labels can help robots follow instructions.**

**[Paper](https://arxiv.org/abs/2612.30565v1)** · Track · VLN · Continuous instruction following · RxR-CE

**Problem.** Route videos show what a traveler sees but rarely specify the correct waypoint at each step. How can they help train a policy?

**Method.** Trajectory prediction and next-frame feature prediction run separately with shared parameters. Labeled routes train both tasks. Video and instruction pairs train only the latter. At deployment the model predicts trajectories alone.

<div align="center">
<img src="/images/vln/weekly-20261226-naviwam.webp" alt="NaviWAM · The prediction paths share a network, so video supervision updates the navigation policy." width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. The prediction paths share a network, so video supervision updates the navigation policy. <a href="https://arxiv.org/pdf/2612.30565v1#page=3">Source figure</a></figcaption>
</div>

**Evidence.** With matched data and optimization budgets, the paper reports gains of 1.5 and 2.2 percentage points in RxR-CE success and path-length-weighted success. Additional videos add another 3.2 and 2.4 points, reaching 63.6% and 52.5%.

**Assessment.** These comparisons separate the effect of the training objective from that of extra data. A comparison with [Canvas-VLN](#canvas-vln), which uses official demonstrations alone, should match video exposure too.

**Next step.** Hold video duration constant and compare repeated versus novel routes on unseen scenes.

### 7. SCOPE
{: id="scope"}

**Knowing where the kitchen is may still leave the robot unsure which door to take.**

**[Paper](https://arxiv.org/abs/2612.37020v1)** · Track · Embodied agentic navigation · Indoor navigation memory diagnostics · HM3D and a physical robot

**Problem.** A robot reaches the hallway, knows the kitchen is nearby and walks back into the bedroom. Did it forget a fact or fail to recognize the way back?

**Method.** The researchers hold policy and execution fixed, vary memory and compare targeted corrections with sham prompts at the diagnosed decision. Their Experience Skeleton Memory (ESM) keeps key locations along the incoming path to match the current view to past travel.

<div align="center">
<img src="/images/vln/weekly-20261226-scope.webp" alt="SCOPE · The same closed-loop evaluation runs with different combinations of scene and episode memory." width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. The same closed-loop evaluation runs with different combinations of scene and episode memory. <a href="https://arxiv.org/pdf/2612.37020v1#page=4">Source figure</a></figcaption>
</div>

**Evidence.** Across 128 tasks in 64 HM3D scenes, the paper reports 35 failures even with ground-truth scene knowledge. Localization or matching accounted for 24. A targeted correction rescued 15 tasks versus 5 for sham prompts. On a physical robot, ESM completed 12 of 20 tasks versus 8 with structured episode memory.

**Assessment.** Intervening at one decision helps isolate which choice changed the outcome. The small physical trial leaves transfer to other buildings open.

**Next step.** At similar doorways, compare wrong returns after providing room names versus the incoming direction.

## Also worth reading
{: id="also-worth"}

**Memory and timing**

- **[ResetGuard](https://arxiv.org/abs/2612.38133v1)** · With an 800 ms decision period, early context rebuilds cut late responses from 55.4% to 4.1%.
- **[RING-Nav](https://arxiv.org/abs/2612.34244v1)** · Tool outcomes inform the next episode without weight updates.

**Field trials and aerial benchmarks**

- **[RTK-GNSS](https://arxiv.org/abs/2612.35759v1)** · A ground vehicle corrects lateral drift in cotton rows. The abstract lists no open data.
- **[ConRobo-Nav](https://arxiv.org/abs/2612.33888v1)** · Trains gait and avoidance separately on rough construction terrain. No code link in the abstract.
- **[TriNav-UAV](https://arxiv.org/abs/2612.32189v1)** · Indoor drones start from matched poses for category, instance and route tasks. Code and data releases are planned.
- **[EDT-Bench](https://arxiv.org/abs/2612.31889v1)** · Tests occlusions and elevation changes in UnrealZoo. No download link in the abstract.

**Robot-use agents (RUA)**

- **[When Should Robot-Use Agents Forget?](https://arxiv.org/abs/2612.41181v1)** · Clearing dialogue improves success by 44.3 percentage points after slips but costs 42.0 points on intact grasps.
- **[InfiniRUA](https://arxiv.org/abs/2612.32891v1)** · Compacts old context while handling the next task to reduce waiting.
- **[Continual RUA](https://arxiv.org/abs/2612.31068v1)** · Carries physical state across tasks and tests initial transfer to multi-target lifelong navigation in HabitatGS.

## Trends and next steps
{: id="trends-and-actions"}

**Trends**

- **Memories can expire.** [Canvas-VLN](#canvas-vln) preserves evidence of movement and [Etak](#etak) revises connections across tasks. The RUA slip experiment suggests rechecking memories when doors close or objects move.
- **Inference time changes which actions remain feasible.** [CoCo](#coco) generates rules offline and [OpenXNav](#openxnav) overlaps planning with motion. A useful comparison would measure pedestrian displacement between observation and action.

**Open question**

- When a route closes temporarily, can a robot invalidate just one segment while retaining useful landmarks?

**Next steps**

- **High · Reproduce** Randomly close a door in the same corridor and compare detours under full retention, complete resets and local updates.
- **Medium · Evaluate** Replay identical traffic with increasing decision delays and count missed gaps, collisions and timeouts.
- **Low · Follow up** Repeat trials in rural and off-road settings, separating localization drift from semantic errors.

## Full index
{: id="full-index"}

A covers both navigation tracks, B covers related methods and evaluations, and C groups other work by topic. Includes 3 late additions from 12/17.

<details markdown="1">
<summary>A · VLN and semantic navigation · 17 papers</summary>

- [SPM-Nav](https://arxiv.org/abs/2612.39390v1) · Tracks search progress across spaces and portals
- [Propose, then Execute](https://arxiv.org/abs/2612.38127v1) · Uses a lattice planner to avoid pedestrians
- [Fast-CogNav](https://arxiv.org/abs/2612.38771v1) · Cuts repeated visual reasoning during object search
- [GRONav](#gronav) · See review
- [Diffusion navigation](https://arxiv.org/abs/2612.36216v1) · Generates continuous paths from onboard views
- [Quarry](https://arxiv.org/abs/2612.38041v1) · Grounds language constraints in three-dimensional volumes
- [STORM](https://arxiv.org/abs/2612.35226v1) · Redetects objects after viewpoint changes
- [Lifelong navigation](https://arxiv.org/abs/2612.35901v1) · Uses regional context for successive goals
- [Reactive Control](https://arxiv.org/abs/2612.35640v1) · Adds reactive control to discrete VLN
- [Let Tokens Compete](https://arxiv.org/abs/2612.33969v1) · Selects visual evidence across frames
- [ConfluxNav](https://arxiv.org/abs/2612.34907v1) · Distills task specialists into one policy
- [FLARE-Nav](https://arxiv.org/abs/2612.34667v1) · Combines frequency learning with action refinement
- [NavCompose](https://arxiv.org/abs/2612.32110v1) · Learns composable transitions for image goals
- [NaviWAM](#naviwam) · See review
- [D2AVN](https://arxiv.org/abs/2612.30171v1) · Locates a target among multiple sound sources
- [Canvas-VLN](#canvas-vln) · See review
- [Alpamayo2 vs. Nav2](https://arxiv.org/abs/2612.31680v1) · Compares a visual policy with a modular stack in closed loop

</details>

<details markdown="1">
<summary>A · Embodied agentic navigation · 12 papers</summary>

- [MAC-Nav](https://arxiv.org/abs/2612.40565v1) · Shares evidence from reasoning traces across agents
- [ResetGuard](https://arxiv.org/abs/2612.38133v1) · Schedules context rebuilds ahead of demand
- [OpenXNav](#openxnav) · See review
- [CoCo](#coco) · See review
- [SCOPE](#scope) · See review
- [NavInOne](https://arxiv.org/abs/2612.37792v1) · Learns goal order, actions and completion together
- [OrbitVLN](https://arxiv.org/abs/2612.34840v2) · Orchestrates skills over panoramic observations
- [FS-Nav](https://arxiv.org/abs/2612.34800v1) · Coordinates fast and slow systems for zero-shot search
- [RING-Nav](https://arxiv.org/abs/2612.34244v1) · Uses past tool outcomes to choose the next call
- [WorldWalker](https://arxiv.org/abs/2612.30215v1) · Adds navigation tools and closed-loop training to a general agent
- [LociNav](https://arxiv.org/abs/2612.30051v1) · Reuses visual features by pose across searches
- [Etak](#etak) · See review

</details>

<details markdown="1">
<summary>B · Related methods and evaluations · 13 papers</summary>

- [When Should Robot-Use Agents Forget?](https://arxiv.org/abs/2612.41181v1) · Tests stale dialogue after grasp slips
- [SkyWard](https://arxiv.org/abs/2612.36200v1) · Estimates risk when local geometry fails
- [MemSeek](https://arxiv.org/abs/2612.36166v1) · Combines active search and memory-guided return
- [HomeBody](https://arxiv.org/abs/2612.36163v1) · Reuses scene knowledge across humanoid tasks
- [Embodied Agent Harnesses](https://arxiv.org/abs/2612.33998v1) · Surveys how agents interact with environments
- [RTK-GNSS](https://arxiv.org/abs/2612.35759v1) · Tests row following in cotton fields
- [ConRobo-Nav](https://arxiv.org/abs/2612.33888v1) · Separates locomotion and guidance on construction terrain
- [InfiniRUA](https://arxiv.org/abs/2612.32891v1) · Predicts context growth and compacts asynchronously
- [TriNav-UAV](https://arxiv.org/abs/2612.32189v1) · Matches scenes and starts across indoor flight tasks
- [MFDI](https://arxiv.org/abs/2612.31806v1) · Profiles how service robots adapt to changing constraints
- [EDT-Bench](https://arxiv.org/abs/2612.31889v1) · Tests drone tracking through occlusions
- [Continual RUA](https://arxiv.org/abs/2612.31068v1) · Persists state across mobile manipulation tasks
- [AeroDive](https://arxiv.org/abs/2612.30655v1) · Selects descent sites with multiple views and motion feedback

</details>

<details markdown="1">
<summary>C · Other areas · 155 papers</summary>

- **Robot-use agents and tools (21)** · [η₀](https://arxiv.org/abs/2612.40976v1), [STARS∗](https://arxiv.org/abs/2612.40330v1), [RUA-R1](https://arxiv.org/abs/2612.41437v1), [Obs2Act](https://arxiv.org/abs/2612.40783v1), [LoopRUA](https://arxiv.org/abs/2612.40549v1), [GroundedRUA](https://arxiv.org/abs/2612.41331v1), [WorldRUA](https://arxiv.org/abs/2612.38306v1), [JevBot](https://arxiv.org/abs/2612.38446v1), [VSAP](https://arxiv.org/abs/2612.36946v1), [StreamingRUA](https://arxiv.org/abs/2612.37232v1), [RUA-Arena](https://arxiv.org/abs/2612.37516v2), [LongRua-Mech](https://arxiv.org/abs/2612.36158v1), [ForceDuplex](https://arxiv.org/abs/2612.36391v1), [LiveRUA](https://arxiv.org/abs/2612.34811v1), [Keep Moving, Robot](https://arxiv.org/abs/2612.35234v1), [HoloAgent-1 Technical Report](https://arxiv.org/abs/2612.35204v1), [Datum](https://arxiv.org/abs/2612.35146v1), [Free-RUA](https://arxiv.org/abs/2612.32974v1), [Embodied Studio](https://arxiv.org/abs/2612.33569v1), [Robot Design-and-Use Agent](https://arxiv.org/abs/2612.30328v1), [AuroRUA](https://arxiv.org/abs/2612.31345v1)
- **Driving and road decisions (10)** · [Self-Evolving Agentic Verification of…](https://arxiv.org/abs/2612.41273v1), [Polarity-Aware Interactive Routing for…](https://arxiv.org/abs/2612.40282v1), [Driving-OPD](https://arxiv.org/abs/2612.38396v2), [Knowing Is Not Doing](https://arxiv.org/abs/2612.36909v1), [RT-Glance](https://arxiv.org/abs/2612.35707v1), [PhiDrive](https://arxiv.org/abs/2612.32028v1), [Does Reasoning Autonomously Drive?…](https://arxiv.org/abs/2612.31971v1), [R²-VLA](https://arxiv.org/abs/2612.30211v1), [Harnessing Frontier Models for…](https://arxiv.org/abs/2612.30158v1), [Measuring the Model, Not the Drive](https://arxiv.org/abs/2612.29585v1)
- **Mobility and control (13)** · [Mobility General Intelligence](https://arxiv.org/abs/2612.40144v1), [TrackMotif](https://arxiv.org/abs/2612.38358v1), [RoboChief](https://arxiv.org/abs/2612.38854v1), [PiP-X revisited](https://arxiv.org/abs/2612.40079v1), [Intent-Aware UAV Communications for…](https://arxiv.org/abs/2612.38678v1), [Whole-Body Coordination in Mobile…](https://arxiv.org/abs/2612.37522v1), [Learning Symbolic Control Barrier…](https://arxiv.org/abs/2612.36621v1), [FLEX](https://arxiv.org/abs/2612.36295v1), [Tell Me What You See](https://arxiv.org/abs/2612.33957v1), [A Cross-Embodiment Agent for Humanoid…](https://arxiv.org/abs/2612.35138v1), [WBC-Agent](https://arxiv.org/abs/2612.32725v1), [Density-Aware Policy Adaptation for…](https://arxiv.org/abs/2612.32859v1), [Learning-Based Cost Functions for…](https://arxiv.org/abs/2612.31010v1)
- **Spatial perception and scenes (12)** · [SplatWorlds](https://arxiv.org/abs/2612.40948v1), [Rethinking Scene Graphs in the…](https://arxiv.org/abs/2612.41457v1), [Re3D](https://arxiv.org/abs/2612.39166v1), [Memor](https://arxiv.org/abs/2612.38632v1), [Learning Embodied Spatial Hearing in…](https://arxiv.org/abs/2612.38003v1), [WeaveMem](https://arxiv.org/abs/2612.34096v1), [ReSegMap](https://arxiv.org/abs/2612.34265v1), [ViT4CD](https://arxiv.org/abs/2612.32889v1), [ScenePress](https://arxiv.org/abs/2612.33100v1), [Spatial Intelligence](https://arxiv.org/abs/2612.31362v1), [FLaME](https://arxiv.org/abs/2612.31692v1), [Beyond Scene Geometry](https://arxiv.org/abs/2612.30012v1)
- **World models and memory (14)** · [WAM Beats VLA on Most Tasks in a…](https://arxiv.org/abs/2612.41454v1), [R3M-WAM](https://arxiv.org/abs/2612.40741v1), [Selection, Not Compression](https://arxiv.org/abs/2612.39037v1), [Minecraft-CoT](https://arxiv.org/abs/2612.36183v1), [TreeHarness](https://arxiv.org/abs/2612.34417v2), [StateVLA](https://arxiv.org/abs/2612.34336v2), [Scaling Reinforcement Learning in…](https://arxiv.org/abs/2612.35592v2), [Rehearsal](https://arxiv.org/abs/2612.34257v1), [PLATO](https://arxiv.org/abs/2612.34276v1), [DR-JEPA](https://arxiv.org/abs/2612.35193v1), [Action Error Is Not Consequence](https://arxiv.org/abs/2612.35054v1), [NoteVLA](https://arxiv.org/abs/2612.33253v1), [CrossMemVLA](https://arxiv.org/abs/2612.30283v1), [STAGE-WAM](https://arxiv.org/abs/2612.29539v1)
- **Touch, grasping and dexterity (14)** · [SuTaR](https://arxiv.org/abs/2612.40558v1), [GRAM](https://arxiv.org/abs/2612.40603v1), [EquiKey](https://arxiv.org/abs/2612.40587v1), [Virtual Hand](https://arxiv.org/abs/2612.40013v1), [TouchICL](https://arxiv.org/abs/2612.37035v1), [PER](https://arxiv.org/abs/2612.37531v1), [ForceSteer](https://arxiv.org/abs/2612.37085v1), [DexWLA](https://arxiv.org/abs/2612.35449v1), [TARGET-VLA](https://arxiv.org/abs/2612.32937v2), [MatVLA](https://arxiv.org/abs/2612.33271v1), [The Teachable Robot](https://arxiv.org/abs/2612.30564v2), [TacFRS](https://arxiv.org/abs/2612.30045v1), [DexPrism](https://arxiv.org/abs/2612.29869v1), [Hyper-Dynamic Robot Manipulation](https://arxiv.org/abs/2612.29536v1)
- **Inference and action generation (19)** · [MF-OPD](https://arxiv.org/abs/2612.41128v1), [Trust Region Q-Adjoint Matching on…](https://arxiv.org/abs/2612.38580v1), [NUDGE](https://arxiv.org/abs/2612.38437v1), [MARLIN-VLA](https://arxiv.org/abs/2612.39048v1), [PlanSpan](https://arxiv.org/abs/2612.36206v1), [PipeKV](https://arxiv.org/abs/2612.37657v1), [Parallelizing Flows for One-Pass…](https://arxiv.org/abs/2612.37079v1), [Ordered Action Transport for…](https://arxiv.org/abs/2612.37738v1), [InfoGainVLA](https://arxiv.org/abs/2612.37219v1), [Where Low-Bit VLA Policies Fail](https://arxiv.org/abs/2612.35884v1), [VLA-PIM](https://arxiv.org/abs/2612.34230v1), [DyFlow](https://arxiv.org/abs/2612.35065v1), [CPAR](https://arxiv.org/abs/2612.35237v1), [WeavePace](https://arxiv.org/abs/2612.33332v1), [Intent-Aware Selective Correction for…](https://arxiv.org/abs/2612.32977v1), [Same Objective, Different Moments](https://arxiv.org/abs/2612.32184v1), [One Advantage, Many Denoising Steps](https://arxiv.org/abs/2612.30083v1), [Flow-GRO](https://arxiv.org/abs/2612.30686v1), [EventVLA](https://arxiv.org/abs/2612.29910v1)
- **Evaluation, reliability and safety (24)** · [ForeGuard](https://arxiv.org/abs/2612.41074v1), [Predicting What Matters](https://arxiv.org/abs/2612.38688v1), [Vision-Language-Action Models are…](https://arxiv.org/abs/2612.36153v1), [Raiden](https://arxiv.org/abs/2612.36361v1), [PIVOT](https://arxiv.org/abs/2612.36440v1), [CHIRP](https://arxiv.org/abs/2612.36473v1), [When Visual Signals Fade](https://arxiv.org/abs/2612.35168v1), [When Does Looking Help? Measuring…](https://arxiv.org/abs/2612.34519v1), [Vision-Language Judges Prevent Reward…](https://arxiv.org/abs/2612.33811v1), [Scaling by Structure](https://arxiv.org/abs/2612.35965v1), [QH Align](https://arxiv.org/abs/2612.34418v1), [Project MoMaInf](https://arxiv.org/abs/2612.35350v1), [Observing and Steering Affordance in…](https://arxiv.org/abs/2612.35018v1), [HATSUNE](https://arxiv.org/abs/2612.34118v1), [EmoSafe](https://arxiv.org/abs/2612.33970v1), [Counterfactual Ground Truth for Credit…](https://arxiv.org/abs/2612.35807v1), [Which Embodied Reasoning Fields…](https://arxiv.org/abs/2612.32213v1), [Instruction Following or Behavior…](https://arxiv.org/abs/2612.32277v1), [EgoChem](https://arxiv.org/abs/2612.32243v1), [Counterfactual Recoverability of…](https://arxiv.org/abs/2612.32650v1), [A2-VLA](https://arxiv.org/abs/2612.32655v1), [Hidden in Plain Pieces](https://arxiv.org/abs/2612.29963v1), [Executable but Not Composable](https://arxiv.org/abs/2612.30380v1), [CHARM](https://arxiv.org/abs/2612.30271v1)
- **Policy learning and generalization (18)** · [WSP4VLA](https://arxiv.org/abs/2612.41035v1), [ORIGIN-0](https://arxiv.org/abs/2612.40796v1), [Auriga-Atom](https://arxiv.org/abs/2612.40608v1), [What Should We Collect Next?…](https://arxiv.org/abs/2612.39999v1), [MARPLE](https://arxiv.org/abs/2612.39169v1), [Agent-Guided Reinforcement Learning…](https://arxiv.org/abs/2612.38679v1), [Learning to Generalize across Visual…](https://arxiv.org/abs/2612.37227v1), [Alignment-Keyed Replay](https://arxiv.org/abs/2612.36454v1), [Same Policy, Better View](https://arxiv.org/abs/2612.34207v1), [PARIS](https://arxiv.org/abs/2612.34830v1), [Experience Prompting](https://arxiv.org/abs/2612.34022v1), [Boosting Compositional Generalization…](https://arxiv.org/abs/2612.33834v1), [AfterImage](https://arxiv.org/abs/2612.34384v1), [No Single Recipe](https://arxiv.org/abs/2612.33472v1), [An Empirical Study of Nonparametric…](https://arxiv.org/abs/2612.33305v1), [Ego-LAM](https://arxiv.org/abs/2612.32128v1), [RoLT](https://arxiv.org/abs/2612.30082v1), [ReCo](https://arxiv.org/abs/2612.30528v1)
- **Other research (10)** · [FlexVLMs](https://arxiv.org/abs/2612.40807v1), [Speak, Plan, Switch](https://arxiv.org/abs/2612.37610v2), [From Semblions to Language in the…](https://arxiv.org/abs/2612.37634v1), [Exploring Simple Emergent Intelligence…](https://arxiv.org/abs/2612.37237v1), [EvolveSPI](https://arxiv.org/abs/2612.36417v1), [From AI/machine learning to governed…](https://arxiv.org/abs/2612.35342v1), [A Mobility-Centered Survey of…](https://arxiv.org/abs/2612.34170v1), [NeSyKC](https://arxiv.org/abs/2612.32773v1), [Can Multi-Agent Systems Synthesize…](https://arxiv.org/abs/2612.30367v1), [ACTS](https://arxiv.org/abs/2612.30580v1)

</details>
