---
layout: post
lang: en
translation_id: vln-weekly-2026-12-04
permalink: /en/vln-weekly-2026-12-04/
source_path: _posts/weekly-reports/2026-12-04-VLN-Weekly.md
source_url: /vln-weekly-2026-12-04/
source_revision_date: 2026-12-12
translation_updated: 2026-12-12
title: "Embodied Navigation Weekly · Issue 16"
date: 2026-12-04
last_modified_at: 2026-12-12
period_start: 2026-11-28
period_end: 2026-12-03
issue_number: 16
tags: [VLN, VLA, Embodied Navigation, Weekly Digest, arXiv]
categories: weekly
comments: false
author: Tingde Liu
toc: true
excerpt: "With the same planner backbone, ANCHOR improves arrival rates while route fidelity falls. ScoutNav splits local evidence gathering from remote action selection, reducing API calls from 20.7 to 11.0 per episode."
---

> **This issue** covers 205 distinct works · VLN 12 / embodied agentic navigation 13 · Other directions 180 · WeChat 0

## Key findings
{: id="key-points"}

- **Where should a fixed-size map keep its detail?** Comparing a coverage-aware map with a single-scale map shows what adaptive resolution contributes. [CoReMem](#coremem)
- **Navigation decisions have two distinct costs.** Depth queries and history lookups incur API charges, while route deviations require a trajectory measure beyond reaching the goal. [ScoutNav](#scoutnav) · [ANCHOR](#anchor)
- **What remains after the robot reaches the door?** A separate interactive-task success rate brings actions such as opening a door or retrieving an object into the completion criterion. [HarnessNav-0](#harnessnav)
- **When should a robot ask for help?** On R2R-CE, the same external model yields higher success with learned requests than with random requests. [NavBrain-VLN](#navbrain-vln)

## Deep reads
{: id="deep-reads"}

### 1. CoReMem
{: id="coremem"}

**A fixed-size map can preserve detail at junctions as the route grows.**

**[Paper](https://arxiv.org/abs/2612.01187v1)** · Track · VLN · Long-horizon instruction following · R2R-CE / RxR-CE

**Problem.** When a robot returns to a junction, its visual history has grown, while a fixed-range local map may already have dropped the rooms it passed.

**Method.** RGB-D observations accumulate in a common coordinate frame. Coarse nodes retain explored space, and the remaining budget refines local geometry. The frozen policy reads an encoding of these nodes and the objects associated with each region.

<div align="center">
<img src="/images/vln/weekly-20261204-coremem.webp" alt="CoReMem architecture and information flow" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. The map retains coverage before allocating nodes to local geometry and linking objects to regions. <a href="https://arxiv.org/html/2612.01187v1#S2.F2">Original figure</a></figcaption>
</div>

**Evidence.** On the continuous unseen validation splits, the authors report a success rate (SR) of 63.8% and path-length-weighted success (SPL) of 57.6% on R2R-CE. On RxR-CE these are 61.8% and 53.5%. The single-scale map reaches 60.9% SR in the R2R-CE ablation.

**Assessment.** The single-scale comparison isolates the value of node allocation more closely. On a physical robot, pose drift could merge neighboring doorways into one region.

**Next step.** Reproduce with a fixed node count and policy. Compare SR and SPL by route length and whether a junction is revisited.

### 2. ScoutNav
{: id="scoutnav"}

**A local model gathers evidence while the remote model decides when to move or stop.**

**[Paper](https://arxiv.org/abs/2611.41535v1)** · Track · embodied agentic navigation · Zero-shot instruction following · R2R-CE Rand100

**Problem.** A single move can incur several remote calls to query depth or retrieve an earlier view. Which of those calls can a local model take over?

**Method.** A local Scout retrieves observations and depth, then passes evidence and a scene sketch to the Decider. The Decider can ask for more before moving or stopping. If a waypoint is infeasible, repair stays near the chosen direction.

<div align="center">
<img src="/images/vln/weekly-20261204-scoutnav.webp" alt="ScoutNav architecture and information flow" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. Local evidence gathering, remote decision-making and waypoint checks occupy distinct steps within one move. <a href="https://arxiv.org/html/2611.41535v1#S3.F2">Original figure</a></figcaption>
</div>

**Evidence.** On the Rand100 subset of continuous R2R-CE val-unseen, the authors report 82% SR for the API-only baseline and 86% for ScoutNav with GPT-6-Astra. API calls fall from 20.7 to 11.0 per episode, and list-price API cost falls to 46.5% of the baseline.

**Assessment.** This comparison helps size a remote-call budget. The sample contains 100 episodes, and a deployment budget also needs local inference time and energy.

**Next step.** Reproduce on matched episodes and log remote charges, local inference time and end-to-end latency.

### 3. ANCHOR
{: id="anchor"}

**Pre-execution checks can improve arrival rates while route fidelity still needs its own measure.**

**[Paper](https://arxiv.org/abs/2612.02981v1)** · Track · embodied agentic navigation · Zero-shot navigation · 100 unseen R2R-CE episodes

**Problem.** A correct image reference can still produce an unreachable base position. In a multi-step task, a bad destination can also corrupt the checklist used for the next step.

**Method.** The planner submits one typed action per turn. The runtime converts image or map points into metric goals, verifies them before motion, and updates spatial memory and the checklist from execution outcomes.

<div align="center">
<img src="/images/vln/weekly-20261204-anchor.webp" alt="ANCHOR architecture and information flow" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. The runtime handles geometric adaptation, pre-motion checks and post-motion verification between proposal and execution. <a href="https://arxiv.org/html/2612.02981v1#S3.F2">Original figure</a></figcaption>
</div>

**Evidence.** On a 100-episode subset of continuous R2R-CE val-unseen, the paper reports 48% and 63% SR for AgenticNav and ANCHOR with Qwen3.8-27B. Their normalized dynamic time warping scores (nDTW) are 61.58 and 56.40. ANCHOR also uses MolmoPoint-8B for pointing.

**Assessment.** Arrival and instruction-path fidelity move in different directions here. The system comparison also changes the pointing component, so it cannot isolate the effect of pre-motion checks.

**Next step.** Reproduce with a fixed pointing module, toggling verification and recording SR, nDTW and recovery after rejection.

### 4. HarnessNav-0
{: id="harnessnav"}

**Adding interactions such as opening a door makes end-to-end task completion measurable.**

**[Paper](https://arxiv.org/abs/2612.01281v1)** · Track · embodied agentic navigation · Interactive navigation · MolmoSpaces-MuJoCo

**Problem.** When an instruction requires changing an object's state before moving on, reaching the vicinity completes only part of the task.

**Method.** The agent maintains a semantic topological graph, decomposes tasks and replans from observed progress. A skill layer composes navigation and interaction, and a robot layer translates calls into platform-specific controls.

<div align="center">
<img src="/images/vln/weekly-20261204-harnessnav.webp" alt="HarnessNav-0 architecture and information flow" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 2. The three layers let the planner revise its next step from the outcome of an executed skill. <a href="https://arxiv.org/html/2612.01281v1#S3.F2">Original figure</a></figcaption>
</div>

**Evidence.** The authors report 34.1% SR on navigation-only tasks and 22.73% on interactive tasks in MolmoSpaces-MuJoCo. They also demonstrate the system on hardware. Both success rates come from simulation.

**Assessment.** The two task sets differ in difficulty, so their gap does not estimate an interaction skill's failure rate. For deployment, failures at arrival, contact and state verification need separate counts.

**Next step.** Track arrival, interaction success and final completion separately on a matched set of doorway tasks.

### 5. NavBrain-VLN
{: id="navbrain-vln"}

**A navigation policy can learn when to ask a general-purpose vision-language model to check a turn.**

**[Paper](https://arxiv.org/abs/2612.05398v1)** · Embodied agentic navigation · Continuous instruction following · R2R-CE / RxR-CE

**Problem.** Two pixel goals can lead down the same corridor or into different branches of a junction. Which disagreements warrant a second opinion?

**Method.** The policy learns from demonstrations weighted by difficulty, then corrects errors uncovered in simulation. Online reinforcement learning groups candidate goals by physical route and emphasizes decisions where plausible routes differ in quality. At inference, the policy can issue CALL to ask a general-purpose model to approve its proposal or take over for up to three high-level decisions.

<div align="center">
<img src="/images/vln/weekly-20261204-navbrain-vln.webp" alt="NavBrain-VLN training stages, selective assistance and a real robot rollout" width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 1. Training and simulation results appear above. Red dots below mark the goals the robot policy selects in its front view. <a href="https://arxiv.org/pdf/2612.05398v1#page=1">Original figure</a></figcaption>
</div>

**Evidence.** Tables 6 and 7 report 79.3% success for the panoramic policy alone on R2R-CE val-unseen, 78.8% with random requests to Astra high and 82.5% with learned requests. On RxR-CE val-unseen, collaboration raises success from 83.8% to 87.7% while path-weighted success falls from 75.9% to 74.7%.

**Assessment.** Request timing deserves a separate evaluation. The authors tested collaboration only in simulation. On one quadruped, a single-front-view policy running offline without external assistance succeeded in 26 of 30 trials across six tasks.

**Next step.** Reproduce with matched routes and request counts. Compare random and learned requests on recovery rate, extra distance and waiting time.

## Also worth reading
{: id="also-worth"}

- <span id="note-2612-05553"></span>**[3DWorld-Nav](https://arxiv.org/abs/2612.05553v1)** · Lets the agent inspect reconstructed space from virtual viewpoints before moving.
- <span id="note-2612-01567"></span>**[ArbiterVLN](https://arxiv.org/abs/2612.01567v1)** · Two critics arbitrate between the policy proposal and bounded alternatives.
- <span id="note-2611-39028"></span>**[O-STaR](https://arxiv.org/abs/2611.39028v1)** · Updates likely object locations on a furniture-anchored graph.
- <span id="note-2612-06297"></span>**[RoboLINE](https://arxiv.org/abs/2612.06297v1)** · Evaluates reaching a destination while attending to a live speaker.

## Trends and next steps
{: id="trends-and-actions"}

**Trends**

- [CoReMem](#coremem) budgets map nodes and [ScoutNav](#scoutnav) budgets remote calls. Logging both on the same route would reveal which becomes limiting as route length grows.

- Route fidelity and arrival diverge in [ANCHOR](#anchor), while [HarnessNav-0](#harnessnav) separates arrival from interaction completion. Scoring path, destination and final object state independently would distinguish shortcuts from completed instructions.

**Open question**

- When a visible object can only be operated from a designated side, how do map detail and decision-call budgets affect task completion?

**Next steps**

- **High · Evaluate** Pair “go to the door” with “go around and open it from the other side” at the same start. Record stopping side, door state and cost per episode.

- **Medium · Reproduce** Plot completion against node count and remote calls separately for short and long routes to identify where extra budget still helps.

## Full index
{: id="full-index"}

Browse the two navigation tracks (A), transferable methods (B) and adjacent research (C).

<details markdown="1">
<summary>VLN and semantic navigation · 12 works</summary>

- [Mobile VLA Navigation Benchmark](https://arxiv.org/abs/2611.38808v1) · Separates velocity control, semantic goals and sensor dropout.
- [ReCoNav](https://arxiv.org/abs/2611.39103v1) · Triggers compensation for a quantized policy at uncertain decisions.
- [Nav3R](https://arxiv.org/abs/2611.39285v1) · Uses depth and confidence to filter reconstruction memory for navigation.
- [RANGER](https://arxiv.org/abs/2611.41562v1) · Learns diverse social navigation behaviors from interaction-rich data.
- [RecWM](https://arxiv.org/abs/2611.41827v1) · Allows predicted observations to revise the action within a rollout step.
- [ReGeoVLN](https://arxiv.org/abs/2612.01147v1) · Learns action-conditioned geometry while accounting for observation reliability.
- [CoReMem](#coremem) · See deep read.
- [BioAVNav](https://arxiv.org/abs/2612.01439v1) · Uses target identity and spatial agreement to reject distracting sounds.
- [ArbiterVLN](#note-2612-01567) · See reading note.
- [From Symbols to Scenes](https://arxiv.org/abs/2612.04066v1) · Trains in symbolic scenes and aligns visual features for ObjectNav.
- [NaviX-WAM](https://arxiv.org/abs/2612.05977v1) · Trains waypoint actions and predicted frames to describe the same transition.
- [RoboLINE](#note-2612-06297) · See reading note.

</details>

<details markdown="1">
<summary>Embodied agentic navigation · 13 works</summary>

- [BeliefNav](https://arxiv.org/abs/2611.38857v1) · Maintains beliefs over instruction stage and possible departure points.
- [MaRSNav](https://arxiv.org/abs/2611.38940v1) · Retrieves history for the current task and permits progress revisions.
- [O-STaR](#note-2611-39028) · See reading note.
- [RecurNav](https://arxiv.org/abs/2611.39306v1) · Separates current-route memory from lessons distilled across attempts.
- [EmbodiedBrain](https://arxiv.org/abs/2611.39655v1) · Lets the model manage memory and point to targets in overhead views.
- [Frontier-as-Token](https://arxiv.org/abs/2611.40343v1) · Assigns persistent frontier identities and accumulates evidence for stopping.
- [RetrACER](https://arxiv.org/abs/2611.40911v1) · Retrieves records by place to compare observations across visits.
- [ScoutNav](#scoutnav) · See deep read.
- [NavCWM](https://arxiv.org/abs/2611.41729v3) · Verifies a 3D scene program from observations before planning to a semantic goal.
- [HarnessNav-0](#harnessnav) · See deep read.
- [ANCHOR](#anchor) · See deep read.
- [NavBrain-VLN](#navbrain-vln) · See deep read.
- [3DWorld-Nav](#note-2612-05553) · See reading note.

</details>

<details markdown="1">
<summary>Transferable methods · 10 works</summary>

- [LoGo](https://arxiv.org/abs/2611.39475v1) · Transfers active visual sensing to gaze choices at junctions.
- [MicroDuck](https://arxiv.org/abs/2611.39991v1) · Tests voice-to-velocity control, bipedal walking and maze policies separately.
- [MURIS](https://arxiv.org/abs/2611.41423v1) · Tests reasoning about indoor space using map-centric questions.
- [PuzzleMixEscape](https://arxiv.org/abs/2612.00725v1) · Escape-room tasks distinguish missing clues from failed execution.
- [Temporal Hierarchical Diffusion](https://arxiv.org/abs/2612.00910v1) · Refines the immediate segment of a sparse route for online planning.
- [RETAIN](https://arxiv.org/abs/2612.00920v1) · A fixed-size object memory can retrieve a previously seen target.
- [UAV-ON 2.0](https://arxiv.org/abs/2612.01021v1) · The aerial object-search benchmark informs cross-view evaluation design.
- [OnQue](https://arxiv.org/abs/2612.01380v1) · Query-adaptive spatial graphs could localize previously seen landmarks.
- [NavOCR](https://arxiv.org/abs/2612.03322v1) · Separates route-relevant signage from incidental text for landmark grounding.
- [EviPilot](https://arxiv.org/abs/2612.05163v1) · Retains intermediate tool outputs for tracing a planning decision.

</details>

<details markdown="1">
<summary>Adjacent research · 170 works</summary>

- **Driving policies and evaluation (12)** · [Patronus](https://arxiv.org/abs/2611.38400v1), [InterScenes](https://arxiv.org/abs/2611.38619v1), [GWMDriveVLA](https://arxiv.org/abs/2611.40897v1), [CoMeT-VLA](https://arxiv.org/abs/2612.01352v1), [Trailblazer](https://arxiv.org/abs/2612.01806v1), [Learning from Failures via Privileged…](https://arxiv.org/abs/2612.02720v1), [You Better Be Sure](https://arxiv.org/abs/2612.02825v1), [Loop2Scenic](https://arxiv.org/abs/2612.02878v1), [SafeRoute-MoE](https://arxiv.org/abs/2612.03080v1), [Look or Wait](https://arxiv.org/abs/2612.04672v1), [Coarse-to-Refine](https://arxiv.org/abs/2612.04922v1), [DriveZip](https://arxiv.org/abs/2612.06007v1)
- **Aerial navigation and perception (10)** · [PAWN](https://arxiv.org/abs/2611.38696v1), [UAV-CinePilot](https://arxiv.org/abs/2611.39384v1), [FaB-Fly](https://arxiv.org/abs/2612.01211v1), [AeroVLA+](https://arxiv.org/abs/2612.03001v1), [When Vision Falters](https://arxiv.org/abs/2612.03092v1), [WAVE-Nav](https://arxiv.org/abs/2612.03100v1), [AeroChrono](https://arxiv.org/abs/2612.03337v2), [SURE](https://arxiv.org/abs/2612.03878v1), [SpatioSight](https://arxiv.org/abs/2612.04110v1), [PalmEV](https://arxiv.org/abs/2612.05193v1)
- **Mapping, localization and motion planning (8)** · [Enhanced Magnetic-Inertial Odometry…](https://arxiv.org/abs/2611.38539v1), [Short--Long Memory Cooperation for…](https://arxiv.org/abs/2611.38765v1), [Lateral Reciprocal Collision Avoidance](https://arxiv.org/abs/2611.39744v1), [LP-LIL](https://arxiv.org/abs/2611.41363v1), [Complete3D](https://arxiv.org/abs/2612.03578v1), [Safe Multi-Robot Planning under…](https://arxiv.org/abs/2612.04167v1), [Learning Visual Navigation Policies…](https://arxiv.org/abs/2612.04842v1), [In4Graph](https://arxiv.org/abs/2612.04994v1)
- **Robot perception and world models (22)** · [ATLAS](https://arxiv.org/abs/2611.39194v1), [Demo2Skill](https://arxiv.org/abs/2611.39453v1), [AWAM-0](https://arxiv.org/abs/2611.39553v1), [Self-Improving Embodied Agents](https://arxiv.org/abs/2611.39809v2), [WorldAug](https://arxiv.org/abs/2611.40282v1), [FreeAct](https://arxiv.org/abs/2611.40406v1), [PhysiOmniDuplex-Bench](https://arxiv.org/abs/2611.40424v1), [VLA3](https://arxiv.org/abs/2611.40705v1), [Code2RSI](https://arxiv.org/abs/2611.40749v1), [PhysQ2QBench](https://arxiv.org/abs/2611.40807v1), [ReCal-VLA](https://arxiv.org/abs/2611.41252v1), [RAPID](https://arxiv.org/abs/2611.41658v1), [Physical AI through Touch](https://arxiv.org/abs/2612.00636v1), [Anticipating Physical Consequences](https://arxiv.org/abs/2612.01845v1), [World-as-Prompt](https://arxiv.org/abs/2612.03472v2), [EPGS-World](https://arxiv.org/abs/2612.03496v1), [Look Back, Look Ahead, Act Now](https://arxiv.org/abs/2612.04141v1), [EgoWearGen](https://arxiv.org/abs/2612.05088v1), [WBench-Long](https://arxiv.org/abs/2612.05396v1), [EditableWorlds](https://arxiv.org/abs/2612.05581v1), [Learning Task Completion](https://arxiv.org/abs/2612.05789v1), [Next-WAM](https://arxiv.org/abs/2612.05971v1)
- **Inference efficiency and compression (16)** · [Parameter-Efficient Multi-Task…](https://arxiv.org/abs/2611.39685v1), [PruneCheck](https://arxiv.org/abs/2611.40453v1), [MOSAIC-VLA](https://arxiv.org/abs/2611.40787v1), [Two Bits per Weight, One Demo per Task](https://arxiv.org/abs/2611.41603v2), [RONDO](https://arxiv.org/abs/2612.00673v1), [Residual Ordered Action Tokenization](https://arxiv.org/abs/2612.00919v1), [Resource-Efficient Cloud-Assisted VLA…](https://arxiv.org/abs/2612.00984v1), [CUE-VLA](https://arxiv.org/abs/2612.01383v1), [Scaling Gain Estimator](https://arxiv.org/abs/2612.02941v1), [Language-Guided Vision-Token…](https://arxiv.org/abs/2612.03186v1), [SnapAct](https://arxiv.org/abs/2612.03522v1), [System-Level Pipeline Architectures…](https://arxiv.org/abs/2612.04953v1), [Lower Cost, Better Actions](https://arxiv.org/abs/2612.05002v1), [PEACH](https://arxiv.org/abs/2612.05027v1), [JPT-Pruner](https://arxiv.org/abs/2612.05108v1), [StriPE](https://arxiv.org/abs/2612.05221v1)
- **Task evaluation and data (24)** · [ReflexMem](https://arxiv.org/abs/2611.38435v1), [Success Rates Are Not Model Properties](https://arxiv.org/abs/2611.38676v2), [Rewarding Success as Risk](https://arxiv.org/abs/2611.39445v1), [Robo-EMG](https://arxiv.org/abs/2611.39508v1), [AIRoA MoMa](https://arxiv.org/abs/2611.40310v1), [RoboVerify](https://arxiv.org/abs/2611.40769v1), [HUMANO](https://arxiv.org/abs/2611.41337v1), [Look Before You Jump In](https://arxiv.org/abs/2611.41406v1), [A Dataset and Benchmark for…](https://arxiv.org/abs/2611.41449v1), [Zetta-RSR](https://arxiv.org/abs/2611.41455v2), [Robot-to-Robot Transfer of Public VLA…](https://arxiv.org/abs/2611.41730v1), [iCub-LeRobot](https://arxiv.org/abs/2612.00389v1), [Can VLMs Reason When to Stop for…](https://arxiv.org/abs/2612.00917v1), [SAGE-LabBench](https://arxiv.org/abs/2612.01851v1), [Can the General Public Teach Robots…](https://arxiv.org/abs/2612.02385v1), [Noise-Space Safety Corrector for…](https://arxiv.org/abs/2612.03665v1), [RoboIntervene](https://arxiv.org/abs/2612.05133v1), [Act with Sight, Verify by Touch](https://arxiv.org/abs/2612.05625v1), [What Transfers to Action](https://arxiv.org/abs/2612.05699v1), [ARISE](https://arxiv.org/abs/2612.05720v1), [Beyond Motion Execution](https://arxiv.org/abs/2612.05836v1), [Scaling Neural Network Verification…](https://arxiv.org/abs/2612.06067v1), [Agentic Data Curation](https://arxiv.org/abs/2612.06252v1), [Introspective Features for Failure…](https://arxiv.org/abs/2612.06308v1)
- **Memory, planning and recovery (19)** · [RoboRAM](https://arxiv.org/abs/2611.39179v1), [T4CT](https://arxiv.org/abs/2611.40505v1), [Towards Agentic Embodied Intelligence](https://arxiv.org/abs/2611.40518v1), [Heed](https://arxiv.org/abs/2611.41246v1), [MIKASA-Robo-MMM](https://arxiv.org/abs/2611.41642v1), [RAAG](https://arxiv.org/abs/2611.41672v1), [MIKU](https://arxiv.org/abs/2612.00519v1), [AlignVLA](https://arxiv.org/abs/2612.01027v1), [PRISM](https://arxiv.org/abs/2612.01586v1), [Agentic AI for Long-Horizon Robotic…](https://arxiv.org/abs/2612.01746v1), [ReViSE](https://arxiv.org/abs/2612.01887v1), [EmbodiEvo](https://arxiv.org/abs/2612.03276v1), [LongContextVLA](https://arxiv.org/abs/2612.03534v1), [Where Should VLA Policies Take Over?…](https://arxiv.org/abs/2612.03777v1), [PACE](https://arxiv.org/abs/2612.04051v1), [CARE-VLA](https://arxiv.org/abs/2612.05148v1), [Dual-Channel Human Intervention…](https://arxiv.org/abs/2612.05206v1), [Pass-Critic](https://arxiv.org/abs/2612.05317v1), [S2Mem](https://arxiv.org/abs/2612.06133v1)
- **Manipulation skills and policy learning (50)** · [Compatibility-Conditioned Policy…](https://arxiv.org/abs/2611.38725v1), [Unlocking Hidden Skills of Generalist…](https://arxiv.org/abs/2611.39249v1), [Lifted Bellman Linear Programming…](https://arxiv.org/abs/2611.39337v1), [GenVLA](https://arxiv.org/abs/2611.39395v2), [Decodable Targets but Incorrect Actions](https://arxiv.org/abs/2611.39429v1), [SimVLA 2.0](https://arxiv.org/abs/2611.39682v2), [Flow2Act](https://arxiv.org/abs/2611.39834v1), [QuadArm-VLA](https://arxiv.org/abs/2611.40244v1), [Eq.Bot](https://arxiv.org/abs/2611.40348v2), [CaAP](https://arxiv.org/abs/2611.40563v1), [GRAF-VLA](https://arxiv.org/abs/2611.40869v2), [Abstractions for Scaling…](https://arxiv.org/abs/2611.41000v1), [Act on the Low Frequencies](https://arxiv.org/abs/2611.41170v1), [SPINDLE](https://arxiv.org/abs/2611.41225v1), [Venture](https://arxiv.org/abs/2611.41235v1), [SkilledVLA](https://arxiv.org/abs/2611.41634v1), [Says Left, Reaches Right](https://arxiv.org/abs/2611.41640v1), [Adapting Vision-Language-Action…](https://arxiv.org/abs/2611.41679v1), [SpikeFlowVLA](https://arxiv.org/abs/2612.00997v1), [Regularized Online Residual RL for…](https://arxiv.org/abs/2612.01035v1), [GESTO](https://arxiv.org/abs/2612.01063v1), [When Attribute Cues Bypass Prohibitions](https://arxiv.org/abs/2612.01192v1), [SCAR](https://arxiv.org/abs/2612.01225v1), [Consecutive Action Chunks Generation…](https://arxiv.org/abs/2612.01298v1), [LATCH-VLA](https://arxiv.org/abs/2612.01416v1), [PONIX](https://arxiv.org/abs/2612.01467v1), [ProLA](https://arxiv.org/abs/2612.01526v1), [Steering Policies with Emergent…](https://arxiv.org/abs/2612.01958v1), [SageVLA-D0](https://arxiv.org/abs/2612.02556v1), [InterTrojan](https://arxiv.org/abs/2612.03110v1), [AUC-CoT](https://arxiv.org/abs/2612.03209v1), [Not Where You Think](https://arxiv.org/abs/2612.03212v1), [Situated Learning](https://arxiv.org/abs/2612.03264v1), [MetricBridge](https://arxiv.org/abs/2612.03290v1), [RCVA](https://arxiv.org/abs/2612.03293v1), [Beyond Text Coordinates](https://arxiv.org/abs/2612.03325v1), [Robot Control Does Not Make Agents…](https://arxiv.org/abs/2612.03452v1), [DuAG](https://arxiv.org/abs/2612.03855v1), [Beyond Static Policies](https://arxiv.org/abs/2612.03897v2), [Denoising-Time Heterogeneity in VLA…](https://arxiv.org/abs/2612.03961v1), [Actor-Critic Neural Control Barrier…](https://arxiv.org/abs/2612.04327v1), [Repair2Skill](https://arxiv.org/abs/2612.04796v1), [PAT](https://arxiv.org/abs/2612.04896v1), [CrossWAM](https://arxiv.org/abs/2612.05268v1), [When Action History Overrides Vision](https://arxiv.org/abs/2612.05412v1), [Imitation Policies Fail Between…](https://arxiv.org/abs/2612.05635v1), [When Does a Small VLA Pay Off? A…](https://arxiv.org/abs/2612.05650v1), [Thor2](https://arxiv.org/abs/2612.05666v1), [Think Less, Act Better](https://arxiv.org/abs/2612.05733v1), [DemoPrior](https://arxiv.org/abs/2612.06043v1)
- **Related research (9)** · [SuperDyn](https://arxiv.org/abs/2611.39972v1), [Deploying Embodied Model with Online…](https://arxiv.org/abs/2611.40852v1), [HoloMotion-2 Technical Report](https://arxiv.org/abs/2611.41643v1), [Can Small Language Models Be…](https://arxiv.org/abs/2611.41807v1), [Vision in the Era of Agents](https://arxiv.org/abs/2611.41879v1), [WASD](https://arxiv.org/abs/2612.02446v1), [Words to Masks](https://arxiv.org/abs/2612.02971v1), [EgoCo](https://arxiv.org/abs/2612.04361v1), [Exploration through Splicing](https://arxiv.org/abs/2612.06076v1)

</details>
