---
layout: post
lang: en
translation_id: rua-survey
permalink: /en/RUA-Survey/
source_path: _posts/research/2026-12-09-RUA-Survey.md
source_url: /RUA-Survey/
source_revision_date: 2026-12-26
translation_updated: 2026-12-26
title: "Robot-Use Agents: A Survey"
date: 2026-12-26
rua_survey: true
tags: [Robot-Use-Agent, Agent, Computer-Use, Embodied-AI, Harness-Engineering, Robotics, VLA, Benchmark]
categories: research
comments: false
author: Tingde Liu
toc: true
excerpt: "Robot-use agents let general multimodal models operate robots the way they operate computers. This survey first traces their origin in a decade of computer use, then covers observation and action interfaces, the harness spectrum, design lessons, self-improvement, open-model post-training, real-time operation, benchmarks and leaderboard integrity, and closes with detailed readings of 24 representative papers."
---

**A Robot-Use Agent (RUA) uses a multimodal model to read camera views and robot state, call tools, write code or emit motion targets, and adapt to execution feedback.** Some systems use general models directly. Others train them on robot trajectories and interaction feedback. In the second half of 2026 such systems quickly matched, and on several manipulation benchmarks surpassed, purpose-trained VLA and WAM policies, making them one of the most discussed directions in embodied AI.

The survey follows the line "what it is → where it came from → how it is built → which designs work → how it improves itself → how to move beyond closed models → how to make it fast → how to evaluate it → what is still missing", and Chapter 11 reads 24 representative papers in detail. It covers more than fifty papers, projects, and the official RoboDojo leaderboard from July to December 2026, plus representative computer-use work since 2017.

> **Scope and evidence boundary**: Paper conclusions follow the linked originals, and all numbers are self-reported by the authors. Unless stated otherwise, numbers from different papers come from different task subsets, evaluation runs, and harnesses and cannot be compared directly. RoboDojo leaderboard numbers come from a snapshot of the official page taken on 2026-12-09. The taxonomy and the harness spectrum are this survey's own synthesis, not a field consensus. A few details in the paper readings come from appendices; they were checked against the main text where possible, and the original papers take precedence in case of conflict.
>
> Companion reading: [AI Agents](/en/AI-Agent-Survey/) covers the prehistory such as Code as Policies, [Embodied Agents: Harness and Runtime Architecture](/en/Embodied-Agent-Harness-Survey/) covers the engineering of harnesses and robot runtimes, and [Embodied Agent Paper Readings](/en/Embodied-Agent-Papers/) contains detailed readings of RUA papers such as uni-robot-agent and GPT-6-Astra-JRT. This survey focuses on comparing these works on one map.

# 1. What Is a Robot-Use Agent {#what-is-rua}

## 1.1 From Computer Use to Robot Use {#from-cua-to-rua}

A Computer-Use Agent (CUA) looks at screenshots and decides where to click and what to type. An RUA carries the same pattern over to robots: the model looks at camera images and joint states and decides where the gripper should go next and whether to close it, or writes a program for the robot to run. Put simply, a CUA is an assistant operating your computer over remote desktop, and an RUA is an assistant operating a robot arm over a camera and a remote control: the brain is the same, only the "hands" and "eyes" change.

<figure class="rua-fig">
<div class="rua-compare">
<div class="head">Computer-Use Agent</div><div></div><div class="head">Robot-Use Agent</div>
<div class="rua-node">screenshot / a11y tree / DOM</div><div class="lab">observe</div><div class="rua-node robot">RGB(-D) / joints / gripper</div>
<div class="rua-node model shared"><b>Multimodal model (the same one)</b><small>decide: the brain stays, only the "eyes" and "hands" change</small></div>
<div class="rua-node"><code>click(x,y)</code> / <code>type</code> / script</div><div class="lab">act</div><div class="rua-node robot"><code>move_pose</code> / <code>grasp</code> / program</div>
<div class="rua-node">OS, browser<small>mostly undoable</small></div><div class="lab">world</div><div class="rua-node robot">physical world<small class="warn">often not undoable</small></div>
</div>
<figcaption>CUA and RUA share the same multimodal model and differ in three layers: observation, action and environment. The key difference is that actions in the physical world often cannot be undone.</figcaption>
</figure>

The name spread largely through the essay [Robot-Use Agents](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html) published by MIT's Phillip Isola in September 2026. His core argument comes down to three points:

- **A robot is one more tool that a large model can call**, alongside calculators, web search, and whole computers; a cloud model drives the robot body like a puppeteer.
- **The robot itself need not change**: no new sensors, actuators, or onboard GPU are required. A software update that exposes sensor and actuator interfaces is enough, and the intelligence is delivered from the cloud.
- **The biggest effect is the speed of diffusion**: robot intelligence today is mostly tuned per platform and deployed slowly, while the infrastructure for cloud models is already mature, so capability may spread through the robot ecosystem faster than expected.

He also acknowledges that LLM-driven robots still fall well short of purpose-built solutions, with high latency between commands, lower reliability than mature robot systems, and exposure to attacks once interfaces are opened.

Before the essay, Stanford's [VIA](https://arxiv.org/abs/2607.11119) (2026-07) had already recast robot control as an agent task of operating a visual interface (see [Section 2.6](#via-bridge)). The claim that computer use is the origin of RUAs is more than an analogy, and Chapter 2 traces that line along a timeline.

## 1.2 Division of Labor with VLA and WAM {#rua-vs-vla}

RUAs and VLAs do not replace each other: their sources of capability and their weaknesses are mirror images. [Toward Agentic Robotics](https://arxiv.org/abs/2611.34778) sums up the complementarity this way: VLMs understand scenes and can write policy code but predict 3D gripper poses poorly, while VLAs/WAMs execute trained tasks quickly and smoothly but fail under domain shift, long-horizon memory, or reasoning demands.

| Dimension | VLA / WAM | RUA |
| :--- | :--- | :--- |
| Source of capability | Trained or fine-tuned on robot demonstrations | General multimodal model, frozen weights, connected through a harness |
| Output | High-frequency action chunks (joint or end-effector deltas) | Tool calls, control code, or the next end-effector target pose |
| Strengths | Dexterous, smooth, fast execution within the training distribution | New instructions, new scenes, long-horizon reasoning, memory, failure recovery |
| Weaknesses | Poor generalization to new tasks and scenes | 3D localization precision, inference latency, token cost |
| Adapting to a new robot | Usually needs new data and retraining | Write an adapter and prompts (HexaShell needs 350 to 1,450 lines of adapter code per platform) |

An intuitive example comes from [PEAR](https://arxiv.org/abs/2611.18562): on LIBERO-Pro, when a familiar scene is given a new task, a demonstration-fine-tuned π0.5 succeeds in only 0.75% of episodes, while their RL-trained RUA reaches 57.4%. Another comes from Apple's [AMP1](https://arxiv.org/abs/2611.09892): with vaguer instructions, the WAM baseline FLUX 3 Action drops from 42.9% to 28.4% and π0.5 from 28.0% to 15.2%, while AMP1 driven by Gemini 4 Argon only moves from 85.6% to 84.0%.

## 1.3 Why 2026 {#why-2026}

"Letting language models control robots" is not new: SayCan (2022) had an LLM choose skills from a library, and Code as Policies (2022) had an LLM write robot control code (see [Section 2.5](#robotics-lineage)). The consensus of that older line was that LLMs suit high-level planning but not full control, because of latency, weak spatial intelligence, and limited understanding of physical causality.

What changed in 2026 is that the spatial reasoning and tool use of frontier models crossed some threshold, and much of that capability was trained through computer-use and coding-agent work. Key points on the timeline:

| Date | Event |
| :--- | :--- |
| 2026-07 | RoboDojo benchmark and leaderboard launch, initially listing 30 learned policies |
| 2026-07 | VIA recasts robot control as an interface-operation task |
| 2026-09-07 | Isola publishes the essay Robot-Use Agents |
| 2026-09-16 | RoboDojo adds an official GPT-6 Astra direct-control baseline, Score 28.97 |
| 2026-10 | OpenRUA, HexaShell, PyRUA-Lean, RobotWorld, the ORA preview and others appear in quick succession |
| 2026-11 | Systems and controlled studies such as Auriga, AMP1, JustRUA, Harness2, RegHarness; ORA v0.1 is open-sourced |
| 2026-11-14 | RoboDojo publishes formal Agent-track rules; non-compliant entries are marked with an asterisk |
| 2026-11 to 12 | Open-model post-training (PEAR, CaPtain, Fast-RUA, RoboHarness-RL) and self-improving harnesses (Kinex, Robota-RSI, SnowBall) become the new focus |
| 2026-12 | Real-time work appears: RoboLive uses latent grounding for 20 Hz control, RUAcc-3D co-designs a chip and a harness |

[Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) treats the release of GPT-6 Astra as the marker of a new "agentic robotics" paradigm: within weeks, frontier models with harnesses matched or beat task-specific policies on many embodied benchmarks.

# 2. Origins: A Decade of Computer Use {#computer-use-origin}

Most of the "parts" of an RUA appeared first in computer use: the screenshot-and-action loop, harnesses that wrap complex operations as tools, pixel-level visual grounding, executable success checkers, public leaderboards, and finally "training harness capabilities into the model with reinforcement learning". This chapter walks through that line chronologically, then the parallel line inside robotics, and how the two met in 2026.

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
<ul><li>Claude Computer Use</li><li>OpenAI CUA / Operator</li><li>UI-TARS / OpenCUA</li><li>native CUA models + RL</li></ul>
<ul><li>VIA: robot = interface</li><li>OpenRUA / HexaShell</li><li>PEAR: RL learns to "use robots" natively</li></ul>
<div class="band gui b-gui">web / GUI agents</div>
<div class="band gui b-grd">grounding</div>
<div class="band gui b-com">products &amp; training</div>
<div class="band merge b-mrg">merge into RUA</div>
<div class="band bot b-bot">robot LLM line: planning → code → value maps</div>
</div>
</div>
<div class="rua-legend"><span class="model">web / GUI agent line</span><span class="robot">robot LLM line</span></div>
<figcaption>The computer-use line and the robot LLM line evolved in parallel and met in RUAs in the second half of 2026. Green entries belong to the robot line.</figcaption>
</figure>

## 2.1 Before LLMs: World of Bits and MiniWoB {#world-of-bits}

The first systematic attempt to treat "operating a computer" as an agent task was OpenAI's [World of Bits](https://proceedings.mlr.press/v70/shi17a.html) (Shi et al., ICML 2017). Agents completed web tasks from pixels and keyboard/mouse actions only, and the accompanying MiniWoB was a set of small synthetic web tasks (click a button, fill a form, pick a date). [MiniWoB++](https://arxiv.org/abs/1802.08802) (Liu et al., ICLR 2018) expanded the tasks and introduced workflow-guided exploration, using a few demonstrations to constrain RL exploration.

Agents of this era learned from scratch through RL or behavior cloning, the tasks were tiny, and generalization was close to zero. But this work fixed the problem form that persists today: **the observation is the screen, the action is keyboard and mouse, and a program in the environment decides the reward.** The RUA formulation, "the observation is the camera, the action is a pose, the simulator decides success", is the same form.

## 2.2 LLM Web Agents and Executable Benchmarks {#llm-web-agents}

With large language models, web agents went from "learning to click buttons" to "understanding the task and then operating":

- [WebShop](https://arxiv.org/abs/2207.01206) (Yao et al., 2022) built a simulated store with 1.18 million products, where agents search, compare, and buy according to a natural-language request.
- [Mind2Web](https://arxiv.org/abs/2306.06070) (Deng et al., 2023) collected over two thousand tasks on 137 real websites, emphasizing cross-site generalization.
- [WebArena](https://arxiv.org/abs/2307.13854) (Zhou et al., 2023) self-hosted e-commerce, forum, code hosting, and map sites as reproducible environments and judged completion with **executable functional checks**. At release a GPT-4 agent succeeded about 14% of the time and humans about 78%.
- [OSWorld](https://arxiv.org/abs/2404.07972) (Xie et al., 2024) extended the scope from the browser to a whole operating system: 369 cross-application tasks, real virtual machines, and a check script per task. At release the best model scored about 12% and humans about 72%.

These benchmarks became the "RoboDojo" of computer use. Two lessons from them reappear unchanged in RUAs: first, **executable checkers are more reliable than human grading, but the checkers themselves have bugs** (see RoboDojo's predicate issues in [Section 9.2](#leaderboard-integrity); 238 of OpenRUA's failed episodes trace to checkers or undocumented machine behavior); second, **scores rise fast and benchmarks saturate within a few years** (see [Section 9.4](#progress-rate)).

## 2.3 Visual Grounding: From DOM to Pixels {#gui-grounding}

Early web agents read HTML or accessibility trees, which limited them to structured interfaces. The key difficulty in moving to "screenshots only" was **visual grounding**: the model knows it should click "Submit" but cannot say which pixel it is on.

- [Set-of-Mark](https://arxiv.org/abs/2310.11441) (Yang et al., 2023) first segmented the image into regions and labeled each with a number, so GPT-4V could answer "click number 7" instead of emitting coordinates.
- [SeeAct](https://arxiv.org/abs/2401.01614) (Zheng et al., 2024) put the conclusion in its title: GPT-4V is a generalist web agent, **if grounded**. A correct plan with wrong grounding still fails.
- [CogAgent](https://arxiv.org/abs/2312.08914) (Hong et al., 2023) and [SeeClick](https://arxiv.org/abs/2401.10935) (Cheng et al., 2024) trained GUI grounding directly; the latter introduced the ScreenSpot grounding benchmark.
- [OmniParser](https://arxiv.org/abs/2408.00203) (Lu et al., 2024) parsed screenshots into lists of semantically labeled interactive elements as a "perception tool" for general models.

Set against RUA work, the correspondence is almost one to one. The repeated RUA finding that "planning is mostly right; failures are mostly in 3D localization and execution" (Auriga's planning–execution gap, K1's spatial failures) is SeeAct's conclusion transposed into the 3D physical world. K1 and HexaShell segment with SAM 3 and then measure, a 3D version of Set-of-Mark and OmniParser. RoboLive trains a small probe to read target positions from the model's attention, matching the "train grounding specifically" approach of CogAgent and SeeClick.

## 2.4 Commercial CUAs and Native Agent Models {#commercial-cua}

On October 22, 2024, Anthropic released [computer use](https://www.anthropic.com/news/3-5-models-and-computer-use) as a beta with the new Claude 3.5 Sonnet: the model looks at screenshots and outputs mouse movements, clicks, and keystrokes, which developers execute in their own virtual machines. It scored 14.9% on OSWorld in the screenshot-only setting (22.0% with more steps), far below humans, but it was the first time a frontier model publicly offered "operating a whole computer" as a general capability. On January 23, 2025, OpenAI released the [Computer-Using Agent](https://openai.com/index/computer-using-agent/) and the Operator product, reporting 38.1% on OSWorld and 58.1% on WebArena. Scores then rose quickly; Claude Sonnet 4.5 (2025-09) reported 61.4% on OSWorld, steadily approaching human level.

Two lines from the same period strongly shaped RUAs:

- **Agent frameworks (harnesses)**: [Agent S](https://arxiv.org/abs/2410.08164) (Agashe et al., 2024) combined experience retrieval, hierarchical planning, and a dedicated grounding module, a representative of "using a harness to cover model weaknesses". It corresponds to the thick-harness side of RUAs, such as K1 and Auriga.
- **Native agent models**: ByteDance's [UI-TARS](https://arxiv.org/abs/2501.12326) (Qin et al., 2025) trained perception, grounding, reasoning, and action into one model that maps screenshots to actions end to end, with later versions improved by multi-turn RL; [OpenCUA](https://arxiv.org/abs/2508.09123) (Wang et al., 2025) open-sourced data, tooling, and models. This line corresponds to PEAR, CaPtain, and Fast-RUA among RUAs.

By the second half of 2025, frontier model training routinely included large amounts of computer-use and coding-agent data. A major reason RUAs could start "zero-shot" in 2026 is that the skills these models practiced on computers (reading images, grounding, calling tools, writing code, checking results, recovering from errors) carry over directly to robots. The PEAR paper says explicitly that it trains robot use "the way frontier models learned computer use" (see [Section 11.12](#read-pear)).

## 2.5 The Robotics Line: From Skill Selection to Code {#robotics-lineage}

Robotics had its own line of "language models controlling robots", developing in parallel with computer use for three years:

| Work | Year | Role of the language model | Open issue it left |
| :--- | :--- | :--- | :--- |
| [SayCan](https://arxiv.org/abs/2204.01691) | 2022 | Picks the next skill from a pretrained library, with a value function judging feasibility | Capped by the skill library |
| [Inner Monologue](https://arxiv.org/abs/2207.05608) | 2022 | Feeds success detection and scene descriptions back as text for closed-loop replanning | Feedback relies on external modules and is coarse |
| [Code as Policies](https://arxiv.org/abs/2209.07753) | 2022 | Writes Python calling perception and control APIs; code is the policy | Code is written once and cannot see the scene during execution |
| [ProgPrompt](https://arxiv.org/abs/2209.11302) | 2022 | Generates task plans from programmatic prompts | Relies on predefined actions |
| [VoxPoser](https://arxiv.org/abs/2307.05973) | 2023 | Writes code that builds spatial value maps for a motion planner | Spatial reasoning not precise enough |

The consensus of this line was "the LLM plans, specialized modules handle the low level". RUAs differ in two ways: the model stays in the control loop and decides after each new observation (AMP1 calls this an Agentic Manipulation Policy, distinct from "choosing skills" and "writing code once"), and the low-level tools are kept as general as possible rather than prewritten per task. Auriga's ablation illustrates the difference well: with the same model, switching from "programs in the loop with checked execution" to classic code-as-policy drops success from 30/30 to 20/30, because a program written once still exits normally when a motion exceeds tolerance (see [Section 11.3](#read-auriga)).

## 2.6 Where the Two Lines Meet: VIA {#via-bridge}

Stanford's [VIA](https://arxiv.org/abs/2607.11119) (Visual Interface Agent, 2026-07) is the paper that joins the two lines. It trains no model; it builds a "robot control interface" for off-the-shelf Claude Code and Codex: a virtual workspace that renders a translucent target gripper over the real scene. Like a user operating 3D software with a mouse, the agent adjusts the target gripper with MCP tools such as hover (show depth), click (move the target near the clicked point), translate, and rotate, and only when satisfied calls execute_waypoint to move the real arm.

<figure class="rua-fig rua-via">
<div class="rua-scroll">
<div>
<div class="outer">
<div class="rua-node robot"><b>Observe</b><small>camera view</small></div><div class="rua-arrow">→</div>
<div class="rua-node model"><b>Plan next waypoint</b><small>adjusted in the virtual interface</small></div><div class="rua-arrow">→</div>
<div class="rua-node harness"><b><code>execute_waypoint</code></b><small>committed only when satisfied</small></div><div class="rua-arrow">→</div>
<div class="rua-node robot"><b>Robot moves</b><small>real arm</small></div><div class="rua-arrow">→</div>
<div class="rua-arrow">↺<small>observe again</small></div>
</div>
<div class="hook"><span>↕ inside this step</span></div>
<div class="inner"><b>Inner "virtual" loop (robot stays still)</b><span class="tag">hover</span><span class="tag">click</span><span class="tag">translate</span><span class="tag">rotate</span><span class="rua-arrow">→</span>re-render the translucent target gripper<span class="rua-arrow">→</span>adjust again<span class="rua-arrow">↺</span></div>
</div>
</div>
<figcaption>VIA's two loops: each turn of the outer loop moves the real robot once; the inner loop only previews and edits in the virtual interface, so it can be repeated with no physical cost.</figcaption>
</figure>

The point of the design is the inner loop: in the real world, the consequence of an action is known only after the robot moves, while in the virtual interface the model can preview and revise repeatedly, just as a CUA hovers before clicking. Codex driving GPT-6 Astra succeeded 100% on all six robosuite tasks, and 24/25 on five real tasks with a Stretch mobile manipulator; stronger models gain more, with Claude Code rising from 43.3% (Sonnet 5) to 85.0% (Fable 5) and Codex from 38.3% (Terra 5.6) to 100% (Astra 6). The authors conclude that coding or computer-use agents are, in a sense, "already robot-control agents"; what they lack is the right interface.

Auriga's later trajectory preview, SnowBall's plan_motion preview, and ORA's dry_run and reach_check all turn VIA's "try it virtually, then do it physically" into a standard harness component.

## 2.7 What RUAs Inherited, and What They Added {#cua-to-rua-mapping}

Both sides in one table:

| Stage | Computer Use | Robot Use | 2026 RUA practice |
| :--- | :--- | :--- | :--- |
| Observation | Screenshot, accessibility tree, DOM | RGB(-D), joints, gripper, force, touch | Raw files (OpenRUA), perception tools (K1), scene geometry (JustRUA) |
| Grounding | Element coordinates, Set-of-Mark | 3D poses, grasp points | SAM 3 + depth measurement, multi-view triangulation, attention probes (RoboLive) |
| Action | click / type / shortcuts / scripts | End-effector poses, gripper, motion primitives, ROS 2 programs | Tool calls, code cells, direct poses |
| Preview | Hover, confirmation dialogs | Trajectory rehearsal, collision and reachability checks | VIA virtual gripper, Auriga preview, ORA dry_run |
| Verification | Check scripts, page state | Partial observability, uncertain contact | Execution-time tolerance guards; task-level verification remains hard |
| Reversibility | Most operations can be undone | Most actions cannot | Admission gateways, refusal before motion, guarded primitives |
| Benchmarks | WebArena, OSWorld | LIBERO-PRO, RoboDojo, RoboLab | Both went through fast score inflation and checker bugs |
| Going native | UI-TARS, OpenCUA, RL training | PEAR, CaPtain, Fast-RUA | Simulated RL teaches open models to use robots directly |

[Multimodal Embodied Agents: From Computer-Use to Robot-Use](https://arxiv.org/abs/2610.30108) (Chen et al., 2026-10) abstracts this correspondence into a shared task loop, PAPAV: **Perceive, Anticipate, Plan, Act, Verify**. Its core argument: agents on computers can rely on structured state and direct software feedback, traditional robot systems rely on constraints fixed for a known setting, and open-ended physical interaction removes both supports, pushing more decisions into the interaction itself. It lists five extra constraints of the physical world:

1. **Partial observability**: occlusion, reflections, and invisible contact states.
2. **Limited simulatability**: consequences cannot be tried first in a copy, as they can for a web page.
3. **Irreversibility**: a knocked-over cup has no "undo".
4. **Real-time coupling**: the world keeps changing while the model thinks; the robot either waits or keeps moving toward a stale target.
5. **Unverifiable outcomes**: success can often be judged only indirectly and with delay, and the verifier often shares sensors with the actor.

The paper surveys 64 benchmarks and finds that almost all evaluate "Act" explicitly, but only 5 (8%) explicitly evaluate "Anticipate" and only 3 (5%) explicitly evaluate "Verify". This matches the "verification gap" observed by several RUA papers in Sections 3.4 and 10.2: RUAs inherited a mature perception–action interface from CUAs, but anticipation and verification in the physical world largely have to be built from scratch.

# 3. Anatomy {#anatomy}

## 3.1 A Minimal Loop {#minimal-loop}

RUA implementations differ widely, but all can be broken down into the same loop: the model reads observations and chooses an action, the harness turns the action into commands the robot can execute, and the result is returned to the model after execution.

<figure class="rua-fig">
<div class="rua-scroll">
<div class="rua-loop">
<div class="rua-node model"><b>Task instruction</b></div><div class="rua-arrow">→</div>
<div class="rua-node model"><b>Multimodal model</b><small>reasoning and decisions; emits tool calls, code or target poses</small></div><div class="rua-arrow">→</div>
<div class="rua-node harness"><b>Harness</b><small>parse, validate, dispatch</small></div><div class="rua-arrow">→</div>
<div class="rua-node robot"><b>Motion planning and controller</b><small>or VLA skill</small></div><div class="rua-arrow">→</div>
<div class="rua-node robot"><b>Robot</b><small>simulation or real</small></div>
<div class="rua-arrow up">↑</div><div class="rua-arrow down">↓</div>
<div class="ret">← measurements and receipts (via perception tools)<br>← raw observations (direct)</div>
<div class="rua-node harness perc"><b>Perception tools</b><small>segmentation, depth, geometry</small></div><div class="rua-arrow from-right">←</div>
<div class="rua-node robot obs"><b>Observations</b><small>camera images, joint and gripper state</small></div>
</div>
</div>
<div class="rua-legend"><span class="model">model side</span><span class="harness">harness interfaces and tools</span><span class="robot">robot side</span></div>
<figcaption>The minimal RUA loop: the top row is the downward action path, the bottom row is the observation return path. Works differ mainly in the observation interface, the action interface and verification.</figcaption>
</figure>

Blue is the model side, yellow is the interfaces and tools provided by the harness, and green is the robot side. Works differ mainly in three places: what the model can see (observation interface), how the model expresses actions (action interface), and who decides whether an action actually succeeded (verification).

## 3.2 Observation Interface {#observation-interface}

The simplest observation is RGB images plus joint states. The problem is that the model has to convert 2D images into 3D spatial relations, which is exactly where frontier models are weakest. Approaches fall roughly into three tiers:

- **Give raw data and let the model compute.** [OpenRUA](https://arxiv.org/abs/2610.02459) turns perception into file I/O; in 96.80% of episodes the model spontaneously writes programs to process raw sensor data and derive metric information.
- **Make perception callable tools.** [Robo-Harness K1](https://arxiv.org/abs/2609.29389) provides region grounding, calibrated depth and geometry, persistent visual anchors, and projected grasp candidates; [HexaShell](https://arxiv.org/abs/2610.23479) segments objects with SAM 3 and then uses NumPy and OpenCV to compute position, size, and grasp angle from multi-camera silhouettes or depth maps; [Fast-RUA](https://arxiv.org/abs/2612.06021) finds that frontier models spend much of their reasoning on camera intrinsics, extrinsics, and geometry, and gives them dedicated 3D perception tools instead.
- **Have the harness supply scene geometry directly.** [JustRUA](https://arxiv.org/abs/2611.16009) finds scene geometry to be the single largest gain, even when depth is only predicted from RGB.

More observation is not always better. In [AMP1](https://arxiv.org/abs/2611.09892)'s sensor ablation, Opus 5.5 scores 75.8% on RoboLab-120 with RGB alone and 82.8% after adding camera parameters, depth, and touch, with model calls falling from 53.5 to 34.8; replacing images with text descriptions leaves only 36.8%. [Kinex](https://arxiv.org/abs/2612.12448) finds that RGB-D beats RGB at medium reasoning effort (65.5% vs 47.6%), but at maximum effort RGB alone is best (77.4%). One explanation: strong models compute geometry from multi-view images themselves, and an extra depth channel may add more noise than information.

Touch is a newly added observation. [TouchMem](https://arxiv.org/abs/2612.01109) compresses GelSight-style tactile signals into seven physical feature channels per fingertip. On its eight-task tactile benchmark, the physical-feature representation reaches 86.3%, raw sensor maps only 12.5%, and text descriptions 20.0%, showing that how touch is translated for a language model matters more than whether touch is present.

[Uni-MapX](#read-uni-mapx) shares a metric point cloud across perception, planning and control. The planner measures the distance to a socket using the same geometry that the controller checks for clearance. Precision and recency help identify points that need remeasurement.

## 3.3 Action Interface {#action-interface}

The action interface decides what "language" the model uses to command the robot. [RUIBench](https://arxiv.org/abs/2611.31115) calls this the Robot-Use Interface (RUI) and, under shared perception and control, crosses 6 action abstractions with 2 interaction forms to obtain 13 interfaces. This survey groups existing work into five categories:

| Action interface | Model output | Representative work |
| :--- | :--- | :--- |
| Visual interface | Click pixels and drag end-effector targets in a virtual workspace | VIA |
| Tool calls | One motion or perception tool per step | Robo-Harness K1, Auriga (direct-call mode), Robota-RSI native skills |
| Code cells | A Python cell that composes several primitives and checks and retries locally | HexaShell, PyRUA-Lean, CaPtain, ORA code mode, Kinex exec |
| Native software stack | Programs written directly against ROS 2 in a terminal | OpenRUA, Kinex (rclpy async interface) |
| Direct poses | The next end-effector pose after chain-of-thought | JustRUA, PEAR, the GPT-6-Astra policy on RoboMME |

Code cells are becoming the mainstream. [ORA](https://fastrua.ai/blog/2026-11-code-mode/) gives the most direct comparison: with the same open model, DeepSeek-V4.1-Flash, on 59 paired RoboDojo cases, tool-call mode solves 6 and code mode 20; code mode executes 3.62 robot actions per acting turn on average versus 1.10 for tool calls.

A further class of hybrid interfaces treats a VLA as a callable skill: the model plans and checks, and the VLA executes the actual grasps; see [Section 4.5](#hybrid).

## 3.4 Verification and Recovery {#verification}

"The action finished" does not mean "the task is done". Several papers independently observe the same class of failure:

- [RobotWorld](https://arxiv.org/abs/2610.10409): agents reach the commanded pose but lose track of object state, fail to correct ineffective actions, recover too late, or treat unfinished tasks as finished.
- [Embodied Agent Arena](https://arxiv.org/abs/2610.00854): agents complete early subgoals but lose control of objects, bind actions to the wrong receiving region, or stop before the required physical state holds; code repair can resume execution without completing the task, and self-review can even overturn judgments that were originally correct.
- [RUIBench](https://arxiv.org/abs/2611.31115): agents often declare success in the face of observable failure, which the authors call the "verification gap", arguing for task-level verification beyond individual actions.
- [The GPT-6-Astra policy study on RoboMME](https://arxiv.org/abs/2610.17350): 25 of 63 failed episodes are "premature completion".

The corresponding engineering response is to let the harness take over part of the gatekeeping: [Auriga](https://arxiv.org/abs/2611.01112) has the model inspect a trajectory preview in a paused simulation before moving, checks declared stage tolerances and grasp ranges during execution, and on deviation stops and returns the measured error to the model for in-place recovery; [CaPtain](https://arxiv.org/abs/2610.40799) returns a short text receipt after every call and exposes only guarded motion primitives; [ORA](https://fastrua.ai/blog/2026-11-code-mode/) rejects unreachable or colliding targets with named error codes before any motion; [RoboMATCH](https://arxiv.org/abs/2611.40428) has the model write executable monitoring conditions itself (for example, "treat a change in object–gripper distance beyond a threshold as slip"), which a local monitor checks at every control step; [RegHarness](https://arxiv.org/abs/2611.33739) adds a read-only LLM auditor, and a step is committed only when "executed without error, verifier reports success, and auditor agrees" all hold.

**What should follow an empty grasp?** [Bayesian-RUA](https://arxiv.org/abs/2612.22791v1) models uncertainty over depth calibration and possible causes of failure. After repeated misses it can request a wrist view and search locally for a grasp. Fast-RUA 27B-RL improves from 45.8% to 79.2% in the authors’ Hard-Drift simulation.

**When to intervene?** [Glancer](#read-glancer) checks completion and anomalies separately from recent images. [ReSET](https://arxiv.org/abs/2612.24820v1) accumulates sequential evidence of deviations during frozen VLA execution and triggers RUA takeover at a threshold. Compare false alarms, warning time and episodes actually recovered after intervention.

# 4. The Harness Spectrum {#harness-spectrum}

Existing work can be arranged on a spectrum by how much the harness does on the model's behalf. "Thin" and "thick" here describe only the scope of the harness's responsibilities, not quality.

| Position | Representative work | What the harness does | What the model does |
| :--- | :--- | :--- | :--- |
| Very thin | OpenRUA, AMP1 (basic) | Only a ROS 2 terminal and docs, or only observations, code execution, and direct arm control | Writes its own perception, motion clients, and closed-loop control |
| Thin | VIA, RoboHarness, HexaShell, Kinex | A few general tools, a unified loop, or a unified device layer | Composes tools to complete the task |
| Medium | PyRUA-Lean, JustRUA, ORA | Lean interaction loop, collision-aware motion tools, context control and early stopping | Checks and retries inside code cells |
| Thick | Robo-Harness K1, Auriga, RUAcc-3D tool layer | Calibrated perception, trajectory preview, execution guards, refusal before motion | Makes every task decision based on measurements |
| Hybrid | X-Harness, GPT-6-Astra-JRT, Harness2, DynaHarness | Dispatches VLA/WAM skills or trained specialized tools | Plans, checks, and handles fallbacks |

## 4.1 Thin Harnesses: Trust the Model to Organize Its Own Work {#thin-harness}

[OpenRUA](https://arxiv.org/abs/2610.02459) asks a direct question: since robots already have software stacks that engineers have used for decades, is extra harness engineering really necessary? Its answer is "zero abstraction": give an off-the-shelf coding agent terminal access, ROS 2 docs, and basic tools, and orchestrate no workflow. Claude Code driven by Claude Opus 5 reaches 99.0% on CaP-Bench and 87.0% on LIBERO-PRO. In 95.87% of episodes the agent spontaneously builds motion-control clients (for example, gripper control), and in 50.13% it writes closed-loop programs that adjust actions from sensor feedback.

[RoboHarness](https://arxiv.org/abs/2610.14018) also argues for a "minimal coding harness", with the added benefit that trajectories from different embodiments and tool sets can be pooled for training and the harness can evolve with the model.

[HexaShell](https://arxiv.org/abs/2610.23479) starts from a concern about benchmark-grinding systems: the strongest systems refine task-specific code over many rounds of trial and error, which overfits benchmarks, exploits their loopholes, and transfers poorly. It designs only 14 basic tools (4 motion, 5 perception, 5 state), called from one Python cell per turn; the same code runs on 3 simulators, 4 simulated benchmarks, and real robots. With GPT-6-Astra and no task-specific input, success on RoboDojo, RoboCasa365, LIBERO-PRO, and RoboTwin 2.0 is 69.9%, 59.3%, 78.3%, and 82.2%; with about one page of task-skill notes it rises to 85.0%, 85.6%, 96.7%, and 96.8%. Nine real dual-arm tasks succeed 76/90.

Apple's [AMP1](https://arxiv.org/abs/2611.09892) pushes this camp to another extreme: the basic harness provides no grasp, push, or place primitives, and the model writes them with an SDK each episode; single-arm, bimanual, and mobile manipulation use the same harness with only the robot description and camera configuration changed. Driven by Gemini 4 Argon it reaches 85.6% on RoboLab-120 and 104/108 on 12 real tasks.

[Kinex](https://arxiv.org/abs/2612.12448) from Georgia Tech and Harvard turns "thin" into infrastructure: all hardware, neural models (SAM 3, VLAs), and ROS 2 packages are wrapped as typed devices, the agent has a single exec tool that orchestrates them in async Python, and simulators expose a unified clock through a world device, so the same program runs unchanged in simulation and on hardware. RoboDojo zero-shot: 77.4%.

## 4.2 Thick Harnesses: Perception and Execution Guards to Cover the Model's Weaknesses {#thick-harness}

[Robo-Harness K1](https://arxiv.org/abs/2609.29389) holds that the main difficulty for a VLM acting as an RUA is turning 2D observations into the 3D relations motion needs. K1 has the model call perception tools to measure the scene before deciding on the next action, then measure again after execution. On LIBERO-PRO, K1 raises Gemini 3.7 Flash from 16.7% to 71.7% and GPT-6 Astra from 63.3% to 93.3%, with the largest gains on spatial tasks; without fine-tuning, the Gemini agent also transfers to three RoboSuite arms, RoboTwin bimanual tasks, and RoboCasa mobile manipulation.

[Auriga](https://arxiv.org/abs/2611.01112) first quantifies the "planning–execution gap" on RoboDojo: removing arm execution raises GPT-6 Astra's success under the reference control interface from 22.5% to 76.2%, showing that high-level decisions are mostly right and failures lie mainly in physical execution. Auriga has the model make all decisions on an explicit task belief, while the harness provides calibrated 3D measurement, finger-referenced bimanual control, and a unified robot admission gateway, plus the trajectory preview and execution-time tolerance checks described in Section 3.4. Zero-shot, it closes 68.3% of the gap. Frozen, Auriga reaches 57.7% success on RoboDojo (Score 64.0), more than twice the same model under the reference harness; under scene randomization learned policies drop by up to 33.9 points while Auriga stays first.

The tool layer of [RUAcc-3D](https://arxiv.org/abs/2612.11103) is another kind of "thick": on top of ORA it adds three classes of stateless tools that compute geometry directly (part segmentation and pull axes, constrained grasp candidates, bimanual reachability), refuse unsafe or unreachable commands before execution with a concrete correction, and keep execution stable at zero token cost (segmented transport, retreat after release, depth-aware lifts). Changing only the tool layer raises RoboDojo success from 11.1% to 29.4%; observationally, tool-computed grasps succeed 92% of the time (541 attempts) versus 71% for model-computed ones (322).

## 4.3 Lean Interaction Loops: Fewer Model Calls, Fewer Useless Observations {#lean-loop}

Each frontier-model call carries latency and token cost. [PyRUA-Lean](https://arxiv.org/abs/2610.01939) lets the agent compose robot primitives (including VLA policies) inside Python cells, check and retry locally, and return only the images and state it requests. On 700 simulated task instances from LIBERO-PRO, RoboTwin 2.0, and RoboCasa365, with the same GPT-6 Astra planner and primitives, success rises from 63.1% with tool calls to 71.7%, and on instances both solve, LLM calls fall by 49% and input tokens by 65%.

[JustRUA](https://arxiv.org/abs/2611.16009) starts from RoboDojo's official L3 harness and takes apart the contributions of the harness, action interface, experience reuse, and scene geometry one by one. Its conclusions: a lean harness that keeps full episode history and stops each motion early goes a long way; experience reuse changes model behavior but is not free; scene geometry helps most. Keeping only the most important items, with no learned policy, self-improvement loop, or task-specific tuning, raises the RoboDojo Score from 29.7 to 50.3.

[Lento 1.0](#read-lento) uses ablations to choose the interface. Localization, reaching, relative motion, gripper control and termination cover many tabletop tasks. Removing feedback makes it hard to correct a previous error even with the same action set.

## 4.4 An Open Harness: ORA {#ora}

UCSD's [ORA](https://github.com/hao-ai-lab/ORA) (Open Robot-Use Agents) is currently the most complete open-source RUA harness, emphasizing open-weight models, zero-shot operation, no VLA, no robot training, and no task memory. Its design sits between medium and thick: each request rebuilds a 1 cm voxel collision world from depth cameras; all motion goes through a single move_pose tool, planned with cuRobo and time-parameterized with TOPP-RA and Ruckig; unreachable, colliding, or blocked targets are rejected before motion with named error codes; v0.1 adds a code mode that executes up to 12 robot motions per turn. Zero-shot with DeepSeek-V4.1-Flash: LIBERO-Pro 87.5%, RoboTwin 2.0 79.6%, RoboLab 79.2%, RoboDojo 39.9% (only 10.6% within the step limit).

ORA's value lies more in becoming a shared base for later work: RUAcc-3D co-designs a chip on top of ORA, RoboHarness-RL runs RL on ORA's tools, and models trained by PEAR are evaluated inside ORA (Qwen3.8-27B scores 5.4% on RoboLab-120 alone, 52.5% inside ORA, and 61.9% after PEAR training).

## 4.5 Hybrid VLM and VLA {#hybrid}

[Toward Agentic Robotics](https://arxiv.org/abs/2611.34778) combines VLM reasoning and perception with the precise control of VLAs/WAMs inside a policy harness. It notes that the harness design space has thousands of configurations, the same model can differ by tens of points across configurations, and testing one design takes thousands of rollouts. Across 8 simulated benchmarks, 6 VLMs, and 15 VLA/WAM checkpoints, the authors ran over 470,000 rollouts in 7 controlled experiments and conclude that an effective harness must fit the capabilities of both the VLM and the VLA/WAM. The reference recipe, X-Harness, updates no weights and improves base policies by up to 42.8 points on memory, reasoning, and domain-shift tasks.

The blog's reading of [GPT-6-Astra-JRT](/en/Embodied-Agent-Papers/#gpt-6-astra-jrt) contains a similar control-framework ablation: the slow, reasoning-strong GPT-6-Astra acts as System 2 and a RoboDojo-fine-tuned π0.5 as the executor, comparing different collaboration modes and action interfaces.

After November, finer-grained hybrids appeared, and the question shifted from "VLA or not" to "which stage goes to whom":

- [Harness2](https://arxiv.org/abs/2611.41846) (Tsinghua, Peking University, Galbot and others) targets millimeter-level fine manipulation. A coding agent (the outer harness) automatically splits tasks into stages in simulation, uses a "takeover probe" to decide whether each stage is control-limited or perception-limited, and trains VLA skills or keypoint localizers accordingly; at deployment a frozen GPT-6 Astra still dispatches. On the eight hardest fine-grained RoboDojo tasks it averages 69.0%, against 38.5% for the best leaderboard entry at the time (see [Section 11.10](#read-harness2)).
- [DynaHarness](https://arxiv.org/abs/2609.40306) (NTU) splits a slow and a fast brain: the slow brain, Qwen3-VL-4B, gives only a capability name and symbolic arguments and never names poses; the fast brain is a deterministic scheduler that decides at 22 Hz whether to continue, recover, switch capability (including calling a frozen π0.5), or request a replan. It averages 74.25% on four hard LIBERO-Pro cells, against 16.2% for frozen π0.5.
- [Atomic Policy](https://arxiv.org/abs/2611.32813) (Purdue) has a VLM estimate symbolic state and a PDDL solver produce a phase plan; each phase goes to a skill policy steered by a 2D point or language, and the VLM checks completion. On an out-of-distribution real crossword task, separately fine-tuned MolmoBot and π0.5 both score 0, and with Atomic Policy they score 72.5 and 60.0.

# 5. Design Lessons {#design-lessons}

JustRUA, Embo-Harness, RUIBench, and X-Harness all run "fixed model, varied harness" controlled experiments, and AMP1 and Kinex add the "fixed harness, varied model" side. Taken together, they show several fairly consistent lessons.

## 5.1 The Harness Matters as Much as the Model {#harness-matters}

| Study | Change from varying only the harness or interface |
| :--- | :--- |
| [RUIBench](https://arxiv.org/abs/2611.31115) | Changing only the RUI: frontier agents 45% → 81%, a fine-tuned 4B model 13% → 47% |
| [JustRUA](https://arxiv.org/abs/2611.16009) | RoboDojo Score 29.7 → 50.3 |
| [Robo-Harness K1](https://arxiv.org/abs/2609.29389) | Gemini 3.7 Flash on LIBERO-PRO 16.7% → 71.7% |
| [Auriga](https://arxiv.org/abs/2611.01112) | More than twice the reference harness's RoboDojo success with the same model |
| [X-Harness](https://arxiv.org/abs/2611.34778) | Up to 42.8 points over base policies without updating weights |
| [uni-robot-agent](/en/Embodied-Agent-Papers/#uni-robot-agent) | The same open model scores 10.38 points above its strongest comparison harness |
| [Robota-RSI](https://arxiv.org/abs/2612.13193) | Opus 5.5 on 27 RoboDojo tasks: 9.1% with no harness to 49.4% with the learned harness |
| [SO-101 Bench](https://arxiv.org/abs/2610.36420) | GPT-6.1 Sol: direct tool calls 35% → PyRUA-Lean 67% → with VLA grasp hand-off 85% |

The direct implication: when comparing "which model is better suited to be an RUA", the harness must be fixed, or the comparison is really between harnesses.

## 5.2 But the Model Gap Is Just as Large {#model-matters}

Fix the harness and vary the model, and the gap is just as striking. AMP1 tests 13 models under the same basic harness, with RoboLab-120 success ranging from 12.8% (Qwen3.6-35B-A3B) to 85.6% (Gemini 4 Argon); among Claude models, Opus 5.5 scores 82.8%, Haiku 5.5 51.6%, and Opus 4.5 35.2%; the best open model, Qwen3.8-Flash-Next, scores 64.9%. The [LIBERO-10 frontier-model benchmark](https://arxiv.org/abs/2610.30051) also finds that under the same minimal tool interface, GPT-6 Astra reaches 44% while GPT-6 Luna scores 0 at every reasoning effort.

Together: the harness determines how much of a model's capability is realized, and the model determines where the ceiling is.

## 5.3 Spatial Targets Matter More than Low-Level Trajectories {#geometry}

[Embo-Harness](https://arxiv.org/abs/2611.31201) studies four components (prompting, planning, action execution, and tool use) and distills six empirical findings, reaching 83.3% on RoboLab-120, 26.2 points above the strongest reported baseline, and 15/20 zero-shot on four real tasks. Its controlled interventions show that the models studied depend more on accurate spatial target estimates than on explicitly generating low-level joints or trajectories.

This agrees with JustRUA (scene geometry helps most), K1 (largest gains on spatial tasks), Fast-RUA (3D perception tools to lighten the model's computation), and Harness2 (a keypoint localizer lifts an insertion stage from 3/32 to 26/28): the RUA bottleneck lies mainly in "where the target is", not "how to move".

## 5.4 Stronger Models Need Less Assistance {#less-is-more}

AMP1 runs an instructive comparison: on top of the basic harness, it adds "assistive routines" (the model requests ranked grasp and place poses, a motion planner executes them, and picks are checked and retried automatically). The four strongest models lose up to 7.5 points, the six weakest gain up to 17.6 points, and the three in the middle show no change. Kinex's observation ablation (RGB alone is best at high reasoning effort) points the same way.

This gives a finer answer to "thick or thin": the value of assistive tools depends on model strength. For weak models a thick harness is a crutch; for strong models heavy wrapping limits their ability to organize their own work, like giving a skilled driver a navigator that only follows fixed routes. It also means that thick harnesses designed for today's open models may need to be dismantled step by step as models improve.

## 5.5 Fewer Unnecessary Decisions, Essential Feedback Preserved {#fewer-decisions}

RUIBench's analysis holds that effective interfaces reduce unnecessary decisions while keeping necessary feedback, and the size of the gain also depends on agent behavior and physical uncertainty. Embo-Harness's recipe likewise prioritizes the model's native visual reasoning and tool use over hand-designed plans, skills, or action priors; it also identifies effective choices for action representation, action chunking, reasoning effort, visual observation, and short multi-action sequences.

PyRUA-Lean's code cells keep local checks and retries local, JustRUA's early stopping splits a motion into interruptible segments, and RoboMATCH switches adaptively between large and fine steps; all three compress the number of decisions without losing feedback.

## 5.6 Where the Studies Disagree {#open-disagreements}

The studies do not agree everywhere. At least three points deserve attention:

- **Should the harness be thick or thin?** OpenRUA, HexaShell, and AMP1 argue that general tools plus a strong model suffice and that heavy custom layers tend to overfit; Auriga, K1, and RUAcc-3D argue that calibrated perception, execution guards, and refusal before motion are key to closing the planning–execution gap. AMP1's assistive-routine experiment suggests the answer may depend on model strength, but direct comparisons under the same conditions remain scarce.
- **Should VLAs be brought in?** X-Harness, GPT-6-Astra-JRT, Harness2, and DynaHarness argue that VLMs and VLAs should divide the work; HexaShell, Auriga, Kinex, and PyRUA-Lean score highly on RoboDojo without any VLA. Harness2's results suggest that for control-limited stages such as millimeter-level insertion, trained skills cannot yet be replaced.
- **Is experience reuse worth it?** JustRUA finds that experience reuse changes model behavior but is not a free lunch; AMP1, Kinex, and SnowBall report large gains (Chapter 6); and the RoboDojo leaderboard began marking entries with asterisks because task-specific walkthroughs crept into prompts (see [Section 9.2](#leaderboard-integrity)). The line between "reusable experience" and "benchmark-specific cheating" still needs a clearer definition.

# 6. Self-Improvement and Accumulating Experience {#self-improvement}

**Reuse across navigation episodes.** In [Nav-RUA](/en/Agentic-Navigation-Papers/#nav-rua), mapping, recall, search and instruction following share a SQLite atlas via MCP. Retaining maps reduces episodes using frontier exploration from 55 to 15 across 89 return visits. An old photograph still needs checking against the current location of the object.

By November, gains from zero-shot harnesses began to flatten, and attention turned to "letting the agent get better from experience without updating weights". This line also has a computer-use shadow (Agent S's experience retrieval, coding agents' skill libraries); the difference is that robot experience comes from physical interaction, which is costlier and more dependent on the specific situation.

## 6.1 Four Forms of Experience {#experience-forms}

Grouped by "what the experience is finally stored as":

| Form | Representative work | What is stored | LLM needed at run time? |
| :--- | :--- | :--- | :--- |
| Notes and code library | AMP1+ | Markdown notes and a Python function library managed by the agent | Yes |
| Skill and tool library | Kinex Code-as-Skill, Robota-RSI, TouchMem, RegHarness | Task-agnostic tool functions, SKILL.md files, skill chains with checks and recovery | Yes, with fewer calls |
| Task program | Kinex Code-as-Policy | A standalone task program | No |
| Conditional cases and knowledge | SnowBall | Three layers: raw evidence, cases with applicability conditions, reusable knowledge | Yes |
| Trained tools | Harness2, DynaHarness | VLA skills, keypoint localizers, tuned capability parameters | Yes (as dispatcher) |

**When should an agent forget?** [When Should Robot-Use Agents Forget?](#read-rua-forget) varies dialogue history while providing fresh views from matched physical states. For the primary policy, clearing history adds 44.3 success points after slips and costs 42.0 points on intact grasps. A balanced mixture shows only a 1.15-point change.

[Continual RUA](https://arxiv.org/abs/2612.31068v1) keeps evidence and task state in a shared world state. Over eight successive requests in each of three scenes, the full runtime raises completion from 91.7% to 99.2% over conventional tool use and reduces travel by 27.5%. Coordination also contributes. To isolate memory, hold scheduling fixed and revoke only the grasp assumption after a slip, retaining the destination and pending steps.

## 6.2 Practice: AMP1+ and Kinex {#practice}

AMP1+ adds a persistent memory folder with no imposed format. In few-shot mode, each round runs 4 practice layouts in parallel, a reflecting agent reads all episodes' rewards and transcripts and rewrites the next memory, up to 48 episodes; evaluation uses only the frozen final memory. On RoboDojo it rises from 26.4% zero-shot to 84.1%; in continual mode, one pass over 42 tasks in random order keeping only general lessons still reaches 57.6%.

Kinex's self-improvement has an orchestrator launch waves of parallel practice, each trial running in an isolated container and producing a trace, images, and a pass/fail verdict; a distillation agent compares traces and produces the next version. It has two products: Code-as-Skill distills a task-agnostic tool library and skill guides that a coding agent still calls at run time; Code-as-Policy distills a standalone task program that runs with zero LLM calls. Ten waves of practice on RoboCasa raise zero-shot success from 41% to 82%; on real robots Code-as-Policy is about 3× faster than Kinex Basic.

## 6.3 Pretraining a General Harness: Robota-RSI {#robota-rsi}

NVIDIA's [Robota-RSI](https://arxiv.org/abs/2612.13193) maps "revising the harness" onto the three stages of model training: **pretraining** jointly revises one strategy document and executable library across 27 RoboDojo tasks; **consolidation** packages recurring tool sequences as native skills with checks and bounded recovery, minimizing execution cost without lowering success; **post-training** copies the harness for each target task and adjusts only the strategy. Opus 5.5 rises from 9.1% with no harness to 49.4%; the same harness transferred directly to GPT-6.2 Astra lifts it from 40.0% to 65.3%, and to a PEAR-trained open model from 2.1% to 24.4%. Consolidation cuts output tokens per decision from about 2,840 to 325 and end-to-end time by 1.49×.

## 6.4 More Experience Is Not Always Better: SnowBall and RegHarness {#experience-governance}

[SnowBall](https://arxiv.org/abs/2612.05284) from Ant Group and others (paper title "Robots Should Not Start Over") points out a key problem: a previously successful action can fail once grasp configuration, contact geometry, or task context changes, and naive memory reuse injects wrong actions. It stores experience in three layers (raw evidence, cases with applicability conditions, reusable knowledge), lets the model query actively during execution and cite experience IDs, and after execution compares actual outcomes with the cited experience, adding supporting or conflicting evidence and revising applicability conditions. The three-layer structure beats both dropping the case layer and append-only storage; on four real Franka tasks it succeeds 30/40, against 17/40 for native Codex with the same model.

[RegHarness](https://arxiv.org/abs/2611.33739) addresses the other side of the same problem: Code-as-Policy agents rerun the whole program on each retry, and steps that already passed can be broken on the retry. Within a trial it adds stepwise testing that resets the scene and replays committed steps, with an auditor and six fixed rules deciding which step may be committed; between trials it has Claude Code read failure logs and propose fixes as default-off switches, and the authors choose which to enable. On LIBERO-PRO it rises from 39.4% for the RATs baseline to 87.8%. Notably, the authors are candid about their limits: the initial state used for development makes up a third of the paired trials, so the skill gain may be an upper estimate, and the between-trial loop still needs human gating.

## 6.5 Using a Coding Agent to Build Tools: Harness2 {#tool-building}

Harness2 takes the most radical approach: what fine manipulation lacks is precise perception and fast, reliable control, which cannot be supplied by rewriting prompts, code, or skill libraries and must be trained; yet hand-training per task is the old path. So it has a coding agent (Claude Opus 5.5) do that job in simulation: split stages, run takeover probes, train privileged teachers and distill π0.5 student skills, train keypoint localizers, and use paired comparisons to decide whether to accept a change. Building plug_in_charger from scratch reaches 94.5% in about 7.1 hours with a single human intervention.

Taken together, the "object of learning" in self-improvement is extending from prompts and code to the weights of small models. These works still leave the main model untouched, but they increasingly resemble an automated robotics engineering team.

## 6.6 Unattended Practice and Transfer {#unattended-practice}

[COHERE](#read-cohere) automates resets and distills skills from complete traces. [RoboRSIBench](https://arxiv.org/abs/2612.25122v1) offers a way to test transfer. Start with identical agents and compare no practice, direct target practice and practice on prerequisite skills alone. Freeze experience and allow one attempt per held-out exam instance. Comparing prerequisite practice with no practice measures transfer to the unseen target.

# 7. Open Models and Post-Training {#post-training}

## 7.1 Why Move Beyond Closed Models {#why-open}

As of November 2026, strong RUAs depend almost entirely on closed frontier models such as GPT-6 Astra and Claude Fable 5.2. This creates three problems: the model itself cannot be improved through training; inference latency is high, with [Fast-RUA](https://arxiv.org/abs/2612.06021) noting that a single task can take tens of minutes; and local deployment is impossible.

Open models start from a low base. [Embodied Agent Arena](https://arxiv.org/abs/2610.00854) evaluates 10 VLM agents on 1,000 cases; closed models lead in all five domains (geometry, spatial reasoning, affordance, task planning, and manipulation), and open models show some spatial reasoning but clearly lower planning and manipulation success. [EmbodyAgent](https://arxiv.org/abs/2611.26196) also observes that out-of-the-box open VLMs fail completely at interactive tool protocols. CaPtain reports that Qwen3.5-4B solves not a single LIBERO episode in its harness.

## 7.2 Open Baselines Under a Unified Harness {#open-baselines}

[uni-robot-agent](https://arxiv.org/abs/2611.01560) is the first systematic open-model RUA baseline: without privileged inputs, an out-of-the-box Qwen3.8-Flash-Next reaches a RoboDojo Score of 31.39, above the published GPT-6 Astra-RoboProbe result of 28.97 and many VLA/WAM baselines, and is competitive on 19 real-world tasks. Analysis across model generations, families, and sizes links effective robot use to four general capabilities, and the authors suggest that future RUA training develop them jointly. The blog's [reading](/en/Embodied-Agent-Papers/#uni-robot-agent) has more detail.

[ORA](#ora) pushes zero-shot open-model performance further: DeepSeek-V4.1-Flash reaches 39.9% on RoboDojo. It compares six open models on 39 RoboDojo tasks (code mode): DeepSeek-V4.1-Flash 48.7%, Qwen3.8-Flash-Next 35.9%, Inkling-2-Small 21.8%, Muse Spark Open 16.7%, Qwen3.8-27B 15.4%, Nemotron-3.5-Super-VL 5.1%.

## 7.3 SFT Plus Reinforcement Learning {#sft-rl}

The mainstream route first fine-tunes on frontier models' successful trajectories to teach a small model the harness interface, then runs multi-turn RL in simulation. The works differ mainly in credit assignment and training objectives:

| Work | Base model | Key design | Main results (self-reported) |
| :--- | :--- | :--- | :--- |
| [EmbodyAgent](https://arxiv.org/abs/2611.26196) | 9B open VLM | Black-box teacher data synthesis → SFT → group-relative online RL with runtime-error penalties | LIBERO Spatial held-out states 0/100 → 14/100 (SFT) → 84/100 (RL) |
| [CaPtain](https://arxiv.org/abs/2610.40799) | Qwen3.5-4B | Physics critic reading privileged simulator state assigns credit per request by change in success probability; removed at test time | Held-out LIBERO 73.8% (55.4% after SFT), LIBERO-PRO 78.5% |
| [AgenticRoboRL](https://arxiv.org/abs/2610.28589) | 9B planner | Harness-specific adapters connect different execution mechanisms to one RL pipeline | LIBERO-PRO 18.1% → 71.0% |
| [RoboHarness-RL](https://arxiv.org/abs/2611.32016) | Qwen3.5-9B | LiteHarness built on ORA's tools, hierarchical memory, multi-turn GRPO, adaptive task scheduling | LIBERO-PRO SFT 57.8% → RL 73.3%; randomized RoboTwin 26.4% → 38.0% |
| [Fast-RUA](https://arxiv.org/abs/2612.06021) | Qwen3.8-27B | 3D perception tools + SFT on concise expert trajectories + simulated RL | Under 1 second per decision; LIBERO 88.76% after 30 RL updates in about 10 hours |
| [PyRUA-Lean Coder](https://arxiv.org/abs/2610.01939) | 4B | GRPO on 45 LIBERO-PRO instances | Unseen instances 18.8% → 44.1%, above the Qwen3.5-27B base model |
| [Robo-Harness K1](https://arxiv.org/abs/2609.29389) | Qwen3.5-9B | Distilled from 107 successful frontier-model trajectories | New initial states 44.2%, vs 30.2% for OpenVLA trained on the same data |

Three details worth remembering: removing CaPtain's critic-based credit assignment costs 7.1 points, and switching to critic-free GRPO costs 22.9, showing that "which step was right" credit assignment is key in long interactive episodes; EmbodyAgent finds that outcome-based RL on executable code induces a self-reinforcing runtime-error pattern, requiring monitoring by failure category and filtering at the sampling end; RoboHarness-RL finds that memory design matters enormously for small models, with a LIBERO subset falling from 75.4% to 0 when history is removed, and keeping all raw history reaching only 54.2%.

## 7.4 Simulated RL Without a Harness {#rurl}

[PEAR](https://arxiv.org/abs/2611.18562) (Training Reasoning Models in Simulation to Natively Use Real Robots) goes further: following the way frontier models learned computer use, the model observes the environment, reasons in its chain of thought, and outputs the next end-effector pose, with no harness and no demonstrations. The authors build the Post-training Engine for Agentic Robotics (PEAR) and use robot-use reinforcement learning (RURL) to train a 27B open reasoning model at scale in simulation.

- After training on LIBERO and RoboDojo, it succeeds in 60% of trials on a real dual-arm robot, where the base model scores 0.
- LIBERO success rises from 1.6% to 74.4%, close to GPT-6 Astra and GPT-6.1 Sol at maximum reasoning effort.
- The skills transfer to unseen robots, the real world, and new instructions.
- There is no measurable degradation on nine reasoning, coding, and vision benchmarks.

The authors therefore argue that robot-use RL can become a routine part of foundation-model post-training. If this route holds, RUAs will move from "harness bolted on" to a native capability of foundation models, just as computer use moved from Agent S-style frameworks to UI-TARS-style native models. Fast-RUA's comparison suggests, however, that "no harness at all" may not be the cheapest path: the same Qwen3.8-27B starts at about 20% instead of 1.6% just by adding a harness, and with SFT and RL uses roughly one thirtieth of PEAR's compute.

[Datum](#read-datum) keeps the setup of no harness and direct pose output but changes the starting point: teach first, then practice. Applying PEAR's recipe directly to Qwen3.5-4B gave 4 successes in 1,952 attempts, too few for one parameter update. The authors instead write scripts that read object positions from the simulator and generate both the reasoning text and the action command for SFT, with no human demonstrations and no teacher model.

| Item | PEAR (LIBERO only) | Datum-4B |
| :--- | :--- | :--- |
| Model size | 27B | 4B |
| How it starts | RL directly, with an easy-to-hard curriculum | SFT on scripted demonstrations, then optional RL |
| LIBERO success | 74.4% | 74.3% with SFT, 80.6% with RL added |
| Training compute (H100-equivalent GPU-hours) | About 33,000 (estimated by the Datum authors) | 37.5 for SFT, 130.1 in total with RL |
| Inference cost (GPU-seconds per episode) | 948 | 86 with SFT, 84 with RL added |

Taken together, Fast-RUA raises the starting point with a harness and Datum raises it with scripted demonstrations. Both avoid the cost of RL exploring from scratch. Going without a harness can therefore be cheap too, provided someone first writes the skills as scripts. Datum trains and evaluates on the same 40 LIBERO tasks, and once knob turning is removed from the demonstrations, the stove task stays at 0/20 even after 20 RL updates.

## 7.5 What Should Each Turn Produce? {#native-output}

[SPAR](#read-spar) learns to emit end-effector targets directly. [Native-RUA](#read-native-rua) writes Python subgoals and delegates multiview geometry to calibrated routines. [Lento](#read-lento) limits generation to a small set of primitives with execution receipts. Comparisons of model size should identify the external modules responsible for localization and verification.

[TurboRUA](https://arxiv.org/abs/2612.21840v1) combines teacher, expert and student trajectories for supervised fine-tuning with online reinforcement learning for progress and efficiency. Its tool-free 4B model uses 344 A100 GPU hours of training and reaches 74.7% under the paper’s LIBERO protocol. [PEAR-Go](#pear-go) reduces training and inference costs through task decomposition and context pruning.

# 8. Real-Time Operation: Where Latency Comes From and How to Cut It {#real-time}

The most common criticism of RUAs is that they are slow. AMP1's authors say plainly that the robot waits for the model to think and that the approach is therefore "not yet practical"; RoboLive counts that earlier agent systems leave the arm idle for 47 to 345 seconds per success. December brought several works aimed squarely at this problem, attacking it at the model, harness, and hardware layers.

## 8.1 Where the Time Goes {#where-time-goes}

[RUAcc-3D](https://arxiv.org/abs/2612.11103) profiles more than 1,000 ORA trajectories on LIBERO-Pro and RoboDojo: single-stream token decoding takes 81% and 79% of episode time respectively, and the robot spends 96% and 91% of the time waiting for the model; the prefix cache serves over 92% of input tokens, so prefill is not the bottleneck. In other words, RUAs are slow mainly because the model "writes slowly", not because it "reads slowly".

<figure class="rua-fig">
<div class="rua-bars">
<div class="grp">LIBERO-Pro</div>
<div class="k">token decoding</div><div class="track"><div class="fill" style="width:81%"></div></div><div class="v">81%</div>
<div class="k">robot waiting</div><div class="track"><div class="fill idle" style="width:96%"></div></div><div class="v">96%</div>
<div class="grp">RoboDojo</div>
<div class="k">token decoding</div><div class="track"><div class="fill" style="width:79%"></div></div><div class="v">79%</div>
<div class="k">robot waiting</div><div class="track"><div class="fill idle" style="width:91%"></div></div><div class="v">91%</div>
<div class="note">The prefix cache serves over 92% of input tokens, so prefill is not the bottleneck: the model is slow to write, not to read.</div>
</div>
<figcaption>Where an RUA episode’s time goes, as a share of episode duration. Data from RUAcc-3D’s profiling of more than 1,000 ORA trajectories.</figcaption>
</figure>

## 8.2 Three Layers of Solutions {#latency-solutions}

| Layer | Work | Approach | Effect (self-reported) |
| :--- | :--- | :--- | :--- |
| Model | [Fast-RUA](https://arxiv.org/abs/2612.06021) | Non-thinking SFT, about 100 to 300 tokens per reply | Under 1 second per decision; 70% on five unseen real tasks |
| Model | [CaPtain](https://arxiv.org/abs/2610.40799) | 4B model, quantization and speculative decoding | 1.2 s per request on two consumer GPUs |
| Harness | [RoboMATCH](https://arxiv.org/abs/2611.40428) | Model writes action batches with monitoring conditions and switches between large and fine steps | 24.6% fewer action batches; 50.9% fewer input tokens in one instrumented run |
| Harness | [RoboLive](https://arxiv.org/abs/2612.15093) | Three asynchronous loops: discrete reasoning, latent grounding, 20 Hz control | Median time to success on LIBERO-PRO 11.7 s vs 68.7 to 356.5 s for baselines |
| Harness | [StreamRUA](#read-streamrua) | Stream commands and recheck targets before execution | With reasoning off on Spatial-Swap, mean time falls from 15.65 to 9.42 seconds with 7/10 successes in each group |
| Harness | [Kinex](https://arxiv.org/abs/2612.12448) | One exec runs a multi-step program; distilled task programs need no LLM calls | On real robots, 32% lower wall time and 49% lower API cost on average |
| Hardware | [RUAcc-3D](https://arxiv.org/abs/2612.11103) | Dual-die 3D-stacked NPU optimized for decoding | About 19.5× less inference time per success (pre-silicon simulation) |

RoboLive's idea deserves a closer look. It observes that "targets go stale while the model thinks": an object moving at 3 cm/s drifts 3 cm during a one-second query. So it separates "where to look" from text decoding: each motion block (such as "grasp the black bowl") yields a query sentence, a single prefill is run, a 0.22M-parameter probe reads the target pixel from the frozen VLM's attention maps, and depth lifts it to 3D, 4 to 5 times per second; the controller tracks the latest target at 20 Hz. The model only needs to replan when a motion block runs out or fails. On LIBERO-PRO with the simulator running in real time and never paused, RoboLive succeeds 82.3% within 100 seconds against 46.3% for CaPtain; on moving objects on a conveyor and carousel it is the only agent system that succeeds at all (32.3%).

RoboLive also exposes an evaluation problem: in most RUA papers the simulator pauses while the model thinks (OpenRUA, HexaShell, and SO-101 Bench all do this), so "success rate" hides latency. OpenRUA (Gemini 4 Hydrogen) scores 0 within 100 seconds in the unpaused setting and 59.0% within 500 seconds. From now on, RUA results should state whether simulation was paused alongside the success rate.

**Check where the clock starts and stops.** [SPAR](#read-spar) reports 92.0 ms per control decision, [Lento](#read-lento) 0.89 s per hardware turn excluding the network, and [Glancer](#read-glancer) 29.0 ms per streaming check. To test whether a robot can still catch a moving object, simulation must keep running during inference.

# 9. Benchmarks and Evaluation {#benchmarks}

## 9.1 Main Benchmarks {#benchmark-list}

RUA papers still mostly use manipulation benchmarks designed for VLAs (LIBERO, LIBERO-PRO, RoboTwin 2.0, RoboCasa365, SimplerEnv, CaP-Bench, RoboLab-120), but several agent-specific benchmarks have appeared:

| Benchmark | Scale | Characteristics |
| :--- | :--- | :--- |
| [RoboDojo](https://arxiv.org/abs/2607.04434) | 42 simulated tasks, 18 real tasks | Five dimensions: generalization, memory, precision, long horizon, open vocabulary; a separate Agent track |
| [RobotWorld](https://arxiv.org/abs/2610.10409) | 84 tasks | Manipulation, mobile manipulation, legged locomotion, driving, and flight control, with interaction budgets and executable success checks |
| [Embodied Playground](https://arxiv.org/abs/2610.27039) | 410 task environments, curated EP-100 | Long-horizon tasks, separately checking goal completion, rule compliance, and physical validity |
| [Embodied Agent Arena](https://arxiv.org/abs/2610.00854) | 1,000 cases | Five domains: geometry, spatial reasoning, affordance, task planning, manipulation; includes 168 GeoProbe cases |
| [RUIBench](https://arxiv.org/abs/2611.31115) | 30 manipulation tasks, 5 suites | Compares action interfaces specifically: world knowledge, in-context learning, exploration, dynamic interaction, contact-rich manipulation |
| [SO-101 Bench](https://arxiv.org/abs/2610.36420) | 4 tasks, 138 objects, 916 evaluation episodes | Isaac Lab digital twin of a low-cost SO-101 arm, validating that simulated rankings match real ones |
| [LIBERO-10 frontier-model benchmark](https://arxiv.org/abs/2610.30051) | 6 models × 3 effort levels, 1,800 episodes | Closed-loop control through a minimal move_to interface, with a "hindsight" note per episode |
| [TouchMem-Bench](https://arxiv.org/abs/2612.01109) | 8 Isaac Lab tasks | Contact-rich manipulation, evaluating tactile representation and tactile memory |
| [RUABench](https://arxiv.org/abs/2612.25287v1) | 73 dynamic configurations, 4 embodiments | 4 timing modes from offline to real time measure the cost of waiting |
| [RoboRSIBench](https://arxiv.org/abs/2612.25122v1) | 30 tasks, 6,000 control steps per practice task | Freeze experience and compare direct practice with prerequisite transfer |

A few findings from the new benchmarks are worth noting:

- RobotWorld observes that models have different strengths: Astra succeeds more on spatial and constrained-contact goals, and Opus 5.5 more on continuous balance and timed-interaction goals.
- SO-101 Bench, using identical weights and no real data, finds that the simulated ranking of five policies matches the real ranking exactly (Spearman ρ=1.00), though simulation overestimates success by 9 to 31 points. On its PLAN subset no learned policy exceeds 17%, while an RUA reaches 75%.
- The LIBERO-10 benchmark records a hindsight note for each failed episode and finds that move_to's actual displacement averages only 64% to 72% of the commanded amount; models notice "not reached" in their notes but rarely change strategy as a result, matching the "measures but doesn't revise its strategy" failure in the K1 reading.
- Harvard's [RoboMME study](https://arxiv.org/abs/2610.17350) puts the whole episode into context and has a frozen GPT-6-Astra output waypoints directly, reaching 92.1% on 16 memory-dependent tasks and matching or exceeding the human reference on 13. The authors acknowledge that the evidence does not show which memory mechanism the model uses.

[RUABench](https://arxiv.org/abs/2612.25287v1) Table 2 separates success from subtask scores. GPT-6.2 Astra drops from 9.77% offline success to 1.46% in real time, with subtask scores falling from 23.45 to 8.03. Averaging across all four timing modes obscures this gap.

## 9.2 Leaderboard Integrity and Evaluation Rules {#leaderboard-integrity}

RoboDojo is currently the main arena for RUAs, and the evolution of its leaderboard is telling. The official GPT-6 Astra direct-control baseline added on 2026-09-16 (submitted by the RoboDojo Team) scored only 28.97, and GPT-5.5 and DeepSeek V4.1 Flash were both close to 0. Agent submissions from various teams then climbed rapidly, until evaluation problems surfaced: some entries had put task-specific walkthroughs, checker tolerances, and fixed target coordinates into their prompts.

The organizers responded in two steps:

- **2026-11-14**: formal Agent-track rules and standardized task prompts were published, and existing non-compliant entries were marked with an asterisk and an explanatory note.
- **2026-11-28**: the many non-compliant submissions queued before the rules would still be evaluated, but with more prominent asterisks; the Agent board was split into "separate" and "mixed" views, only the mixed view ranks asterisked entries, and those results do not count as fully compliant official Agent-track scores.

Snapshot of the official page on 2026-12-09 (Agent track sorted by the average excluding the open-vocabulary dimension; Score / success rate):

| Category | Entry | Base model | Score / SR |
| :--- | :--- | :--- | :--- |
| Compliant Agent #1 | WorldScape-R²SI (Agent + WAM) | GPT-6 Astra | 45.93 / 37.31% |
| Compliant Agent #2 | Official GPT-6 Astra baseline | GPT-6 Astra | 27.63 / 20.36% |
| Highest asterisked | HexaShell* | GPT-6.2 Astra | 89.80 / 87.52% |
| Asterisked #2 | Mibot-RUA* | GPT-6 Astra | 83.95 / 79.33% |
| Asterisked #3 | PyRUA-REAL* | GPT-6 Astra | 81.42 / 76.75% |
| Highest non-Agent | GigaBrain-0.8-WAM-Preview (WAM) | — | 50.91 / 43.52% |

The non-Agent row uses the same "excluding open vocabulary" metric as the Agent track; averaged over all five dimensions on the main board it is 45.38 / 39.43%. The Fable 5.2 and Opus 5.5 Agent results submitted by Anthropic on the main board (Scores 64.90 and 39.40) are given as totals only and are not ranked.

Two points about this table: first, the compliant leader and the asterisked leader differ by more than forty points; the gap cannot be attributed entirely to the rules, but it is enough to show that scores under different prompt regimes cannot be compared. Second, RoboDojo numbers self-reported in papers (HexaShell 69.9%, Auriga 57.7%, PyRUA-Lean 51.6%, JustRUA Score 50.3, Kinex 77.4%, AMP1+ 84.1%, SnowBall 56.50%) may differ from leaderboard entries in evaluation date, task subset, and compliance, and should be cited separately. For example, Kinex uses 42 tasks × 2 layouts for 84 episodes, Robota-RSI keeps only 27 tasks after a physics review, Auriga uses 6,300 cases, and HexaShell runs 30 episodes per task.

## 9.3 What Evaluations Should Also Report {#reporting}

Drawing on this chapter and Chapter 8, a comparable RUA result should state at least:

1. **The harness and the model**, and the reasoning effort.
2. **Whether simulation pauses while the model thinks**, plus wall-clock time, model calls, and token cost.
3. **Whether prompts contain task-specific information** (skill notes, walkthroughs, coordinates), and whether the experience library has seen the test tasks.
4. **The evaluation subset and episode count**, and how they differ from the official protocol.
5. **Who the verifier is**: a simulator predicate, model self-assessment, or external review, and its false-positive rate (as the PAPAV paper recommends).

## 9.4 How Fast Is Progress {#progress-rate}

[How Much Has Embodied AI Progressed?](https://arxiv.org/abs/2611.37509) borrows test-linking methods from educational measurement to place 44 policies (VLA, WAM, and LLM agents) released between December 2022 and October 2026 on one Elo scale across LIBERO, SimplerEnv, RoboTwin 2.0, and RoboDojo: 212 test cases and 395,092 trials. Main findings:

- The best policy today is about 18 times as capable as RT-1; policy capability doubles every 8.5 months on average, and since June 2026 the best policy has improved about ten times faster than before.
- New benchmarks grow about 8.5 times harder each year; RoboDojo's median task difficulty is about 1,200 times that of LIBERO.
- Benchmarks that are hard at release saturate within 7 to 21 months, and every benchmark except RoboDojo has saturated. At the pace since June 2026, the best policy would saturate RoboDojo around September 2027.

"Since June 2026" covers exactly the period in which RUAs emerged. The authors recommend that the next generation of benchmarks focus on open-ended tasks in randomized scenes, which remain hard. This is the same path WebArena and OSWorld took in computer use: frontier capability jumps, old benchmarks saturate quickly, and the community moves to more open tasks that are harder to grade automatically.

# 10. Open Problems {#open-problems}

## 10.1 Latency and Cost {#latency-cost}

An RUA may call a large model at every step, taking seconds each time; [GPT-6-Astra-JRT](/en/Embodied-Agent-Papers/#gpt-6-astra-jrt) records long-horizon tasks costing over a million tokens per episode on average, and Auriga's episodes average 5.63 million input tokens. The work in Chapter 8 advances each of the model, harness, and hardware layers by one step, but each has preconditions: RoboLive's probe is trained in simulation and covers only six motion-block types; RUAcc-3D's results come from pre-silicon simulation; whether Fast-RUA's concise reasoning holds up on complex tasks is not yet verified. A more realistic division of labor may still be RUA decisions at the scale of seconds and VLA or classical controllers at the scale of milliseconds.

## 10.2 Reliability and Verification {#reliability}

RobotWorld, Embodied Agent Arena, RUIBench, and the RoboMME study all point out that agents treat unfinished tasks as finished. The PAPAV paper's survey shows that only 5% of benchmarks evaluate verification explicitly. Most current harnesses verify whether a single action completed, not whether the task was actually achieved. Task-level verification under partial observability and uncertain contact may be the deciding question for whether RUAs can move beyond benchmarks.

## 10.3 Safety and Permissions {#safety}

Isola notes in his essay that letting a cloud agent drive sensors and actuators directly requires user authorization and may invite attacks. Mistakes in software can be undone; actions in the physical world usually cannot. [Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) lists limited reaction time, mechanical limits, unpredictable environmental change, and irreversible consequences as the core challenges of physical agents compared with digital ones. OpenRUA acknowledges that it has no built-in protection and that force thresholds and stop conditions written by the agent "are not guaranteed to be present or correct"; collisions with the table, bin walls, and the robot itself remain AMP1's main real-robot failure. Engineering measures such as admission gateways (Auriga), guarded motion primitives (CaPtain), refusal before motion (ORA, RUAcc-3D), and deterministic execution contracts (DynaHarness) are only a starting point.

## 10.4 From Single Tasks to Sustained Autonomy {#long-term-autonomy}

Almost all current evaluations are single-episode tasks. [Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) proposes an "embodied System 2" (a foundation model plus an embodied harness) as the decision core of agentic robots and sketches a path toward sustained autonomy: from executing single primitives to holding a fixed job. [Self-Improving Embodied Agents](https://arxiv.org/abs/2611.39809) proposes the EVA framework, in which agents improve recursively in environments that progress from simple to complex and ever closer to reality, eventually entering the real world and continuing to improve. The Kinex, Robota-RSI, and SnowBall work in Chapter 6 already shows the beginnings of cross-task experience accumulation in simulation and on a few real robots, but cross-embodiment transfer remains limited (SnowBall's experience moved from Piper to UR and ARX goes only from 11/20 to 14/20 and from 7/20 to 9/20).

# 11. Paper Readings {#paper-readings}

This chapter reads 24 representative papers in detail, covering zero-shot harnesses, controlled studies, self-improvement, real-time manipulation and post-training. Each reading covers takeaways, background, method, results, and limitations. uni-robot-agent and GPT-6-Astra-JRT, already covered in [Embodied Agent Paper Readings](/en/Embodied-Agent-Papers/), are not repeated.

| No. | Paper | Category | One-line summary |
| :--- | :--- | :--- | :--- |
| 11.1 | [OpenRUA](#read-openrua) | Very thin harness | Only a ROS 2 terminal; the coding agent writes its own perception and control |
| 11.2 | [HexaShell](#read-hexashell) | Thin harness | 14 general tools plus one page of skill notes, across four benchmarks and real robots |
| 11.3 | [Auriga](#read-auriga) | Thick harness | Preview first, then execute, stop on deviation; closes the planning–execution gap |
| 11.4 | [Robo-Harness K1](#read-k1) | Perception augmentation | Perception as tools: measure before acting |
| 11.5 | [JustRUA](#read-justrua) | Controlled study | Takes harness design apart one item at a time along one path |
| 11.6 | [AMP1](#read-amp1) | Very thin harness + memory | No primitives; practice memory lifts RoboDojo from 26% to 84% |
| 11.7 | [Kinex](#read-kinex) | Unified device layer + self-improvement | One exec tool drives any ROS 2 robot; one program for sim and real |
| 11.8 | [Robota-RSI](#read-robota-rsi) | Harness pretraining | Revises the harness in pretraining, consolidation, and post-training stages |
| 11.9 | [SnowBall](#read-snowball) | Experience governance | A three-layer experience library with conditions checked before reuse |
| 11.10 | [Harness2](#read-harness2) | Hybrid + tool building | A coding agent trains fine-manipulation tools in simulation |
| 11.11 | [RoboLive](#read-robolive) | Real time | Reads targets from attention for 20 Hz control |
| 11.12 | [PEAR](#read-pear) | RL without a harness | Learns robot use with RL, the way models learned computer use |
| 11.13 | [CaPtain](#read-captain) | SFT + RL | A physics critic assigns credit to each request |
| 11.14 | [Fast-RUA](#read-fast-rua) | Real-time post-training | Harness + non-thinking SFT + a little RL; sub-second decisions |
| 11.15 | [ORA](#read-ora) | Open harness | The shared base behind open-model zero-shot RoboDojo 39.9% |
| 11.16 | [StreamRUA](#read-streamrua) | Real time | Execute each line as it arrives and recheck targets before dispatch |
| 11.17 | [SPAR](#read-spar) | Native pose control | Learn short reasoning traces and emit pose targets directly at deployment |
| 11.18 | [Native-RUA](#read-native-rua) | Code and geometry | Lift image points into reusable 3D anchors with calibrated cameras |
| 11.19 | [Lento 1.0](#read-lento) | Interface design | Test which capabilities survive with five primitives |
| 11.20 | [COHERE](#read-cohere) | Unattended practice | Automate resets and use complete traces to build shared skills |
| 11.21 | [Uni-MapX](#read-uni-mapx) | Shared spatial state | Let the planner and controller query the same metric cloud |
| 11.22 | [Glancer](#read-glancer) | Online monitoring | Use one small model for completion and anomaly checks |
| 11.23 | [Datum](#read-datum) | SFT on scripted demos | Simulator scripts write both reasoning and actions; a 4B model matches PEAR-27B with SFT alone |
| 11.24 | [When Should Robot-Use Agents Forget?](#read-rua-forget) | Grasp monitoring and dialogue memory | How can a robot stop and recover when a carton slips? |

## 11.1 OpenRUA (2026) {#read-openrua}

📄 **Paper**: [arXiv:2610.02459](https://arxiv.org/abs/2610.02459) · [Code](https://github.com/terminalworld/OpenRUA) · UCL, CMU

### Takeaways {#openrua-takeaways}

1. **The workspace is the harness**: no prescribed workflow, perception pipeline, skill library, or verifier; only a ROS 2 terminal, a machine description file, and a few starter scripts that can be modified or ignored.
2. **Emergent behavior can be quantified**: 96.80% of episodes spontaneously write metric programs, 95.87% build their own motion-control clients, 50.13% write feedback-driven closed-loop programs, and over 90% of Cartesian targets come from coordinates the agent computed itself.
3. **Most failures are not the agent's fault**: of 413 failed episodes, 58% trace to unstated success criteria, predicates contradicting instructions, or undocumented machine behavior.

### Background {#openrua-background}

On LIBERO-PRO, OpenVLA and π0 score 0 under position and task perturbations despite high standard-LIBERO scores. Earlier coding-agent robot systems either add custom primitives or wrap learned policies as tools. The authors ask whether that extra harness engineering is necessary, and whether a capable coding agent needs only a workspace.

### Method {#openrua-method}

<div align="center">
  <img src="/images/agent/OpenRUA-architecture.webp" width="45%" loading="lazy" decoding="async" alt="OpenRUA's workspace-as-harness" />
<figcaption>OpenRUA's workspace-as-harness: (a) the opening prompt states only the task; (b) the workspace tree, where solid branches are starter docs and tools and dashed branches are files the agent creates while running. Source: paper Fig. 2</figcaption>
</div>

```
openrua_workspace/
├── README.md          # entry point: how to get to know this machine
├── machine.yaml       # sensors, control interfaces, joint limits
├── docs/              # robot documentation
├── tools/             # starter scripts (readable, editable, optional)
│   ├── cam_snap       # save one RGB (PNG) / depth (.npy) frame
│   ├── px2world       # back-project a pixel to world coordinates
│   ├── fjt_send       # FollowJointTrajectory
│   ├── gripper_cmd    # GripperCommand
│   ├── ik_move        # call the IK service
│   └── base_goto      # RoboCasa365 only: odometry-based base control
└── snaps/ scripts/ work/   # the agent's own observations, programs, logs (memory beyond the context window)
```

- **The opening prompt** only states the task and asks the agent to survey the machine, complete the task, and verify the result; it begins "You are working on a robot's onboard computer."
- **Perception as file I/O**: subscribe to image, camera-info, joint-state, force, odometry, and tf2 topics, save to the workspace, then process.
- **Manipulation as coding**: call trajectory, IK, gripper, and velocity interfaces through ros2cli or self-written rclpy clients.
- **Budgets**: up to 500 turns or 240 minutes of active time; simulation pauses while the model thinks; the evaluator's verdict is not returned to the agent.

### Results {#openrua-results}

Claude Code + Claude Opus 5 (high), 2,000 episodes in total:

| Benchmark | OpenRUA | Comparison |
| :--- | :--- | :--- |
| CaP-Bench (7 tasks) | 99.0% | Human expert 82.6%, ASPIRE 81.0%, CaP-Agent0 68.3% |
| LIBERO-PRO eight-cell average | 87.0% | Harness VLA (CC) 82.4%, π0.5 12.8% (six cells), OpenVLA/π0 0.0% |
| RoboCasa365 | 39.4% | Harness VLA (Codex) 57.1%, GR00T N1.5 post-trained on target-task data 51.1% |

Swapping agents on LIBERO-10: Sonnet 5 24.0%, Opus 5 72.5%, Fable 5.1 75.0% (11.2 US dollars per success), GPT-6 Astra high 69.0%. Raising Opus 5's budget from 100 to 200 turns lifts success from 50% to 70%.

### Limitations {#openrua-limitations}

The authors list three: simulation pauses while the model thinks, so real latency is untested; simulated sensors lack real noise, missing depth, and calibration error; success does not mean safety, and some failed motions would hit the table on a real robot, so deployment needs independent safety controls. All experiments are in simulation. It trails hybrid approaches clearly on RoboCasa365, suggesting the zero-abstraction route still has a gap on mobile manipulation and composite tasks.

## 11.2 HexaShell (2026) {#read-hexashell}

📄 **Paper**: [arXiv:2610.23479](https://arxiv.org/abs/2610.23479)

### Takeaways {#hexashell-takeaways}

1. **General tools against overfitting**: the earlier HexaShell-TaskTools spent 769 optimization rounds writing about 78,000 lines of task-specific code, and once frozen passed only 36% of development episodes; 14 general tools without skills beat it.
2. **Skill notes are prose, not code**: only 3 of 205 task skills contain code, with a median length of 39 to 61 lines, yet they lift RoboDojo success from 69.9% to 85.0%.
3. **The main failure is slipping**: with skills, 153 of 1,020 episodes contain a slip, and only 46% of those succeed versus 91% of the rest.

### Background {#hexashell-background}

The strongest RUAs refine task-specific code over many rounds of trial and error; such code overfits benchmarks, may exploit loopholes, and is costly to transfer. The authors ask how far general tools alone can go and identify two difficulties: spatial grounding (VLMs judge centimeter distances poorly) and task knowledge (success conditions, parameters only revealed by contact, step order).

### Method {#hexashell-method}

<div align="center">
  <img src="/images/agent/HexaShell-architecture.webp" width="100%" loading="lazy" decoding="async" alt="HexaShell overview" />
<figcaption>HexaShell overview: each turn the model writes one Python cell that runs in a sandbox; robot.* calls go to host-side perception (SAM 3 + geometry) and the Robot API, and per-setting adapters drive five environments. Source: paper Fig. 2</figcaption>
</div>

One Python cell per turn, running in a sandbox restricted by Landlock and seccomp (no network, no new processes), with robot calls forwarded to a host process. The only tools are python(code) and finish(status, summary); the robot API has 14 calls:

| Category | API | Notes |
| :--- | :--- | :--- |
| Motion (consumes steps) | goto, gripper, home, wait | goto supports dry_run and contact=True |
| Perception (no steps) | look, find, measure, to_world, to_pixel | find uses SAM 3; measure returns 3D center, size, grasp yaw, and an error estimate |
| State | task, state, things, image, camera | — |

- **Geometry**: RoboDojo has no depth, so measure intersects visual hulls across cameras; benchmarks with depth back-project masks through depth. to_world uses a known height, a second view (a gap over about 5 mm flags a mismatch), or a plane sweep.
- **Errors are exceptions with remedies**: for example, NotExecuted offers a reachable alternative pose, and Dropped means the object fell.
- **Adapters**: RoboDojo 352 lines, LIBERO-PRO 694, RoboCasa365 1,373, RoboTwin 1,449, real robots 907.
- **Task skills**: one Markdown page per task with five sections (judging, flow, verified parameters, common failures and fixes, typical step costs), drafted by an analysis agent from earlier runs and reviewed by a person.

### Results {#hexashell-results}

All with GPT-6-Astra:

| Benchmark | No skills | With skills | Reference |
| :--- | :--- | :--- | :--- |
| RoboDojo (42 tasks, 30 episodes each) | 69.92% | 85.00% | Q0-Preview 68.87%, GO-3 Nano Preview 56.42% |
| RoboCasa365 (50 tasks) | 59.3% | 85.6% | Best leaderboard entry 64.4% |
| LIBERO-PRO (156 tasks) | 78.3% | 96.7% | Harness VLA (CC) eight cells 82.4% |
| RoboTwin 2.0 randomized (50 tasks) | 82.2% | 96.8% | OmniBrain-0 90.4% |
| 9 real tasks (3 dual-arm PiPER-X) | — | 76/90 | — |

Paired comparison: of 1,020 RoboDojo episodes, 234 succeed only with skills and 37 only without (p<0.001); skills cut turns by 17% and reasoning tokens by 44%. In tool usage, goto accounts for 41% to 43% and find only 2% to 3%, and about one episode in ten writes its own image-processing code.

### Limitations {#hexashell-limitations}

The authors' own evaluations use fewer episodes than official protocols, so leaderboard comparisons are not exact; a new task needs a few prior runs before a skill can be written, and how many is unmeasured; SAM 3 and the geometry module are not ablated; real robots run without SAM 3 and with few episodes. Also, the skills version is asterisked on the leaderboard (see [Section 9.2](#leaderboard-integrity)): the line between "one page of skill notes" and "task-specific walkthroughs" is exactly what the rule change was about.

## 11.3 Auriga (2026) {#read-auriga}

📄 **Paper**: [arXiv:2611.01112](https://arxiv.org/abs/2611.01112) · [Code](https://github.com/lose4578/Auriga) · [Project](https://auriga.stelledge.com/)

### Takeaways {#auriga-takeaways}

1. **Measure the gap before designing**: with the same GPT-6 Astra, privileged actions that move objects directly succeed 76.2%, while driving the arm through the reference interface succeeds 22.5%; failures lie in execution, not planning.
2. **Preview, verify, recover**: the whole action sequence is compiled into a trajectory for the model to inspect; during execution, deviations beyond 10 mm or 0.15 rad stop the arm and are reported, and completed motions are kept.
3. **Nothing task-specific**: frozen after 13 iterations, with the RoboDojo Score rising from 21.5 to 64.0.

### Background {#auriga-background}

The authors define zero-shot single-episode manipulation: no trial runs on the target task, no demonstrations, no resets. They argue that step-wise interfaces hide the full motion route, while code-as-policy hands execution to scripts that cannot see the scene, so neither closes the planning–execution gap.

### Method {#auriga-method}

<div align="center">
  <img src="/images/agent/Auriga-architecture.webp" width="100%" loading="lazy" decoding="async" alt="Auriga overview" />
<figcaption>Auriga overview: the top shows the Cortex's decision policy, task belief and evidence record, with locating and previewing while the world is paused and execution and receipts while it advances; the bottom walks through the hang_mugs task. Source: paper Fig. 4</figcaption>
</div>

<figure class="rua-fig">
<div class="rua-pipe">
<div class="rail"><span>receipt: failed stage, miss, unexecuted stages, fresh view</span></div>
<div class="rua-node model"><b>Cortex</b><small>one persistent model session per episode; task belief: plan / attention items / premise ledger</small></div>
<div class="rua-arrow">↓</div>
<div class="rua-node harness"><b>Capability layer</b><small>measure · act · compute · recall</small></div>
<div class="rua-arrow">↓</div>
<div class="rua-node harness"><b>Admission gateway A</b><small>the only path that moves the robot</small></div>
<div class="rua-arrow">↓</div>
<div class="rua-node harness"><b>Preview</b><small>compile into a trajectory: gripper paths, arm configurations, timing, clearance</small></div>
<div class="rua-arrow">↓</div>
<div class="rua-node robot"><b>Execute + per-stage verification</b><small>stop when tolerance is exceeded</small></div>
</div>
<figcaption>Auriga’s execution chain: every physical action passes the admission gateway and a whole-trajectory preview, and receipts flow back to the Cortex along the left.</figcaption>
</figure>

- **Task belief**: each premise in the ledger is pending, supported, contradicted, or unknown; no physical action is admitted before a belief is submitted.
- **Information boundary**: no simulator depth, hidden object poses, contact state, or evaluator internals.
- **Perception**: VGGT-Omega predicts per-pixel depth scaled to a known table height; SAM 3.1 segments; points are located by ray–plane intersection or two-view triangulation, with reliability reported.
- **Action**: targets are set at finger contact points rather than the wrist flange; both arms share one timeline with declared waits, speeds, and gripper timing.
- **Three nested loops**: a stage loop inside the gateway, an action loop in which the model diagnoses receipts, and a belief loop that revises premises on contradicting evidence.

### Results {#auriga-results}

RoboDojo (6,300 cases): 57.74% success, Score 64.00; GO-3 Nano Preview 56.42/61.90, PyRUA-Lean 50.35/55.26, RoboProbe 22.48/28.97. Memory-dimension success is 92.99% and precision 38.50% (GO-3 Nano Preview leads on precision at 76.00%). In ten unseen RoboCasa365 kitchens it reaches 73.2%, 19.4 points above RPent on composite tasks.

Ablations (50 cases per cell, 30 for programs):

| Component removed | Success (full → removed) | Notes |
| :--- | :--- | :--- |
| Geometry tools | 46/50 → 30/50 | First-grasp hold rate falls to 65.3% |
| Trajectory preview | 42/50 → 36/50 | 4.31 unreviewed motions per episode |
| Finger-referenced targets (wrist flange instead) | 39/50 → 37/50 | 3.42 planning failures per episode |
| Programs in the loop (code-as-policy instead) | 30/30 → 20/30 | Programs exit with code 0 even when a motion exceeds tolerance |

Cost: 47.5 model calls, 5.63 million input tokens (85.4% cached), and 18.8 minutes per episode on average; failed episodes average 27.5 minutes.

### Limitations {#auriga-limitations}

There is no dedicated limitations section in the main text. The conclusion names future work on continuous force-sensitive manipulation, lower deliberation latency, and automated cross-task tool synthesis. Failure cases show that locally completed motions often do not add up to overall progress before the budget runs out. All 13 iterations were done on RoboDojo; although nothing task-specific was added, whether the general guidance carries a benchmark bias deserves testing on other benchmarks (the RoboCasa365 result partly answers this).

## 11.4 Robo-Harness K1 (2026) {#read-k1}

📄 **Paper**: [arXiv:2609.29389](https://arxiv.org/abs/2609.29389)

### Takeaways {#k1-takeaways}

1. **Weak models fail spatially**: with the same RGB-only interface, Gemini 3.7 Flash scores only 5.0% on spatial tasks and wrongly declares completion in a third of failed episodes.
2. **Perception and feedback are both required**: both off 10%, perception only 30%, feedback only 13.3%, both on 70%.
3. **Tool traces can be distilled**: Qwen3.5-9B trained on 107 successful traces reaches 44.2% on new initial states, against 30.2% for OpenVLA trained on the same data.

### Method {#k1-method}

<div align="center">
  <img src="/images/agent/Robo-Harness-K1-architecture.webp" width="100%" loading="lazy" decoding="async" alt="Robo-Harness K1's agent loop" />
<figcaption>Robo-Harness K1's agent loop: starting from RGB observations, the model calls perception tools for region grounding, depth and geometry, anchor tracking and grasp candidates as needed, then action tools that an embodiment adapter turns into native control. Source: paper Fig. 2(A)</figcaption>
</div>

The model chooses one tool and its arguments at a time. Query tools return a receipt without moving the robot; physical commands return a receipt and a new observation after execution.

| Tool family | Representative tools | Role |
| :--- | :--- | :--- |
| Region grounding | find_regions, inspect_region, check_region_view | SAM 3 masks with persistent IDs, cross-camera depth-consistency checks |
| Depth and geometry | measure_depth, fit_geometry, region_relation | Back-project pixels to calibrated world points, fit planes and principal axes |
| Anchor tracking | TAPNext++ | Track image points across frames as world-frame anchors |
| Grasp candidates | GraspGen | Parallel-jaw poses from point clouds; the model selects and executes the approach itself |
| Motion | move_relative (at most 3 cm per axis), move_to_pose, move_toward | Report achieved motion and residual error |
| Memory | search_history, read_history | Default context keeps only the last 8 text exchanges and the previous images |

### Results {#k1-results}

60 matched LIBERO-PRO cases: Gemini 16.7% → 71.7%, Astra 63.3% → 93.3% (McNemar p of 2.1×10⁻⁹ and 1.2×10⁻⁴). Full 180-episode Gemini + K1 average: 77.2%. Frozen Gemini with only the adapter changed: RoboSuite Panda 90.0%, UR5e 88.8%, IIWA 86.2%; RoboTwin Easy 32.0%, Hard 28.0%. Three real Piper tasks: 1/9 to 8/9.

Tool usage (6,282 responses): motion 67.5%, perception 25.5%; 64.6% of perception requests come after the initial frame, showing the model really does measure repeatedly during execution; tracking tools were never called.

### Limitations {#k1-limitations}

The authors note that fine contact, coordinated release, and recovery planning remain open, and that the agent does not turn measured errors into strategy changes. A typical failure: when placing on a plate, late corrections achieved only 26% and 10% of the requested motion, a 6.7 cm alignment error persisted until timeout, and the agent kept issuing local corrections. It depends on calibrated depth; ablations use 30 episodes per cell, so some differences are within noise; Astra + K1 averages 7.31 minutes per episode, slower than 4.47 minutes RGB-only.

## 11.5 JustRUA (2026) {#read-justrua}

📄 **Paper**: [arXiv:2611.16009](https://arxiv.org/abs/2611.16009) · [Code](https://github.com/ZefanW/JustRUA) · [Project](https://zefanw.github.io/JustRUA)

### Takeaways {#justrua-takeaways}

1. **Change one thing at a time**: starting from the official L3 harness, try designs along four axes (harness, action interface, experience reuse, scene geometry) and keep only those that help without touching scored tasks.
2. **The cheapest changes help most**: keeping full history (29.7 → 34.7) and stopping each motion after 20 steps (→ 38.0).
3. **Geometry is the last and biggest jump**: solving pixel-to-3D coordinates in code pushes the Score to 50.3, but raises cost to 12.53 US dollars per episode.

### Method {#justrua-method}

<div align="center">
  <img src="/images/agent/JustRUA-architecture.webp" width="90%" loading="lazy" decoding="async" alt="JustRUA's testbed loop and the four axes of the study" />
<figcaption>JustRUA's testbed loop and the four axes of the study: the model issues a command, the unchanged CuRobo planner turns it into a motion, and the simulator returns the next observation. Solid boxes changed from the official L3 harness; dashed boxes vary along one axis of the study. Source: paper Fig. 2</figcaption>
</div>

The starting point is RoboDojo's official L3 harness: three RGB views, grasp-point and joint state, actions move_eef or give_up, and images kept only from the last two observations. The testbed puts the same loop into a Codex session (medium reasoning effort) with built-in tools off, returning one JSON per decision. The evaluation set has 111 episodes: the 23 highest-variance tasks on 4 fixed layouts each, and the other 19 on 1 layout. GPT-6.1 Sol separately reviews each episode's logs and video, counting empty grasps, drops, view adjustments, collisions, and other behaviors.

### Results {#justrua-results}

| Design | Score | Success | Cost per episode (USD) |
| :--- | :--- | :--- | :--- |
| Official L3 harness | 29.7 | 22.5% | — |
| Codex + full history | 34.7 | 27.1% | 3.76 |
| + 20-step cap per motion | 38.0 | 31.0% | 4.94 |
| Relative targets (not kept) | 33.9 | 27.1% | 4.60 |
| Semantic operations (not kept) | 34.6 | 29.2% | 5.97 |
| Visual demonstration reuse (not kept) | 39.9 | 35.8% | 5.11 |
| Self-built skill library (not kept) | 37.0 | 26.3% | 5.43 |
| Simulator depth (reference, not leaderboard-eligible) | 46.0 | 38.3% | 7.26 |
| Predicted depth (RGB only) | 42.4 | 35.4% | 7.74 |
| **JustRUA (code-based coordinate solving)** | **50.3** | **43.3%** | 12.53 |

In the behavior counts, relative targets raise arm hits from 7 to 20, and semantic operations raise view adjustments from 59 to 211; depth images cut first-round empty grasps from 41 to 16.

### Limitations {#justrua-limitations}

Simulation only, one benchmark, one model; each configuration run once; designs explored along one path rather than a full factorial; experience-reuse runs used the scored tasks; the evaluation set is the authors' own, not a leaderboard score. The authors also acknowledge that remaining failures are mostly long-tail, and fixing them one by one would approach tuning on the test tasks.

## 11.6 AMP1 (2026) {#read-amp1}

📄 **Paper**: [arXiv:2611.09892](https://arxiv.org/abs/2611.09892) · Apple

### Takeaways {#amp1-takeaways}

1. **A third paradigm**: unlike skill orchestration and write-once code, an Agentic Manipulation Policy keeps a generalist model in the control loop, commanding the arm directly and revising actions as the task unfolds.
2. **No primitives**: the basic harness has no grasp, push, or place skills; the model writes them each episode, and single-arm, bimanual, and mobile setups share one harness.
3. **Assistance hurts strong models**: with assistive routines, the four strongest models lose up to 7.5 points and the six weakest gain up to 17.6.
4. **Practice pays off enormously**: RoboDojo goes from 26.4% zero-shot to 84.1% after practice, with no weight updates.

### Method {#amp1-method}

<div align="center">
  <img src="/images/agent/AMP1-architecture.webp" width="70%" loading="lazy" decoding="async" alt="The AMP1 harness" />
<figcaption>The AMP1 harness: the generalist model controls the robot by writing code in a persistent Python interpreter, builds its own skills on top of the Harness SDK (perception, sensing, motion), and learns from experience through memory. Source: paper Fig. 6</figcaption>
</div>

- **Harness components**: an SDK called from a persistent Python interpreter, a robot server (returns images, depth, state; segments the point cloud into objects; checks and executes motion), and SDK docs appended to the system prompt.
- **Observations**: instruction, remaining steps, joints, TCP pose, gripper, and per camera RGB, subsampled depth, intrinsics, and pose. The model sees an image only when its code displays one, and can project 3D elements onto images or render virtual viewpoints.
- **Actions**: timed TCP waypoints. Position and orientation are interpolated separately with quintic time scaling, damped least-squares IK gives joint targets, and trajectories exceeding pose-error or joint-speed limits are refused with a reason. The basic version does no collision checking.
- **Error recovery**: SDK calls can query arm state and clear Franka collision-reflex errors before replanning.
- **AMP1+ memory**: a persistent folder with no imposed format; in practice the agent keeps a Markdown notes file and a Python code library. Few-shot mode runs 4 parallel practice episodes per round, a reflecting agent rewrites the memory, the budget is 48 episodes, and the only feedback is a binary reward.

### Results {#amp1-results}

| Benchmark | AMP1 | Comparison |
| :--- | :--- | :--- |
| RoboLab-120 | Gemini 4 Argon 85.6%, Opus 5.5 82.8% | SenseNova-RoboRSI 57.1%, BiMind v0.5 (VLA) 49.2%, FLUX 3 Action (WAM) 42.9% |
| LIBERO-PRO | 95.2% | HarnessPAI 96.5%, π0.5 34.9%, CaP-Agent0 18.2% |
| BEHAVIOR-1K | 96% (48/50) | CaP-Agent0 64%, human-written programs 54% |
| RoboDojo (AMP1+ practice) | 26.4% → 84.1% | Q0-Preview 68.9% |
| Real Franka, 12 tasks × 9 trials | 104/108 (94/108 without error recovery) | π0.5 27.8%, FLUX 45.4% |

Failure analysis shows that many failures in the default RoboLab-120 setting come from the benchmark itself (object geometry or mass unsuited to a parallel-jaw gripper, flaky verifiers); on the 95 unaffected tasks, Gemini 4 Argon reaches 96.2%.

### Limitations {#amp1-limitations}

The robot waits for the model's reasoning, so the authors consider AMPs not yet practical; the model cannot revise a trajectory mid-execution, and evaluations are essentially quasi-static; not suited to mission-critical settings; the main real-robot failures are collisions with the table, bin walls, and the robot itself, since motion planning relies on calibration and simplified geometry.

## 11.7 Kinex (2026) {#read-kinex}

📄 **Paper**: [arXiv:2612.12448](https://arxiv.org/abs/2612.12448) · [Code](https://github.com/stacx-lab/kinex) · [Project](https://kinex-agent.org) · Georgia Tech, Harvard

### Takeaways {#kinex-takeaways}

1. **Wrap everything as a device**: hardware, neural models, and ROS 2 packages are unified into eleven typed device kinds that can live on different hosts.
2. **One program for sim and real**: a world device exposes now, wait, and rate; simulators run in real-time or stepped mode, and async programs need no changes.
3. **The agent chooses its own execution boundary**: from open-loop multi-step scripts to closed-loop routines, all in a single exec, much faster and cheaper than step-wise calls.
4. **Two self-improvement products**: Code-as-Skill (a general tool library) and Code-as-Policy (task programs with zero LLM calls).

### Background {#kinex-background}

The authors argue that existing harnesses such as OpenRUA and ORA rely on task- or benchmark-specific wrappers that pre-bundle perception, kinematics, and actuation into fixed APIs; simulation benchmarks use synchronous step(action) loops that diverge from asynchronous hardware; static tool suites cap zero-shot performance, and self-improvement built on bespoke APIs gains little.

### Method {#kinex-method}

<div align="center">
  <img src="/images/agent/Kinex-architecture.webp" width="100%" loading="lazy" decoding="async" alt="Kinex overview" />
<figcaption>Kinex overview: a coding agent drives real hardware and Kinex-Sim through a three-layer Skill / Execution / Device runtime, and improves itself through Code-as-Policy and Code-as-Skill. Source: paper Fig. 1</figcaption>
</div>

<figure class="rua-fig">
<div class="rua-stack">
<div class="rua-node model"><b>Skill layer</b><small><code>.kinex/skills/*.md</code>; progressive disclosure, name and description first</small></div>
<div class="rua-node harness"><b>Execution layer<br>a single <code>exec</code> tool</b><small>inline Python or saved script → rclpy async interface (<code>asyncio.gather</code>, timeouts) → <code>finish(JSON)</code><br>persistent runtime: devices live across turns, tf2 tree anchored to a shared world clock</small></div>
<div class="rua-node robot"><b>Device layer<br>11 device kinds</b><small>validated <code>profile.yaml</code>; service (one-shot) · topic (stream) · action (long-running with feedback)<br>e.g. SAM3 / VLA / MoveIt 2</small></div>
<div class="foot">Kinex-Sim: 8 public benchmarks, 14 embodiments, 892 base tasks (MuJoCo / SAPIEN / Isaac)</div>
</div>
<figcaption>Kinex’s three layers: the model writes code through a single exec tool, device capabilities are described by profiles, and skills unfold on demand.</figcaption>
</figure>

New robots are onboarded by an /onboarding skill that turns a workspace description and vendor URDFs into device definitions, and a /calibrate skill that performs intrinsic, hand-eye, mounting, and tool-center calibration.

### Results {#kinex-results}

RoboDojo zero-shot (42 tasks × 2 layouts):

| Method | Effort | Success | API cost per episode (USD) |
| :--- | :--- | :--- | :--- |
| OpenRUA | xhigh | 75.00% | 2.72 |
| uni-robot-agent | xhigh | 73.81% | 5.31 |
| ORA | xhigh | 53.57% | 2.15 |
| Kinex Basic | xhigh | 77.38% | 1.11 |
| Kinex Code-as-Skill | xhigh | 79.76% | 1.55 |

On the same bottle-transfer task, uni-robot-agent uses four move calls and Kinex one exec; mean wall time over 84 episodes is 6.6 minutes versus 22.1. Ten waves of practice on RoboCasa raise success from 41% to 82%, and the frozen tool library also helps other models (for example, DeepSeek V4.1 Flash from 4% to 34%). On two real bimanual YAM tasks everything succeeds 3/3; Kinex Basic is about 30% faster than OpenRUA at roughly half the API cost, and Code-as-Policy is another 3× faster.

### Limitations {#kinex-limitations}

No dedicated limitations section was found in the version read. From the experiments: only two real tasks with 3 layouts each, a very small sample; Code-as-Policy produces task-specific programs whose generalization differs from Code-as-Skill, suiting highly repetitive fixed jobs; RoboDojo uses only seed 0 and 84 episodes, a different protocol from other papers.

## 11.8 Robota-RSI (2026) {#read-robota-rsi}

📄 **Paper**: [arXiv:2612.13193](https://arxiv.org/abs/2612.13193) · [Project](https://robota-ai.github.io/robota-rsi/) · NVIDIA

### Takeaways {#robota-rsi-takeaways}

1. **Harness = strategy document + executable library**: revised by a coding agent from execution feedback with model weights fixed; episode memory resets each run, but learned instructions and code persist.
2. **Three stages borrowed from training**: pretraining (joint revision across tasks), consolidation (packaging common tool sequences as skills with checks and recovery), post-training (only the strategy changes per target task).
3. **Harnesses transfer across models**: a harness learned on Opus 5.5 gives large gains when handed directly to GPT-6.2 Astra and to a PEAR-trained open model.

### Method {#robota-rsi-method}

<div align="center">
  <img src="/images/agent/Robota-RSI-architecture.webp" width="100%" loading="lazy" decoding="async" alt="Robota-RSI carries the three stages of model training over to the harness" />
<figcaption>Robota-RSI carries the three stages of model training over to the harness: pre-training yields one shared harness across many tasks, consolidation packages recurring tool sequences into native tools, and post-training adapts a copy to each target task. Source: paper Fig. 2 (top)</figcaption>
</div>

- **Pretraining**: starting from the no-harness baseline, one strategy and library are revised across 27 RoboDojo tasks; the reviser compares traces with stronger reference runs; strategies containing task names are rejected to keep task-specific information out.
- **Consolidation**: a skill is a chain of "primitive → check → bounded recovery" stages; if recovery fails, execution stops and returns the failed stage and reason; skills are exposed as native tools with a JSON schema. The objective minimizes execution cost (weighting uncached input, cached input, and output tokens) without lowering success below the pretrained version.
- **Five tool families**: perception and geometry, planning, manipulation, verification, local recovery; planning dry-runs IK and collision checks first and returns refused before any motion if infeasible.
- **Platform adapter**: only five operations to implement: capture, state, move, grip, plan.

### Results {#robota-rsi-results}

27 tasks, 34 configurations, 10 episodes each, 340 episodes in total:

| Setting | Success |
| :--- | :--- |
| Opus 5.5, no harness | 9.1% |
| Opus 5.5, pretrained harness | 38.5% |
| Opus 5.5, Robota-Harness (consolidated) | 49.4% |
| GPT-6.2 Astra, no harness → Robota-Harness | 40.0% → 65.3% |
| PEAR model, no harness → Robota-Harness | 2.1% → 24.4% |

After consolidation, on 101 layouts solved by both, end-to-end time falls from 10.12 to 6.81 minutes, estimated cost by 45.5%, and output tokens per decision from about 2,840 to 325 (total tokens actually rise slightly). Shared skills take Make Kong from 0/10 to 10/10, but Build Tower regresses from 2/10 to 0/10. On ten real-world Mobile ALOHA tasks in RoboWild, 30 post-training steps from the Robota-Harness initialization reach higher mean progress than from scratch (0.488 vs 0.293), but full successes are only 6/40.

### Limitations {#robota-rsi-limitations}

No separate limitations section. From the results: only 27 tasks remain after physics review, not comparable to full RoboDojo; some tasks regress; real robots show qualitative demonstrations only; real success after post-training is still low.

## 11.9 SnowBall (2026) {#read-snowball}

📄 **Paper**: [arXiv:2612.05284](https://arxiv.org/abs/2612.05284) (Robots Should Not Start Over) · [Project](https://robbyant-research.github.io/Agentic-SnowBall/) · Nanjing University, Ant Group, Zhejiang University and others

### Takeaways {#snowball-takeaways}

1. **The value of experience lies in knowing when it applies**: the same successful action can fail once grasp configuration or contact geometry changes, so every piece of experience carries applicability conditions.
2. **Three layers**: raw evidence, conditional cases, reusable knowledge, with links between them.
3. **Citation enables accountability**: actions can cite experience IDs, and after execution outcomes are compared with the cited experience to add supporting or conflicting evidence.

### Method {#snowball-method}

<div align="center">
  <img src="/images/agent/SnowBall-architecture.webp" width="100%" loading="lazy" decoding="async" alt="SnowBall overview" />
<figcaption>SnowBall overview: a frozen VLM controls robots through an action-native harness (top left), memory covers body relations and external interaction (top right), and experience is organized as raw evidence → conditional cases → reusable knowledge (bottom). Source: paper Fig. 1</figcaption>
</div>

<figure class="rua-fig">
<div class="rua-lib"><b>Experience library L = (E, C, K)</b>
<div class="tiers">
<div class="rua-node robot"><b>E raw evidence</b><small>images, measurements, execution records</small></div>
<div class="rua-arrow">←<small>links to</small></div>
<div class="rua-node harness"><b>C conditional cases</b><small>conditions + action + response</small></div>
<div class="rua-arrow">←<small>links to</small></div>
<div class="rua-node model"><b>K reusable knowledge</b><small>relation or procedure + conditions</small></div>
</div>
</div>
<div class="rua-phases">
<div class="rua-node"><b>Before</b><small>a memory agent selects context</small></div>
<div class="rua-node"><b>During</b><small>the VLM calls <code>query_experience</code></small></div>
<div class="rua-node"><b>After</b><small>compare outcome with cited experience → add evidence or revise conditions (source and consistency checks)</small></div>
</div>
<figcaption>SnowBall’s experience library: abstraction grows to the right, and every tier traces back to evidence in the tier below; the library is read and written before, during and after execution.</figcaption>
</figure>

The execution interface is "action-native": the VLM outputs end-effector poses and gripper commands; a single move uses move_eef, and a staged motion uses plan_motion to get a preview and execute_plan to approve execution up to the next observation point; with calibrated RGB-D, it can query the 3D position of image points without moving the robot.

### Results {#snowball-results}

- RoboDojo (50 rounds, library reset each round): Score 62.91, success 56.50%.
- Held-out layouts: empty library 27.3% → task library 35.5%.
- Interface ablation: removing geometric tools drops 52.4% to 29.4%; single-step moves only drops to 48.4%.
- Representation ablation: full three layers 34.7%, without the case layer 32.3%, append-only 31.3%.
- Four real Franka tasks: 30/40, versus 17/40 for native Codex with the same model; from the 1st to the 10th success, decisions fall by about 40% and total tokens by 52% to 63%.
- Cross-embodiment (read-only transfer of a Piper library): UR 11/20 → 14/20, ARX 7/20 → 9/20.

### Limitations {#snowball-limitations}

No dedicated limitations section was found in the version read. The representation ablation gaps are only 2 to 3 points; cross-embodiment gains are limited; in the RoboDojo table, GO-3 Nano Preview's Score (61.90) is close to SnowBall's, so the ranking depends on which metric is chosen.

## 11.10 Harness2 (2026) {#read-harness2}

📄 **Paper**: [arXiv:2611.41846](https://arxiv.org/abs/2611.41846) · [Project](https://galaxygeneralrobotics.github.io/Harness-2/) · Tsinghua, Peking University, Beihang, SJTU, Nankai, Galbot

> Not to be confused with Google's similarly named [Harness² (arXiv:2610.14224)](/en/Embodied-Agent-Papers/#harness2), which targets configuration improvement for general agents.

### Takeaways {#harness2-takeaways}

1. **What fine manipulation lacks cannot be prompted in; it must be trained**: millimeter alignment and stable contact need precise perception and fast control.
2. **Two harnesses**: the inner one is a frozen VLM with a router and tools, used at deployment; the outer one is a coding agent that builds those tools in simulation.
3. **A takeover probe decides the split**: a student replaces the teacher on one stage; if the chain still succeeds the stage is control-limited (train a VLA skill), otherwise perception-limited (train a localizer).

### Method {#harness2-method}

<div align="center">
  <img src="/images/agent/Harness2-framework.webp" width="100%" loading="lazy" decoding="async" alt="Harness² couples two levels of recursion" />
<figcaption>Harness² couples two levels of recursion: within a task, editors propose invariant and domain-specific candidates, execute them, and pass the evidence to a composer; after the task, a reflector stores reusable harnesses and evidence-supported lessons in the improvement library. Source: paper Fig. 3</figcaption>
</div>

A task is a chain of stages whose success probabilities multiply, so the weakest stage bounds the whole. The outer coding agent (Claude Opus 5.5) loops: estimate each stage's success → find the first stage below the gate → attribute the failure to coverage, program, interface, or allocation → change it → accept only if a paired comparison on identical layouts improves.

- **VLA skills**: privileged state-based teachers (chunked TD3) → DAgger-style distillation into a π0.5 student, with three RGB views + proprioception and joint-space action chunks.
- **Visual localizers**: KPNet (a ResNet-18 encoder-decoder of about 11.5M parameters) predicts keypoint heatmaps, and PnP against the CAD model recovers the pose; keypoints are preferred over masks because occlusion near contact shifts masks. Localizers return only a metric reading and a validity flag and never move the robot.
- **Scripts**: a guarded visual servo that descends only inside a funnel.
- **The VLM stays in charge at deployment**: tools return observations, not success judgments; skill cards list each tool's function, preconditions, cost, and measured reliability.

### Results {#harness2-results}

Eight fine-grained RoboDojo tasks (the five hardest on the leaderboard plus three insertion tasks):

| Method | Overall | Hardest five | Three insertion |
| :--- | :--- | :--- | :--- |
| Best leaderboard entry (2026-11-02) | 38.5% | 22.8% | 64.7% |
| Astra direct control | 0.0% | 0.0% | 0.0% |
| Auriga | 13.2% | — | — |
| PyRUA-Lean | 14.8% | — | — |
| **Harness2** | **69.0%** | **52.8%** | **96.0%** |

Tool ablation (Plug / Key / Tubes): full 96.4 / 95.2 / 95.2; without VLA skills 9.1 / 0.0; without localizers 20.0 / 3.6 / 0.0. KPNet is within 3 mm on 78.7% of near frames, versus 51.1% for PyRUA-Lean's wrist localization and 25.8% for Auriga's. On real robots with zero real demonstrations: plug in charger 9/10, insert key 9/10, fill egg holder 5/10, versus 2/10, 0/10, and 5/10 for π0.5 trained on 100 teleoperated demonstrations per task; 8.1 to 14.8× faster than direct VLM control.

### Limitations {#harness2-limitations}

It needs a task simulator and object CAD models to train object-specific localizers, which limits it to tasks with known geometry; asynchronous reasoning remains open; it is not yet validated across embodiments.

## 11.11 RoboLive (2026) {#read-robolive}

📄 **Paper**: [arXiv:2612.15093](https://arxiv.org/abs/2612.15093) · [Project](https://robolive-latent2target.github.io/) · UIUC

### Takeaways {#robolive-takeaways}

1. **The robot should not stop while the model thinks**: discrete task reasoning, continuous target grounding, and 20 Hz control run as three asynchronous loops.
2. **Read targets from attention**: one prefill, no token decoding, no external detector; a 0.22M-parameter probe maps attention to a target pixel in 0.19 s.
3. **Queries are conditioned on the action**: "move the gripper to the black bowl" and "place on the plate" need different locations, so the query sentence comes from the current motion block.

### Method {#robolive-method}

<div align="center">
  <img src="/images/agent/RoboLive-architecture.webp" width="100%" loading="lazy" decoding="async" alt="RoboLive overview" />
<figcaption>RoboLive overview: (1) at events, the frozen VLM composes a short plan of motion blocks; (2) four to five times per second, one prefill of the same VLM plus a probe grounds the target in 3D; (3) a 20 Hz controller servoes to the latest target and checks outcomes. Source: paper Fig. 2</figcaption>
</div>

<figure class="rua-fig">
<div class="rua-rates">
<div class="hz">on demand<small>event-driven</small></div><div class="rua-node model"><b>VLM → up to 5 motion blocks as JSON</b><small>e.g. <code>[{"grasp":"black bowl"},{"place":"plate"}]</code>; constrained decoding, ≤80 tokens; re-queried when blocks run out or fail</small></div>
<div class="link">↓ current block → query "Move the gripper to the black bowl"</div>
<div class="hz">4–5 Hz<small>target grounding</small></div><div class="rua-node harness"><b>frozen VLM single prefill → probe → 3D target</b><small>attention of the last 8 positions in 12 full-attention layers (2,304 maps of 16×16 per view) → probe <code>g_θ</code> → target pixel → depth → 3D target</small></div>
<div class="link">↓ latest target</div>
<div class="hz">20 Hz<small>control</small></div><div class="rua-node robot"><b>controller servoing</b><small>reference point approaches the target and servoes; blocks check gripper gap and depth</small></div>
</div>
<figcaption>RoboLive’s three rates: the slow VLM plans motion blocks only when needed, the mid-rate attention probe keeps the target fresh, and the fast controller tracks it.</figcaption>
</figure>

The probe mixes the 2,304 maps into 64 channels with a 1×1 convolution, adds a view embedding and two residual 3×3 convolutions, and outputs a logit and an offset per cell; it is trained only on LIBERO simulator reads, with no real-robot data.

### Results {#robolive-results}

LIBERO-PRO, 300 episodes, simulator running at 20 Hz against the wall clock and never paused:

| Method | 20 s | 100 s | 500 s | Median time to success |
| :--- | :--- | :--- | :--- | :--- |
| **RoboLive** | 69.0% | 82.3% | 84.1% | 11.7 s |
| CaPtain | 0.0% | 46.3% | 78.0% | 68.7 s |
| AgenticRoboRL | 0.0% | 5.3% | 52.3% | 202.6 s |
| OpenRUA (Gemini 4 Hydrogen) | 0.0% | 0.0% | 59.0% | 356.5 s |

Grounding accuracy (300 held-out frames): probe median error 21 mm, 90% within 4 cm, 0.19 s; VLM-decoded text boxes 36 mm and 3.3 s; VLM-assisted SAM 3 37 mm, with no mask found on 198 reads. Moving-object tasks average 32.3%, while all agent baselines and DynamicVLA score 0. Zero-shot transfer to eight RoboLab conjunction tasks: 6/8. Five real xArm6 tasks: 24/25, 2.7 to 8.0× faster than the fastest baseline.

### Limitations {#robolive-limitations}

No dedicated limitations section was found in the version read. From the method: only six motion-block types, limiting expressiveness for complex manipulation; the probe is tied to one VLM's attention structure and must be retrained for another model; moving-object success is still only about a third.

## 11.12 PEAR (2026) {#read-pear}

📄 **Paper**: [arXiv:2611.18562](https://arxiv.org/abs/2611.18562) (Training Reasoning Models in Simulation to Natively Use Real Robots) · [Code](https://github.com/mit-han-lab/pear) · MIT, UC Berkeley, UCSD, NVIDIA, Inco AI (corresponding author Song Han)

### Takeaways {#pear-takeaways}

1. **Learn robot use the way models learned computer use**: no harness, no demonstrations, no SFT, only RL on a binary success reward.
2. **A curriculum is what gets learning started**: the base model succeeds on only about 2% of episodes in the first three LIBERO suites and 0.4% on LIBERO-Long; with a binary reward, all-failure groups carry no gradient, so tasks must be ordered from easy to hard.
3. **It reads the instruction instead of replaying motions**: when LIBERO-Pro swaps the task, π0.5, which imitates demonstrations, falls from 96.9% to 0.75%, while PEAR falls from 74.4% to 57.4%.
4. **General capability is preserved**: the mean change across nine general benchmarks is -0.15 points, and every paired confidence interval includes zero.
5. **The price is speed and compute**: at xhigh reasoning effort each round uses about 3.2k thinking tokens and about 4.3 seconds; training costs about 30,000 H100-equivalent GPU-hours.

### Motivation {#pear-motivation}

The computer-use recipe is: look at a screenshot, reason, emit one click or keystroke, then train that ability into a native model with RL. PEAR carries the same recipe over to robots: look at camera frames and arm state, reason, emit the next end-effector pose (the paper calls this Robot-Use RL, RURL).

The authors deliberately add no harness, arguing that components such as SAM 3, skill libraries and motion primitives restrict the action space. They also skip SFT: high-quality in-distribution data is lacking, and they worry SFT would hurt general capability. In their view robotics data belongs in pretraining or mid-training, not in post-training SFT.

### Method {#pear-method}

<div align="center">
  <img src="/images/agent/PEAR-architecture.webp" width="100%" loading="lazy" decoding="async" alt="Robot-use reinforcement learning (RURL) in PEAR" />
<figcaption>Robot-use reinforcement learning (RURL) in PEAR: like a CUA, the agent observes, reasons and outputs end-effector poses; it is trained with RL across simulators and transfers zero-shot to a real robot. Source: paper Fig. 1 (top)</figcaption>
</div>

**Interface**

- **Model**: Qwen3.8-27B reasoning model.
- **Observation**: each round first gives the current value of every named quantity as JSON, grouped by part, followed by camera images; what each quantity means is conveyed only by its name. The system prompt consists of a shared protocol (OBSERVATION, ACTION, EXECUTION, RESPONSE FORMAT), an environment section (cameras, frames, initial gripper orientation) and the task, and earlier rounds stay in context.
- **Action**: a JSON with the same structure giving the change to each quantity, lengths in cm and angles in radians, 0 meaning no change. The reply must end with exactly one fenced JSON action block. There are no perception tools, planners, or skill libraries.
- **Execution**: LIBERO uses Franka's operational-space controller, RoboDojo uses IK following Cartesian waypoints on a dual-arm ARX, and the real robot uses its own IK and controller. The controller runs until all targets are reached and the robot is at rest, or until it is blocked. When IK has no solution the model retries, and the retry counts as a round.
- **Termination**: an episode ends when the simulator reports success, when the step limit or context budget is reached, or when the reply contains no valid action.

**Reinforcement learning**

- **Reward and advantage**: 1 for success, 0 otherwise. Episodes with the same task and initial state form a group and get group-normalized advantages; every generated token of an episode (reasoning and actions in all rounds) shares that advantage, and the loss is averaged over tokens.
- **Loss**: REINFORCE with the group mean as baseline, without PPO clipping.
- **Filtering**: all-success and all-failure groups have zero advantage, so they are dropped and resampled (DAPO-style).
- **Asynchrony correction**: rollouts and updates are fully asynchronous, so the rollout policy lags one or two versions behind. The loss adds a "score-centering" term: from each token's score function it subtracts that function's expectation under the rollout policy's next-token distribution (the method comes from Marek & Ryabinin 2026). It is used alone, without truncated importance sampling.
- **Hyperparameters**: 128 groups × 8 rollouts per step after filtering, AdamW with learning rate 1e-6, no KL or entropy term, temperature 1.0; all training uses xhigh reasoning effort, and chain-of-thought length is unlimited apart from the context budget.

**Curriculum**

| Stage | Training steps | Tasks |
| :--- | :--- | :--- |
| 1 | 1–148 | LIBERO Goal, Spatial, Object |
| 2 | 149–225 | Add LIBERO-Long (step 225 is the "LIBERO-only" model) |
| 3 | 226–340 | RoboDojo general_pickup and align_blocks |

**Infrastructure**

- Built on verl and LMCache (prefix KV cache offloaded to CPU), fully asynchronous; the training context is 256k for LIBERO and 160k for RoboDojo, with a prefix-cache hit rate of about 95% or higher.
- Rollouts use the model's own MTP layer for speculative decoding (frozen during training, average acceptance length 2.4), at about 11k tokens/s per node. LIBERO renders on the rollout nodes' CPUs; RoboDojo runs in Isaac containers on separate GPU nodes.
- An episode averages about 94k tokens, 19.7 rounds, and 39 to 59 images; over training this falls from 119k tokens / 19.9 rounds to 82k tokens / 18.5 rounds.
- About 50,000 H100-equivalent GPU-hours for an earlier version; the current version is estimated at about 30,000.

### Results {#pear-results}

**LIBERO** (50 episodes per task, 2,000 in total; paper Table 2)

| Model | Spatial | Object | Goal | Long | Average |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Qwen3.8-27B base (xhigh) | 1.2 | 1.8 | 2.8 | 0.4 | 1.6 |
| **PEAR, LIBERO only (xhigh)** | 85.8 | 97.0 | 61.4 | 53.2 | **74.4** |
| PEAR, LIBERO only (low) | 30.4 | 35.9 | 18.9 | 2.5 | 21.9 |
| GPT-6 Astra (max) | 82.6 | 82.2 | 80.2 | 77.4 | 80.6 |
| GPT-6 Astra (medium) | 26.0 | 67.0 | 59.4 | 44.6 | 49.3 |
| GPT-6.1 Sol (max) | 78.8 | 83.4 | 76.8 | 65.8 | 76.2 |
| π0.5 (SFT on LIBERO) | 98.8 | 98.2 | 98.0 | 92.4 | 96.9 |

Training curve: 64.0% at step 148, 69.5% at step 184, 74.4% at step 225. Before it was added to training (step 148), LIBERO-Long already reached 39.0% zero-shot. In Goal and Long, 19% and 33% of episodes end because the context fills its 256k budget.

**LIBERO-Pro perturbations** (paper Table 3)

| Model | Task swap | Position swap | Reworded instruction | Restyled objects | Mean |
| :--- | :--- | :--- | :--- | :--- | :--- |
| π0.5 | 0.75 | 20.8 | 95.8 | 96.0 | 53.3 |
| PEAR (LIBERO only) | 57.4 | 57.5 | 73.3 | 60.2 | 62.1 |

π0.5 is stronger on reworded instructions and restyled objects, but fails almost completely when the same scene gets a different task, because it imitates demonstrations and repeats the old motion; PEAR reads the new instruction and acts on it. On LIBERO-Plus the two drop by similar amounts (11.2 points for π0.5, 12.2 for PEAR), and robot initial-state perturbation hurts PEAR most (-36.5 points).

**RoboLab-120 zero-shot** (120 tasks; the final result averages two runs; paper Table 5)

| Model | All | Simple (64) | Moderate (39) | Complex (17) | Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Base model | 5.4 | 5.2 | 7.7 | 1.2 | 12.1 |
| PEAR LIBERO only | 22.1 | 28.6 | 19.5 | 3.5 | 35.0 |
| **PEAR final** | **37.3** | **44.6** | **35.8** | 13.2 | 51.3 |
| Cosmos3-Nano-Policy | 36.8 | 40.6 | 35.4 | **25.3** | **51.9** |
| π0.5 (DROID) | 28.0 | 29.7 | 31.5 | 13.5 | 43.4 |
| DreamZero | 25.7 | 26.1 | 30.0 | 14.1 | 39.8 |
| GR00T N1.6 | 7.2 | 8.8 | 7.9 | 0.0 | 17.1 |

PEAR leads on All, Simple and Moderate, but trails Cosmos3-Nano-Policy clearly on Complex tasks and slightly on the official Score.

**RoboDojo** (dual-arm ARX)

- LIBERO-only model, zero-shot: general_pickup 39.9% (base 10.7%), align_blocks 17.0% (base 13.0%).
- After 115 steps of stage-3 RL: general_pickup 71.2%, align_blocks 78.8%.
- Full benchmark, 42 tasks in 54 settings × 10 episodes: base 1/540, final 21/540 (general_pickup 8/10, align_blocks 7/10, match_and_pick_from_conveyor 3/10, solve_equation 3/10); 370 of 540 episodes (68.5%) fail because the 256k context runs out.

**Real dual-arm YAM** (no real-robot data, 30 trials per model; a trial fails after more than 25 rounds or more than 32k reasoning tokens in one round)

| Model | align blocks (5 scenes × 2) | general pickup (10 objects × 2) | Total |
| :--- | :--- | :--- | :--- |
| Base model | — | — | 0/30 |
| LIBERO only | 1/10 | 6/20 | 7/30 (23%) |
| **Final** | 6/10 | 12/20 | **18/30 (60%)** |

Of the final model's 12 failures, 6 ran out of rounds, 3 left blocks unaligned, 2 toppled the object, and 1 let a ball roll away; the air pump toppled in all 6 attempts across models. Successful episodes used 7 to 24 rounds and 23k to 132k context tokens. The paper also shows two reasoning tasks (drawing a line version of The Starry Night on a whiteboard, and choosing phenolphthalein over iodine and ethanol to test alkalinity), without success counts.

**General capability** (thinking mode, paired bootstrap 95% confidence intervals; paper Table 6): AIME 2026 +0.2, GPQA Diamond +0.1, IFBench -0.3, LiveCodeBench v6 +0.4, RealWorldQA -0.4, ERQA -2.0, MMMU val +0.3, MMMU-Pro standard +0.3, MMMU-Pro vision +0.1; the nine-benchmark mean moves from 81.64 to 81.49. The largest drop is on embodied reasoning, ERQA (68.5 to 66.5).

**Reasoning effort and speed**: on LIBERO, thinking tokens per round are 3.23k at xhigh and 0.86k at low, with success of 74.4% and 21.9% respectively (training used only xhigh). At about 747 tokens/s on one GB300, a round takes about 4.3 seconds (xhigh) or 1.1 seconds (low); one RTX 5090 decodes about 221 tokens/s and an M5 Max about 52 tokens/s.

### Limitations {#pear-limitations}

Issues the authors list:

- **Scale**: limited GPUs meant RoboDojo training covered only two tasks; only two simulators, starting from a 27B base model. Most full-RoboDojo failures are context exhaustion, and the authors expect a stronger base model with longer context, or a harness that manages context, to help.
- **Speed**: about 4.3 seconds per round at xhigh, and some chains of thought reach 32k tokens (over half a minute per move); training has no length penalty, and shortening chains of thought is left to future work.
- **Prompt dependence**: the 27B model lacks embodiment knowledge, and harder tasks need detailed descriptions of the robot and task in the prompt.
- **Action granularity**: each round outputs one end-effector pose rather than an action chunk, accuracy depends on the controller, and complex motions take many rounds.

Also note when reading: the paper has no run without the curriculum, so its necessity rests on indirect evidence; the real robot has only 30 trials, and the only no-RL control is the base model; RoboDojo's 71.2% / 78.8% (163 to 200 episodes per task) and the full benchmark's 8/10 and 7/10 (10 episodes per setting) are two evaluations of different size.

Fast-RUA was proposed to address the compute, latency and low-starting-point problems among these.

### Follow-up on PEAR-Go {#pear-go}

[PEAR-Go](https://arxiv.org/abs/2612.29072v1) splits demonstrations into short, verifiable tasks so partial progress supplies a training signal. Successful runs incur a reasoning penalty only beyond a per-turn allowance. Inference discards images and reasoning for completed subtasks.

The authors report LIBERO success rising from 73.4% to 76.5% with over 80% lower training cost and 78% lower inference token cost. Zero-shot RoboLab success rises from 20.4% to 26.8%. Token savings do not translate directly into arm motion time.

## 11.13 CaPtain (2026) {#read-captain}

📄 **Paper**: [arXiv:2610.40799](https://arxiv.org/abs/2610.40799) · [Code](https://github.com/waltstephen/CaPtain) · [Project](https://waltstephen.github.io/captain/) · CUHK MMLab

### Takeaways {#captain-takeaways}

1. **The small model makes every decision**: the harness has no grasp, place, or VLA skills; every grasp pose, approach direction, and gripper command is computed by the 4B policy.
2. **The physics critic exists only during training**: it reads 36 privileged simulator features and assigns credit by how much each request changed the predicted success.
3. **Compare changes at the same request index**: so that merely "stalling" is not counted as progress.

### Method {#captain-method}

<div align="center">
  <img src="/images/agent/CaPtain-architecture.webp" width="100%" loading="lazy" decoding="async" alt="CaPtain overview" />
<figcaption>CaPtain overview: the top shows one inference episode in CaPtain-Harness, where the policy writes Python cells against a low-level API and receives text receipts; the bottom shows the two training stages, SFT then RL with a physics critic, and the test settings. Source: paper Fig. 2</figcaption>
</div>

- **Harness**: a ReAct loop with actions as Python in a persistent sandbox; 22 capabilities plus finish(), covering perception (SAM 3, Molmo2 pointing), measurement (geometry only, never a grasp pose), motion (move_to, hold, recover, release), checks, and state queries; each call returns a text receipt of up to 300 characters.
- **SFT**: about 26k synthetic trajectories from frontier models (mainly GPT-6 Astra), 0.86B tokens, a third visual QA; loss on agent tokens only, with turns showing repeated failures masked.
- **RL**: streaming single-pass updates, 4 rollouts per start state, KL coefficient 0.002; reward 1 for success with finish(), 0.25 for success without, -0.3 for a false finish.
- **Critic**: an ensemble of five MLPs that excludes counters of the policy's own behavior (such as perception-call counts), co-trained online with the policy; episodes stop early when predicted success stays below 0.02 for five consecutive requests.
- **Compute**: about 1,290 H100-hours for RL and 120 for SFT.

### Results {#captain-results}

Held-out LIBERO: base 0%, SFT 55.4%, CaPtain-4B 73.8%; false finishes fall from 7.1% to 2.1%. LIBERO-PRO (3 suites) 78.5%, against 68.5% for GPT-6 Astra in the same harness. Trained only on LIBERO, zero-shot transfer reaches 83.3% on SimplerEnv WidowX and 75.0% on CaP-Bench, but only 0.8% on RoboDojo. Four real SO-101 tasks: 80% to 100%.

Ablations (relative to 72.5% at round 128): without critic credit -7.1, without early stop -9.6, with the policy's own value head -72.5 (complete failure), critic-free GRPO -22.9.

### Limitations {#captain-limitations}

No dedicated section. The paper mentions late-RL "over-verification"; RoboDojo failures concentrate on bimanual motion and reach; RL used a single seed; a LIBERO task-5 predicate rejects correct flat placements. From the results, a small model trained only on single-arm LIBERO transfers poorly to bimanual long-horizon tasks.

## 11.14 Fast-RUA (2026) {#read-fast-rua}

📄 **Paper**: [arXiv:2612.06021](https://arxiv.org/abs/2612.06021) · [Code](https://github.com/roboterax/Fast-RUA) · [Project](https://roboterax.github.io/Fast-RUA) · Tsinghua, HKUST (Guangzhou), Peking University, Shanghai Jiao Tong University, RobotEra; project lead Yanjiang Guo, advisor Jianyu Chen

### Takeaways {#fast-rua-takeaways}

1. **The harness raises the starting point first**: the same Qwen3.8-27B goes from the 5.4% PEAR reported on RoboLab-120 to 20.0%, and at LIBERO update 0 from about 1.6% to about 20%.
2. **Geometry goes to tools**: frontier models often write their own code for camera matrices, two-camera triangulation and ray–plane intersection; Fast-RUA turns these into tools so the model only needs a short plan.
3. **Good results without thinking**: non-thinking SFT, 100 to 300 tokens per reply, decisions in under a second.
4. **SFT before RL**: after SFT, RL converges in 30 updates; skipping SFT and running RL directly makes replies grow longer and reaches only 45.0% on RoboLab-120 (50.8% with SFT+RL).
5. **Compute-efficient**: 30 RL updates take about 650 GPU-hours, which the paper calls roughly one thirtieth of PEAR.

### Motivation {#fast-rua-motivation}

The authors see two barriers to deploying RUAs: strong performance relies on closed frontier models behind paid APIs, and long reasoning causes high latency, so a single tabletop task can take tens of minutes.

PEAR showed that an open model can learn robot use through simulated RL, but at a high price: about 30,000 H100-equivalent GPU-hours, and thousands of reasoning tokens and several seconds per round; lowering reasoning effort drops its LIBERO success from 74.4% to 21.9%.

The authors also observe that frontier models spend much of their reasoning in RUA tasks recovering spatial information: writing code for camera intrinsics and extrinsics, two-camera triangulation, and ray–plane intersection. Fast-RUA hands geometry to tools, teaches the planning style through expert demonstrations, and leaves only the final improvement to RL.

### Method {#fast-rua-method}

<div align="center">
  <img src="/images/agent/Fast-RUA-architecture.webp" width="100%" loading="lazy" decoding="async" alt="Fast-RUA post-training and deployment" />
<figcaption>Fast-RUA post-training and deployment: expert trajectories collected in simulation are combined with visual question answering data for SFT, followed by RL, and the agent then runs locally in real time on a real robot. Source: paper Fig. 3</figcaption>
</div>

**Harness**

- **Action space**: following CodeAct, each round the model writes a short plan and then one or more executable Python calls, run in order. Feedback can be printed output, the value of the last expression, an execution error, or requested camera views.
- **Session**: each episode opens a fresh Python session; variables and functions persist across rounds, so later calls can reuse earlier measured poses by name.
- **Tools**: general motion and perception tools such as goto, look, find and measure. find returns candidate masks for a text description or image location; measure estimates an object's center and dimensions from a mask or image location, using depth points when depth is available and silhouettes plus camera geometry in RGB-only settings. The agent can also read the gripper pose, check whether candidate poses are reachable, lift only after the gripper confirms a hold, and request fresh views from external or wrist RGB-D cameras. 3D computation supports depth-based estimation, two-camera triangulation and ray–plane intersection (the paper does not give these tools' function signatures).
- **Context**: each round is appended in order so the KV cache can be reused. During demonstration collection the initial views are kept, and once images exceed the budget the oldest later images are replaced with text placeholders, while code and text results stay. An episode ends when the environment terminates or the budget runs out.

**Expert data**

The teacher is GPT-6 Astra using the same harness, instructed to give concise reasoning before each code block. Only trajectories the simulator judges successful are kept, with the verdict removed from the interaction history; each round becomes one training example.

| Simulator | Task settings | Trajectories | Decision steps |
| :--- | :--- | :--- | :--- |
| RoboDojo | 50 | 594 | 11,803 |
| LIBERO-PRO | 155 | 1,240 | 8,929 |
| RoboTwin 2.0 | 50 | 482 | 4,341 |
| RoboCasa | 51 | 477 | 8,859 |
| **Total** | **306** | **2,793** | **33,932** |

**SFT**

- **Non-thinking mode**: only the tokens after an empty thinking block are supervised, that is, concise reasoning plus executable code.
- **Visual QA co-training**: QA data comes from FineVision and LLaVA-OneVision-1.5, covering spatial relations, diagrams and charts; the targets are the base Qwen model's own full thinking-enabled answers at varying reasoning effort, to preserve general capability.
- **Mixing**: each update has equal numbers of robot and QA examples, and the two sources are token-normalized separately and weighted equally. The paper does not report SFT learning rate, epochs or compute.

**RL**

- Starts from the SFT checkpoint and trains on the four LIBERO suites with thinking disabled.
- Binary terminal reward: 1 for task completion, 0 otherwise.
- GRPO: 8 rollouts per task and initial state; the advantage applies only to policy-generated tokens, while tool outputs and observations serve only as context.
- Only mixed-outcome groups are kept; initial states where all 8 rollouts succeed are sampled less often afterwards.
- 30 updates take about 650 GPU-hours and about 10 hours of wall-clock time.
- **Length-penalty trial**: reward falls linearly once a reply exceeds 400 tokens, bottoming out at 1,200 excess tokens. Replies do get shorter, but convergence takes 80 updates; direct RL with the harness alone needs 50, and Fast-RUA only 30.

### Results {#fast-rua-results}

| Evaluation | Result | Reference |
| :--- | :--- | :--- |
| LIBERO (training curve) | 88.76% (30 updates, about 10 hours) | GPT-6 Astra max 80.6%, PEAR 74.4% |
| RoboLab-120 zero-shot (120 tasks × 2 seeds) | base + harness 20.0% → SFT 42.1% → SFT+RL 50.8% | Direct RL without SFT 45.0%; PEAR LIBERO-only 22.1%, final 37.3% |
| RoboDojo General Pickup | 90.0% after SFT (45/50; 36/40 on the 40 layouts unseen in SFT) | PEAR 71.2% |
| Real Franka, five unseen tasks | 70% (35/50) | Base model + harness 18% (9/50) |

**What the harness alone does**: with direct RL at the same xhigh reasoning effort, by update 30 PEAR's model reaches about 65% with Fast-RUA's harness and under 20% with PEAR's original interface.

**Model scale** (after SFT, without RL, RoboLab-120): Qwen3.5-4B 18.3%, Qwen3.5-9B 30.8%, Qwen3.8-27B 42.1%. Without RL, the 9B model already beats π0.5 (28.0%) and LIBERO-only PEAR (22.1%).

**Real robot** (Franka, zero-shot, 10 trials per task; paper Table 2)

| Task | Base model + harness | Fast-RUA |
| :--- | :--- | :--- |
| Color-matched drawers | 0% | 50% |
| Sort tubes by cap color | 30% | 80% |
| Marker into cup | 20% | 70% |
| Tree handover | 30% | 70% |
| Build an equation with number tiles | 10% | 80% |
| **Total** | **18% (9/50)** | **70% (35/50)** |

Two more tasks are shown only qualitatively: reading a handwritten equation and writing the answer with a marker, and a three-disk Tower of Hanoi solved in 7 moves in about 3.5 minutes. A natural-language hint (such as "use a 60° pitch on the drawer handle") fixes IK failures, showing that the concise-reasoning agent stays easy for a person to steer.

**General capability** (paper Table 1)

| Model | MMMU | RealWorldQA | ERQA |
| :--- | :--- | :--- | :--- |
| Qwen3.8-27B | 80.70 | 84.10 | 68.50 |
| PEAR | 81.00 | 83.70 | 66.50 |
| Fast-RUA (SFT checkpoint) | 80.78 | 81.83 | 64.25 |

**Latency**: each decision (from submitting the observation to receiving a complete tool call) takes under 1 second, with replies of about 100 to 300 tokens. Baselines' per-round latency and the GPU-hours of four configurations appear only in Fig. 5; the text gives no numbers.

### Limitations {#fast-rua-limitations}

The authors mention three points:

- **Reasoning versus latency**: non-thinking mode may limit hard planning and failure recovery; future work is per-turn adaptive reasoning that spends thinking tokens only when needed.
- **High-frequency control**: discrete Python tool calls suit continuous force control and dexterous or deformable-object manipulation poorly; learned low-level visuomotor policies could be exposed as callable skills.
- **Dependence on 3D perception**: execution is sensitive to RGB-D noise, severe occlusion, reflective surfaces and calibration drift; visual verification and active viewpoint selection could help.

Also note when reading:

- 88.76% is a success rate on the RL training curve, not a held-out evaluation; the paper gives no held-out LIBERO result and no per-suite numbers.
- LIBERO-PRO, RoboTwin 2.0 and RoboCasa serve only as SFT data sources; the paper reports no evaluation on these three benchmarks.
- The general-capability table reports the SFT checkpoint, not SFT+RL; ERQA drops 4.25 points, slightly more than the "under 3%" stated in the text.
- By the paper's own numbers (30,000 / 650), the "roughly one thirtieth of PEAR" is about 46 times, and PEAR counts H100-equivalent GPU-hours while Fast-RUA does not state its GPU type, so the two may not be comparable.
- The checkpoint used on the real robot added RoboLab simulation trajectories to SFT (still no real-robot data); the paper names the robot inconsistently (Franka Research 3 versus a Franka Panda in the DROID setup).
- The model-scale comparison mixes two generations, Qwen3.5 and Qwen3.8.

## 11.15 ORA (2026) {#read-ora}

📄 **Project**: [GitHub](https://github.com/hao-ai-lab/ORA) · [Blog: ORA v0.1](https://fastrua.ai/blog/2026-11-code-mode/) · UC San Diego · Apache-2.0

### Takeaways {#ora-takeaways}

1. **A harness designed for open models**: zero-shot, no VLA, no training, no task memory.
2. **Code mode is the key v0.1 upgrade**: RoboDojo rises from 5.2% in the preview to 39.9%.
3. **Refuse before moving, report clearly**: unreachable, colliding, or blocked targets are rejected before motion with named error codes, and executed moves return reached or not reached with a reason.

### Method {#ora-method}

- **Loop**: one tool call per turn (tool mode) or one Python program (code mode); the robot sits behind a trust boundary, every motion passes a supervisor, and success is decided by the benchmark's own check; requests, actions, and receipts are sealed for replay.
- **Perception**: each request rebuilds a 1 cm voxel collision world from depth cameras; SAM 3 segmentation and Contact-GraspNet grasps.
- **Motion**: a single move_pose tool, planned with cuRobo and time-parameterized with TOPP-RA and Ruckig; optional interaction types (free space, precision, contact approach) and speed modes; helper tools dry_run, reach_check, expect_contact, recover_pose.
- **Code mode**: the same tools called as functions in a persistent workspace, up to 12 robot motions per turn admitted one at a time, in a sandbox without network. Across 727 RoboDojo episodes, models wrote 34,327 helper functions.

### Results {#ora-results}

DeepSeek-V4.1-Flash, zero-shot, code mode: LIBERO-Pro 87.5%, RoboTwin 2.0 79.6%, RoboLab 79.2%, RoboDojo 39.9% (10.6% within the step limit). With the same model, the official RoboDojo leaderboard entry scores 1.9% and uni-robot-agent 27.8%. Code mode cuts collision-stopped moves on RoboDojo from 14.1% to 7.0%. Median model calls per episode are 58, versus 462 for uni-robot-agent.

### Limitations {#ora-limitations}

The README lists none. The blog mentions that light contact is unsolved, long-horizon RoboDojo tasks score 0, and open models lose many programs to errors. In addition, most of the 39.9% on RoboDojo comes from successes beyond the step limit, with only 10.6% under the strict step limit; RoboLab numbers differ slightly between sources (79.2% over 500 cases in the README, 78.3% over 300 in the blog).

## 11.16 StreamRUA (2026) {#read-streamrua}

Can a queued grasp still work if the bowl moves during approach?

📄 **Paper**: [arXiv:2612.26902](https://arxiv.org/abs/2612.26902) · [Code](https://github.com/synsis/StreamRUA)

### Takeaways {#streamrua-takeaways}

**Choose the bowl early and compute the grasp just before dispatch.** The VLM writes one command at a time. While the arm executes the first, the rest queue up. The scheduler updates coordinates for small shifts and cancels the plan for larger ones. Continuous listening cuts the wait for human overrides. Disabling extra reasoning can further shorten replanning.

### Background {#streamrua-background}

Waiting for a complete plan leaves the arm idle. With reasoning off, the model can write several lines in about 0.3 seconds while the first motion alone takes 1.5–3.5 seconds. This time-scale inversion can leave a later command pointing at stale coordinates.

### Method {#streamrua-method}

<div align="center">
  <img src="/images/agent/StreamRUA-architecture.webp" alt="Dual cameras, streaming planner, scheduler and execution lanes" width="100%" loading="lazy" decoding="async" />
  <figcaption>Fig. 1. Commands flow from the scene table to the arm. Overrides and faults interrupt execution.</figcaption>
</div>

Perception tracks objects, the planner streams commands and the scheduler validates each line before dispatch to a geometric controller or a learned policy. Planning, motion and monitoring overlap, with only one writer controlling the arm at a time.

#### Tracking the bowl {#streamrua-scene}

SAM3 masks on RGB-D frames yield 3D clouds. A table records center, rim, height, visibility and time. The planner sees numbered objects in the main view, a wrist view, the table, gripper state and recent feedback without simulator ground truth.

A matched track moving over 6 cm between scans advances from, for example, `o3:1` to `o3:2`. The 20 Hz controller reads cached data. SAM3 scans at initialization, on demand and after skills, refreshing every 5 steps in the drift test.

#### Checking a queued line {#streamrua-admission}

The planner streams up to 6 lines per round over server-sent events. On receiving the newline after `reach o3:1 pregrasp`, the scheduler can check it while the planner writes `reach o3:1 grasp`. Each line carries a plan ID and a snapshot. Targeted `reach` and `skill` commands require visibility, a matching version and a measurement within 120 seconds. Equation (1) also bounds displacement for command $c_j$.

$$
d = \lVert c_{\mathrm{live}} - c_{\mathrm{plan}} \rVert_2
\leq \delta_{\mathrm{rebind}}(c_j).
$$

A 4 cm shift passes the 6 cm approach tolerance but exceeds the 3.5 cm grasp tolerance. Assuming other checks pass, the former updates the pose and the latter clears the queue and replans.

| Command | Tolerance | On acceptance |
|---|---:|---|
| Pregrasp or handle approach | 6.0 cm | Recompute pose |
| Grasp | 3.5 cm | Update point and orientation |
| Place above or lower to support | 5.5 cm | Adjust for support and grasp offset |
| Object-linked `skill` | 6.0 cm | Validate target and let the policy use vision |

After this just-in-time rebinding, only pregrasp and grasp keep polling. With an unchanged version they can update waypoints and orientation for movements up to 6 cm between consecutive observations. The table instead compares against the plan snapshot.

#### Execution and interruption {#streamrua-execution}

Lane A sends poses to `OSC_POSE`, targeting a solid object’s center or a bowl’s rim. Placement offsets the gripper by 85% of the measured horizontal grasp offset, capped at 8 cm per axis. A grasp 4 cm right of center thus aims 3.4 cm right of the plate center, leaving 0.6 cm error in the ideal rigid case.

Lane B uses frozen π0.5 for contact-rich tasks such as opening drawers. It takes images, proprioception and a goal and runs 5 steps at a time, checking bounds and cancellation each step. A rescan updates the held object before control returns. Both lanes reuse [FlashRUA](https://arxiv.org/abs/2612.13580) without retraining.

Every 50 ms the monitor checks overrides and large shifts. The controller checks failed grasps, slip and stalls. A fault cancels the stream, queue and motion and starts replanning with feedback. An outstanding π0.5 network request can delay cancellation.

Object-linked `close` and `open` check visibility and version. With an object in hand, a release more than 8.5 cm above support or over 14 cm off horizontally is rejected. The queue clears and the gripper stays closed pending a lower approach.

#### When to reason {#streamrua-thinking}

DeepSeek-V4.1-Flash-1214 uses `low` reasoning initially, on errors, overrides and safety rejections, and after release or inspection. Smooth progress within a phase uses `off`.

### Results {#streamrua-results}

<div align="center">
  <img src="/images/agent/StreamRUA-latency.webp" alt="Drift, overrides and queue latency" width="100%" loading="lazy" decoding="async" />
  <figcaption>Fig. 2. Queue invalidations, human override delays and dispatch latency by line.</figcaption>
</div>

Observation, generation, scheduling, controller response, motion and feedback overlap. At paced 20 Hz with reasoning off, median dispatch wait is 0.3 ms for the first line and 3,241 ms for later lines.

In LIBERO-PRO Spatial-Swap (Table 3), 2.9 cm drift at 20 Hz gives 5/10 successes in both low-reasoning groups. Per-line checks cut invalidations from 22 to 0, rounds from 6.6 to 3.3 and mean time from 31.94 to 26.61 seconds. For an abrupt 8.7 cm move with physics paused during inference, replanning improves success from 0/5 to 3/5. Human overrides at 20 Hz use 10 trials per condition.

| Dispatch | Listening | Reasoning | Override to new action | Success |
|---|---|---|---:|---:|
| Full plan | No | `low` | 8.09 s | 6/10 |
| Full plan | Yes | `low` | 1.17 s | 7/10 |
| Per line | Yes | `low` | 1.26 s | 7/10 |
| Per line | Yes | `off` | **0.41 s** | 6/10 |

<div align="center">
  <img src="/images/agent/StreamRUA-benchmarks.webp" alt="Success, timing and ablations" width="100%" loading="lazy" decoding="async" />
  <figcaption>Fig. 3. LIBERO-PRO, geometry-only RoboSuite and Spatial-Swap ablations.</figcaption>
</div>

With reasoning off, streaming cuts Spatial-Swap mean time from 15.65 to 9.42 seconds (1.66×) at 7/10 success in both groups. Time to first motion drops from 295.3 to 290.9 ms, excluding the first SAM3 scan (median 1.41 seconds). Adaptive thinking gives 8/10 in 9.73 seconds.

| Simulation | Success | Mean time | Conditions |
|---|---:|---:|---|
| LIBERO-PRO | **63.8%** (51/80) | 25.7 s | [Fast-RUA](#read-fast-rua) with the same planner reaches 60.0% in 460.7 s |
| Standard LIBERO | **62.5%** (25/40) | 29.9 s | Initial state 0 here versus 1 externally precludes ranking |
| RoboSuite 1.5 | **92.0%** (23/25) | 58.4 s | Geometry only, 5 tasks and 5 seeds each, [Robo-Harness K1](#read-k1) reaches 56.0% on matched seeds |

FlashRUA took 188 seconds at 70.0% success versus 25.7 seconds at 63.8% here, with a larger reasoning budget and an extra visual checker. Removing π0.5 cuts Goal from 65% to 50% and leaves Long-10 at 30%. None of the 40 Spatial and Object tasks invoked it.

In Spatial-Swap without reasoning or a reminder to lower first, the guard blocked 9 premature releases and prevented drops above 8.5 cm, while success fell from 6/10 to 5/10.

### Limitations {#streamrua-limitations}

Results are simulated with just 5–10 trials per dynamic condition. Hardware contact, network jitter and synchronous scans need testing. The release guard estimates height from the gripper tip and misses releases internal to π0.5.

## 11.17 SPAR (2026) {#read-spar}

📄 **Paper**: [arXiv:2612.22941v1](https://arxiv.org/abs/2612.22941v1) · [Code](https://github.com/manyuan97/spar)

### Takeaways {#spar-takeaways}

**A model can learn from explanations during training and skip them at deployment.** SPAR emits end-effector targets as text in the existing vocabulary. A low-level controller tracks each target.

### Background {#spar-background}

Grasping requires repeated visual corrections. A long description at each step can cost the robot its chance to catch a moving target. Simply suppressing reasoning can also hurt a model trained on long explanations.

### Method {#spar-method}

<div align="center">
  <img src="/images/agent/SPAR-overview.webp" alt="Original Fig. 1. Robot trajectories become dialogues for spatial control, interaction and online correction." width="100%" loading="lazy" decoding="async" />
  <figcaption>Original Fig. 1. Robot trajectories become dialogues for spatial control, interaction and online correction.</figcaption>
</div>

**From demonstrations to decisions.** The pipeline extracts targets from roughly 500,000 real trajectories across 7 platforms, pairs them with images and robot state, and turns the resulting sequences into dialogues. Replay checks whether the commands reproduce the demonstration. Coordinates and gripper commands use the original vocabulary.

**Two response modes.** Continual pretraining teaches spatial relations and numerical control. Joint supervised fine-tuning mixes general visual questions with robot trajectories and teaches both brief motion reasoning and direct answers. In controlled training runs, roughly 22 tokens of motion reasoning per turn worked better than roughly 70 tokens of scene description. Removing all reasoning from training also hurt performance.

**Credit for new progress.** Online reinforcement learning tracks the best progress so far. Equation (3) rewards improvements over that record and penalizes regressions. Grasping a cup again after dropping it merely restores the previous record. Setting it on the tray earns fresh credit. This prevents repeated grasps from accumulating rewards.

### Results {#spar-results}

| SPAR-9B evaluation | Success |
|---|---:|
| LIBERO, direct | 99.55% |
| LIBERO, explicit reasoning | 99.15% |
| LIBERO-Pro, direct | 80.25% |

On one RTX 5090D, direct output with quantization and a dedicated inference engine takes 92.0 ms per step. The LIBERO gap is just 0.40 percentage points. The useful deployment finding is that the model can omit verbal reasoning at each step while retaining high success.

### Limitations {#spar-limitations}

The 9B model reaches only 12.27% on the full bimanual RoboDojo evaluation. Fast decisions still leave coordination and long-horizon failures.

## 11.18 Native-RUA (2026) {#read-native-rua}

📄 **Paper**: [arXiv:2612.28879v1](https://arxiv.org/abs/2612.28879v1)

### Takeaways {#native-rua-takeaways}

**Keep track of when a coordinate expires.** Native-RUA generates executable Python. The runtime feeds localization results, motion status and anomalies back into the next turn.

### Background {#native-rua-background}

When stacking red on blue, grasping moves the red block while the blue block may stay put. Remeasuring both wastes time. Reusing both coordinates sends the gripper to an empty spot.

### Method {#native-rua-method}

<div align="center">
  <img src="/images/agent/Native-RUA-overview.webp" alt="Original Fig. 2. The runtime and feedback loop sit above the trajectory filtering and training pipeline." width="100%" loading="lazy" decoding="async" />
  <figcaption>Original Fig. 2. The runtime and feedback loop sit above the trajectory filtering and training pipeline.</figcaption>
</div>

**Pixels to anchors.** The model identifies a target in calibrated RGB views. Each pixel defines a ray from one camera. Measurement errors can keep the rays from intersecting. Equation (1) finds the 3D point minimizing the sum of squared distances to the rays. Subsequent code can express a grasp relative to this anchor.

**Guarded execution.** The model writes subgoals such as approach, close and lift in a persistent workspace. Motion anomalies return control early. The next turn gets fresh images and a structured receipt indicating, for instance, whether the gripper holds anything. Versioned memory flags observations that need checking after scene changes.

**Learning from attempts.** Continual pretraining builds localization and coding skills. Supervised fine-tuning covers full movements and recovery. After online reinforcement learning, another supervised pass consolidates selected trajectories generated by the model itself.

### Results {#native-rua-results}

| RoboDojo, 9B model, original Table 2 | Success | Graded score |
|---|---:|---:|
| Excluding Open | 52.9% | 61.7 |
| Including Open, 42 tasks | 51.3% | 59.8 |

In a separate transfer test, training only on clean RoboTwin 2.0 scenes yielded 55.6% success on randomized scenes. This measures transfer across scenes and offers no direct estimate of hardware success.

### Limitations {#native-rua-limitations}

Localization depends on calibration and cross-view correspondence. Physical demonstrations show the bimanual runtime in action but leave reliability under calibration drift open.

## 11.19 Lento 1.0 (2026) {#read-lento}

📄 **Paper**: [arXiv:2612.18627v2](https://arxiv.org/abs/2612.18627v2) · [Project](https://lento-1.github.io)

### Takeaways {#lento-takeaways}

**Remove one capability at a time to learn what the interface must preserve.** Lento keeps localization, relative motion and feedback-driven correction available through a small set of primitives.

### Background {#lento-background}

Two overlapping movement functions split limited demonstrations across equivalent programs. Removing small relative adjustments, on the other hand, can leave a model able to see a grasp error yet unable to fix it.

### Method {#lento-method}

<div align="center">
  <img src="/images/agent/Lento-overview.webp" alt="Original Fig. 4. Five primitives and a program that branches on execution receipts." width="100%" loading="lazy" decoding="async" />
  <figcaption>Original Fig. 4. Five primitives and a program that branches on execution receipts.</figcaption>
</div>

**Ablating the interface.** The authors tested increasingly expressive interfaces with GPT-6 Astra. In Fig. 3, the minimal complete interface reaches 61.3% weighted success across three simulation suites versus 63.5% for unrestricted programming. Base Qwen gets just 3.3% on the same compact interface. Interface coverage and model competence require separate tests.

**An off-center grasp.** The model uses `ground` to locate an object and `move_pose` to approach it. A frozen MolmoPoint model helps resolve visual references. If the gripper stops to the left, images and execution receipts can prompt a rightward `move_delta`, followed by `set_gripper` to close. The model calls `finish` after checking the outcome.

**Training and deployment.** Qwen3.8-27B receives closed-loop supervised fine-tuning on 6,600 simulation trajectories without real robot data or reinforcement learning. At deployment the runtime reuses context and overlaps motion with part of the observation processing.

### Results {#lento-results}

| Four Franka suites, original Table 3 | Success | Turn latency excluding network | Episode time |
|---|---:|---:|---:|
| Base Qwen | 30.0% | 2.53 s | 83.4 s |
| Lento | 82.5% | 0.89 s | 70.8 s |
| GPT-6 Astra | 97.5% | 11.10 s | 165.9 s |

Each suite has 10 trials. Lento succeeds in 10/10 multi-object trials and 7/10 under lighting perturbations. Deployment decisions need both speed and robustness to local conditions.

### Limitations {#lento-limitations}

The five primitives target parallel grippers. Synchronized arms and mobile bases still need extensions. Remote operation adds communication time to the reported 0.89 s.

## 11.20 COHERE (2026) {#read-cohere}

📄 **Paper**: [arXiv:2612.27471v1](https://arxiv.org/abs/2612.27471v1)

### Takeaways {#cohere-takeaways}

**Treat resetting the scene as another chance to practice.** Two planners share an executor. A background process studies the last attempt while the robot prepares the next one.

### Background {#cohere-background}

A successful demonstration can hide substantial labor. Who puts everything back? Who checks yesterday’s tool revisions? Depending on human operators for both limits how often a robot can practice.

### Method {#cohere-method}

<div align="center">
  <img src="/images/agent/COHERE-overview.webp" alt="Original Fig. 2. Robots alternate between acting and resetting while background agents maintain shared libraries." width="100%" loading="lazy" decoding="async" />
  <figcaption>Original Fig. 2. Robots alternate between acting and resetting while background agents maintain shared libraries.</figcaption>
</div>

**Alternating roles.** The task planner breaks its goal into subgoals. A reset planner starts from the resulting state and prepares the next scene. Both send anonymous subgoals to the same low-level agent, which can reuse geometry tools and experience across roles.

**Asynchronous review.** A Writer reads full traces, identifies recurring errors or redundant actions, and proposes written skills or executable tools. A Reviewer checks proposals before accepted versions enter the shared library. The robot can keep moving during review.

**What transfers?** A skill from tying an overhand knot explains how to thread a loose end through a loop. To tie a bow and keep both ends free, the planner threads a folded section instead. The threading technique transfers while the grasp point still depends on the current observation.

### Results {#cohere-results}

| Physical deployment | Observation |
|---|---|
| 5 dual-arm robots | 200.6 robot-hours across 311 episodes |
| Skills consulted by other embodiments | 44/51 |
| Tools executed by other embodiments | 29/33 |

Reading instructions and running code provide distinct evidence of reuse. The authors also froze the library and demonstrated bow tying without a task-specific demonstration.

### Limitations {#cohere-limitations}

200.6 hours aggregates the fleet, and the 311 episodes span different tasks. Cross-embodiment usage counts alone cannot isolate the causal effect of each tool on success.

## 11.21 Uni-MapX (2026) {#read-uni-mapx}

📄 **Paper**: [arXiv:2612.22483v3](https://arxiv.org/abs/2612.22483v3)

### Takeaways {#uni-mapx-takeaways}

**The planner and controller should locate a socket in the same coordinate frame.** Uni-MapX combines RGB images and joint positions in a 3D point cloud with metric scale.

### Background {#uni-mapx-background}

A plug aligned with a socket in the image may still be far from the panel. Independent depth guesses by the planner and obstacle estimates by the controller make the resulting errors hard to diagnose.

### Method {#uni-mapx-method}

<div align="center">
  <img src="/images/agent/Uni-MapX-overview.webp" alt="Original Fig. 2. Wrist motion supplies parallax for a map shared by planning and control." width="100%" loading="lazy" decoding="async" />
  <figcaption>Original Fig. 2. Wrist motion supplies parallax for a map shared by planning and control.</figcaption>
</div>

**Depth from wrist motion.** Joint angles give the camera poses at two exposures. The shift of a matching point between views and the known baseline yield its range. With little parallax, a small pixel error can induce a large depth error.

**Track measurement quality.** The cloud records precision and recency. More precise observations carry more weight. A new ray passing through an old surface provides evidence for removing that point. Occlusion alone gives no such evidence. Grasping also requires clearing stale geometry around the manipulated object.

**Two readers.** The planner can request distances and projected views. The controller previews routes and the motion of the held object against the same geometry. Both can check alignment using the updated socket location before insertion.

### Results {#uni-mapx-results}

| RoboDojo Agent excluding Open | Precision score | Overall score |
|---|---:|---:|
| GPT-6.3 Astra | 95.00 | 98.58 |
| Gemini 4 Neon | 97.50 | 92.36 |

Original Table 1 holds perception and control fixed. Each planner runs the first 5 valid layouts for each of 46 tasks, totaling 230 episodes. The binary success rate of 98.7% for GPT-6.3 Astra uses a different aggregation from the graded score of 98.58.

### Limitations {#uni-mapx-limitations}

The authors sample a limited set of layouts locally. Both planners use the map, so this comparison cannot isolate the contribution of the point cloud.

## 11.22 Glancer (2026) {#read-glancer}

📄 **Paper**: [arXiv:2612.24607v1](https://arxiv.org/abs/2612.24607v1)

### Takeaways {#glancer-takeaways}

**Ask separately whether the subtask is complete and whether something went wrong.** A single 4B judge answers both questions. The planner intervenes when it needs to choose another goal or recover.

### Background {#glancer-background}

A block may still be moving into position or may already have slipped out of the gripper. A completion check alone cannot tell the planner whether to wait or intervene.

### Method {#glancer-method}

<div align="center">
  <img src="/images/agent/Glancer-overview.webp" alt="Original Fig. 2. Completion checks on the left and a collapsing stack on the right." width="100%" loading="lazy" decoding="async" />
  <figcaption>Original Fig. 2. Completion checks on the left and a collapsing stack on the right.</figcaption>
</div>

**Use only frames available so far.** The model takes recent RGB frames and a question and returns the probability of a positive answer. Its training data include about 2.8M completion queries and over 50,000 time-labeled failure events. Successful trajectories help it distinguish normal motion from faults.

**After an alarm.** In CaP-X the monitor inspects 8 frames from the past 1.75 seconds every simulated second. An alarm pauses execution and GPT-6 Astra decides whether to rewrite the remaining actions, with up to 5 replans. Detection, intervention and recovery are distinct outcomes.

### Results {#glancer-results}

| CaP-X simulation, original Table 7 | Stack success | Restack success |
|---|---:|---:|
| Open loop | 75/100 | 0/100 |
| Glancer, threshold 0.8 | 86/100 | 22/100 |

On one A800 a standalone query takes 52.4 ms. Reusing computation across adjacent windows brings this to 29.0 ms per streaming check. A separate hardware test required two consecutive checks above 0.95. It detected 24 of 27 severe events and raised false alarms in 18 of 126 clean runs (Table 6).

### Limitations {#glancer-limitations}

Detecting a failure does not ensure the planner can fix it. Deployment also requires weighing missed alarms, unnecessary stops and replanning costs.

## 11.23 Datum (2026) {#read-datum}

📄 **Paper**: [arXiv:2612.35146v1](https://arxiv.org/abs/2612.35146v1) (Datum: A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents) · [Code](https://github.com/bennidict23/Datum-4B) · [Project](https://bennidict23.github.io/Datum-4B/) · The University of Hong Kong, Nanyang Technological University, Peking University, A\*STAR, Sun Yat-sen University (corresponding author Lingkai Kong)

### Takeaways {#datum-takeaways}

1. **Let the simulator write the worked examples**: a script knows where objects really are, so at each step it writes both why to move and how far. The 4B model learns from these.
2. **SFT alone matches PEAR-27B**: 74.3% versus 74.4% on LIBERO, with 37.5 H100-equivalent GPU-hours for SFT.
3. **RL polished skills but did not teach a new one**: 40 updates raise success to 80.6%. Without knob turning in the demonstrations, the agent still cannot turn on the stove after 20 updates.
4. **Teach one motion in many notations**: varying coordinate frames and field names during training makes the model read the rules in the prompt instead of memorizing a mapping from images to commands.

### Background {#datum-background}

PEAR learns only from success or failure. It needs both outcomes from the same initial state to tell which behavior is better. A 27B model occasionally succeeds by chance, but a 4B model almost never does: 240 of 244 groups of attempts failed completely, and 47.9 H200-hours did not yield enough groups for one update.

SFT avoids this cold start, but the demonstrations must come from somewhere. Human collection takes time, and distillation needs a teacher that can already do the task. Datum has the simulator set the problems and supply the solutions.

### Method {#datum-method}

<figure class="rua-fig">
<div class="rua-compare">
<div class="head">Script (data generation only)</div><div></div><div class="head">4B model (training and deployment)</div>
<div class="rua-node harness">Simulator ground truth: object poses, contacts</div><div class="lab">Sees</div><div class="rua-node model">External and wrist images, gripper pose, finger separation, task instruction</div>
<div class="rua-node harness">Picks an action for the task phase and fills a reasoning template with measurements</div><div class="lab">Does</div><div class="rua-node model">Infers the same offsets from images, then writes the command</div>
<div class="rua-node robot shared"><b>One shared training target: reasoning + command</b><small>The grasp point is offset by (9.8, −1.6, −23.3) cm; stop 12 cm above it, so Δz = 12 − 23.3 = −11.3 cm<br>Command: x = 9.8, y = −1.6, z = −11.3, gripper unchanged</small></div>
</div>
<div class="rua-legend"><span class="harness">Script side</span><span class="model">Model side</span><span class="robot">Training target</span></div>
<figcaption>How Datum generates data: the script computes the answer from ground truth, and the model must learn to reach the same answer from images and robot state alone. Drawn for this survey from Section 3.2 of the paper, with numbers from the example in its Fig. 3.</figcaption>
</figure>

**Interface.** At each step the model sees only the current observation and instructions, with no history. It writes its reasoning and then one JSON pose command. There are no perception tools and no motion planner; a controller executes the command. Each step generates about 280 tokens, compared with about 3,300 for PEAR-27B.

**Scripted demonstrations.** Six skill scripts (pick-and-place, opening drawers, closing drawers, closing doors, turning knobs, pushing) cover 40 LIBERO tasks and 2,543 training layouts. Layouts too close to an evaluation layout are rejected.

**Two augmentations.**

- **Action representation**: the images and the physical motion stay fixed while the origin, axis directions, angle units, field names, or the use of absolute targets vary at random. The reasoning and command are rewritten to match. These changes or prompt rewording apply to 75% of robot examples.
- **Recovery examples**: the gripper is made to miss, close early, or put an object back down, and the script explains the error and the fix. An example is kept only if the script can still finish the task from the error state.

**Mixing in general questions.** Robot examples make up 70% of training records (98,832 records from 69,177 distinct examples). The other 30% pair general questions with the model's own answers from before training, to reduce forgetting. SFT uses LoRA for 13,383 steps.

**Online RL.** As in PEAR, the reward is binary and attempts are compared within a group. Each update uses 16 groups of 8 attempts, for 40 updates in total.

### Results {#datum-results}

**LIBERO** (50 episodes per task, 2,000 in total; Tables 2 and 10 of the paper, with baseline scores taken from the PEAR paper)

| Model | Spatial | Object | Goal | Long | Average | Training compute (H100-equivalent GPU-hours) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PEAR-27B (LIBERO only) | 85.8 | 97.0 | 61.4 | 53.2 | 74.4 | About 33,000 (estimate) |
| **Datum-4B, SFT** | 84.0 | 97.0 | 73.6 | 42.4 | **74.3** | 37.5 |
| **Datum-4B, SFT + RL** | 89.0 | 99.4 | 78.6 | 55.4 | **80.6** | 130.1 |
| GPT-6 Astra (max) | 82.6 | 82.2 | 80.2 | 77.4 | 80.6 | — |
| π0.5 (SFT on LIBERO) | 98.8 | 98.2 | 98.0 | 92.4 | 96.9 | — |

The averages match but the strengths differ: the SFT model is 12.2 points above PEAR on Goal and 10.8 points below it on the multi-stage Long suite. RL helps Long the most, adding 13 points.

**Perturbation tests** (112 episodes per condition; Table 11 of the paper)

| Model | New task | Swapped positions | Reworded instruction | New object appearance | LIBERO-Pro average | LIBERO-Plus |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PEAR-27B | 53.6 | 60.7 | 74.1 | 58.9 | 61.8 | 60.3 |
| Datum-4B, SFT | 65.2 | 67.9 | 73.2 | 47.3 | 63.4 | 63.6 |
| Datum-4B, SFT + RL | 61.6 | 74.1 | 75.0 | 62.5 | 68.3 | 73.2 |

The Datum authors reran PEAR here, so its numbers differ slightly from the self-reported ones in [11.12](#read-pear). With SFT alone, Datum is clearly weaker than PEAR when object appearance changes.

**What does RL actually teach?** (20 held-out layouts each, 20 updates; Table 13 of the paper)

| Turning on the stove | After SFT | After SFT + RL |
| :--- | ---: | ---: |
| Knob turning in the demonstrations | 8/20 | 16/20 |
| Knob turning removed | 0/20 | 0/20 |

On the other 38 tasks the two agents complete 606 and 605 of 760 episodes after RL, so the gap appears only in the skill that lacked demonstrations. If every attempt from a state fails, there is nothing to compare within the group and RL receives no signal.

**What the data design contributes.**

- **Varied action representations**: with a shifted coordinate origin, the model trained on a fixed representation succeeds in 11/100 episodes and the one trained on varied representations in 86/100. On standard LIBERO they are close (585 and 595 of 800).
- **Recovery examples**: LIBERO rises from 72.8% to 74.3% and LIBERO-Plus from 59.6% to 63.6%. The authors note that it is unclear how much of this comes from better recovery.
- **General questions**: at a quarter of the training budget, the average on general benchmarks rises from 57.1% to 67.3% with no loss on LIBERO.

**Zero-shot on a real robot.** After training only on a simulated Franka, the SFT and RL models each complete 15/20 pick-and-place trials on a real arm of a different design; the base model scores 0/20. When the agent must work out the matching block and basket colors by itself, the SFT model succeeds in 2/10 trials and the RL model in 4/10.

**General capabilities.** The average over four benchmarks moves from 70.4% to 69.5% after SFT and 67.9% after RL.

### Limitations {#datum-limitations}

The authors raise three open questions: how to divide SFT and RL according to how well each skill is learned; the low sample efficiency of a binary reward that gives no credit for partial progress; and whether longer tasks transfer, since real-robot tests cover only two pick-and-place variants on one arm.

Also keep in mind:

- **The 1/880 figure covers SFT only.** The authors derive the PEAR side by prorating the roughly 50,000 hours of its original run by update count. With RL the ratio is 1/254. PEAR estimates about 30,000 hours in total with newer software; prorated the same way, the SFT ratio is about 1/530 (this survey's calculation). Script development effort and exploratory runs are not counted.
- **Training and evaluation use the same tasks.** All 40 tasks have scripts, and only object layouts are held out. The result shows that tasks one can script can be learned cheaply. It does not show that the model can perform skills it has no demonstrations for.
- **The RL behind 80.6% samples directly from the evaluation initial states.** In a separate held-out test, success on 800 episodes not used in RL rises from 74.4% to 80.3% after 20 updates, so the gain is not just familiarity with evaluation layouts.
- **Some memorization remains.** When gripper commands take effect only beyond ±5, the SFT model scores 0/100 and the RL model 1/100, against 90/100 for PEAR. Adding a seven-step example to the prompt lifts the SFT model to 91/100.
- **Each model was trained once, and RoboDojo was not tested.** The code repository also notes that the full GPU pipeline has not been rerun with the released code.

## 11.24 When Should Robot-Use Agents Forget? (2026) {#read-rua-forget}

📄 **Paper**: [arXiv:2612.41181v1](https://arxiv.org/abs/2612.41181v1) · [Code](https://github.com/yikise/RUA-Forget) · Yi Zhang, Linseng Zhang, Xiqiao Xiong, Xiang Fan, Hongwei Du

### Takeaways {#rua-forget-takeaways}

A milk carton slides back onto the table just after the robot confirms its grasp. The cameras show the change, yet the arm carries an empty gripper toward the basket. The same record that helps the robot finish a placement can keep it from trying another grasp. **When should the controller interrupt a move and look again?**

### Background {#rua-forget-background}

A confirmed grasp tells the agent to carry and place the object next. If the tool reports no slip, that record conflicts with the new images. Clearing history at every turn has a cost too. The robot may start another grasp by opening its fingers and dropping the carton it still holds.

<div align="center">
  <img src="/images/agent/RUA-Forget-grasp.webp" alt="Figure 1. Clearing history makes the robot release a carton it still holds, but helps it pick the carton up again after a slip." width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 1. Clearing history makes the robot release a carton it still holds, but helps it pick the carton up again after a slip.</figcaption>
</div>

### Method {#rua-forget-method}

**Separate the value of forgetting from the ability to detect a slip.** The authors save execution states after grasp confirmation in LIBERO and construct both slipped and intact conditions. Within each condition, two runs start from the same state. One retains dialogue and one clears intermediate interactions. Both receive refreshed external and wrist views with the same system prompt, task, execution environment and remaining step budget. This isolates the effect of history at a fixed physical state.

**Why not ask the agent whether it still holds the object?** Table 6 tests binary judgments on identical pairs of views. Fast-RUA 4B-RL detects 0% of slips with the original dialogue and 94.3% with neutral history of the same length. Removing history entirely raises detection to 95.7%, but also labels 62.9% of intact grasps as empty. Detection alone gives a misleading picture of reliability.

<div align="center">
  <img src="/images/agent/RUA-Forget-monitor.webp" alt="Figure 3. Cache a reference at grasp confirmation and monitor during motion. On a slip, halt, refresh both views, clear dialogue and replan." width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 3. Cache a reference at grasp confirmation and monitor during motion. On a slip, halt, refresh both views, clear dialogue and replan.</figcaption>
</div>

**Let a separate visual monitor interrupt motion.** At grasp confirmation, Anchor Preemption caches an empty-gripper score from a frozen visual encoder and a trained linear head. During motion it scores the views again every 12 control steps. The visual trigger in Figure 3 requires two conditions.

1. **Has the score risen enough?** Compare it with the score when this grasp was confirmed. Fingers holding a thin object may already look empty. A reference specific to that grasp helps avoid false alarms.
2. **Does the gripper look empty now?** If the reference was unusually low, even a large increase can leave the score low. The current score must also exceed a floor.

On a trigger, the controller halts the move, refreshes both views, clears dialogue and asks the original policy to replan. The default version has telemetry fallbacks. The pure-visual version uses only the visual rule. Neither retrains the action policy. The controller selects **when to clear history**. It does not choose individual sentences to delete.

### Results {#rua-forget-results}

**An average gain of 1.15 percentage points hides opposite effects.** Table 1B induces slips through simulated physics during motion. The Fast-RUA 4B-RL comparison uses 131 matched prefixes. The change in task success is clear minus retain.

| Grasp state | Retain dialogue | Clear dialogue | Change (percentage points) |
|---|---:|---:|---:|
| Slipped | 18.3% | 62.6% | +44.3 |
| Intact | 86.3% | 44.3% | −42.0 |

With equal weights, the average change is just (44.3 − 42.0) ÷ 2 = 1.15 percentage points. If slips are rare, frequent resets can disrupt many more successful grasps. The effect also depends on the policy. In the same table, clearing improves intact success by 2.4 points for CAPTAIN-4B.

**Late detection eats into recovery time.** Table 8 uses a separate set of 140 standard drops. Immediate clearing yields 62.1% success. Waiting 30 control steps reduces it to 39.3%. Restoring those 30 steps brings success back to 60.7%, accounting for most of the loss in this experiment.

<div align="center">
  <img src="/images/agent/RUA-Forget-recovery.webp" alt="Figure 7. After a slip at step 88, the blue run interrupts motion at step 100 and places the can at step 259. The orange run lifts it only at step 260 and times out." width="100%" loading="lazy" decoding="async" />
<figcaption>Figure 7. After a slip at step 88, the blue run interrupts motion at step 100 and places the can at step 259. The orange run lifts it only at step 260 and times out.</figcaption>
</div>

**Letting the controller choose when to clear.** Table 10 measures recovery on 131 trajectories where a slip actually occurred across matched controllers. A separate set of 300 control runs measures how often dialogue was cleared. The columns have different denominators.

| Controller | Task success after a slip | Controls with a reset |
|---|---:|---:|
| Monitor only | 9.2% | 0.0% |
| Check only at policy turn boundaries | 26.7% | 6.7% |
| Single-frame checks during motion | 61.8% | 19.3% |
| Default Anchor Preemption | 64.9% | 8.0% |
| Pure-Visual Anchor Preemption | 66.4% | 3.7% |

Single-frame checks recover many slips but interrupt control runs more often. Measure both how often the robot picks up a dropped object and how often the controller interrupts an intact grasp.

### Limitations {#rua-forget-limitations}

The main experiments start from confirmed grasps in simulation. Occlusion, camera latency and natural slip rates could change how the trigger behaves on hardware. Whether the same rule works for other kinds of stale task information remains open.

# 12. Conclusion {#conclusion}

The core claim of RUAs is that most capabilities robot control needs (understanding instructions, spatial reasoning, writing code, recovering from failure) already exist in general large models, and what is missing is the right interface. In hindsight, this claim was validated once already in computer use: from World of Bits to OSWorld, and then Claude computer use, OpenAI CUA, and UI-TARS, "reading screenshots and clicking buttons" went from research toy to a routine capability of frontier models. The RUA work of late 2026 largely confirms the first half of the claim, and also shows the second half is far more complicated than it looks: the same model can differ by tens of points across harnesses, compliant and non-compliant entries on the same leaderboard differ by more than forty points, and the physical world's irreversibility, poor verifiability, and real-time demands have no "undo" key.

Four lines are worth watching next: whether harness design converges from empirical recipes into reusable interface standards (Kinex and ORA are moving that way); whether self-improvement can accumulate experience across tasks and embodiments without overfitting benchmarks; whether simulated RL on open models can make "robot use" a native capability of foundation models, as computer use did; and whether evaluation can move from single-episode success rates to task-level verification, real time, and long-term reliability.

# References {#references}

**Computer use and robot LLM prehistory**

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

**Robot-use agents (2026)**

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
