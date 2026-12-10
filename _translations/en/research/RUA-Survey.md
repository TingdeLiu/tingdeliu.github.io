---
layout: post
lang: en
translation_id: rua-survey
permalink: /en/RUA-Survey/
source_path: _posts/research/2026-12-09-RUA-Survey.md
source_url: /RUA-Survey/
source_revision_date: 2026-12-09
translation_updated: 2026-12-09
title: "Robot-Use Agents: A Survey"
date: 2026-12-09
tags: [Robot-Use-Agent, Agent, Embodied-AI, Harness-Engineering, Robotics, VLA, Benchmark]
categories: research
comments: false
author: Tingde Liu
toc: true
excerpt: "Robot-use agents let general multimodal models operate robots the way they operate computers. This survey covers their definition, observation and action interfaces, the harness spectrum, design lessons from controlled studies, open-model post-training, benchmarks and leaderboard integrity, and open problems in latency, verification, and safety."
---

**A Robot-Use Agent (RUA) is a general multimodal model, with no robot-specific training, that reads cameras and robot state through a harness and either calls perception and motion tools or writes control code, operating a robot the way a Computer-Use Agent operates a computer.** In the second half of 2026 such systems quickly matched, and on several manipulation benchmarks surpassed, purpose-trained VLA and WAM policies, making them one of the most discussed directions in embodied AI.

The survey follows the line "what it is → how it is built → which designs work → how to move beyond closed models → how to evaluate it → what is still missing", covering some twenty papers from July to December 2026 together with the official RoboDojo leaderboard.

> **Scope and evidence boundary**: Paper conclusions follow the linked originals, and all numbers are self-reported by the authors. Unless stated otherwise, numbers from different papers come from different task subsets, evaluation runs, and harnesses and cannot be compared directly. RoboDojo leaderboard numbers come from a snapshot of the official page taken on 2026-12-09. The taxonomy and the harness spectrum are this survey's own synthesis, not a field consensus.
>
> Companion reading: [AI Agents](/en/AI-Agent-Survey/) covers the prehistory such as Code as Policies, [Embodied Agents: Harness and Runtime Architecture](/en/Embodied-Agent-Harness-Survey/) covers the engineering of harnesses and robot runtimes, and [Embodied Agent Paper Readings](/en/Embodied-Agent-Papers/) contains detailed readings of RUA papers such as uni-robot-agent and GPT-6-Astra-JRT. This survey focuses on comparing these works on one map.

# 1. What Is a Robot-Use Agent {#what-is-rua}

## 1.1 From Computer Use to Robot Use {#from-cua-to-rua}

A Computer-Use Agent (CUA) looks at screenshots and decides where to click and what to type. An RUA carries the same pattern over to robots: the model looks at camera images and joint states and decides where the gripper goes next, whether to close it, or writes a program for the robot to run.

The name spread with the essay [Robot-Use Agents](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html) by MIT's Phillip Isola, published in September 2026. His core argument can be summarized in three points:

- **A robot is one more tool a large model can call**, alongside a calculator, web search, and a whole computer; a cloud model drives the robot body like a puppeteer.
- **The robot itself need not change**: no new sensors, actuators, or onboard GPUs. A software update that exposes sensor and actuator interfaces is enough, and the intelligence is delivered from the cloud.
- **The largest effect is the speed of diffusion**: robot intelligence today is mostly tuned per robot type and deployed slowly, while cloud model infrastructure is mature, so capabilities may spread through the whole robot ecosystem faster than expected.

He also acknowledges that LLM-driven robots still perform far below dedicated solutions, with high latency between commands, lower reliability than established robotic systems, and possible attacks once the interfaces are exposed.

Before the essay, Stanford's [VIA](https://arxiv.org/abs/2607.11119) (2026-07) had already recast robot control as an agentic task of "operating a visual interface": an off-the-shelf agent probes pixels with mouse-like tools in a virtual workspace and sets target end-effector poses, completing tabletop manipulation and real-world mobile manipulation zero-shot. The authors conclude that a coding agent or CUA is, in a sense, already a robot-control agent.

## 1.2 Division of Labor with VLA and WAM {#rua-vs-vla}

RUAs do not replace VLAs; their sources of capability and their weaknesses are mirror images. [Toward Agentic Robotics](https://arxiv.org/abs/2611.34778) summarizes the complementarity this way: VLMs understand scenes and can write policy code but predict 3D gripper poses poorly; VLA/WAM models execute fast and smoothly on trained tasks but fail under domain shift or when tasks need long-horizon memory or reasoning.

| Dimension | VLA / WAM | RUA |
| :--- | :--- | :--- |
| Source of capability | Trained or fine-tuned on robot demonstrations | General multimodal model, frozen weights, connected through a harness |
| Output | High-frequency action chunks (joint or end-effector deltas) | Tool calls, control code, or the next end-effector target pose |
| Strengths | Dexterous, smooth, fast execution within the training distribution | New instructions, new scenes, long-horizon reasoning, memory, and failure recovery |
| Weaknesses | Poor generalization to new tasks and scenes | 3D localization accuracy, inference latency, token cost |
| Adapting to a new robot | Usually needs new data and retraining | Write an adapter and a prompt (HexaShell needs 350 to 1,450 lines of adapter code per new platform) |

An intuitive example comes from [PEAR](https://arxiv.org/abs/2611.18562): on LIBERO-Pro, when a new task is assigned in a familiar scene, the demonstration-fine-tuned π0.5 succeeds in only 0.75% of episodes, while their RL-trained RUA reaches 57.4%.

## 1.3 Why 2026 {#why-2026}

Letting language models control robots is not new: SayCan (2022) had an LLM pick skills from a library, and Code as Policies (2022) had an LLM write robot control code. The consensus of that era was that LLMs suit high-level planning but not full control, because of latency, weak spatial intelligence, and limited understanding of physical causality.

What changed in 2026 is that frontier models' spatial reasoning and tool use crossed some threshold. Key points on the timeline:

| Time | Event |
| :--- | :--- |
| 2026-07 | RoboDojo benchmark and leaderboard launch with 30 learned policies |
| 2026-07 | VIA recasts robot control as an interface-operation task |
| 2026-09-07 | Isola publishes the essay Robot-Use Agents |
| 2026-09-16 | RoboDojo adds an official GPT-6 Astra direct-control baseline, Score 28.97 |
| 2026-10 | OpenRUA, HexaShell, PyRUA-Lean, RobotWorld, and other papers appear in quick succession |
| 2026-11-14 | RoboDojo publishes official Agent-track rules; non-conforming entries get an asterisk |
| 2026-11 to 12 | Open-model post-training (PEAR, CaPtain, EmbodyAgent, Fast-RUA) becomes the new focus |

[Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) treats the release of GPT-6 Astra as the marker of a new paradigm, agentic robotics: within weeks, frontier models with harnesses matched or exceeded task-specific policies on many embodied benchmarks.

# 2. Anatomy {#anatomy}

## 2.1 A Minimal Loop {#minimal-loop}

Implementations differ widely, but all can be decomposed into the same loop: the model reads observations and chooses an action, the harness turns the action into commands the robot can execute, and the result returns to the model after execution.

```mermaid
flowchart LR
    Task["Task instruction"] --> Model["Multimodal model<br/>reasoning and decisions"]
    Model -->|"tool call / code / target pose"| Harness["Harness<br/>parse, validate, schedule"]
    Harness --> Exec["Motion planner and controller<br/>or VLA skill"]
    Exec --> Robot["Robot<br/>simulated or real"]
    Robot --> Obs["Camera images<br/>joint and gripper state"]
    Obs --> Perc["Perception tools<br/>segmentation, depth, geometry"]
    Perc -.->|"measurements and receipts"| Model
    Obs -.->|"raw observations"| Model
    classDef model fill:#e8f1fb,stroke:#4a7fb5,color:#1f3b57
    classDef harness fill:#fff4d6,stroke:#d19a1f,color:#5a4100
    classDef robot fill:#eaf6ef,stroke:#4f9a6c,color:#1f4630
    class Task,Model model
    class Harness,Perc harness
    class Exec,Robot,Obs robot
```

Blue is the model side, yellow the interfaces and tools the harness provides, and green the robot side. Works differ mainly in three places: what the model can see (the observation interface), how the model expresses actions (the action interface), and who judges whether an action really succeeded (verification).

## 2.2 Observation Interface {#observation-interface}

The simplest observation is RGB images plus joint states. The problem is that the model must turn 2D images into 3D spatial relations, which is exactly where frontier models are weakest. Approaches fall into three tiers:

- **Give raw data and let the model compute.** [OpenRUA](https://arxiv.org/abs/2610.02459) recasts perception as file I/O; in 96.80% of episodes the model spontaneously writes programs that process raw sensor data and derive metric measurements.
- **Make perception a callable tool.** [Robo-Harness K1](https://arxiv.org/abs/2609.29389) offers region grounding, calibrated depth and geometry, persistent visual anchors, and projected grasp candidates; [HexaShell](https://arxiv.org/abs/2610.23479) segments objects with SAM 3 and uses NumPy and OpenCV to compute position, size, and grasp angle from multi-camera outlines or depth images; [Fast-RUA](https://arxiv.org/abs/2612.06021) finds that frontier models spend much of their reasoning on camera intrinsics, extrinsics, and geometry, and gives the model dedicated 3D perception tools instead.
- **Have the harness provide scene geometry directly.** [JustRUA](https://arxiv.org/abs/2611.16009) finds scene geometry to be the single most helpful ingredient, even when depth is only predicted from RGB.

## 2.3 Action Interface {#action-interface}

The action interface decides the "language" in which the model commands the robot. [RUIBench](https://arxiv.org/abs/2611.31115) calls this the Robot-Use Interface (RUI) and, under shared perception and control, crosses 6 action abstractions with 2 interaction forms to obtain 13 interfaces. This survey groups existing work into five kinds:

| Action interface | Model output | Representative work |
| :--- | :--- | :--- |
| Visual interface | Clicks pixels and drags end-effector targets in a virtual workspace | VIA |
| Tool calls | One motion or perception tool call per step | Robo-Harness K1, Auriga (direct-call mode) |
| Code cells | A Python cell that composes several primitives and checks and retries locally | HexaShell, PyRUA-Lean, CaPtain, EmbodyAgent |
| Native software stack | Programs written directly against ROS 2 in a terminal | OpenRUA |
| Direct pose | The next end-effector pose after a chain of thought | JustRUA, PEAR |

A further hybrid interface treats a VLA as a callable skill: the model plans and checks while the VLA carries out the actual grasp; see [Section 3.4](#hybrid).

## 2.4 Verification and Recovery {#verification}

"The action finished" does not mean "the task is done". Several papers independently observe the same family of failures:

- [RobotWorld](https://arxiv.org/abs/2610.10409): agents reach commanded poses yet lose task-relevant object states, fail to correct ineffective actions, recover too late, or mistake unfinished tasks for completion.
- [Embodied Agent Arena](https://arxiv.org/abs/2610.00854): agents achieve early subgoals yet lose object control, bind an action to the wrong receiving region, or stop before the required physical state holds; code repair can restore execution without completing the task, and self-review can even reverse correct judgments.
- [RUIBench](https://arxiv.org/abs/2611.31115): agents often declare success in the face of observable failures. The authors call this the "verification gap" and argue for task-level verification beyond individual actions.

The engineering response is to let the harness take on part of the checking. [Auriga](https://arxiv.org/abs/2611.01112) has the model inspect a visual trajectory preview while simulation is paused before motion, checks declared stage tolerances and grasp bounds during execution, and on divergence stops the robot and returns the measured discrepancy to the model for in-place recovery; [CaPtain](https://arxiv.org/abs/2610.40799) returns a text receipt after every call and exposes only guarded motion primitives.

# 3. The Harness Spectrum {#harness-spectrum}

Ordering existing work by how much the harness does for the model yields a spectrum. "Thin" and "thick" here describe only the harness's scope of responsibility, not quality.

| Position | Representative work | What the harness does | What the model does |
| :--- | :--- | :--- | :--- |
| Thinnest | OpenRUA | Provides only a ROS 2 terminal and documentation | Writes its own perception, motion clients, and closed-loop control |
| Thin | VIA, RoboHarness, HexaShell | A few general tools and a shared loop | Composes tools to complete the task |
| Medium | PyRUA-Lean, JustRUA | A lean interaction loop that manages context and early stopping | Checks and retries inside code cells |
| Thick | Robo-Harness K1, Auriga | Calibrated perception, trajectory preview, execution-time guards | Makes all task decisions from measurements |
| Hybrid | X-Harness, GPT-6-Astra-JRT | Schedules VLA/WAM skills | Plans, checks, and handles fallbacks |

## 3.1 Thin Harnesses: Trust the Model to Organize Its Own Work {#thin-harness}

[OpenRUA](https://arxiv.org/abs/2610.02459) asks a direct question: since robots already have a software stack that engineers have used for decades, is extra harness engineering really necessary? Its answer is "zero abstraction": give an off-the-shelf coding agent only terminal access, ROS 2 documentation, and basic tools, without orchestrating any workflow. Claude Code powered by Claude Opus 5 reaches 99.0% success on CaP-Bench and 87.0% on LIBERO-PRO. In 95.87% of episodes the agent spontaneously builds motion-control clients (for example gripper control), and in 50.13% it writes closed-loop programs that adjust motion from sensor feedback.

[RoboHarness](https://arxiv.org/abs/2610.14018) also argues for a "minimal coding harness", with the added benefit that trajectories from different embodiments and toolsets can be pooled for training and the harness can evolve together with the model.

[HexaShell](https://arxiv.org/abs/2610.23479) starts from a concern about benchmark-tuned systems: the strongest systems refine task-specific code over many rounds of trial and revision, which tends to overfit the benchmark, exploit its shortcuts, and transfer poorly. It designs only 14 basic tools (4 for motion, 5 for perception, 5 for state), called in one Python cell per turn; the same code runs on 3 simulators, 4 simulated benchmarks, and real robots. With GPT-6-Astra and no task-specific input, it reaches 69.9%, 59.3%, 78.3%, and 82.2% on RoboDojo, RoboCasa365, LIBERO-PRO, and RoboTwin 2.0; with about a page of task-skill guidance this rises to 85.0%, 85.6%, 96.7%, and 96.8%. On real dual-arm robots it succeeds in 76/90 episodes across 9 tasks.

## 3.2 Thick Harnesses: Perception and Execution Guards to Cover the Model's Weaknesses {#thick-harness}

[Robo-Harness K1](https://arxiv.org/abs/2609.29389) holds that the main difficulty for a VLM acting as an RUA is turning 2D observations into the 3D relations motion requires. K1 has the model call perception tools to measure the scene before choosing its next motion, and measure again after acting. On LIBERO-PRO, K1 raises Gemini 3.7 Flash from 16.7% to 71.7% and GPT-6 Astra from 63.3% to 93.3%, with the largest gains on spatial tasks; without fine-tuning, the Gemini agent also transfers to three RoboSuite arms, dual-arm RoboTwin tasks, and RoboCasa mobile manipulation.

[Auriga](https://arxiv.org/abs/2611.01112) first quantifies the "planning-execution gap" on RoboDojo: removing arm execution raises GPT-6 Astra's success rate under the reference control interface from 22.5% to 76.2%, showing that high-level decisions are mostly right and failures come mainly from physical execution. Auriga has the model make all decisions over an explicit task belief, while the harness supplies calibrated 3D measurements, finger-referenced dual-arm control, and a single admission gateway to the robot, plus the trajectory preview and execution-time tolerance checks described in Section 2.4; zero-shot, it closes 68.3% of the gap. Frozen, Auriga reaches 57.7% success (Score 64.0) on RoboDojo, more than twice the reference harness on the same model, and remains first under scene randomization while learned policies drop by up to 33.9%.

## 3.3 Lean Interaction Loops: Fewer Model Calls, Fewer Useless Observations {#lean-loop}

Every frontier-model call costs latency and tokens. [PyRUA-Lean](https://arxiv.org/abs/2610.01939) has the agent compose robot primitives (including VLA policies) into Python cells that check and retry locally and return only the images and state the agent requests. Across 700 simulated task instances from LIBERO-PRO, RoboTwin 2.0, and RoboCasa365, with the same GPT-6 Astra planner and primitives, success rises from 63.1% with tool calling to 71.7%, using 49% fewer LLM calls and 65% fewer input tokens on jointly solved instances.

[JustRUA](https://arxiv.org/abs/2611.16009) starts from the official RoboDojo L3 harness and takes apart the roles of the harness, the action interface, experience reuse, and scene geometry. Its conclusions: a lean harness that keeps the full episode history and stops each motion early goes a long way; experience reuse changes model behavior but is not a free lunch; scene geometry helps most. Keeping only what matters most, with no learned policy, self-improvement loop, or task-specific tuning, raises the RoboDojo Score from 29.7 to 50.3.

## 3.4 Hybrid VLM and VLA {#hybrid}

[Toward Agentic Robotics](https://arxiv.org/abs/2611.34778) combines VLM reasoning and perception with precise VLA/WAM control in one policy harness. It notes that the harness design space spans thousands of configurations, that the same models can shift by tens of points across configurations, and that testing one design takes thousands of rollouts. The authors ran over 470,000 rollouts across 8 simulation benchmarks, 6 VLMs, and 15 VLA/WAM checkpoints in 7 controlled studies, concluding that effective harnesses must adapt to both VLM and VLA/WAM capabilities. The reference recipe X-Harness, with no weight updates, lifts base policies by up to 42.8 points on memory, reasoning, and domain-shift tasks.

The blog's reading of [GPT-6-Astra-JRT](/en/Embodied-Agent-Papers/#gpt-6-astra-jrt) contains a similar control-framework ablation: the slow, reasoning-strong GPT-6-Astra acts as System 2 and a RoboDojo-fine-tuned π0.5 as the executor, comparing different collaboration modes and action interfaces.

# 4. Design Lessons {#design-lessons}

JustRUA, Embo-Harness, RUIBench, and X-Harness all run controlled "fix the model, change the harness" experiments. Read together, they show several fairly consistent lessons.

## 4.1 The Harness Matters as Much as the Model {#harness-matters}

| Study | Change from altering only the harness or interface |
| :--- | :--- |
| [RUIBench](https://arxiv.org/abs/2611.31115) | Changing only the RUI: frontier agent 45% → 81%, fine-tuned 4B model 13% → 47% |
| [JustRUA](https://arxiv.org/abs/2611.16009) | RoboDojo Score 29.7 → 50.3 |
| [Robo-Harness K1](https://arxiv.org/abs/2609.29389) | Gemini 3.7 Flash on LIBERO-PRO 16.7% → 71.7% |
| [Auriga](https://arxiv.org/abs/2611.01112) | More than twice the reference harness's RoboDojo success rate on the same model |
| [X-Harness](https://arxiv.org/abs/2611.34778) | Base policies improve by up to 42.8 points with no weight updates |
| [uni-robot-agent](/en/Embodied-Agent-Papers/#uni-robot-agent) | The same open model scores 10.38 points above its strongest comparison harness |

The direct implication: when comparing "which model makes a better RUA", the harness must be held fixed; otherwise the comparison is really between harnesses.

## 4.2 Spatial Targets Matter More than Low-Level Trajectories {#geometry}

[Embo-Harness](https://arxiv.org/abs/2611.31201) studies four components, namely prompting, planning, action execution, and tool use, and distills six empirical findings. It reaches 83.3% success on RoboLab-120, 26.2 percentage points above the strongest reported baseline, and succeeds in 15/20 zero-shot trials across four real-world tasks. Its controlled interventions show that the studied model depends more on accurate spatial target estimation than on explicitly generating low-level joints or trajectories.

This agrees with JustRUA (scene geometry helps most), K1 (largest gains on spatial tasks), and Fast-RUA (3D perception tools to lighten the computation burden): the RUA bottleneck lies less in "how to move" than in "where the target is".

## 4.3 Fewer Unnecessary Decisions, Essential Feedback Preserved {#fewer-decisions}

RUIBench's analysis finds that effective interfaces reduce unnecessary decisions while preserving essential feedback, with benefits shaped by agent behavior and physical uncertainty. Embo-Harness's recipe likewise prioritizes the model's native visual reasoning and tool use over handcrafted plans, skills, or action priors, and identifies effective choices for action representation, chunking, reasoning effort, visual observations, and short multi-action sequences.

PyRUA-Lean's code cells keep local checks and retries on the robot side, and JustRUA's early stopping splits a motion into interruptible segments; both cut the number of decisions without losing feedback.

## 4.4 Where the Studies Disagree {#open-disagreements}

The studies do not agree everywhere. At least three points deserve attention:

- **Thick or thin harness?** OpenRUA and HexaShell argue that general tools plus a strong model suffice and that heavy custom layers tend to overfit; Auriga and K1 argue that calibrated perception and execution guards are the key to closing the planning-execution gap. The two groups use different benchmarks and models, and there is no head-to-head comparison under identical conditions yet.
- **Should a VLA be involved?** X-Harness and GPT-6-Astra-JRT argue that VLMs and VLAs should divide the work; HexaShell, Auriga, and PyRUA-Lean reach high RoboDojo scores without any VLA. The answer may depend on how fine and how fast the required motions are.
- **Is experience reuse worth it?** JustRUA finds that experience reuse changes model behavior but is not a free lunch; the RoboDojo leaderboard started marking entries with asterisks because task-specific guides had entered their prompts (see [Section 6.2](#leaderboard-integrity)). The line between "reusable experience" and "benchmark-specific cheating" still needs a clearer definition.

# 5. Open Models and Post-Training {#post-training}

## 5.1 Why Move Beyond Closed Models {#why-open}

As of November 2026, strong RUAs depended almost entirely on closed frontier models such as GPT-6 Astra and Claude Fable 5.2. This creates three problems: the model itself cannot be improved through further training; inference latency is high, and [Fast-RUA](https://arxiv.org/abs/2612.06021) notes that a single task can stretch to tens of minutes; and local deployment is impossible.

Open models start from a low base. [Embodied Agent Arena](https://arxiv.org/abs/2610.00854) evaluates 10 VLM agents on 1,000 cases: closed-weight models lead all five domains of geometry, spatial reasoning, affordance, task planning, and manipulation, while open-weight models show useful spatial reasoning but substantially lower planning and manipulation success. [EmbodyAgent](https://arxiv.org/abs/2611.26196) likewise observes that out-of-the-box open VLMs fail completely at interactive tool contracts.

## 5.2 An Open Baseline Under a Unified Harness {#open-baselines}

[uni-robot-agent](https://arxiv.org/abs/2611.01560) is the first systematic open-model RUA baseline: without privileged inputs, an out-of-the-box Qwen3.8-Flash-Next reaches a RoboDojo Score of 31.39, above the published GPT-6 Astra-RoboProbe result of 28.97 and many VLA/WAM baselines, and is competitive on 19 real-world tasks. Analysis across model generations, families, and sizes links effective robot use to four general capabilities, and the authors suggest that future RUA training develop them jointly. The blog's [reading](/en/Embodied-Agent-Papers/#uni-robot-agent) has more detail.

## 5.3 SFT Plus Reinforcement Learning {#sft-rl}

The mainstream route first uses successful frontier-model trajectories for supervised fine-tuning, teaching a small model the harness interface, and then runs multi-turn reinforcement learning in simulation. The works differ mainly in credit assignment and training objectives:

| Work | Base model | Key design | Main result (self-reported) |
| :--- | :--- | :--- | :--- |
| [EmbodyAgent](https://arxiv.org/abs/2611.26196) | 9B open VLM | Black-box teacher data synthesis → SFT → online group-relative RL with a runtime-error penalty | LIBERO Spatial held-out states 0/100 → 14/100 (SFT) → 84/100 (RL) |
| [CaPtain](https://arxiv.org/abs/2610.40799) | Qwen3.5-4B | A physics critic reading privileged simulator state credits each request by its change in predicted success; removed at test time | Held-out LIBERO 73.8% (55.4% after SFT), LIBERO-PRO 78.5% |
| [AgenticRoboRL](https://arxiv.org/abs/2610.28589) | 9B planner | Harness-specific adapters connect different execution mechanisms to one RL pipeline | LIBERO-PRO 18.1% → 71.0% |
| [Fast-RUA](https://arxiv.org/abs/2612.06021) | Qwen | 3D perception tools + SFT on concise expert reasoning + simulated RL | Tool calls under 1 second; LIBERO 88.76% after 30 RL updates in about 10 hours |
| [PyRUA-Lean Coder](https://arxiv.org/abs/2610.01939) | 4B | GRPO on 45 LIBERO-PRO instances | Unseen instances 18.8% → 44.1%, above the Qwen3.5-27B base model |
| [Robo-Harness K1](https://arxiv.org/abs/2609.29389) | Qwen3.5-9B | Distillation from 107 successful frontier-model episodes | 44.2% on new initial states, versus 30.2% for OpenVLA trained on the same data |

Two details are worth remembering. Removing CaPtain's critic credit costs 7.1 points, showing that credit assignment, knowing which step was right in a long interactive episode, is key. EmbodyAgent finds that outcome-based RL on executable code induces a self-reinforcing runtime-error mode, which requires failure-category monitoring and sampling-side data curation.

## 5.4 Simulated RL Without a Harness {#rurl}

[PEAR](https://arxiv.org/abs/2611.18562) (Training Reasoning Models in Simulation to Natively Use Real Robots) goes further. Mirroring how frontier models acquire computer use, the model observes the environment, reasons in a chain of thought, and outputs the next end-effector pose, with no harness and no demonstrations. The authors build the Post-training Engine for Agentic Robotics (PEAR) and use robot-use reinforcement learning (RURL) to train a 27B open reasoning model at scale in simulation.

- After training on LIBERO and RoboDojo, it succeeds in 60% of trials on a real dual-arm robot, where the base model succeeds in none.
- LIBERO success rises from 1.6% to 74.4%, approaching GPT-6 Astra and GPT-6.1 Sol at maximum reasoning effort.
- The skills transfer to an unseen robot, to the real world, and to novel instructions.
- There is no measurable degradation on nine reasoning, coding, and vision benchmarks.

The authors conclude that robot-use reinforcement learning can become a regular component of foundation-model post-training. If this route holds, the RUA turns from an "external harness" into a native capability of the foundation model, as computer use is today.

# 6. Benchmarks and Evaluation {#benchmarks}

## 6.1 Main Benchmarks {#benchmark-list}

RUA papers still mostly use manipulation benchmarks designed for VLAs (LIBERO, LIBERO-PRO, RoboTwin 2.0, RoboCasa365, SimplerEnv, CaP-Bench), but several agent-oriented benchmarks have appeared:

| Benchmark | Scale | Characteristics |
| :--- | :--- | :--- |
| [RoboDojo](https://arxiv.org/abs/2607.04434) | 42 simulation tasks, 18 real-world tasks | Five dimensions: generalization, memory, precision, long horizon, open vocabulary; a separate Agent track |
| [RobotWorld](https://arxiv.org/abs/2610.10409) | 84 tasks | Manipulation, mobile manipulation, locomotion, driving, and aerial control, with interaction budgets and executable success checks |
| [Embodied Playground](https://arxiv.org/abs/2610.27039) | 410 task environments, curated EP-100 | Long-horizon tasks with independent checks of goal completion, rule compliance, and physical validity |
| [Embodied Agent Arena](https://arxiv.org/abs/2610.00854) | 1,000 cases | Five domains: geometry, spatial reasoning, affordance, task planning, manipulation; includes 168-case GeoProbe |
| [RUIBench](https://arxiv.org/abs/2611.31115) | 30 manipulation tasks, 5 suites | Compares action interfaces: world knowledge, in-context learning, discovery, dynamic interaction, contact-rich manipulation |

RobotWorld also observes that models have different strengths: Astra succeeds more often on spatial and constrained-contact goals, while Opus 5.5 succeeds more often on continuous-balance and timed-interaction goals.

## 6.2 Leaderboard Integrity and Evaluation Rules {#leaderboard-integrity}

RoboDojo is currently the main arena for RUAs, and the evolution of its leaderboard is telling. The official GPT-6 Astra direct-control baseline added on 2026-09-16 (submitted by the RoboDojo Team) scored only 28.97, and GPT-5.5 and DeepSeek V4.1 Flash were near zero. Agent submissions from other teams then climbed quickly, until an evaluation problem surfaced: some entries had added task-specific solution guides, checker tolerances, fixed target coordinates, and similar content to their prompts.

The organizers responded in two steps:

- **2026-11-14**: official Agent-track rules and standardized task prompts were published; existing entries that deviate from the new rules are marked with an asterisk and an explanation.
- **2026-11-28**: the many non-conforming submissions queued before the rules would still be evaluated, with more prominent asterisks; the Agent board offers "Separate" and "Mixed" views, only the Mixed view ranks starred entries, and these results are not fully compliant official Agent-track results.

Snapshot of the official page on 2026-12-09 (the Agent track is sorted by the average without the open-vocabulary dimension; Score / success rate):

| Category | Entry | Base model | Score / SR |
| :--- | :--- | :--- | :--- |
| Compliant Agent, 1st | WorldScape-R²SI (Agent + WAM) | GPT-6 Astra | 45.93 / 37.31% |
| Compliant Agent, 2nd | GPT-6 Astra official baseline | GPT-6 Astra | 27.63 / 20.36% |
| Highest starred | HexaShell* | GPT-6.2 Astra | 89.80 / 87.52% |
| Starred, 2nd | Mibot-RUA* | GPT-6 Astra | 83.95 / 79.33% |
| Starred, 3rd | PyRUA-REAL* | GPT-6 Astra | 81.42 / 76.75% |
| Highest non-agent | GigaBrain-0.8-WAM-Preview (WAM) | — | 50.91 / 43.52% |

The non-agent row uses the same "without open vocabulary" average as the Agent track; on the main board, averaged over all five dimensions, it scores 45.38 / 39.43%. The Fable 5.2 and Opus 5.5 agent results submitted by Anthropic on the main board (Scores 64.90 and 39.40) report only a total and are unranked.

Two cautions apply to this table. First, the top compliant entry and the top starred entry differ by more than forty points; the gap cannot be attributed entirely to the rules, but it is enough to show that scores obtained under different prompt conventions cannot be compared. Second, RoboDojo numbers self-reported in papers (HexaShell 69.9%, Auriga 57.7%, PyRUA-Lean 51.6%, JustRUA Score 50.3) may differ from leaderboard entries in evaluation date, task subset, and rule compliance, and should be cited separately.

## 6.3 How Fast Is Progress {#progress-rate}

[How Much Has Embodied AI Progressed?](https://arxiv.org/abs/2611.37509) borrows test linking from educational measurement to place 44 policies (VLAs, WAMs, and LLM agents) released between December 2022 and October 2026 on one Elo scale, using their results on LIBERO, SimplerEnv, RoboTwin 2.0, and RoboDojo: 212 test cases and 395,092 trials. Main findings:

- Today's best policy is about 18 times as capable as RT-1; policy capability doubled every 8.5 months on average, and since June 2026 the best policy has improved about ten times as fast as before.
- The difficulty of new benchmarks grows about 8.5-fold a year; the median RoboDojo task is about 1,200 times as difficult as LIBERO's.
- Benchmarks that were hard at release saturate 7 to 21 months later, and every benchmark except RoboDojo is already saturated. At the pace since June 2026, the best policy will saturate RoboDojo around September 2027.

"Since June 2026" covers exactly the period in which RUAs emerged. The authors suggest that the next benchmark focus on open-ended tasks in randomized scenes, which remain hard.

# 7. Open Problems {#open-problems}

## 7.1 Latency and Cost {#latency-cost}

An RUA may call a large model at every step, taking seconds each time, and Fast-RUA notes that a single task can stretch to tens of minutes; [GPT-6-Astra-JRT](/en/Embodied-Agent-Papers/#gpt-6-astra-jrt) records long-horizon tasks costing over a million tokens per episode on average. PyRUA-Lean's code cells, JustRUA's early stopping, and Fast-RUA's concise reasoning all reduce this overhead, but real-time control is still some way off. A more realistic division of labor may be RUA decisions at the scale of seconds and VLA or classical controllers at the scale of milliseconds.

## 7.2 Reliability and Verification {#reliability}

RobotWorld, Embodied Agent Arena, and RUIBench all point out that agents mistake unfinished tasks for completed ones. Most current harnesses verify whether an individual action finished, not whether the task was actually achieved. Task-level verification under partial observability and uncertain contact states may decide whether RUAs make it beyond benchmarks.

## 7.3 Safety and Permissions {#safety}

Isola notes in his essay that letting a cloud agent drive sensors and actuators requires user permission and may be vulnerable to attacks. Mistakes in software can be undone; actions in the physical world usually cannot. [Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) lists limited reaction time, mechanical limits, unpredictable environment changes, and irreversible consequences as the core challenges of physical agents compared with digital ones. Engineering measures such as an admission gateway (Auriga) and guarded motion primitives (CaPtain) are only a starting point.

## 7.4 From Single Tasks to Sustained Autonomy {#long-term-autonomy}

Almost all current evaluation consists of single-episode tasks. [Envisioning Agentic Robotics](https://arxiv.org/abs/2611.18359) proposes "Embodied System 2" (a foundation model plus an embodied harness) as the decision-making core of agentic robots and lays out a roadmap toward sustained autonomy: from executing individual primitives to filling a standing role. [Self-Improving Embodied Agents](https://arxiv.org/abs/2611.39809) proposes the EVA framework, in which an agent recursively improves in environments that grow more complex and closer to reality, eventually entering the real world and continuing to improve. Both are position papers, and their concrete paths remain to be validated.

# 8. Conclusion {#conclusion}

The core claim of RUAs is that most of what robot control requires (understanding instructions, spatial reasoning, writing code, recovering from failure) already exists in general large models, and what is missing is a suitable interface. Work in the second half of 2026 has largely confirmed the first half of that claim and shown the second half to be far more complicated than expected: the same model can shift by tens of points across harnesses, and on the same leaderboard compliant and non-compliant entries differ by more than forty points.

Three lines are worth watching next: whether harness design converges from empirical recipes into reusable interface standards; whether simulated RL on open models turns "robot use" into a native capability of foundation models; and whether evaluation moves from single-episode success rates to task-level verification and long-term reliability.

# References {#references}

1. Isola, P. "Robot-Use Agents." Blog post, 2026-09-07. [Link](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html)
2. Hu, H., et al. "VIA: Visual Interface Agent for Robot Control." arXiv:2607.11119, 2026. [Link](https://arxiv.org/abs/2607.11119)
3. Chen, T., et al. "RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies." arXiv:2607.04434, 2026. [Link](https://arxiv.org/abs/2607.04434)
4. Li, Z., et al. "Robo-Harness K1: Harnessing Robot-Use Agents via Perception Augmentation." arXiv:2609.29389, 2026. [Link](https://arxiv.org/abs/2609.29389)
5. Chu, Z., et al. "OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies." arXiv:2610.02459, 2026. [Link](https://arxiv.org/abs/2610.02459)
6. Si, R., et al. "Fewer Tokens, Better Action: GPT-6 Astra Robot Agents with 14% Higher Success Rate but 65% Fewer Tokens." arXiv:2610.01939, 2026. [Link](https://arxiv.org/abs/2610.01939)
7. Huang, H., et al. "Are Frontier VLM Agents Ready to Be Robot Generalists? An Empirical Study with the Embodied Agent Arena." arXiv:2610.00854, 2026. [Link](https://arxiv.org/abs/2610.00854)
8. Yang, Z., et al. "RobotWorld: Benchmarking Multimodal Agents for Robot Use Across Diverse Tasks and Embodiments." arXiv:2610.10409, 2026. [Link](https://arxiv.org/abs/2610.10409)
9. Qu, B., et al. "RoboHarness: Minimal Coding Harness, General Robot Agents." arXiv:2610.14018, 2026. [Link](https://arxiv.org/abs/2610.14018)
10. Qin, C., et al. "Towards Agentic Robots: Model, Data, Environment, and Harness." arXiv:2610.20442, 2026. [Link](https://arxiv.org/abs/2610.20442)
11. Gao, H., et al. "HexaShell: A Universal Harness for Robot Coding Agents in Simulation and the Real World." arXiv:2610.23479, 2026. [Link](https://arxiv.org/abs/2610.23479)
12. Chen, F., et al. "Embodied Playground: A Long-Horizon Agentic Robotics Benchmark for Physical, Strategic, and Spatial Reasoning." arXiv:2610.27039, 2026. [Link](https://arxiv.org/abs/2610.27039)
13. Liu, X., et al. "AgenticRoboRL: Bringing Coding-Agent Post-Training to Agentic Robotics." arXiv:2610.28589, 2026. [Link](https://arxiv.org/abs/2610.28589)
14. Fan, Y., et al. "CaPtain: Post-Training Open Robot-Use Agents with a Physics Critic." arXiv:2610.40799, 2026. [Link](https://arxiv.org/abs/2610.40799)
15. Wang, C., et al. "Auriga Technical Report: A Task-Agnostic Agent Harness for Zero-Shot Embodied Manipulation." arXiv:2611.01112, 2026. [Link](https://arxiv.org/abs/2611.01112)
16. Yuan, J., et al. "Democratizing Robot-Use Agents: A Unified Harness with Open Models." arXiv:2611.01560, 2026. [Link](https://arxiv.org/abs/2611.01560)
17. Wang, Z., et al. "JustRUA: A Controlled Study of GPT-6 Robot-Use Agents." arXiv:2611.16009, 2026. [Link](https://arxiv.org/abs/2611.16009)
18. Grid Robotics, et al. "Envisioning Agentic Robotics: A New Era of Robotic Systems." arXiv:2611.18359, 2026. [Link](https://arxiv.org/abs/2611.18359)
19. Tang, J., et al. "Training Reasoning Models in Simulation to Natively Use Real Robots." arXiv:2611.18562, 2026. [Link](https://arxiv.org/abs/2611.18562)
20. Dai, W., et al. "EmbodyAgent: Post-Training Embodied VLM Agents via Distillation, SFT, and RL." arXiv:2611.26196, 2026. [Link](https://arxiv.org/abs/2611.26196)
21. Chen, Y., et al. "RUIBench: What Makes a Good Robot-Use Interface?" arXiv:2611.31115, 2026. [Link](https://arxiv.org/abs/2611.31115)
22. Wu, X.-M., et al. "Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness." arXiv:2611.31201, 2026. [Link](https://arxiv.org/abs/2611.31201)
23. Lai, Y., et al. "Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents." arXiv:2611.34778, 2026. [Link](https://arxiv.org/abs/2611.34778)
24. Yang, G., et al. "How Much Has Embodied AI Progressed? A Meta-Analysis on Robot Manipulation Benchmarks vs. VLA, WAM, and LLM Agents." arXiv:2611.37509, 2026. [Link](https://arxiv.org/abs/2611.37509)
25. Dong, C., et al. "Self-Improving Embodied Agents: Making the Leap from Virtual to Real Worlds." arXiv:2611.39809, 2026. [Link](https://arxiv.org/abs/2611.39809)
26. Guo, Y., et al. "Fast-RUA: Post-Training a Real-Time Robot-Use Agent." arXiv:2612.06021, 2026. [Link](https://arxiv.org/abs/2612.06021)
27. RoboDojo Team. RoboDojo Leaderboard, snapshot 2026-12-09. [Link](https://robodojo-benchmark.com/leaderboard)
