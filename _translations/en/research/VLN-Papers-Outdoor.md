---
layout: post
lang: en
translation_id: vln-papers-outdoor
permalink: /en/VLN-Papers-Outdoor/
source_path: _posts/research/2026-01-06-VLN-Papers-Outdoor.md
source_url: /VLN-Papers-Outdoor/
source_revision_date: 2026-12-16
translation_updated: 2026-12-17
title: "VLN Papers: Outdoor Navigation"
date: 2026-12-17
translation_scope: complete
categories: research
comments: false
author: Tingde Liu
toc: true
toc_expand: 2
excerpt: "Twelve outdoor navigation readings covering city-scale request-to-arrival evaluation, kilometer-scale UAV instruction following, localization perturbations, alpine hiking, and a 430 km walking dataset, with separate protocols and deployment conditions."
---

> This companion to the [VLN survey](/en/VLN-Survey/) examines how robots combine maps, language, and vision to navigate city streets, sidewalks, and outdoor trails over long distances. It contains twelve readings: WayTrace, CausalNav, DA-Nav, CityWalker, UrbanNav, MOSU2, LM-Nav, Compass 1, ROAM, CityLoop, STEMFly, and Journey. Topics extend from map guidance and semantic retrieval to web-video learning, landmark grounding, drift recovery, traffic interaction, long-history backtracking, city-scale route closure, kilometer-scale aerial navigation, alpine hiking, and a 430 km walking dataset. MOSU is introduced as the predecessor of MOSU2, not counted separately. Compass 1 is a general indoor–outdoor navigation method; this collection emphasizes its outdoor deployment and persistent memory, without treating its aggregate score as an outdoor-only metric.
>
> Related collections cover [instruction following](/en/VLN-Papers/), [goal navigation](/en/VLN-Papers-Extended/), and [agentic navigation](/en/Agentic-Navigation-Papers/). Outdoor evaluations are recorded separately, including routes, localization errors, and human intervention conditions.
>
> [Journey](#journey) is the twelfth reading. The dataset aligns panoramas, video, GNSS, and IMU measurements along a 430.2 km walking route. Its benchmarks cover long-range localization, SLAM, and off-road generalization. It provides no language instructions or closed-loop navigation scores.

# Outdoor navigation evaluation records
{: id="outdoor-navigation-benchmarks"}

These records retain each paper's complete-system results, original benchmark names, and evaluation conditions. Success rates are not directly ranked against indoor VLN or unrelated outdoor benchmarks. Unreported metrics are marked “–”.

| Model | Year | Benchmark | Paradigm | Evaluation condition | SR ↑ | SPL ↑ |
|:---|:---:|:---|:---:|:---|:---:|:---:|
| [WayTrace](#waytrace) | 2026 | Zurich old-town long-range navigation (custom) | Trained | Perfect GNSS | 83.3 | – |
| [WayTrace](#waytrace) | 2026 | Zurich old-town long-range navigation (custom) | Trained | GNSS drift: 7 m RMS | 63.3 | – |

**Protocol:** Ten routes with three seeds each, giving 30 runs per condition. Success requires stopping within 5 m of the destination and keeping at least half of the in-road path of every crossing inside the crosswalk. The longest, 1.37 km real-robot task is a separate demonstration with two human language-instruction replacements, not part of these simulation SR values.

**Separate DA-Nav records.** These three settings are kept separate from WayTrace's Zurich benchmark. All use a **trained** method: Qwen2.5-VL-7B-Instruct is LoRA-fine-tuned on ReDA. Zero-shot sim-to-real transfer does not mean training-free navigation.

| Model | Benchmark / split | Evaluation condition | SR (%) ↑ | SPL ↑ |
|:---|:---|:---|---:|---:|
| [DA-Nav](#da-nav) | CARLA 0.9.15, seen + unseen towns | 239 closed-loop trajectories; Table II | 59.00 | 58.66 |
| [DA-Nav](#da-nav) | CARLA, unseen towns | Town 06 / 07 / 15; unseen-environment result in the abstract | 56.16 | – |
| [DA-Nav](#da-nav) | Real city streets + park | 5 routes over 100 m in each setting, 3 repeats each, 30 trials; Table V | 46.7 | – |

SPL retains the original table's scale. The mixed-town CSR of 98.15% is the **recovery success rate for drift events**, not task SR. The real-world single-maneuver SR of 83.3% and the humanoid demonstration exceeding 1.2 km are also excluded from this table. Baselines use public pretrained weights with adapted interfaces, whereas DA-Nav trains on ReDA; see the [detailed comparison conditions](#da-nav-results).

**Independent protocols for additional works—not a cross-paper ranking.**

| Work | Paradigm | Original evaluation and metric | Result | Comparison boundary |
|---|---|---|---|---|
| [CityWalker](#citywalker-results) | Trained: web-video pretraining + robot fine-tuning | Original Table 2, real-world task SR | 77.3% | Human takeover counts as failure; position-goal interface, not a language task |
| [UrbanNav](#urbannav-results) | Trained: web-video pretraining + robot fine-tuning | Original Table 2, language-landmark real-world SR | 83.3% | Adapted baseline interfaces; trial and route details are insufficient for ranking against DA-Nav |
| [MOSU2](#mosu2-results) | Pretrained modules; no joint fine-tuning for the new reasoning pipeline | Unweighted mean of SR across five interaction groups | 94.2% | Not pooled trial SR; mean decision latency 3.83 s; cloud calls required |
| [LM-Nav](#lm-nav-results) | No additional fine-tuning: frozen GPT-3, CLIP, ViNG | Original Table 1, Net Success for two sets of 10 queries | 80% in both sets | Environment mapped by human traversal first; the prose's 85% differs from the table |
| [Compass 1](#compass-1-results) | Trained: real and web videos jointly | Original Figure 7, four scenarios × eight tasks × ten repeats, 320 real trials | Overall SR 79.4%; outdoor Complex / Terrace / Street about 79% / 81% / 74% | Overall includes the indoor office; rounded scenario values, 80 trials each; odometry and remote GPU required, not comparable across custom benchmarks |
| [ROAM](#roam-results) | Trained: simulated RL policies and a pretrained VLM | Two field routes in the Alps, with autonomy measured by time | Zermatt 10.1 km (96.7%), Seealpsee 2.38 km (97.5%) | One run per route, with human intervention on both |
| [CityLoop](#cityloop-results) | Trained: 4-bit LoRA on Qwen3-VL-4B | Keypoint decision accuracy; full-route 2DGS success | Keypoint: 78.4% (no localization error), 59.0% (medium error); full route: 46.0%, 32.0% | Online map, 2DGS, and robot share an interface; 6/20 preliminary physical trials succeeded; map/trajectory data availability requires checking |
| [STEMFly](#stemfly-results) | Trained: UAV vision-language navigation | OpenUAV unseen-object / unseen-map splits under original and revised protocols | Original Test Unseen Object: SR +7.89 points, SPL +6.32 points, NE −9.25 m | Protocol versions reported separately; aerial results are not directly ranked against ground navigation |

MOSU's GND traversability ratio, CityWalker/UrbanNav offline trajectory errors, and LM-Nav planning success are not merged into task SR. See individual results for breakdowns, sensor dependencies, and evidence limits.

# Outdoor navigation paper readings
{: id="outdoor-navigation-readings"}

## 1. WayTrace (2026)
{: id="waytrace"}
———Connecting web maps to visual paths through language, rather than chasing noisy coordinates

📄 **Paper**: [arXiv:2611.05129](https://arxiv.org/abs/2611.05129) · [Project Page](https://way-trace.github.io)

### Key takeaways
{: id="精华"}

1. Long-range navigation separates into selecting the current local instruction and grounding it into a path in the current view; language connects the two levels.
2. GNSS provides route progress and approximate distance, while the camera determines path placement. Drift therefore mainly affects instruction-switch timing rather than directly shifting a path into a road or off a riverbank.
3. Trace prediction first selects the endpoint's branch, then generates a path to it. Deployment retains language decoding for the endpoint but uses a small regression head to output all path points at once.
4. Scalable training needs different instruction–path pairs for the same scene, including branches the pedestrian never took, so the model cannot simply ignore language and guess the most common route.
5. Slow semantic planning runs asynchronously with fast obstacle avoidance. This supports continuous movement despite roughly 3 s of upper-level response latency, but instruction-switch errors and traffic reactions still limit long-range reliability.

---

### 1. Background and problem
{: id="1-研究背景问题"}

Web maps already provide walking routes for most cities. Directly tracking GNSS waypoints, however, turns meter-scale localization errors into incorrect motion targets, and coordinates do not express requirements such as following sidewalks or using crosswalks. Existing VLN models can struggle even with individual outdoor instructions; errors accumulate over routes spanning hundreds of meters to kilometers. WayTrace therefore separates selecting an instruction from executing it: maps provide global routing, and vision grounds local motion.

---

### 2. Method and innovations
{: id="2-主要方法创新点"}

<div align="center">
  <img src="/images/vln/WayTrace-architecture.webp" alt="WayTrace connects web maps, language instructions, visual paths, and robot motion" width="100%" loading="lazy" decoding="async" style="aspect-ratio:1446/915" />
<figcaption>Figure 2: A map supplies the route, a remote orchestrator selects atomic language instructions, an onboard trace predictor outputs an image-space path, and an RL policy follows the depth-lifted 3D path. The three loops run asynchronously.</figcaption>
</div>

**Framework.** Route/instruction orchestration determines what to do next and when to switch. A language-conditioned trace predictor draws the instruction's path in the current image. An RL policy tracks it using the latest depth and avoids obstacles. Language interfaces between high and low levels, while the 2D image trace connects visual understanding to embodied control.

**① Route and orchestrator: maps select the action; cameras determine its timing.** Inputs include the destination, nearby route instructions and distances, a roughly 50 m-wide heading-up satellite view, current and past camera observations over 15 m, and the current instruction. Real deployment resolves destinations with Google Places API, obtains walking routes with Google Routes API, then replans over OpenStreetMap's pedestrian network to include sidewalks and annotated crossings. Simulation uses preconstructed directions matching the style of web maps.

An unfine-tuned Qwen3.8-Flash-Next receives a request every 2 s and outputs a reason plus an atomic instruction such as “turn left at the intersection” or “cross the road.” Atomic instructions specify locally groundable actions, not exact travel distances. GNSS projected onto the route identifies the current step and estimates distance; the local trace does not track that coordinate. Robot-side rules reject premature crossings, check arrival instructions, and expire outdated commands. Crossings progress through “turn onto the crosswalk → cross → leave the crosswalk and enter the next segment,” rather than retaining a directional turning command throughout.

```mermaid
graph TD
    A["Web-map route + noisy GNSS"] --> B["Identify next action and approximate distance"]
    B --> C["Orchestrator uses recent views to time the switch"]
    D["Current and past views + traveled path"] --> C
    C --> E["Atomic instruction: turn left at the next intersection"]
    E --> F["Trace predictor selects the left path in the image"]
    D --> F
    F --> G["Depth lifting to 3D + RL tracking and avoidance"]
```

This reader-oriented diagram highlights the division of labor. Even if GNSS places the robot on the road beside the sidewalk, the low-level model can still draw a sidewalk path from the image if the route step remains correct. If localization error triggers an early turn, however, the wrong intersection may still be taken. The system reduces, rather than eliminates, localization dependence.

**② Trace predictor: choose the branch before filling in the path.** Inputs are the current RGB image, five historical images sampled every 1.8 m, an odometry-based bird's-eye view of the traveled path, and the current instruction. History covers about 9 m and indicates how much of a turn has already been completed, preventing repeated left turns every time the instruction is reread.

Initialized from RynnBrain-9B, the model encodes images and language, predicts an endpoint in normalized image coordinates, then predicts 10 2D path points ending there. The endpoint is where the instruction-conditioned path leaves the view or becomes fully occluded, not necessarily the final task destination:

$$
p_\theta(\tau\mid x,c)=p_\theta(g\mid x,c)\,p_\theta(\tau\mid g,x,c).
$$

Here $x$ is visual and travel history, $c$ the instruction, $g$ the endpoint, and $\tau$ the trace. Selecting an endpoint first constrains branch choice and reduces averaging between diverging paths.

> **Illustrative example, not an experimental result:** Suppose the left and right branches end at $(0.2,0.2)$ and $(0.8,0.2)$, with a divider between them. A model averaging both routes might aim at $(0.5,0.2)$. Choosing the left endpoint from “take the left fork” before connecting the path separates branch selection from path construction.

**③ From two-stage training to single-call deployment.** The two-stage version receives one epoch of LoRA supervised fine-tuning on about 1.19 million samples. Autoregressive cross-entropy trains the endpoint and trace, with the reference endpoint provided during trace training. To reduce onboard latency, the deployment version autoregressively generates only about 15 endpoint tokens. A LayerNorm, two linear layers, and GELU read the hidden state at the endpoint's end and regress 20 numbers—10 2D points—with sigmoid normalization. This avoids decoding roughly 140 trace tokens individually.

Its training objective is:

$$
\mathcal L=\frac{1}{N}\sum_{i=1}^{N}\lVert\hat u_i-u_i\rVert_1
+2\lVert\hat u_N-g\rVert_1
+0.5\mathcal L_{\mathrm{CE}},\qquad N=10.
$$

The terms supervise all path points, strengthen terminal-point consistency, and supervise endpoint tokens. The appendix specifies 250,000 samples drawn proportionally from the full dataset. For 30% of samples, the regression head trains on model-predicted endpoints with endpoint cross-entropy masked, making it tolerant of imperfect endpoints. The final temporal trace model uses supervised fine-tuning; the single-image teacher uses supervised fine-tuning and GRPO. These recipes should not be conflated.

**④ Automatic annotation: learn both the traveled route and alternatives in the same view.**

<div align="center">
  <img src="/images/vln/WayTrace-training-data.webp" alt="Reconstructed walking traces and intent-conditioned traces form the training data" width="100%" loading="lazy" decoding="async" style="aspect-ratio:1446/776" />
<figcaption>Figure 3: The upper branch reconstructs traces from actual walks and annotates instructions. The lower branch trains a teacher from limited manual labels, generates different traces for different instructions in one image, and propagates them to later frames with real history.</figcaption>
</div>

Intent-conditioned traces give different paths for different commands in the same image. Projecting only the pedestrian's future motion back into the image normally provides one path per view, allowing the model to guess from scenery and ignore the instruction.

| Dimension | Reconstructed walking data only | With intent-conditioned traces |
|---|---|---|
| Supervision for one image | Only the pedestrian's actual path | Different instructions and paths for visible branches and selected landmarks |
| Learning signal | Scene appearance is tied to the observed route | Instructions must disambiguate routes within the same scene |

**Actual-walk branch.** The raw pool contains 51,907 Mapillary sequences from 182 cities and regions. VGGT-Ω recovers camera poses and geometry from short sequences; GNSS trajectory length sets scale. Future ground positions beneath the camera are projected into the current image. A VLM generates a trace description plus four rewrites, and another VLM check retains consistent instruction–trace pairs. This yields 26,740 clips and approximately 288,000 samples.

**Intent-conditioned branch.** A single-image teacher is trained using the NaviTrace training split plus about 1,900 manually drawn traces on 605 Mapillary images. Anchor views are sampled at intersections, crossings, and paths. A VLM generates instructions for visible branches and uniquely identifiable landmarks; the teacher draws a trace for each. 3D reconstruction propagates these traces to subsequent frames, adding genuine history to single-image labels. About 106,000 anchor images yield 863,000 samples.

Together with manual and NaviTrace base samples, the final dataset contains **1,190,594 samples**, including 3,950 base samples repeated ten times during training. Test sequences are excluded from every training source. Scale comes from reconstruction, teacher annotation, and propagation, not an equally large collection of robot demonstrations.

**⑤ 3D lifting and RL execution: traces guide motion; fresh depth handles the body and obstacles.** Given the 2D trace, depth, odometry, and robot velocity, the system lifts points to 3D and anchors them in odometry coordinates. It retains the prefix lying on observed traversable ground and supplies a tracking target 4.5 m ahead along the path to an RL navigation policy. This policy learns depth-based local point-goal navigation and avoidance in simulation, updating velocity commands at 5 Hz; real deployment uses a retrained version.

One orchestrator call takes about 1.3 s and onboard trace prediction about 1.5 s. The controller follows the previous path while waiting. A new trace is requested after a new instruction, 3 m of travel, completion of 40% of the current path, or more than 5 s since the previous request. Once the final arrival instruction is active, the robot stops within 1.5 m of the trace goal. Thus map/history select an instruction, vision generates a trace, depth/odometry update the local target, and RL executes continuously—not by waiting for an entire model pipeline before each movement.

---

### 3. Results and findings
{: id="3-核心结果发现"}

**Long-range closed loop.** In Isaac Sim 5.0, the authors reconstruct about 0.91 km² of Zurich's old town, with ten routes spanning 152–864 m and three seeds per condition, totaling 30 trials. Success requires stopping within 5 m of the destination and keeping at least half of each crossing's in-road path in the crosswalk. SR therefore includes a crossing-compliance condition.

| Method | SR with perfect GNSS | SR with 7 m RMS drift |
|---|---:|---:|
| CityWalker + this paper's RL controller | 36.7% | 23.3% |
| VAMOS + this paper's RL controller | 63.3% | 10.0% |
| WayTrace | **83.3%** | **63.3%** |

With their originally released controllers, CityWalker, VAMOS, and OmniVLA achieve 20.0%, 13.3%, and 0%. Even with individually tuned oracle instructions, TIC-VLA, Foresight, and VENTURA reach only 6.7%, 3.3%, and 6.7%. Replacing WayTrace's high level with an oracle while keeping trace prediction and RL unchanged raises SR to 90.0%, implicating both high-level decisions and local execution in remaining failures.

<div align="center">
  <img src="/images/vln/WayTrace-gnss-robustness.webp" alt="Success and violation rates under GNSS drift" width="100%" loading="lazy" decoding="async" style="aspect-ratio:1446/409" />
<figcaption>Figure 5: With the same RL controller, WayTrace degrades more gradually under GNSS drift. Crosswalk violation rates stay below 6% and the fraction of travel on the road below 1% across noise conditions, though instruction-switch errors still affect success.</figcaption>
</div>

**Local traces and ablations.** On manually annotated Human-Test—332 images, 953 traces—WayTrace obtains a NaviTrace score of 83.2 versus a best baseline of 57.0, and 97.9% turn-side accuracy. NaviTrace combines path matching, endpoint error, and semantic-ground penalties; it is not task SR. On 50 single-instruction episodes with three seeds each, history raises closed-loop SR from 74.7% to 94.7% and reduces repeated turns after completing a turn from 56.0% to 9.3%. Adding 863,000 intent-conditioned samples raises the data-ablation NaviTrace score from 79.33 to 83.32. Open-loop tables mainly use the two-stage model; closed-loop tests use the single-call version, which also scores about 83.2 on Human-Test.

**Real robot.** A Unitree B2W uses a ZED X depth camera and LiDAR-inertial odometry fused with GNSS. Trace prediction runs on Jetson AGX Thor, the RL controller on Jetson AGX Orin, and the high-level model remotely on four H100s.

| Real-world task | Planned route length | Mean speed | Human instruction interventions counted by the authors |
|---|---:|---:|---:|
| Starbucks | 426 m | 1.12 m/s | 0 |
| Snipes | 248 m | 1.01 m/s | 0 |
| Dieci | 312 m | 1.11 m/s | 0 |
| Mendokoro | 1,368 m | 1.19 m/s | 2 |

Both interventions on the longest route replaced a persistent turning instruction with a straight-ahead instruction, without teleoperation. The authors report 97.2% of distance traveled without intervention. On Starbucks, an operator also briefly stopped the robot to check an approaching tram; because no instruction or trace changed, the authors did not count this as an intervention. That route also included entering the road early and subsequently joining the crosswalk. “0” therefore does not mean no traffic supervision or strict compliance throughout.

<div align="center">
  <img src="/images/vln/WayTrace-real-world.webp" alt="Real routes, visual traces, and human instruction replacements on the longest task" width="100%" loading="lazy" decoding="async" style="aspect-ratio:1446/952" />
<figcaption>Figure 6: Snipes, Dieci, and the 1.37 km Mendokoro deployments span crowded streets, bridges, and campus routes. Two human language-instruction replacements are marked on the longest task.</figcaption>
</div>

**Language-interface extensions.** Simulation demonstrates rerouting after a closure or missed turn and a 127 m route specified by six human landmark directions. The latter uses neither maps nor GNSS, but adds odometry rules and a 0.6 m/s speed limit; it does not establish GNSS independence for the whole long-range system. Replay of 957 logged decisions yields a 5.1% critical-error rate for the default high-level model and 3.2% for a stronger model at three to five times the latency. These are replay decisions, not full closed-loop task results with the stronger model.

---

### 4. Limitations
{: id="4-局限性"}

The high level still depends on remote connectivity, GNSS-based progress, and heuristics, and may issue premature, late, or repeated actions. Roughly 3 s of serial semantic latency, limited forward view, and short history affect narrow intersections and extended maneuvers; red-light stopping and approaching-tram reactions remain unsupported. Evaluation covers one static simulated city without traffic or pedestrians and four real demonstrations without comparative baselines. Success even permits roughly half of an individual crossing's in-road path to fall outside the crosswalk, so the results do not establish general urban traffic safety or unsupervised kilometer-scale deployment.

---

## 2. CausalNav (2026)
{: id="causalnav"}
———First Scene Graph-based Semantic Navigation for Dynamic Outdoor Environments

📄 **Paper**: [arXiv:2601.01872](https://arxiv.org/abs/2601.01872) · 🏛️ **IEEE RA-L**

### Key takeaways
{: id="causalnav-精华-12"}

CausalNav combines a multilevel scene graph, the Embodied Graph, with RAG for long-range semantic navigation supporting open-vocabulary queries—a useful “graph as knowledge base” design. Its hierarchy, from fine-grained objects to buildings and clusters, unifies semantic representation and retrieval across spatial scales. Spatial-Temporal Corridor filtering distinguishes static, quasi-static, and dynamic obstacles without additional annotations. A local open-source LLM replaces commercial APIs for hierarchical retrieval, enabling semantic reasoning without cloud dependence.

---

### 1. Background and problem
{: id="1-研究背景问题-11"}

Large-scale outdoor semantic navigation faces open-vocabulary understanding, adaptation to moving pedestrians and vehicles, and long-term stability. Existing VLN research largely targets static indoor scenes and relies on accurate maps or large training sets; robust long-range execution in real outdoor dynamics remains insufficiently validated.

---

### 2. Method and innovations
{: id="2-主要方法创新点-9"}

<div align="center">
  <img src="/images/vln/CausalNav-overview.webp" width="100%" loading="lazy" decoding="async" style="aspect-ratio:715/565" alt="CausalNav overall workflow" />
<figcaption>CausalNav integrates semantic reasoning, adaptation to dynamic environments, and Embodied Graph planning.</figcaption>
</div>

The framework comprises three modules.

**Module 1: Open-vocabulary target tracking and ego-motion estimation.** YOLO-World extracts open-vocabulary 2D boxes and segmentation masks from RGB, and ByteTrack performs multi-object tracking. LiDAR associates detections with 3D space to recover object poses $$^w\mathbf{T}_{obj}$$. FAST-LIO2 LiDAR–IMU odometry estimates ego-motion for localization and coordinate transformations.

**Module 2: Dynamic-object filtering and Embodied Graph construction.**

<div align="center">
  <img src="/images/vln/CausalNav-architecture.webp" width="100%" loading="lazy" decoding="async" style="aspect-ratio:1446/699" alt="CausalNav three-module architecture" />
<figcaption>Tracking and ego-motion estimation → dynamic filtering and graph construction → graph updates and natural-language navigation.</figcaption>
</div>

- **Spatial-temporal corridor filtering:** Each object's history becomes a corridor $$\mathcal{T} = \{^w\mathbf{T}^n_{obj}, \text{3DBBox}_i, t_i\}_{i=1}^n$$. Displacement exceeding a threshold within $k$ steps identifies a dynamic object, which is removed to prevent motion-induced false graph nodes.
- **Hierarchical Embodied Graph:** Building nodes $\nu_i^{build}$ come from offline maps and object nodes $\nu_i^{obj}$ from live perception. LLM-guided spatial-semantic clustering forms object (Level $L-1$), building/place (Level $L$), and clustering-node abstractions. Every ego-motion interval exceeding distance $d$ adds a robot node $\nu_i^l$ to record the traveled route.
- **RAG semantic retrieval:** Hierarchical LLM scoring combines spatial similarity $\kappa^{spatial}$ with semantic similarity $\kappa^{semantic}$ to select the best-matching node path, level by level, for open-vocabulary localization.

**Module 3: Dynamic graph updates and natural-language navigation.**

<div align="center">
  <img src="/images/vln/CausalNav-embodied-graph.webp" width="100%" loading="lazy" decoding="async" style="aspect-ratio:715/610" alt="Embodied Graph in simulation" />
<figcaption>The simulated Embodied Graph combines coarse building nodes with fine-grained objects such as hydrants and mailboxes.</figcaption>
</div>

- **Global planning:** Parse instructions, retrieve the Embodied Graph with RAG to infer the goal, and prioritize Dijkstra shortest paths over historical routes. If unreachable, offline maps or Google Maps provide coarse routes as waypoints $\mathcal{W} = \{w_1, w_2, \ldots, w_n\}$.
- **Local planning:** RH-Map builds a dynamic local map, Informed-RRT* initializes a trajectory, and NMPC-CBF—Nonlinear Model Predictive Control with Control Barrier Function—tracks it while avoiding moving pedestrians and vehicles.

---

### 3. Results and findings
{: id="3-核心结果发现-10"}

<div align="center">
  <img src="/images/vln/CausalNav-real-world-results.webp" width="100%" loading="lazy" decoding="async" style="aspect-ratio:709/997" alt="Short- and long-range real-world navigation" />
<figcaption>Real-world navigation at two scales: a 130 m object-level instruction and a 512 m building-level instruction.</figcaption>
</div>

**Simulation, compared with ViNT, NoMaD, GNM, and CityWalker:**
- Small tasks: SR 100%, SPL 88.9%, CC 0.2, best among compared methods.
- Medium tasks: SR 92%, SPL 82.2%.
- Large tasks: SR 80%, SPL 66.0%, CC 1.2, TL 141.82 m.

**Real world:**
- At 130 m, ViNT and CausalNav succeed; the others fail.
- At 512 m, only CausalNav succeeds; the others fail through collisions.
- CityWalker degrades substantially from simulation and is sensitive to lighting changes and dynamic obstacles.

**Ablations:**
- Dynamic graph updates raise SR from 78% to 90% and SPL from 54.7% to 80.1%.
- Best hyperparameters: $\alpha=\beta=0.5$, $\gamma=1.5$, balancing space and semantics.
- Runtime: 105 ms/cycle, approximately 10 Hz, with only 11% more overhead than NoMaD.

---

### 4. Limitations
{: id="4-局限性-10"}

Robustness under extreme lighting and weather needs improvement. Long-term graph compression and forgetting are not yet mature, risking graph growth and retrieval degradation over very long operation.

## 3. DA-Nav (2026)
{: id="da-nav"}
———Grounding map directions in image grids and learning recovery from deliberately induced drift

📄 **Paper**: [arXiv:2607.11638v2](https://arxiv.org/abs/2607.11638v2)

### Key takeaways
{: id="da-nav-takeaways"}

1. Urban navigation need not make a large model regress 3D coordinates directly. Selecting image-grid locations before geometric projection and control separates visual decisions from physical execution.
2. Learning correct demonstrations does not imply recovery ability. ReDA deliberately induces drift and retains recovery episodes, exposing the policy to states outside ideal trajectories.
3. “Drift? → normal or corrective action → six grid points” is a supervised decision decomposition, not a separate general model performing unconstrained reasoning.
4. Drift frequency and recovery success must be distinguished: a policy that rarely drifts but fails whenever it does may be less reliable than one that recovers effectively.
5. Transfer to quadruped and humanoid platforms is demonstrated, but real closed-loop SR is 46.7%; a kilometer-scale showcase cannot replace multi-route statistics or unsupervised-safety evidence.

---

### 1. Background and problem
{: id="da-nav-background"}

Commercial maps offer sparse human-oriented directions, not local robot trajectories. Direct continuous 3D waypoint regression by a VLM can mismatch spatial reasoning and action representation. Small long-range errors also place robots outside expert demonstrations, where policies trained only on perfect trajectories may not know how to recover. DA-Nav changes both representation and data: discrete image grids describe paths, and drift-recovery samples teach correction.

---

### 2. Method and innovations
{: id="da-nav-method"}

<div align="center">
  <img src="/images/vln/DA-Nav-architecture.webp" width="100%" alt="DA-Nav architecture" />
<figcaption>Original Figure 2: Visual history and directional instructions enter Qwen2.5-VL-7B, which outputs drift status, an action, and an image-grid trajectory. The vision encoder and base weights are frozen; LoRA adapts the model.</figcaption>
</div>

**Framework.** A direction interface, structured VLM policy, image-to-body geometric projection, and farthest-point controller work together. ReDA supplies normal and recovery supervision. Commercial maps guide globally; the model selects where to go in the image; geometry converts that to a local physical target; the controller outputs linear and angular velocities.

**① Input interface: discrete directions, not the full map.** Each step receives five egocentric RGB frames—the current one plus four previous frames—and one of `FORWARD / TURN LEFT / TURN RIGHT / STOP`. A phone asynchronously parses commercial directions such as “turn left in 30 meters” into this discrete instruction. The paper does not fully specify distance-to-command switching thresholds; the policy should not be described as directly reading maps, GNSS coordinates, or full-route text.

**② Image grid: select pixels before geometric grounding.** Valid rows are 13–23 and columns 0–28, excluding sky and distant background and retaining $11\times29=319$ candidate cells ahead. Six grid positions sampled at 2 Hz represent the next 3 s. These are image locations, not six forward/turn commands.

<div align="center">
  <img src="/images/vln/DA-Nav-spatial-grounding.webp" width="100%" alt="Discrete image locations projected into the robot frame" />
<figcaption>Original Figure 3: Predicted RGB grid locations become continuous targets in the robot's local body frame through geometric projection.</figcaption>
</div>

> **Interface example, not an actual prediction:** `(22,14) → (20,14) → (18,15) → …` selects successive image locations, not 22 meters forward and 14 meters sideways. A cell's ground distance changes with depth, so camera calibration and depth or a ground-plane assumption are needed for metric waypoints.

“Valid grid” only restricts output locations; it does not mean every cell has passed obstacle checks or is certified traversable.

**③ ReDA: induce drift, retain correct recovery.** CARLA provides 2,102 trajectories in 126 scenes, about **286,000 temporal samples**: 158,000 expert-navigation frames and 128,000 recovery frames. Collection has three states:

| State | Collection process | Used for training? |
|---|---|---|
| Stable | Track the expert route | Retain normal demonstrations |
| Drifting | Inject steering perturbations to leave the route | Discard unstable perturbed motion |
| Recovering | Activate recovery at lateral error 0.35 m; adapt lookahead to lateral error | Retain corrective demonstrations |

Directions are synthesized from turning and motion states. Drift labels come from the collection state machine; corrective actions depend on lateral-error direction. Future expert 3D waypoints are cubic-spline smoothed, camera-projected, and grid-discretized. This is neither unlabeled trial and error nor online DAgger: recovery examples are generated during simulation collection.

**④ Structured CoT: detect drift, select an action, output a trajectory.** Qwen2.5-VL-7B-Instruct encodes visual history, maps it through a lightweight adapter into language embeddings, and combines it with the direction. The prompt specifies the grid and output order:

- **State:** `Yes / No` for deviation from the reference route.
- **Action:** `FORWARD / TURN LEFT / TURN RIGHT / CORRECT LEFT / CORRECT RIGHT / STOP`.
- **Trajectory:** six image-grid points.

Correction differs from a route turn: a forward instruction may require a left correction first. The collection system supplies state labels in training; deployment predicts them from vision and language, without ground-truth lateral error as policy input.

> **Example:** The map says forward, but the robot has drifted right. An appropriate output is “Drift: Yes; Action: CORRECT LEFT; Trajectory: return gradually to the corridor ahead.” Forward-only labels without recovery examples can perpetuate the wrong heading; trajectories without intermediate state supervision may not reliably distinguish turning from correcting.

**Training objective.** Denote the state, action, and grid sequence by $Y_t$ and visual/instruction context by $C_t$:

$$
\pi_\theta(Y_t\mid C_t)=\prod_{j=1}^{\lvert Y_t\rvert}p_\theta(y_t^{(j)}\mid y_t^{(<j)},C_t).
$$

The standard next-token cross-entropy expands to:

$$
\mathcal L_{\mathrm{NTP}}=-\sum_t\sum_{j=1}^{\lvert Y_t\rvert}\log p_\theta(y_t^{(j)}\mid y_t^{(<j)},C_t).
$$

The latter merely expands the stated next-token objective; it is not an additional proposed loss. Attention modules use LoRA while the vision encoder and base LLM remain frozen. No separate collision loss, RL optimization, or output-segment weights are reported, nor detailed learning rates, LoRA rank, or training epochs.

**⑤ Projection: an RGB policy does not make the entire system depth-free.** Reliable depth is combined with intrinsics and local depth statistics to project targets into body coordinates. Otherwise the system falls back to inverse perspective mapping (IPM) under a flat-ground assumption. RGB policy input therefore does not eliminate depth or geometric assumptions throughout execution; sloped and uneven terrain require separate validation.

**⑥ Farthest-point control: follow the final predicted target, not every intermediate point.** To reduce autoregressive delay and jitter, the controller selects the last waypoint and computes a bounded angular velocity:

$$
\omega_z=\operatorname{clip}\!\left(k_{\mathrm{steer}}\operatorname{atan2}(y_{\mathrm{target}},x_{\mathrm{target}}),-\omega_{\max},\omega_{\max}\right).
$$

Clipping is equivalent to the original saturation operator. Linear speed is normal for small angular velocity and reduced above a threshold: sharper turns mean slower travel. This reduces short-term dense-tracking fluctuations, but does not guarantee collision-free traversal of the full predicted trace.

Execution is **phone direction + five RGB frames → drift/action → six image-grid points → depth/IPM projection → farthest-point tracking → linear/angular velocity**. Inference runs on a remote RTX 4090, not entirely onboard. Explicit end-to-end latency and closed-loop frequency are not reported.

---

### 3. Results and findings
{: id="da-nav-results"}

**① Full simulation: 59.00% mixes towns; 56.16% is the abstract's unseen-town result.** CARLA 0.9.15 uses Town 01–05 and 10HD for training/in-domain testing, and Town 06, 07, and 15 for zero-shot generalization, with dynamic vehicles, pedestrians, randomized weather, and lighting. Table II combines seen and unseen towns over **239 closed-loop trajectories**:

| Method | SR (%) ↑ | RC (%) ↑ | SPL ↑ | DF ↓ | CSR (%) ↑ |
|---|---:|---:|---:|---:|---:|
| CityWalker | 38.08 | 70.79 | 37.48 | 2.96 | 30.73 |
| ViNT | 51.88 | 74.44 | 51.33 | 1.25 | 23.54 |
| NaVid | 20.50 | 66.33 | 20.50 | 0.61 | 4.89 |
| NaVILA | 22.59 | 79.49 | 22.59 | 0.39 | 4.90 |
| Zero-shot Qwen2.5-VL | 11.30 | 43.21 | 11.30 | 3.42 | 42.76 |
| **DA-Nav** | **59.00** | **77.82** | **58.66** | **1.85** | **98.15** |

SPL retains the original scale. SR exceeds ViNT by **7.12 percentage points**, but RC is not the highest and DF not the lowest; overall strength does not mean leading every metric.

**Comparison conditions.** DA-Nav trains on CARLA ReDA; baselines use their public pretrained weights without environment-specific fine-tuning. ViNT receives a goal image 5 m ahead, CityWalker sparse waypoints, and NaVid/NaVILA common visual histories with low-level proportional control and visually recognized semantic stopping targets. Zero-shot Qwen2.5-VL replaces the policy within the same framework. These are interface-adapted system comparisons, not backbone comparisons with identical training and route priors.

<div align="center">
  <img src="/images/vln/DA-Nav-town-evaluation.webp" width="100%" alt="Navigation and drift recovery by CARLA town" />
<figcaption>Original Figure 5: Per-town navigation and recovery results. The mixed set of 239 trajectories must not be presented as exclusively unseen-scene evaluation.</figcaption>
</div>

**② CSR is recovery success, not task success.** DF counts new drift events per 100 m: an event begins when lateral error first crosses the safe threshold, rather than counting every subsequent drifting frame. CSR is the fraction of those events returning below the threshold without collision. Its denominator is events, not tasks.

> **Metric example:** Over 1,000 m, 20 drifts and 18 collision-free recoveries give DF = 2/100 m and CSR = 90%. Wrong turns or failed stopping can still ruin the route; task SR cannot be inferred from CSR.

**③ Both recovery data and structured reasoning contribute.** On the same 239 trajectories:

| Variant | SR (%) ↑ | RC (%) ↑ | SPL ↑ | DF ↓ | CSR (%) ↑ |
|---|---:|---:|---:|---:|---:|
| Without recovery data | 29.71 | 62.01 | 29.68 | 1.31 | 15.46 |
| Without CoT reasoning prompt | 38.91 | 68.37 | 38.91 | 4.30 | 50.11 |
| Full DA-Nav | 59.00 | 77.82 | 58.66 | 1.85 | 98.15 |

Removing recovery data lowers DF but collapses CSR from 98.15% to 15.46%: fewer drifts do not imply better recovery. Direct spatial prediction without CoT reduces SR by 20.09 points. However, removing recovery samples also reduces dataset size; no equal-size replacement ablation isolates semantic content from data volume.

**④ Real deployment: single maneuvers, complete routes, and kilometer-scale demonstrations are distinct evidence.** A forward RealSense D455, phone navigation, and remote RTX 4090 support Unitree Go2 and Leju Kuavo-V without real-world fine-tuning.

- **Single-maneuver evaluation, called open-loop in the paper:** 36 intersections, 12 each for forward/left/right, one run each. DA-Nav scores 100%, 75%, and 75%, averaging **83.3%**, versus CityWalker 75% and ViNT 58.3%. This is not long-route SR.
- **Complete closed-loop evaluation:** Five urban and five park routes, each over 100 m with at least one turn, repeated three times: 30 trials per method, as in Table V.

| Method | Urban SR (15 trials) | Park SR (15 trials) | Overall SR (30 trials) | Overall RC |
|---|---:|---:|---:|---:|
| CityWalker | 20.0% | 26.7% | 23.3% | 53.3% |
| ViNT | 13.3% | 20.0% | 16.7% | 49.0% |
| DA-Nav | **40.0%** | **53.3%** | **46.7%** | **76.3%** |

<div align="center">
  <img src="/images/vln/DA-Nav-real-world-comparison.webp" width="100%" alt="Real urban and park routes for DA-Nav, ViNT, and CityWalker" />
<figcaption>Original Figure 4: Closed-loop urban and park trajectories. Red crosses indicate collisions; quantitative SR comes from Table V's 30 trials.</figcaption>
</div>

- **Cross-platform long-range demonstration:** The same pretrained policy transfers to Leju Kuavo-V without embodiment-specific fine-tuning for an outdoor goal-navigation run exceeding **1.2 km**. Independent repeated-trial statistics and complete intervention logs are not provided, so this does not establish universally successful unsupervised kilometer-scale navigation.

<div align="center">
  <img src="/images/vln/DA-Nav-humanoid-deployment.webp" width="100%" alt="Leju Kuavo-V deployment in urban and park environments" />
<figcaption>Original Figure 8: Zero-shot humanoid deployment with a reported route over 1.2 km. This demonstration is distinct from the 30-trial closed-loop evaluation.</figcaption>
</div>

---

### 4. Limitations
{: id="da-nav-limitations"}

Commercial maps, phone localization/direction updates, remote inference, and reliable depth or flat-ground projection remain necessary. Network latency, GNSS errors, and uneven terrain are not fully quantified. Only 30 long-route real trials are reported, with 46.7% overall SR, and success criteria/interventions on the kilometer-scale demonstration are insufficiently detailed. Evidence supports directional grounding and recovery, not general traffic safety or reliably unsupervised kilometer-scale operation.

## 4. CityWalker (2025)
{: id="citywalker"}
———Learning local urban navigation from web walking videos, rather than asking a large model to drive

📄 **Paper**: [arXiv:2411.17820v3](https://arxiv.org/abs/2411.17820v3) · [Project Page](https://ai4ce.github.io/CityWalker/)

### Key takeaways
{: id="citywalker-takeaways"}

1. Web videos lack robot action labels, but short-window visual odometry supplies local motion pseudo-labels. Global drift does not invalidate all short-range supervision.
2. Step normalization lets humans, vehicles, and robots share directional patterns; deployment must still restore the target robot's scale.
3. CityWalker is a position-goal-conditioned policy, not a native language-following model. It focuses on execution between map waypoints.
4. Offline trajectory error, arrival-classification accuracy, and real navigation SR are different metrics; none determines the others.

---

### 1. Background and problem
{: id="citywalker-background"}

Maps specify where the next segment should end but do not handle pedestrians, intersections, or detours for the robot. Urban teleoperation data are expensive, and simulation cannot fully reproduce traffic and social rules. CityWalker learns local navigation from large-scale web walking videos, then adapts with limited robot data.

---

### 2. Method and innovations
{: id="citywalker-method"}

<div align="center">
  <img src="/images/robotics_navigation/CityWalker-architecture.webp" width="100%" alt="CityWalker architecture" />
<figcaption>Original Figure 2: Visual odometry supplies motion supervision. Historical images and position goals enter a Transformer; action and arrival heads predict local decisions. Future visual features provide auxiliary supervision only during training.</figcaption>
</div>

**Framework.** The data pipeline combines videos, visual odometry, and step normalization. The policy combines frozen DINOv2, a coordinate encoder, a Transformer, and action/arrival heads. External navigation supplies deployment waypoints; a PD controller turns predicted local motion into velocity commands.

**① Local supervision from video.** DPVO estimates camera poses. Short-window relative motion replaces full-video absolute positions to reduce accumulated drift. A typical configuration uses five historical and five future steps. Walking videos exceed 2,000 hours; the paper also studies mixing walking and driving videos.

**② Scale and embodiment differences.** Monocular odometry has scale ambiguity, so actions are normalized by average trajectory step length and denormalized using the robot's step size at deployment. This is an action-scale interface, not proof that every robot can execute the same physical trajectory directly.

> **Normalization example:** A human step of 0.6 m and a robot step of 0.3 m can both represent one normalized forward unit. The model learns direction and relative movement; physical distance still depends on robot scale.

**③ Inputs and outputs.** Frozen DINOv2 encodes historical RGB into visual tokens. Historical and goal positions are concatenated and MLP-encoded as coordinate tokens. A Transformer fuses both; the action head predicts future local waypoints and the arrival head detects subgoal completion. It neither reads natural language directly nor replaces global routing.

**④ Predict future features during training.** Features of actual future images supervise Transformer outputs, encouraging representations of upcoming scenes. Future images are unavailable at inference. The four-term objective is:

$$
L=w_1 L_{\mathrm{pos}}+w_2 L_{\mathrm{ori}}+w_3 L_{\mathrm{arr}}+w_4 L_{\mathrm{feat}}.
$$

The terms are waypoint L1, negative-cosine orientation loss, binary arrival cross-entropy, and future-feature MSE, weighted to comparable magnitudes. This is imitation learning with auxiliary supervision, not online RL or action search through generated videos.

**⑤ Robot adaptation.** A Unitree Go1 uses RGB and phone localization; LiDAR-SLAM supplies robot trajectory labels during collection. Fifteen teleoperation hours split into six for fine-tuning and nine for offline testing. Label-collection sensors, localization sensors, and policy inputs must be distinguished rather than described collectively as “vision only, without localization.”

---

### 3. Results and findings
{: id="citywalker-results"}

**Real deployment, original Table 2 (%).** Unseen urban goals typically lie 50–100 m from the start, with 8–14 trials per forward/left/right category. Success requires predicting arrival within 5 m of the goal. Human takeover for possible collision or timeout counts as failure.

| Method | Overall SR | Forward | Left | Right |
|---|---:|---:|---:|---:|
| ViNT zero-shot | 37.7 | 62.5 | 0.0 | 50.0 |
| ViNT fine-tuned | 57.1 | 100.0 | 25.0 | 25.0 |
| NoMaD zero-shot | 42.9 | 75.0 | 16.7 | 28.6 |
| CityWalker fine-tuned | 77.3 | 100.0 | 62.5 | 66.7 |

The 77.3% belongs to this original protocol, not DA-Nav's or WayTrace's adapted CityWalker tests. Goal interfaces, training data, and fine-tuning conditions also differ among baselines here.

**Offline metrics are not task SR.** In Table 1, fine-tuned CityWalker has scene-averaged MAOE 15.2° and arrival accuracy 81.8%; sample-wise averages are 11.5° and 87.8%. MAOE takes the maximum future orientation error per sample before averaging. Scene averaging prevents many easy straight segments from masking difficult intersections. Its all-sample L2 is 1.07 m, not better than every baseline, so it does not lead every metric.

<div align="center">
  <img src="/images/robotics_navigation/CityWalker-data-scaling.webp" width="100%" alt="CityWalker data scaling" />
<figcaption>Original Figure 6: More web video generally reduces orientation error, with walking/driving and fine-tuning comparisons. The vertical metric is offline MAOE, not closed-loop SR.</figcaption>
</div>

Scaling experiments support broader training coverage. The orientation-loss and future-feature gains in Table 3 are small and explicitly within the error range of limited test data. Future-feature supervision can even hurt zero-shot transfer, while fine-tuning gains are clearer; the auxiliary objective should not be presented as a conclusively large independent improvement.

---

### 4. Limitations
{: id="citywalker-limitations"}

External position goals, localization, and scale adaptation remain required. Human behavior in videos is not automatically compatible with robot traversability. Limited real trials and unequal baseline conditions prevent offline angular gains from establishing long-term traffic safety. The supplied PDF does not explicitly confirm conference acceptance, so only its paper version is cited.

## 5. UrbanNav (2026)
{: id="urbannav"}
———Filtering human videos for robot compatibility before grounding landmark language in local trajectories

📄 **Paper**: [arXiv:2512.09607v2](https://arxiv.org/abs/2512.09607v2) · [Code](https://github.com/CASIA-IVA-Lab/UrbanNav)

### Key takeaways
{: id="urbannav-takeaways"}

1. Walking videos are not inherently robot-compatible: head turns, pitch, and crowded movement conflate camera orientation with executable motion, making filtering a central design choice.
2. The VLM mainly annotates landmarks and instructions offline. The online policy uses CLIP, DINOv2, and a Transformer, not free-form large-model reasoning at every step.
3. Landmark-conditioned local navigation differs from long-range search for unseen targets; occlusion or absence from the initial view substantially reduces performance.
4. Web pretraining is followed by limited real-data fine-tuning, so the results are not fully zero-shot deployment.

---

### 1. Background and problem
{: id="urbannav-background"}

Urban users naturally request “go in front of the glass building on the right,” rather than provide exact coordinates or goal images. UrbanNav associates language, landmarks, and trajectories in web walking videos and filters clips unsuitable for a robot with a fixed forward-facing camera, reducing collection costs.

---

### 2. Method and innovations
{: id="urbannav-method"}

<div align="center">
  <img src="/images/vln/UrbanNav-architecture.webp" width="100%" alt="UrbanNav architecture" />
<figcaption>Original Figure 3: Language modulates current visual features; historical vision and instructions enter a Transformer to predict future waypoints, orientation, arrival, and auxiliary future features.</figcaption>
</div>

**Framework.** Offline processing estimates trajectories, filters robot-incompatible clips, and labels landmark language. The online policy converts instructions and visual history into eight future local waypoints and an arrival prediction.

**① Trajectory estimation and filtering.** Two-minute clips are processed with DPVO for relative poses. The paper reports 106,603 posed trajectories, 3,553 hours, before filtering and 47,008 trajectories, 1,566 hours, afterward; these are not interchangeable dataset sizes.

Filters remove pitch changes above 15°, motion/view-direction differences above 60°, and crowds exceeding five people per frame for more than three frames. The crowd criterion is a robot-compatibility heuristic, not proof that every crowded scene is impassable, and it narrows training coverage.

<div align="center">
  <img src="/images/vln/UrbanNav-data-pipeline.webp" width="100%" alt="UrbanNav video filtering and annotation" />
<figcaption>Original Figure 2: Pose estimation, camera-orientation/crowd filtering, and landmark/language annotation. The annotation model is distinct from the deployed policy.</figcaption>
</div>

**② Groundable landmark instructions.** Qwen2.5-VL-72B finds stable, recognizable landmarks near the route, outputs boxes and names, then generates descriptive instructions. Pedestrians and vehicles are excluded as unstable targets. Low-confidence and ambiguous annotations receive human review, so the pipeline is not entirely human-free. It yields about three million annotations, averaging 65 landmarks per trajectory and 17 words per description.

**③ How language affects vision.** Frozen CLIP encodes instructions and frozen DINOv2 encodes current/historical frames. FiLM modulates current visual features with language, before combining them with historical vision and language tokens in a Transformer.

> **Mechanism example:** A view contains a tower and a pavilion. “Go to the white tower” versus “go under the pavilion” changes feature weighting and thus the predicted path, rather than merely replacing map coordinates. FiLM modulates features; it does not explicitly generate an interpretable detection box.

**④ Supervision and goal sampling.** Each sample selects a trajectory landmark and a starting point 10–60 frames before the target time, with additional near-goal arrival samples. The history-context parameter and prediction horizon are each eight steps. Because the paper's indexing and “history plus current frame” can be confused, this is not expanded into an unverified fixed total input-frame count.

The objective is:

$$
L=\lambda_1 L_{\mathrm{reg}}+\lambda_2 L_{\mathrm{ori}}+\lambda_3 L_{\mathrm{arr}}+\lambda_4 L_{\mathrm{hall}}.
$$

These terms supervise waypoint L2, negative-cosine orientation, binary arrival cross-entropy, and future-feature L1. Actual future observations are training targets, not inference inputs. Figure 1 specifies about two hours of real expert data for fine-tuning; this is not a web-video-only zero-shot robot policy.

---

### 3. Results and findings
{: id="urbannav-results"}

**Unseen-environment offline evaluation, Table 1.** UrbanNav achieves AOE 9.22°, MAOE 14.99°, ADE 0.88 m, MADE 1.67 m, compared with LeLaN's 10.36°, 16.49°, 0.98 m, and 1.84 m. The paper describes MADE as discrete Fréchet distance; the acronym should not be reinterpreted as ordinary maximum pointwise Euclidean error.

**Real-world evaluation, Table 2 (%).** Success means reaching the specified landmark without collision. These routes are not pooled with other papers.

| Method | Overall SR | Day | Night |
|---|---:|---:|---:|
| UrbanNav, real data only | 33.4 | 41.7 | 25.0 |
| NoMaD + CLIP | 29.2 | 33.4 | 25.0 |
| ViNT + CLIP | 45.8 | 50.0 | 41.7 |
| LeLaN | 62.5 | 75.0 | 58.3 |
| UrbanNav, web pretraining + fine-tuning | 83.3 | 91.7 | 75.0 |

**Comparison conditions.** NoMaD and ViNT receive added CLIP language inputs/fusion layers, and LeLaN's velocity head is replaced by waypoint regression. These are adapted baselines, not unchanged public models. LeLaN's overall and subgroup values should not be recomputed without known sample weights; the original values are retained, noting insufficient trial details.

<div align="center">
  <img src="/images/vln/UrbanNav-real-world.webp" width="100%" alt="UrbanNav normal, noisy-language, occluded, and night scenarios" />
<figcaption>Original Figure 4: Trajectories under normal, noisy-language, occluded, and night conditions. Qualitative examples and quantitative tables are separate evidence; a few successes do not imply general reliability.</figcaption>
</div>

Table 3 reports SR of 100%, 87.5%, and 62.5% for normal, noisy-language, and occluded-target settings. The authors position this as local navigation, not long-term exploration—more precisely than claiming arbitrary urban language-task support. Table 4's unseen-environment ablations and scaling support FiLM, future features, and web pretraining, but do not completely isolate every design under identical training budgets.

---

### 4. Limitations
{: id="urbannav-limitations"}

Long-term search for targets absent from the initial view remains difficult. Removing crowded and unusual-view clips may create deployment blind spots. The PDF does not adequately specify trial totals, route lengths, control rates, or intervention rules; trial counts cannot be reverse-engineered from SR. No explicit acceptance venue appears in the PDF, so none is added.

## 6. MOSU2 (2026)
{: id="mosu2"}
———Filter physically traversable trajectories first, then investigate traffic and social context as needed

📄 **Paper**: [arXiv:2611.11148v1](https://arxiv.org/abs/2611.11148v1) · [Predecessor MOSU](https://arxiv.org/abs/2507.04686v1) · [Project Page](https://jinggm.github.io/mosu2/)

### Key takeaways
{: id="mosu2-takeaways"}

1. “Traversable” and “appropriate to traverse now” are separate judgments: a flat road may have a red light, and avoiding pedestrians does not imply understanding a stop gesture.
2. Giving a VLM access to measured geometry and motion makes reasoning more verifiable than asking it to guess distance and speed from one image.
3. Conditional deeper reasoning has a cost: the second stage reduces wrong actions but raises mean decision latency to about 2.2 times the predecessor's.
4. Recognizing construction does not establish which side to pass; scene-recognition accuracy and task SR must remain separate.

---

### 1. Background and problem
{: id="mosu2-background"}

Outdoor robots must follow public-map routes while deciding whether vehicles yield, gestures require stopping, or construction restricts passage. MOSU scored trajectories from one RGB frame without reliable motion evidence. MOSU2 adds a queryable local map and conditionally triggered second-stage reasoning.

---

### 2. Method and innovations
{: id="mosu2-method"}

<div align="center">
  <img src="/images/vln/MOSU2-architecture.webp" width="100%" alt="MOSU2 architecture" />
<figcaption>Original Figure 2: Public-map routing, geometric/semantic trajectory filtering, two-stage contextual reasoning, and motion control divide responsibilities. A new local map supplies measured positions and motion.</figcaption>
</div>

**Framework and predecessor boundary.** MOSU combines map routing, LiDAR-conditioned trajectory generation, semantic traversability, and single-pass VLM scoring. MOSU2 retains routing/candidates, filters infeasible trajectories first, then retrieves dynamic evidence as needed to select a trajectory and speed mode. It is not an end-to-end language-to-joint-action model, nor does it rely exclusively on free-form route instructions.

| Component | MOSU | MOSU2 |
|---|---|---|
| Physical constraints | Weighted geometry, semantics, VLM ranking, and goal progress | Geometric and semantic candidate filtering first |
| Context judgment | Single image, single VLM query | Initial screening, then temporal images and map evidence when needed |
| Dynamic information | Velocity is difficult to infer reliably from one frame | Query object positions and motion estimates in the local map |

**① Maps give coarse direction.** OpenRouteService and similar services provide GPS routes, with subgoals about 35 m apart, converted into local coordinates through UTM and GPS–odometry alignment. The system advances to the next subgoal within 15 m. With meter-scale GPS errors, these are direction references, not exact ground points to hit.

**② Generate and filter trajectories.** The inherited MTG/CVAE takes LiDAR sequences and historical velocities, samples latent variables, and generates multiple candidates with geometric confidence. SAM3 adds road, sidewalk, vegetation, building, and stair segmentation; feasible classes depend on robot capability. Semantic traversability along projected trajectory pixels combines with geometric confidence:

$$
k_i=\beta_1 c_i+\beta_2 s_i,\qquad \text{retain if: }k_i>k_{\min}.
$$

This is a shorthand of the paper's filtering rule, not a navigation-success probability or formal collision-safety proof.

**③ Queryable map evidence.** Open-vocabulary RGB segmentation supplies object masks. Calibrated LiDAR projections associate points to masks and transform them into shared odometry coordinates, avoiding confusion between ego-motion and object motion. The local map has radius 20 m, resolution 0.2 m, and a 2 Hz experimental update rate. Same-class nearest-neighbor regions are associated across frames; displacement divided by time estimates velocity. Without valid point support, metric position is unavailable; without reliable correspondence, velocity is unknown, not assumed zero.

<div align="center">
  <img src="/images/vln/MOSU2-queryable-map.webp" width="100%" alt="MOSU2 queryable geometric and dynamic map" />
<figcaption>Original Figure 4: Segmentation, point association, and temporal tracking build geometric/dynamic layers. The VLM requests evidence by semantic class and spatial region.</figcaption>
</div>

**④ Two-stage decisions.** Stage one screens the current image, goal direction, and candidates. If no extra evidence is needed, it selects a trajectory and normal/slow/stop mode. Otherwise it requests objects and information to investigate. Stage two reads the latest five RGB frames sampled every 0.2 s and map-query results before deciding motion. The paper calls this 1 s; five sampling instants span 0.8 s from first to last, so the sampling window and endpoint time difference should not be conflated.

> **Process example:** A car approaches an intersection from the left; a still image only establishes its presence. Stage one requests position and motion. Stage two combines measured deceleration, lane relationships, and signals to decide whether to wait or pass. Deceleration alone does not prove that the driver will yield.

**⑤ Learning and execution.** The new contribution is the reasoning/information-acquisition architecture, without a new end-to-end joint loss. Modules such as the CVAE trajectory generator remain learned components, so the whole system is not wholly untrained. Trajectory generation runs at 20 Hz and motion planning at 50 Hz. VLM inference uses cloud APIs; seconds-long decision latency is not the low-level control rate.

---

### 3. Results and findings
{: id="mosu2-results"}

**New MOSU2 experiments, Table 2.** Husky, Go2, and Diablo platforms use RGB, 3D LiDAR, and GPS. Five interaction groups are evaluated, not a unified long-distance route leaderboard.

| Scenario | MOSU SR (%) | MOSU2 SR (%) | MOSU latency (s) | MOSU2 latency (s) |
|---|---:|---:|---:|---:|
| Stop gestures | 61 | 71 | 1.51 | 2.52 |
| Construction | 50 | 100 | 1.68 | 5.16 |
| Signalized intersections | 42 | 100 | 1.90 | 4.72 |
| Roads shared with vehicles/cyclists/pedestrians | 56 | 100 | 1.79 | 4.95 |
| Ordinary sidewalks | 100 | 100 | 1.74 | 1.80 |
| Unweighted mean of five groups | 61.8 | 94.2 | 1.72 | 3.83 |

Success requires no collision or human intervention and compliance with scene-specific behavior. Remaining stopped when passage is appropriate also fails. **94.2% is the unweighted mean across five groups**, not pooled trial SR. Samples per group are limited, and the authors do not claim statistical significance.

<div align="center">
  <img src="/images/vln/MOSU2-evaluation-scenes.webp" width="100%" alt="MOSU2 interaction scenarios" />
<figcaption>Original Figure 8: Gesture, construction, signal, and road-interaction scenarios. Vehicle and bicycle examples belong to one shared-road group; six panels do not imply six trial categories.</figcaption>
</div>

Condition-recognition accuracy is measured **per decision step**, improving on average from 72.2% to 91.4%. Construction recognition is 100% for both, while SR rises from 50% to 100%: recognizing a scene is not choosing the right action. Ordinary-sidewalk recognition declines from 100% to 86%, so not every recognition metric improves.

**Inherited MOSU results remain separate.** GND traversability is 77% versus PIVOT's 70%, a 7-point absolute or 10% relative gain. This is a traversable-waypoint ratio, not task SR or an ablation gain attributable to MOSU2's new modules. Temporal images, map retrieval, prompts, and added computation are not fully isolated.

---

### 4. Limitations
{: id="mosu2-limitations"}

Calibration, GPS, segmentation, simple cross-frame association, and cloud connectivity are required. Complex decisions can take about five seconds; dynamic measurements do not imply reliable intention recognition. Small scenario groups and predecessor comparisons do not establish general traffic safety. Placeholder journal-template headers in the PDF are not evidence of publication.

## 7. LM-Nav (2022)
{: id="lm-nav"}
———Language extracts landmarks, vision matches nodes, graph search plans routes, and a navigation policy executes

📄 **Paper**: [arXiv:2207.04429v2](https://arxiv.org/abs/2207.04429v2) · [Project Page](https://sites.google.com/view/lmnav)

### Key takeaways
{: id="lm-nav-takeaways"}

1. An LLM need not output controls directly. Specialized pretrained language, vision, and motion modules can form a navigation system through interface design.
2. Landmarks cannot be retrieved independently: visitation order and connectivity costs matter, or the most convincing stop-sign image may belong to the wrong route.
3. No additional fine-tuning does not mean no environment preparation. LM-Nav collects target-environment images and GPS to build a topological graph first.
4. Planning success differs from complete execution. Conflicting prose and table numbers should be retained and explained, not resolved by selecting the better value.

---

### 1. Background and problem
{: id="lm-nav-background"}

Image-goal navigation can learn from trajectories without language, but requiring users to supply goal images is unnatural. LM-Nav connects GPT-3, CLIP, and ViNG without collecting a new language-labeled robot dataset, enabling users to specify landmarks in natural language.

---

### 2. Method and innovations
{: id="lm-nav-method"}

<div align="center">
  <img src="/images/vln/LM-Nav-architecture.webp" width="100%" alt="LM-Nav architecture" />
<figcaption>Original Figure 3: Build a topological graph from environment images, extract language landmarks, perform visual matching and graph search, then execute the node sequence with a visual navigation model.</figcaption>
</div>

**Framework.** GPT-3 turns route language into ordered landmarks. CLIP scores landmark–image-node matches. ViNG supplies temporal distances between nodes and image-goal-conditioned actions. Graph search jointly assigns landmarks to nodes and connects them. All module weights remain frozen, with no new end-to-end training loss.

**① Build the environment graph first.** A human drives the robot to collect images and GPS. Nodes store observations; edges combine ViNG's learned distance, collection-time proximity, and GPS proximity, weighted by estimated travel steps. This is not language-guided exploration of a wholly unknown environment after deployment.

**② GPT-3 extracts ordered landmarks.** Three prompt examples produce lists such as “white building → white truck → stop sign.” Complex language remains prompt-dependent, and ordering does not preserve every directional, safety, or relational constraint in the original instruction.

**③ CLIP supplies candidates, not a final goal.** Image–landmark embedding similarities are normalized into node-match distributions. Retrieval concerns historical graph observations, not live detection boxes. Soft matches retain alternatives for route-based disambiguation.

**④ Joint semantic and route-cost search.** The paper combines path traversability discounts with ordered landmark matches. In log form:

$$
R=\sum_{i=1}^{n}S(v_{t_i},\ell_i)-\alpha\sum_{j=1}^{k-1}D(v_j,v_{j+1}),\qquad t_1\leq\cdots\leq t_n.
$$

Here $S$ abbreviates CLIP scores, $D$ is ViNG's temporal distance, and $\alpha$ weights travel cost. Dynamic-programming states track how many landmarks have been matched and the current node; Dijkstra-like propagation finds the optimal node sequence. This is not independent top-scoring retrieval followed by arbitrary connections.

> **Joint-selection example:** A nearby stop sign scores 0.8, while one on a distant route scores 0.9. Independent retrieval chooses the latter; joint search considers the cost from the previous landmark and onward connectivity and may choose the nearby sign. These illustrative scores are not actual paper probabilities or measurements.

**⑤ ViNG executes the plan.** A Clearpath Jackal follows image subgoals. LLM/VLM queries are precomputed remotely and the route sent wirelessly; visual navigation runs onboard. Hardware includes front/rear RGB, GPS, IMU, and wheel encoders; the execution policy uses forward RGB and unfiltered GPS. This is not an interactive agent calling GPT-3 online every frame.

---

### 3. Results and findings
{: id="lm-nav-results"}

Twenty natural-language queries cover two environments and more than 6 km overall, with goals up to about 800 m away. Original Table 1 separately reports planning, execution efficiency, interventions, and net success:

| Configuration | Environment | Net Success | Execution efficiency | Mean interventions | Planning |
|---|---|---:|---:|---:|---:|
| GPS-Nav, without ViNG execution | EnvSmall-10 | 0.23 | 0.93 | 0.75 | 0.90 |
| LM-Nav | EnvSmall-10 | 0.80 | 0.96 | 0.10 | 0.90 |
| LM-Nav | EnvLarge-10 | 0.80 | 0.89 | 0.00 | 0.80 |

**Version-internal discrepancy.** The v2 prose says 85% of experiments successfully follow instructions, but both Net Success entries are 0.80. Planning values of 0.90 and 0.80 average to 0.85. This notes the discrepancy without asserting that the authors confused metrics. Complete-execution results should preserve the table breakdown instead of treating 85% as an uncontested overall SR.

Efficiency is specified route length divided by actual travel length, clipped at one and averaged over successful trials only; high efficiency does not mean every task succeeds. Without the navigation model, GPS-Nav triggers takeovers for obstacles and unsafe actions, showing that semantic planning cannot replace local execution.

<div align="center">
  <img src="/images/vln/LM-Nav-real-world-routes.webp" width="100%" alt="LM-Nav real routes and landmark matching" />
<figcaption>Original Figure 4: Language landmarks, visual matches, and real routes. Bird's-eye views illustrate results rather than serving as robot inputs; missed landmarks can cause specified locations to be skipped.</figcaption>
</div>

GPT-3 landmark extraction succeeds on all 20 prompts. CLIP detection scores 0.87 over 100 images and 30 landmark classes, but accepts a match among its top three predictions, so this is not general open-world recognition accuracy. Small landmarks and low light still cause failures.

---

### 4. Limitations
{: id="lm-nav-limitations"}

The target environment must be traversed and mapped beforehand, and language landmarks must exist and be visually recognizable. The method does not solve unknown-space online search or all relational instructions. Small experiments and a fixed remote-planning/onboard-execution split do not justify interpreting frozen modules as map-free, prior-free, or universally intervention-free navigation.

## 8. Compass 1 (2026)
{: id="compass-1"}
———Draw history as a map, then use structured questions to teach navigation models to use memory

📄 **Paper**: [arXiv:2611.12087](https://arxiv.org/abs/2611.12087) · [Project Page](https://www.archon.tech/research/compass1)

### Key takeaways
{: id="compass-1-takeaways"}

Compass 1 does not simply pack more historical frames into context: sparse keyframes retain what was seen, while a trajectory map records where it was seen and how the robot got there, making visual and spatial memory complementary.
Supplying a map does not ensure its use, so task-stage, exploration-direction, and historical-target VQA objectives make memory use an explicit learning requirement.
A unified understanding/generation backbone learns language reasoning, future video, and continuous actions jointly, while deployment starts actions before asynchronous language reasoning finishes.
The data pipeline recovers motion from monocular video and constrains language annotation with it, concentrating human checks on trajectory anomalies and stage boundaries rather than every frame.
The transferable principle is that **memory representation, memory-use supervision, and closed-loop execution must be designed together; a larger context alone does not guarantee long-horizon navigation.**

---

### 1. Background and problem
{: id="compass-1-background"}

Real navigation requires multistage instruction execution, exploration for out-of-view goals, and returning to places seen long ago—not merely approaching visible objects. Existing policies can stop early, under-turn, oscillate left/right, or fail to backtrack despite receiving history.
Compass 1 groups these challenges into instruction-following navigation (IFN), beyond-the-view navigation (BVN), and history backtracking navigation (HBN), learning transferable long-horizon policies from monocular RGB videos without redesigning the pretrained backbone architecture.

---

### 2. Method and innovations
{: id="compass-1-method"}

<div align="center">
  <img src="/images/vln/Compass-1-architecture.webp" width="100%" alt="Compass 1 history representation and architecture" />
<figcaption>Figure 2: Keyframe positions, indices, and headings form the HRM. A unified backbone processes images, instructions, and history; an autoregressive language head answers structured questions, while a diffusion video–action head predicts future observations and continuous actions.</figcaption>
</div>

**① Framework: represent history → use history → generate video and actions.** Built on Cosmos3-Edge-4B, the system receives current observations, sparse historical keyframes, a History Representation Map (HRM), instructions, and the previous intention. A shared multimodal backbone supports language-state reasoning and future-motion generation.
“No architecture change” means using the existing unified understanding/generation backbone and treating the history map as an ordinary image. It does not mean no training or no trajectory information.

**② Representation: keyframes retain appearance; HRM retains spatial relationships.**

- **Keyframe selection** takes video and motion trajectories. Single-step and five-frame accumulated yaw identify turns, including transition intervals before/after them. Straight segments are sampled every 3 s; turning/transition regions are sampled more densely when accumulated yaw exceeds 30°. The initial frame is always retained. A one-minute, 4 FPS stream of 240 frames becomes about 40 keyframes on average.
- **HRM construction** takes historical trajectories, keyframe positions, and headings. These are drawn on a 2D canvas, with frame indices, historical arrows, and a red C for the current pose. Nearby indices merge into ranges such as “8–12” to avoid clutter in repeatedly visited areas. The output is an image for the ordinary visual encoder, not a separate map network.
- **Inference keyframes** use fixed distance/angle triggers rather than merely appending frames at fixed times. This handles embodiment differences: a small command may fail to physically move a humanoid, so fixed-rate images can contain repetitions unlike the training video distribution.

> **Illustrative example, not experimental data:** Keyframe 2 saw a red cone at camera position (0, 0). The robot is now at (0, 4), facing north.
> The keyframe establishes that the cone was seen; the HRM places that viewpoint south of the current robot. Together they support “go back behind you.”
> Photos alone do not specify the return route; numbered trajectories alone do not identify the cone.
> Retrieval locates the **camera viewpoint from which the goal was observed**, not necessarily the object's exact 3D coordinates, and does not automatically supply an obstacle-avoiding path.

**③ History use: ask questions whose answers require memory.**

The authors observe that simply supplying HRM can leave it ignored. Structured VQA is therefore not generic chain-of-thought prose but specific supervision targeting closed-loop failures:

| Capability | Failure without targeted constraints | Compass 1 supervision/mechanism |
|---|---|---|
| Task-Stage Grounding | Unclear subtask, premature stopping, wrong turns | Predict current stage, next high-level intention, and whether to stop |
| Exploration Consistency | Independent choices cause repeated left/right turns | Identify visited left/right regions and pass the previous intention into the next prompt |
| Spatiotemporal Target Retrieval | Remembering a sighting does not guide a return | Jointly predict the target's historical keyframe and its relative direction from the current pose |

Qwen-3.8-27B decomposes instructions into task-stage supervision. Stop labels are anticipated four steps before actual stopping to provide inference/execution buffer.
Exploration consistency combines question supervision with intention propagation, preventing repeated changes of mind when either direction could contain an unseen goal.
Retrieval associates a semantic target with an indexed map location, helping both dedicated backtracking and recovery after overshooting a target during ordinary multistage execution.

<div align="center">
  <img src="/images/vln/Compass-1-history-retrieval.webp" width="100%" alt="Compass 1 long-history retrieval" />
<figcaption>Figure 5: Open-loop retrieval over a nearly two-minute trajectory. Around 100 s, the model retrieves a target sighting near 8 s; after re-observation, it updates the keyframe and relative direction. This is a retrieval example, not an aggregate SR for two-minute closed-loop tasks.</figcaption>
</div>

**④ Unified backbone: train language reasoning and video–action prediction jointly.**

The understanding branch encodes HRM, current images, and historical keyframes with ViT and combines them with instruction/VQA tokens in an autoregressive sequence. The generation branch VAE-encodes current vision and processes video/action diffusion sequences.
Shared multimodal attention connects them, with causal attention on the language side and full attention on the diffusion side. The language head outputs stage, intention, stopping, and retrieval answers; the video–action head predicts future visual changes plus 12 continuous actions, each represented by $[\Delta x,\Delta y,\Delta\mathrm{yaw}]$.
Predicting video constrains action learning with future scene changes rather than merely regressing actions from language features. It is not explicit search over multiple sampled candidate routes.

The stated loss weights give:

$$
\mathcal L = 3\mathcal L_{\mathrm{VQA}} + \mathcal L_{\mathrm{video}} + \mathcal L_{\mathrm{action}}.
$$

The terms train structured memory reasoning, future visual prediction, and continuous trajectories. The paper specifies **3:1:1** but does not expand each loss formula in the main text, so no unreported formulas are added here.
Stopping is always queried; other questions are sampled independently with 50% probability to avoid fixed prompt combinations. End-to-end training uses 32 H200s, global batch size 256, and 60,000 steps.

**⑤ Asynchronous inference: actions need not wait for the current language answer.**

After joint training, action generation can operate without the full same-step language output. On one GPU, the system generates and immediately streams actions, letting physical execution overlap subsequent language reasoning. A stop signal interrupts the controller; intentions inform later inference.
Keyframe KV caching and CUDA Graph diffusion denoising reduce overhead. The asynchronous overlap primarily concerns **physical execution and language reasoning**, not two independent large models running simultaneously on separate GPUs.

> **Simplified timing example, not measured latency:** Suppose action computation takes 0.4 s and subsequent language reasoning 0.3 s.
> Synchronous execution begins movement at 0.7 s; asynchronous execution begins at 0.4 s and finishes reasoning while moving, interrupting if a stop signal arrives.
> This reduces the wait before motion, not the amount of reasoning computation. Actual paper timings appear below.

**⑥ Data pipeline: establish motion before describing observations.**

<div align="center">
  <img src="/images/vln/Compass-1-data-pipeline.webp" width="100%" style="max-width: 100%; max-height: none;" alt="Compass 1 semi-automated data pipeline" />
<figcaption>Figure 4: Recover motion, constrain language with actions, select keyframes, refine stage boundaries, perform human checks, and anchor target instances for consistent boxes.</figcaption>
</div>

1. **Recover actions:** π3 and MoGe-2 combine pose and metric scale to derive relative motion from RGB. Trajectories with abnormal scale, roll/pitch, or severe multi-axis turn spikes are removed to reduce monocular pseudo-label noise.
2. **Generate instructions:** Continuous actions become straight/left/right/search segments, supplied with video to Doubao-Seed-Pro-2.1. The VLM matches landmarks to motion rather than guessing turns and boundaries solely from appearance. Demand-driven tasks replace target names with user needs; backtracking tasks rewrite the last stage.
3. **Refine stages:** Qwen-3.8-27B partitions sparse keyframes into subtasks, inspects original video between boundary frames to locate completion precisely, then propagates frame-level labels.
4. **Human quality checks:** Annotators inspect trajectory visualizations and short boundary clips. Severely noisy trajectories are discarded; inconsistent instructions are corrected and stages relabeled. **Human checking covers self-collected data, not all YouTube videos.**
5. **Maintain target identity:** Anchor each target in its stage-final frame and propagate boxes backward, avoiding confusion among same-class objects. Labels are restricted to that stage and earlier ones so later reappearances do not confuse stage semantics.

The corpus contains **over 500 hours of self-collected video and over 2,000 hours of YouTube**, but training samples them at **85% self-collected, 15% YouTube**. Video duration shares are not sampling shares. Most data use a camera near 1.0 m high, followed by transfer tests across heights and locomotion styles.

---

### 3. Results and findings
{: id="compass-1-results"}

**Real-world overall SR: 79.4%, versus 17.8% for the strongest individual baseline.** Office, outdoor Complex, Terrace, and Street scenarios each contain eight tasks with ten trials per task: 320 trials per method. The principal platform is Unitree Go2 with a camera around 0.5 m high.
Baselines are fine-tuned on the paper's data, and the higher score between original and fine-tuned weights is reported. However, the appendix states that real-data AwareVLN fine-tuning supervises only actions, not additional reasoning; other baselines require discretization or target-point approximations. Results therefore apply to this adaptation protocol, not a perfectly controlled backbone comparison.

**Outdoor breakdown.** Figure 7 gives approximately **79%, 81%, and 74%** for Complex, Terrace, and Street, respectively, each over 80 trials and rounded as shown; Office is about 84%. Overall SR 79.4% mixes indoor and outdoor scenarios and must not be called “outdoor SR 79.4%.” Performance under street disturbances also does not establish city-scale traffic safety or intervention-free kilometer routes.

<div align="center">
  <img src="/images/vln/Compass-1-results.webp" width="100%" style="max-width: 100%; max-height: none;" alt="Compass 1 real-world results and ablations" />
<figcaption>Figure 7: Real-world tasks, scenarios, embodiment transfer, and ablations. Overall scores compare individual baselines, whereas the strongest baseline per task can differ. The largest gaps concern multistage execution and long-history backtracking.</figcaption>
</div>

| Real-world task | Compass 1 SR | Best baseline SR for that task |
|---|---:|---:|
| Initial-sight target navigation | 98% | 48% |
| Basic two-stage navigation | 93% | 43% |
| Long straight-line navigation | 73% | 15% |
| Multistage navigation | 50% | 0% |
| Target-driven exploration | 85% | 18% |
| Demand-driven exploration | 83% | 30% |
| Basic history backtracking | 98% | 8% |
| Persistent history backtracking | 58% | 0% |

Task values retain Figure 7's integer display. **79.4% versus 17.8% differs by 61.6 percentage points.** BVN's 84% versus 24% is a 250% relative improvement, not 250 percentage points. Persistent backtracking at 58% remains unsolved.
Transfer also covers wheeled robots at camera height 0.35 m, humanoids at 0.85 m, and drones at 1.5 m, but principally on HBN, not the complete 320-trial matrix on every embodiment.

**Ablations: using the map matters, not simply having it.**

- Removing task-stage VQA reduces multistage SR to zero; stopping and subtask grounding are not optional text outputs.
- Removing exploration consistency mainly hurts target-/demand-driven exploration. Removing spatiotemporal retrieval severely harms historical reasoning even with HRM retained.
- Removing HRM while retaining VQA preserves some short-range reasoning but harms long straight-line and persistent backtracking tasks, demonstrating complementary supervision and representation.
- Removing video generation or YouTube data hurts performance. Video prediction especially helps exploration, multistage tasks, and backtracking; web data gives broader but quality-limited gains.

**Simulation is strong in the monocular setting, but not zero-shot evaluation of the real-world policy.**

| Evaluation | Compass 1 | Comparison and training protocol |
|---|---|---|
| R2R-CE Val-Unseen | SR 70.1, SPL 63.2 | LightNav-0: 68.5 / 62.8; separately trained on R2R with DAgger |
| HM3D-OVON unseen categories | SR 52.2, SPL 26.9 | LightNav-0: 47.0 / 24.2; separately trained on HM3D-OVON with DAgger |
| IntentionNav | SR 42.5, SPL 42.1 | 300 of 500 trajectories for fine-tuning, 200 for testing; every scene contains train/test tasks |
| IndoorUAV-VLN Test-Unseen | SR 18.09, nDTW 12.14 | All methods fine-tuned; trajectories containing ascent/descent removed from training and evaluation |

R2R-CE leadership is among the compared **monocular methods**, not every multiview method. IntentionNav is not an unseen-scene split, and the drone evaluation does not demonstrate full 3D altitude control.

**Efficiency: chunk throughput is not 28 replanning decisions per second.** On RTX PRO 6000, generating 12 actions takes 0.43 s initially and 0.71 s with 63 keyframes. The paper's effective action rates of about 28 Hz and 17 Hz correspond to chunk computation rates of about 2.3 Hz and 1.4 Hz, not per-action closed-loop replanning.
KV caching/CUDA Graph reduce latency by 80.4% at 63 frames; asynchronous execution reduces waiting by about 46.4% relative to synchronous execution. Their reference settings differ, so these percentages cannot simply be added.

---

### 4. Limitations
{: id="compass-1-limitations"}

Persistent backtracking and multistage SR remain only 58% and 50%. Occlusion, turning errors, reflections, and obstacles on return routes still cause lost targets or collisions; a nearly two-minute example does not establish indefinite persistent memory.
Real deployment depends on odometry-based closed-loop control and a remote high-end GPU, so monocular RGB policy input does not mean the whole robot needs no pose support. Four scenarios, custom tasks, and limited embodiment transfer do not establish arbitrary open-world or full 3D flight generalization.

## 9. ROAM (2026)
{: id="roam"}
———Turning scene semantics into terrain costs for quadruped route and foothold selection

📄 **Paper**: [arXiv:2611.25215v1](https://arxiv.org/abs/2611.25215v1) · [Project Page](https://roam-hiking.github.io/) · [Code](https://github.com/leggedrobotics/roam) · 🏛️ **Science Robotics 2026**

---

### Key takeaways
{: id="roam-takeaways"}

1. A VLM names and scores the terrain and objects in view. Open-vocabulary segmentation assigns those scores to pixels, giving local policies a map for route and foothold selection.
2. Risk, suitability for foot contact, and route preference are separate fields. The robot can normally favor a trail, step safely on grass, and use the grass as a detour when the trail closes.
3. Slow semantic reasoning can support fast control. The segmenter applies its latest labels to new frames while local navigation and locomotion policies read the map at their own rates.
4. Both control policies train on simulated geometric and semantic map layers. The real robot supplies the same inputs through perception, keeping the controller training independent of photorealistic signs, lakes, or grass.

---

### 1. Background and problem
{: id="roam-background"}

Quadrupeds can already traverse loose stones, slopes, and stairs. Terrain geometry alone gives little indication of why a flat lakeside lawn, private pasture, or construction site should be avoided. A VLM can interpret these cues, while precise pixel localization and real-time control call for faster components. ROAM records the VLM's judgments in a local elevation map that can influence both the route and individual footholds.

---

### 2. Method and innovations
{: id="roam-method"}

<div align="center">
  <img src="/images/vln/ROAM-overview.webp" alt="ROAM architecture and quadruped control" width="100%" loading="lazy" decoding="async" style="aspect-ratio:1434/1208" />
<figcaption>Figure 1. The VLM generates terrain labels and three semantic fields. Segmentation projects the semantics into an elevation map, and the local navigation and locomotion policies output velocity and actuator commands, respectively.</figcaption>
</div>

ROAM combines scene assessment, semantic elevation mapping, and two levels of control. The VLM uses the current view and context to judge the risk and role of each terrain class. Segmentation and mapping align those judgments with the physical terrain. The local navigation policy reads the map to choose a heading and speed, and the locomotion policy adjusts foot placements and drives the legs.

**① Scene assessment assigns labels and three scores to the terrain in view**

The field setup uses cloud-hosted `gpt-4-vision-preview` to process front and rear RGB views, task instructions, the robot's capabilities, and recent memories. It returns structured JSON with three fields per label, each ranging from $0$ to $1$.

| Field | Question it answers | How the controller uses it |
|---|---|---|
| `risk` | How dangerous is it for the robot to travel through this area? | Local navigation avoids high-risk regions |
| `steppable` | Is this surface suitable for foot contact? | Locomotion avoids unsuitable footholds |
| `preferred_area` | How desirable is this area when it is possible to traverse it? | Local navigation favors the designated trail |

For example, flat grass can bear the robot's weight, while a paved path is usually the first choice. A construction sign can raise the trail's risk and make the grass the preferred detour. The VLM can restore the trail's priority after reading the end-of-construction sign. Queries run every 10 seconds under normal conditions. Subsequent prompts include the last three text memories and an average of recent label scores. A parallel YOLO detector pauses the robot when it spots a sign and adds a crop of the sign to the VLM query.

**② Open-vocabulary segmentation turns class scores into local map costs**

The segmenter receives the current RGB image and the vocabulary generated by the VLM. It estimates a class probability distribution at each pixel. Each field is a probability-weighted sum of the scores for all classes, including `other`.

$$s_f(u,v)=\sum_\ell p_\ell(u,v)\,v_{\ell,f}$$

Here, $p_\ell(u,v)$ is the probability of class $\ell$ at pixel $(u,v)$, and $v_{\ell,f}$ is that class's score for field $f$. Applying the same probabilities to each of the three fields produces three dense semantic layers.

> **Example.** Suppose a pixel is 80% likely to be trail and 20% likely to be grass. With the paper's illustrative risk scores of 0.1 and 0.5, that pixel's risk is $0.8\times0.1+0.2\times0.5=0.18$. A pixel nearer the grass with probabilities of 20% trail and 80% grass has a risk of 0.42, giving the two sides of the trail edge different costs.

The segmenter reuses the latest VLM labels and scores at 6 Hz. Depth cameras and LiDAR provide surface geometry. The mapping module projects pixel semantics into a shared 2.5D elevation map and fuses observations across frames. The map covers 8 × 8 m around the robot with a 4 cm resolution. Each cell can store ground height and all three semantic fields.

**③ Two reinforcement learning policies select routes and footholds at different rates**

- **Local navigation (10 Hz)** reads the local waypoint, terrain height, and risk map and outputs base velocity and yaw rate. When the robot is in a preferred area, the system adds virtual height to less preferred areas nearby to encourage it to stay on the trail. If the robot is already in a non-preferred area, the system removes this height adjustment so it can detour across traversable ground. During training, a pretrained locomotion policy builds a traversability graph in simulation. A reward of $-1.0$ applies when the graph node nearest a foot is marked untraversable.
- **Locomotion (50 Hz)** reads the velocity command, proprioceptive state, terrain height, and samples of the steppable layer to produce joint controls. Perlin noise generates steppable and non-steppable patches in simulation. The teacher policy trains with velocity tracking, joint-velocity and torque terms, and a $0.1$ deduction for contact in a non-steppable area. A student policy learns from the teacher with noisy observations. At deployment, real elevation and steppable layers replace the simulated inputs.

For a long-range mission, the operator selects rough waypoints on a satellite map and OpenRouteService builds a global reference route. Localization fuses GNSS, LiDAR SLAM, and other inputs to transform the route into the robot's frame. An 8 m lookahead selects the local goal. The semantic map guides the route to that goal and the choice of footholds.

---

### 3. Main results and findings
{: id="roam-results"}

**Alpine field hikes.** ANYmal D completed a **10.1 km** route in Zermatt with **1,220 m** of descent and **96.7%** time-based autonomy. The **2.38 km** route around Seealpsee reached **97.5%** autonomy. A missed construction fence in segmentation, safety concerns near the lake, and an impassable gate led to human intervention. Each route was run once.

<div align="center">
  <img src="/images/vln/ROAM-alpine-hikes.webp" alt="Zermatt and Seealpsee routes and trailside photographs" width="100%" loading="lazy" decoding="async" style="aspect-ratio:1437/1442" />
<figcaption>Figure 3. Zermatt and Seealpsee trajectories and photographs along gravel slopes, trails beside railway tracks, lakeshores, and pastures.</figcaption>
</div>

**Campus route comparison.** On a **1.2 km** course at Hönggerberg, ROAM bypassed obstacles when the global route strayed into bushes and identified a mannequin on the path. It detoured across grass after reading a construction sign and returned to the trail after reading the sign marking the end of construction. The geometry-only baseline continued into the construction area. ViNT followed previously recorded goal images, hit the barrier, and required human intervention.

<div align="center">
  <img src="/images/vln/ROAM-campus-comparison.webp" alt="Comparison of three navigation methods on the campus route" width="100%" loading="lazy" decoding="async" style="aspect-ratio:1312/1466" />
<figcaption>Figure 4. The campus comparison covers global route offsets (A), mannequin avoidance (B), and how risk maps, preference maps, and field trajectories changed after reading construction signs (C).</figcaption>
</div>

**Static-image path evaluation.** The authors planned paths with A* on the semantic risk map and compared them with VLM outputs consisting of direct pixel coordinates or selected markers. Table 1 pools trajectory pixels across **27 images valid for all methods**. For ROAM A*, **99.1%** of path pixels fell within human-annotated safe areas and **86.8%** within preferred areas. The ratios were **90.0% / 55.0%** for a straight line and **67.0% / 36.3%** for the goal-conditioned pixel-coordinate method. For **27/27** ROAM A* paths, the endpoint lay no farther from the goal than **20%** of the straight-line distance between the start and goal.

<div align="center">
  <img src="/images/vln/ROAM-output-abstractions.webp" alt="VLM output interfaces and static-image path evaluation" width="100%" loading="lazy" decoding="async" style="aspect-ratio:939/1457" />
<figcaption>Figure 6. VLM output abstractions range from semantic labels to joint actions (A). The evaluation compares paths on the same image (B) and aggregates safe-area and preferred-area metrics (C).</figcaption>
</div>

**Prompt ablation.** Across 12 images containing signs, the full prompt achieved a macro-averaged IoU of **0.904**. It dropped to **0.612** with fixed labels and to **0.803** when directional terms were allowed. Labels need to account for the context and refer to regions the segmenter can locate.

---

### 4. Limitations
{: id="roam-limitations"}

Long-range navigation still requires a global reference route. The field deployment relied on a cloud-hosted VLM and network access, and the main experiments took place in daylight with good visibility. Segmentation errors can undermine correct VLM judgments. Visual reasoning remains unreliable for contact properties such as thin ice or deep mud and for judging stair heights beyond the robot's capabilities.

## 10. CityLoop (2026)
{: id="cityloop"}
——A city-scale navigation loop from user request to physical arrival

📄 **Paper**: [arXiv:2612.09755](https://arxiv.org/abs/2612.09755) · [Code](https://github.com/lalayang123456-ctrl/cityloop)

### Takeaways
{: id="cityloop-takeaways"}

CityLoop connects online map navigation, 2D Gaussian Splatting simulation, and physical robots through a shared policy interface with controllable localization perturbations. RouteGround trains models on route understanding, visual landmark grounding, conflicts between navigation tools and visual evidence, and complete-route execution. It reports both keypoint decision accuracy and full-route 2DGS success, showing that local recognition alone cannot stand in for end-to-end route evaluation. The project can inform our task definitions from request and destination resolution through arrival verification, while motivating explicit reporting of localization error on long city routes.

### 1. Background / problem
{: id="cityloop-background"}

Urban navigation often evaluates global map routes, first-person visual recognition, and robot control separately, obscuring how localization errors affect the full system. CityLoop studies disagreement between route guidance and visual evidence, error accumulation over long routes, and arrival decisions.

### 2. Method / contributions
{: id="cityloop-method"}

One policy interface connects an online navigation service, MatrixCity 2DGS simulation, and a Unitree G1 robot, with perturbations to localization position and heading. The system first resolves a user request to a valid destination and obtains a global route. During execution, the policy uses the instruction, a short visual history, navigation context, and action history. Success requires actively issuing a stop action within the valid destination threshold.

<div align="center">
  <img src="/images/vln/CityLoop-sandbox.webp" width="90%" loading="lazy" alt="A single policy receives a map route and uses recent egocentric views to move or stop. All three back ends share the action and termination interface." />
<figcaption>Source: CityLoop, Fig. 1. A single policy receives a map route and uses recent egocentric views to move or stop. All three back ends share the action and termination interface.</figcaption>
</div>

RouteGround fine-tunes Qwen3-VL-4B on four capability groups covering navigation-context understanding, visual grounding at keypoints, arbitration between route tools and first-person evidence, and complete closed-loop route execution. Counterfactual samples teach the model to choose between route guidance and visible road evidence when they conflict.

<div align="center">
  <img src="/images/vln/CityLoop-curriculum.webp" width="90%" loading="lazy" alt="The four training sets cover route interpretation, grounding at junctions, conflicting guidance, and complete routes." />
<figcaption>Source: CityLoop, Fig. 3. The four training sets cover route interpretation, grounding at junctions, conflicting guidance, and complete routes.</figcaption>
</div>

A GPS offset can trigger a turn cue one junction early. The recent street views let the policy check whether it has reached the intended junction. In Table 3, adding conflict examples raises medium-error keypoint accuracy from 16.6% to 61.0%. Adding full routes then lowers that score to 59.0% but raises closed-loop success under the same perturbation from 20.0% to 32.0%. Both measurements matter when selecting a training checkpoint.

### 3. Main results and findings
{: id="cityloop-results"}

Keypoint decision accuracy reaches 78.4% without localization error and 59.0% under medium error. Full-route success in 2DGS is 46.0% and 32.0%, respectively. In a preliminary zero-shot physical evaluation, the system succeeds in 6 of 20 trials. These figures describe different evaluation levels and should not be collapsed into one success rate.

### 4. Limitations
{: id="cityloop-limitations"}

Full-route success drops substantially under localization error, and the physical evaluation is small. The code is public, while the availability and licensing of complete map and trajectory data require further verification.

---

## 11. STEMFly (2026)
{: id="stemfly"}
——Multisensor context, temporal observations, and arrival verification for kilometer-scale UAV-VLN

📄 **Paper**: [arXiv:2612.11683](https://arxiv.org/abs/2612.11683) · [Code](https://github.com/iLearn-Lab/NeurIPS26-STEMFly)

### Takeaways
{: id="stemfly-takeaways"}

STEMFly targets long-range UAV instruction following on OpenUAV, combining IMU and depth cues, informative historical frames, and arrival verification in a vision-language navigation model. The modules address flight-state context, redundant observations, and termination decisions. The paper reports both original and revised OpenUAV protocols, so comparisons need to state the split and protocol version. The work extends outdoor embodied navigation to aerial routes, whose motion constraints differ from those of ground robots.

### 1. Background / problem
{: id="stemfly-background"}

Long flights can lose pose changes and previously seen landmarks when the model relies only on RGB and sparse keyframes. The UAV must also decide whether it has actually reached the goal, avoiding premature termination or unnecessary flight near the target.

### 2. Method / contributions
{: id="stemfly-method"}

At each step, STEMFly receives front, left, right, downward, and rear camera images plus a 6-DoF pose, then predicts a relative displacement waypoint. Sensor-Augmented Prompt Injection converts IMU and depth readings into language prompts. Temporal-Diversity Frame Selection chooses historical frames based on visual differences. Memory-Augmented Success Verification retrieves representative frames from successful trajectories and compares them with the current view before stopping.

<div align="center">
  <img src="/images/vln/STEMFly-framework.webp" width="90%" loading="lazy" alt="SAPI encodes sensor state, TDFS selects visually distinct history frames, and MASV checks the current destination against visual memories of successful stops." />
<figcaption>Source: STEMFly, Fig. 1. SAPI encodes sensor state, TDFS selects visually distinct history frames, and MASV checks the current destination against visual memories of successful stops.</figcaption>
</div>

Experiments use multimodal OpenUAV trajectories and report repeated runs on Test Unseen Object and Test Unseen Map under both the original and revised protocols. Success requires the final position to be within 20 m of the target.

<div align="center">
  <img src="/images/vln/STEMFly-evaluation.webp" width="90%" loading="lazy" alt="On the same flight, a small downward depth change triggers a collision under the original evaluator. The revised evaluator allows flight to continue." />
<figcaption>Source: STEMFly, Fig. 2. On the same flight, a small downward depth change triggers a collision under the original evaluator. The revised evaluator allows flight to continue.</figcaption>
</div>

Both the model and the evaluator affect termination. On Test Unseen Object in Table 1, original-protocol success is 30.31% for STEMFly and 22.42% for TravelUAV, a difference of 7.89 percentage points. Under the revised protocol the scores are 43.03% and 36.25%, with LongFly at 43.87%. Compare models within each protocol and log both collision decisions on the same flight to distinguish goal recognition from early termination by the evaluator.

### 3. Main results and findings
{: id="stemfly-results"}

On the original Test Unseen Object evaluation, the result summarized in the weekly report is an absolute SR gain of 7.89 percentage points, a 6.32-point SPL gain, and a 9.25 m reduction in navigation error. The authors report consistent gains under the revised protocol. OpenUAV contains 12,149 human-collected trajectories, typically 50–500 m long.

### 4. Limitations
{: id="stemfly-limitations"}

Results under the original and revised protocols need separate interpretation, and public baselines may not all have been rerun under the same version. UAV altitude, attitude, and dynamics differ substantially from ground robots, so these findings do not directly establish performance for urban ground navigation.

---

## 12. Journey (2026)
{: id="journey"}
———A person walks 430 km with cameras, aligning pedestrian motion with 360° surroundings

📄 **Paper**: [arXiv:2612.12714](https://arxiv.org/abs/2612.12714) · [Project Page](https://www.journey.insait.ai)

### Key takeaways
{: id="journey-takeaways"}

1. **Video paired with panoramas is a useful combination for spatial-intelligence data.** Video records how the observer moves and how the scene changes over time, while panoramas capture the surrounding space. Synchronizing both lets models learn motion and environment together.
2. **A low-cost, single-person collection can still reach substantial scale.** One backpack carried three consumer devices—a camera, an action camera, and a GNSS receiver—for 430 km over 15 days. Large-scale data collection does not always require a vehicle fleet or professional surveying equipment.
3. **Turn all devices together to synchronize their clocks.** Comparing only their angular-velocity curves around the vertical axis aligns camera clocks to GPS time, with median errors of 0.5 ms for panoramas and 25 ms for video. The method transfers to other multi-sensor backpacks and robot platforms.
4. **Publish uncertainty for every GPS point so benchmark errors remain interpretable.** A stated GNSS reference floor helps separate model error from reference error, a detail missing from many datasets.
5. **Off-road routes expose failure modes hidden by roads.** On beaches, in forests, and in fields, accumulated SLAM drift and the road-and-city bias of cross-view localization both become more pronounced. Fine-tuning on Journey substantially narrows these gaps.

### 1. Background / Problem
{: id="journey-background"}

Spatial intelligence needs to model how a moving observer's view changes with motion and scene. This requires data with three properties: **diversity** in scenes and movement, **scale** across large geographic areas and continuous long routes, and **spatiotemporal alignment** that places views and motion in one coordinate frame. Existing datasets often capture driving on city roads (KITTI-360, MARS), panoramas without video (VIGOR, street-view datasets), or short or repetitive urban walks (LaMAria, KilometerVision). They also rarely publish GPS uncertainty, so they cannot meet all three needs at once.

### 2. Method / Contributions
{: id="journey-method"}

<div align="center">
  <img src="/images/si/Journey-overview.webp" width="100%" alt="Overview of the Journey dataset" loading="lazy" decoding="async" />
<figcaption>Journey overview. The left panel shows the 430 km, 15-day walking route. The upper middle panel shows varied beaches, forests, and streets. The lower middle panel aligns panoramas and video to one GPS track. The right panel shows three example tasks for geospatially anchored world models, SLAM, and cross-view localization.</figcaption>
</div>

**Overall framework.** Journey has three parts. The **capture equipment and protocol** record panoramas, video, GPS, and IMU along a 430 km route. A **seven-stage processing pipeline** aligns data from three devices to a shared clock and geographic frame, then adds poses, depth, terrain labels, and anonymization. Three **benchmarks**, Journey-WorldBench, Journey-SlamBench, and Journey-CVL, demonstrate the data's value for spatial-intelligence tasks.

| Dimension | Typical datasets | Journey |
|---|---|---|
| Observer motion | Driving smoothly along roads | Walking, including turns, slopes, and off-road sections |
| Visual modalities | Video only or panoramas only | Synchronized video and 360° panoramas |
| Scenes | Mostly urban roads | Cities, fields, forests, beaches, and coasts, with about half the route off paved roads |
| Localization reference | GPS accuracy often unreported | Uncertainty for every 1 Hz fix, with 22 cm median for corrected points and 1.8 m for uncorrected points |

#### 2.1 Capture equipment and protocol
{: id="21-采集装备与协议"}

<div align="center">
  <img src="/images/si/Journey-rig.webp" width="60%" alt="Journey capture equipment" loading="lazy" decoding="async" />
<figcaption>Capture rig. An Insta360 X4 panorama camera sits atop a backpack pole, and the UM981 GNSS receiver is mounted on the side. A DJI Osmo Action 6 forward-facing camera is attached to the right shoulder strap. The two cameras are not rigidly connected, so their relative pose must be estimated during processing.</figcaption>
</div>

- **Input devices.** An Insta360 X4 captures a 72 MP panorama about every 11 s. A DJI Osmo Action 6 records forward-facing 1080p video at 30 fps with stabilization disabled, preserving natural motion and 1 kHz IMU data. A UM981 receiver supports Galileo HAS precise point positioning, reaching about 20 cm accuracy after convergence, and outputs a 1 Hz track and 100 Hz IMU.
- **Design constraints.** One person walks 6–12 hours a day for two weeks without outside support, so the rig must be light, power-efficient, well ventilated, and easy to assemble. The collection occupies 2.7 TB.
- **Protocol.** Each morning, the cameras record a calibration QR code that refreshes on a phone screen. The code encodes phone time, which is aligned to UTC using the phone's GPS log. During breaks, the devices are powered off and restarted at roughly the same location to preserve route continuity. The collection includes 15 continuous walking days and one recovery day to fill GPS and camera gaps.

#### 2.2 Seven-stage processing pipeline
{: id="22-七阶段处理流水线"}

<div align="center">
  <img src="/images/si/Journey-pipeline.webp" width="100%" alt="Journey processing pipeline" loading="lazy" decoding="async" />
<figcaption>Processing pipeline. Raw data from three devices passes through seven stages: raw processing, time synchronization, GNSS processing, registration, anonymization, stabilization, and view-group generation. Outputs include level panoramas, stabilized and unstabilized video, terrain-labeled tracks, 6-DoF poses, and eight-view depth groups.</figcaption>
</div>

1. **Raw processing.** Panoramas are stitched into 11,904 × 5,952 equirectangular images. The 1,448 images (3.9%) affected by a loose lens protector are restitched and repaired with masks. Capture times and IMU data are extracted for each panorama, along with video timecodes, camera poses, and fisheye intrinsics.
2. **Time synchronization.** Morning QR-code calibration gives a global alignment, followed by fine-grained alignment using the shared turns described below. Fine corrections are obtained for 99% of panorama groups and 96% of videos.
3. **GNSS processing.** Horizontal uncertainty (DRMS) is calculated from the 1σ errors in NMEA GST messages. RTKLIB performs post-processed differential corrections for the recovery day. OpenStreetMap adds three labels to the route: scene type, path type, and paved or unpaved surface.
4. **Registration.** Poses are unified in a local east-north-up (ENU) frame. IMU gravity levels the panoramas. OKVIS2-X performs visual-inertial odometry for video and incorporates uncertainty-weighted GPS. Dense RoMa v2 matches and MAGSAC identify links between adjacent segments, revisits, and loop closures. Daily pose-graph optimization then reduces median GPS residuals to 0.4–1.1 m. Panoramas are registered to nearby video frames, giving 94.6% of panoramas a complete 6-DoF pose with a median reprojection error of 0.5 px.
5. **Anonymization.** EgoBlur and SCRFD blur faces, and YOLO11 blurs license plates. Panoramas are split into 20 perspective views for processing, with MobileSAM refining the masks.
6. **Stabilization.** Gyroflow uses the camera's orientation stream, lens parameters, and rolling-shutter readout time to generate offline pinhole video with a 90.0° × 58.7° field of view. Stabilization rotations update each frame's pose while position remains fixed. Both stabilized and original shaky video are provided.
7. **View-group generation.** Each leveled panorama is split into eight pinhole views at 1920 × 1080 resolution and a 122° × 91° field of view. Yaw spacing is 45°, with the first view facing the direction of travel. Depth Anything 3 jointly estimates metric depth consistent across views, stored losslessly.

**Reader challenge 1 — How can shared turns align clocks across devices?**

All three devices are attached to the same person. When the person turns, each device senses the same rotation around the vertical axis. Sliding each device's turn-rate curve along the time axis and finding its best match with the GPS receiver's curve reveals the clock offset. Projecting the gyroscope onto the gravity direction makes the estimate independent of how a device is mounted.

> **Example.** In a 60 s video segment, the forward camera detects turns at 12.30 s and 41.80 s. The GPS receiver records them at 12.42 s and 41.92 s. The method slides the camera curve from −6 s to +6 s in 10 ms steps and calculates Pearson correlation for each offset. The strongest match occurs at +120 ms, then parabolic interpolation refines it to +118 ms. A block is accepted when the absolute correlation exceeds 0.5. Video is divided into 60 s blocks, and the median offset across valid blocks corrects the full recording. At least three valid blocks are required. Panoramas use blocks of 10 images, about 2 minutes. The median deviation from the global correction is 0.5 ms for panoramas and 25 ms for video. The video camera sits on a shoulder strap rather than a rigid mount, so its estimates vary more.

#### 2.3 Dataset statistics
{: id="23-输出数据统计"}

<div align="center">
  <img src="/images/si/Journey-statistics.webp" width="100%" alt="Journey dataset statistics" loading="lazy" decoding="async" />
<figcaption>Dataset statistics. Scene, path, and surface labels show route diversity. GPS uncertainty has two modes, with medians of 22 cm for corrected points and 1.8 m for uncorrected points. Video segments are 2.0 m apart at the median and at most 56 m apart, forming continuous tracks up to 169 km. Median synchronization error is 0.5 ms for panoramas and 25 ms for video.</figcaption>
</div>

- **Scale.** 102.6 hours of video, 37,250 panoramas, and 430.2 km of geolocated imagery.
- **Diversity.** Cities account for 28.1%, forests 15.1%, fields 13.1%, coasts 11.7%, and beaches 8.2%. About 51% of the route is paved and 29.3% is unpaved.
- **Continuity.** Adjacent segments nearly touch. 88% are less than 10 m apart, and connections between days are within 8 m, allowing videos to form tracks far longer than any single recording.

#### 2.4 Application 1 — Geospatially anchored world models (Journey-WorldBench)
{: id="24-应用一地理锚定的世界模型journey-worldbench"}

**Task setup.** The benchmark selects 80 clips from three held-out days, with 20 each from fields, beaches, forests, and cities. Given 7.7 s of real video context, the recorded camera trajectory, and panoramas captured during the segment, a model generates 28.8 s of video along the trajectory. Metrics include static-region PSNR (mPSNR), mLPIPS, DreamSim, and camera-pose errors RotErr and TransErr. Depth Anything 3 estimates poses from generated video. SAM 3 masks dynamic objects such as cars, people, and animals because panoramas do not determine their motion.

**Reader challenge 2 — How can sparse panoramas anchor video generation?**

Panoramas arrive only every 9–11 s, like landmark photos along a route. A world model can invent unseen buildings while generating a scene. Panoramas show what the location actually looks like. The authors reproduce the Seoul World Model approach with Cosmos-Predict2.5-2B, calling it **SWM-J**, and provide panoramas in three ways:

```mermaid
graph TD
    A["7.7 s real context frames"] --> G["SWM-J (Cosmos-Predict2.5-2B)"]
    P["Panoramas from the clip"] --> R["Reference views: panoramas split into perspective views"]
    P --> W["Reprojection: panorama and depth warped to target camera poses"]
    P --> S["Sink frame: panorama closest to the end of the current block"]
    T["Recorded camera trajectory"] --> W
    R --> G
    W --> G
    S --> G
    G --> O["Generate a 77-frame video block"]
    O -- "History for the next block" --> G
```

- **Reference views.** Panoramas are split into perspective views and supplied as appearance references.
- **Reprojection.** Panorama depth warps the panorama to the target camera pose, providing a roughly aligned geometric view.
- **Sink frame.** Training uses the real frame at the end of a block as a target hint. At test time, no future real frame is available, so the closest panorama to the block's end is used to avoid future-data leakage.
- Inference generates four autoregressive blocks of 77 frames each. The first follows the real context, and each later block uses the model's previous output as history.

**Why use real video instead of interpolated panorama video?** Street-view datasets often lack video, so the original SWM method interpolates between adjacent panoramas to create pseudo-video for training. Journey contains real video, enabling a controlled comparison that changes only whether the target video is real or interpolated while keeping panoramas the same.

#### 2.5 Application 2 — Long-range SLAM evaluation (Journey-SlamBench)
{: id="25-应用二长距离-slam-评测journey-slambench"}

- **Terrain subset.** 32 five-minute clips, with eight each from fields, beaches, forests, and cities.
- **Long-duration subset.** 24 recordings lasting 20–70 minutes, plus three full-day recordings lasting 4.8–8.4 hours and covering 21.9–36.0 km.
- Seven SLAM/VIO methods are evaluated with fixed inputs, without GNSS, and without tuning for Journey.

**Reader challenge 3 — How do ATE and RPE differ, and why can one stay stable while the other explodes?**

RPE (relative pose error) asks how much a system drifts over each 100 m, like checking whether each step is accurate. ATE (absolute trajectory error) asks how far the full trajectory ends from the true position after alignment to GNSS. Small errors at each step, especially heading errors, accumulate. RPE can therefore remain nearly constant while ATE grows rapidly with distance.

> **Example.** Suppose the system drifts only 1.1% per 100 m, about 1.1 m, matching OKVIS2-X's RPE. After a five-minute walk of roughly 0.3 km, the error remains a few meters, and the paper reports 3.62 m ATE. If every 100 m also adds 0.5° of heading error, after 300 such windows—about 30 km, a full day's distance—the heading has accumulated by more than 100°. The remaining route then points in the wrong direction, and endpoint error can reach kilometers. The paper reports 1,754 m full-day ATE for OKVIS2-X while RPE remains 1.23%. Long Journey routes expose problems that short benchmarks miss.

#### 2.6 Application 3 — Cross-view localization off road (Journey-CVL)
{: id="26-应用三非道路场景的跨视角定位journey-cvl"}

Cross-view localization takes a ground panorama and an aerial image centered near the camera, in the VIGOR format, and estimates the camera's location in the aerial image, plus heading when it is unknown. The test set contains 9,729 panoramas grouped by scene (city, field, forest, beach) and route type (road, dirt road, off road). Four methods pretrained on VIGOR are evaluated: CCVPE, HC-Net, FG², and Loc². Each is tested zero-shot and after fine-tuning on Journey data from other days.

### 3. Core results / Findings
{: id="journey-results"}

<div align="center">
  <img src="/images/si/Journey-world-model-results.webp" width="70%" alt="A Journey-trained world model generates video along new real-world routes" loading="lazy" decoding="async" />
<figcaption>A Journey-trained world model generates video along new real-world routes. Examples show turns and U-turns, a new path away from the recorded route with moving traffic on a bridge, a viewpoint raised by 12 m, and a five-minute generation along a 290 m route.</figcaption>
</div>

**World models**

- Zero-shot methods make at most a 0.35 dB mPSNR improvement when given real panoramas, suggesting that current models use real visual anchors only to a limited extent. Point-cloud memory methods have weak camera control and need denser point clouds than sparse panoramas provide.
- Training on Journey works better. Fine-tuning WorldCrafter reduces translation error by 40%. SWM-J trained for 10k steps reaches 14.94 mPSNR and 0.123 DreamSim, the best overall result.
- The training-data comparison in Table 4 shows that **paired real panoramas and video** improve mPSNR by 3.4 dB over panoramas paired with interpolated video, and reduce rotation error to about one seventh (0.021 vs. 0.156). Video without panoramas reaches only 13.11 mPSNR. Synthetic CARLA data provides little help for walking scenes. Training with **unstabilized original video** also improves scores on a stabilized test set (14.62 vs. 14.28), showing the value of motion diversity.
- In a consistency test where a route is walked out and back, every method degrades on the second pass. High initial quality does not guarantee consistent revisits. Journey training narrows the gap, but does not remove it. Quality in five-minute generations stabilizes during the first minute.

**SLAM**

- Terrain matters. Beaches are hardest because of sand, waves, and strong backlighting. ORB-SLAM3 in VIO mode tracks only 52% of beach routes. DPVO performs best on beaches with 2.20 m ATE, possibly because the ground has fine texture. OKVIS2-X reaches 1.65 m in fields, while feature-based ORB-SLAM3 VO reaches 1.3–3.1 m in cities and tree-lined streets. Inertial methods are more stable across terrain.
- Over long routes, OKVIS2-X RPE stays nearly constant while ATE grows from 3.62 m after five minutes to 1.75 km over a full day. Loop closure reduces this to 1.50 km. Pure-vision methods degrade more on long routes. AMB3R-SLAM has strong local accuracy, with 1.79% RPE on five-minute clips and below 4% over 70 minutes, but degrades at full-day scale. The authors recommend adding inertial constraints to learned SLAM.

**Cross-view localization**

- Zero-shot errors are several times higher than on city benchmarks. Off-road errors are 2–3.5 times those on roads, and in some cases approach the error from simply guessing the center of the aerial image.
- Fine-tuning on Journey helps every model, especially off road. For CCVPE with known heading, median error falls from 8.6 m to 3.2 m overall and from 19.9 m to 6.7 m off road. Off-road error remains much higher than road error.
- Without retraining, combining adjacent panoramas with synchronized camera motion lowers each model's error by up to about one quarter.

### 4. Limitations
{: id="journey-limitations"}

One person collected the data in a single region and season, during daylight, limiting variation in lighting, weather, and crowds. About half of the route has uncorrected GPS, with 1.8 m median uncertainty, which limits its precision as ground truth for SLAM and localization.

# Related work and further reading
{: id="outdoor-related-readings"}

The following works include outdoor evaluation or general navigation policies but are not centered exclusively on outdoor navigation. Their detailed readings remain in the original collections. Different benchmarks are not ranked together.

- **[ABot-N1](/en/VLN-Papers/#abot-n1):** Includes urban-scale ABotN-PointBench outdoor point-goal evaluation and social-compliance analysis. The outdoor split uses success within three collisions (SR<3col), not directly comparable to indoor zero-collision success (SR<1col). The reading remains in the instruction-following collection.
- **[CanonNav](/en/VLN-Papers-Extended/#canonnav):** Covers CitySim outdoor campuses, AWS Hospital interiors, and outdoor robot deployment as a cross-scenario visual navigation policy.
- **[NoMaD](/en/VLN-Papers-Extended/#nomad):** Unifies exploration and image-goal navigation indoors/outdoors; a useful foundational diffusion policy, not an outdoor-specific method.
- **[SparseVideoNav](/en/VLN-Papers-Extended/#sparsevideonav):** Real tests span courtyards, parks, night plazas, and mountains, relevant to lighting and cross-environment generalization.
- **[VL-Nav](/en/VLN-Papers-Extended/#vl-nav):** Includes an Outdoor open-area evaluation but remains primarily goal navigation.

This collection focuses primarily on outdoor ground robots and includes STEMFly as an adjacent kilometer-scale UAV-VLN case. Aerial and ground platforms use different motion and success criteria, so their results are not combined in one leaderboard. Autonomous driving remains a separate task; WorldVLN and Qwen-Drive are not moved here. General instruction-following methods are not relocated merely because they include an outdoor demonstration.

# References
{: id="参考资料"}

## Paper references
{: id="论文引用"}

1. **WayTrace** (2026). Manthan Patel, Jonas Frey, Pascal Roth, Marco Hutter, Cesar Cadena. *WayTrace: A Map-to-Language-to-Trace Hierarchy for Embodied Urban Navigation*. arXiv: [2611.05129](https://arxiv.org/abs/2611.05129).
2. **CausalNav** (2026). First Scene Graph-based Semantic Navigation for Dynamic Outdoor Environments. arXiv: [2601.01872](https://arxiv.org/abs/2601.01872) · IEEE RA-L
3. **DA-Nav** (2026). Ye Yuan et al. *DA-Nav: Direction-Aware City-Scale Vision-Language Navigation*. arXiv: [2607.11638v2](https://arxiv.org/abs/2607.11638v2).
4. **CityWalker** (2025, v3). *CityWalker: Learning Embodied Urban Navigation from Web-Scale Videos*. arXiv: [2411.17820v3](https://arxiv.org/abs/2411.17820v3).
5. **UrbanNav** (2026, v2). *UrbanNav: Learning Language-Guided Urban Navigation from Web-Scale Human Trajectories*. arXiv: [2512.09607v2](https://arxiv.org/abs/2512.09607v2).
6. **MOSU2** (2026). *MOSU2: Long-range Navigation System with Multi-modal Scene Understanding*. arXiv: [2611.11148v1](https://arxiv.org/abs/2611.11148v1). Predecessor **MOSU** (2025): [2507.04686v1](https://arxiv.org/abs/2507.04686v1).
7. **LM-Nav** (2022). *LM-Nav: Robotic Navigation with Large Pre-Trained Models of Language, Vision, and Action*. arXiv: [2207.04429v2](https://arxiv.org/abs/2207.04429v2).
8. **Compass 1** (2026). Hai Zhang, Siqi Liang et al. *Compass 1: Towards Open-World and Persistent Embodied Navigation from Monocular RGB Videos*. arXiv: [2611.12087v1](https://arxiv.org/abs/2611.12087v1).
9. **ROAM** (2026). Takahiro Miki et al. *Bridging vision-language reasoning and learned control for legged navigation in the wild*. [arXiv:2611.25215v1](https://arxiv.org/abs/2611.25215v1) · [Science Robotics 2026](https://doi.org/10.1126/scirobotics.aee1549).
10. **CityLoop** (2026). *CityLoop: Sandbox for Tool-Grounded Urban Navigation*. arXiv: [2612.09755](https://arxiv.org/abs/2612.09755).
11. **STEMFly** (2026). *STEMFly: Enhancing UAV Vision-Language Navigation via Sensor Grounding, Temporal Diversity and Episodic Memory*. arXiv: [2612.11683](https://arxiv.org/abs/2612.11683).
12. **Journey** (2026). Nedko Savov, Sombit Dey, Lorenzo Venturoli, Danda Pani Paudel, Xi Wang, Luc Van Gool. *Journey Dataset: Connecting Scenes and Motion Along a 400km Walk*. arXiv: [2612.12714](https://arxiv.org/abs/2612.12714) · [Project Page](https://www.journey.insait.ai).
