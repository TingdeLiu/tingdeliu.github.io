---
layout: post
lang: en
translation_id: vln-leaderboard
permalink: /en/VLN-Leaderboard/
source_path: _posts/research/2026-12-01-VLN-Leaderboard.md
source_url: /VLN-Leaderboard/
source_revision_date: 2026-12-26
translation_updated: 2026-12-26
title: "Embodied Navigation Leaderboard"
date: 2026-12-26
translation_scope: complete
tags: [VLN, Embodied Navigation, Benchmark, Robotics]
categories: research
comments: false
author: Tingde Liu
toc: true
toc_expand: 2
excerpt: "20 filterable leaderboards covering continuous and discrete routes, goal navigation, dialog, demand-driven navigation, visual tracking, aerial and social navigation, with cross-benchmark comparisons."
---


* Contents
{:toc}

> Use the overview to jump to any of the 20 tables. See [⑳ GOAT-Bench](#goat-bench) for multimodal lifelong navigation. Alongside [Section 6 of the VLN survey](/en/VLN-Survey/#6-vln-主流数据集), see ⑭ R4R and ⑮ RxR for long and multilingual routes, ⑯ CVDN and ⑰ DDN for dialog and demand-driven tasks, and ⑫ OpenUAV, ⑱ AerialVLN and ⑲ OpenFly for flight.
>
> The tables are generated from the same data as the leaderboards in [Instruction Following](/en/VLN-Papers/#性能排行榜) and [Goal Navigation](/en/VLN-Papers-Extended/#goal-nav-leaderboard), so the pages always match. Click a model name to open the paper reading or the source of the scores; the [VLN survey](/en/VLN-Survey/) covers the methods.

# 1. Overview
{: id="overview"}

The overview compares listed, non-gray entries only. For grouped tables it uses the first group, shown after the method. Scores are GP in meters for ⑯ CVDN, NSR (%) for ⑰ DDN and SR (%) elsewhere.

<!-- leaderboard:summary generated from _data/leaderboards/*.json by scripts/leaderboards.py; do not edit -->

| Leaderboard | Task | Entries | Leading method (non-gray rows) | Best score |
|:-----|:-----|:----:|:-----|:----:|
| [① R2R-CE](#r2r-ce) | Instruction following | 62 | [Navigent (multi-view)](/en/Agentic-Navigation-Papers/#navigent) | SR 84.0 |
| [② RxR-CE](#rxr-ce) | Instruction following | 52 | [NavGPT-3 (four views · Astra)](/en/Agentic-Navigation-Papers/#navgpt-3) | SR 90.43 |
| [③ R2R · REVERIE · SOON](#r2r-reverie) | Instruction following | 18 | [UAGM (panoramic)](/en/VLN-Papers/#uncertainty-aware-gaussian-map) · R2R | SR 78.3 |
| [④ Closed-set object goals · ObjectNav (HM3D · MP3D · Gibson)](#objectnav) | Goal navigation | 37 | [Hydra-Nav (monocular)](/en/VLN-Papers-Extended/#hydra-nav) · HM3D-v2 | SR 84.8 |
| [⑤ Open-vocabulary object goals · HM3D-OVON](#hm3d-ovon) | Goal navigation | 25 | [Hydra-Nav (monocular)](/en/VLN-Papers-Extended/#hydra-nav) | SR 66.3 |
| [⑥ Image goals · HM3D-IIN / Image-Goal](#image-goal) | Goal navigation | 5 | [GaussNav (monocular)](/en/VLN-Papers-Extended/#gaussnav) · HM3D-IIN | SR 72.5 |
| [⑦ Point goals · Point-Goal](#point-goal) | Goal navigation | 2 | [WAM-Nav (monocular)](/en/VLN-Papers-Extended/#wam-nav) · Clutter/Intern (Point-Goal) | SR 80.4 |
| [⑧ Multimodal goals and custom benchmarks](#multimodal-goal) | Goal navigation | 22 | [X-NavDP (monocular)](/en/VLN-Papers-Extended/#x-navdp) · IsaacLab 40-Scenes (Point-Goal) | SR 84.28 |
| [⑨ LHPR-VLN · Long-horizon multi-stage navigation](#lhpr-vln) | Long-horizon multi-stage | 23 | [FantasyVLN](https://github.com/Fantasy-AMAP/fantasy-vln) · Aggregate | SR 2.44 |
| [⑩ Physically realistic simulation · VLN-PE (R2R · humanoid)](#vln-pe) | Instruction following | 11 | [DualVLN (monocular)](/en/VLN-Papers/#dualvln) | SR 51.60 |
| [⑪ Embodied visual tracking · EVT-Bench](#evt-bench) | Target tracking | 46 | [CoMaTrack (multi-view)](https://arxiv.org/abs/2603.22846) · Single-target STT | SR 92.1 |
| [⑫ Aerial navigation · OpenUAV (TravelUAV)](#openuav) | UAV instruction navigation | 25 | [FreqNav (front + down views)](https://arxiv.org/abs/2608.00970) · Test Seen | SR 51.55 |
| [⑬ Social navigation · Social-HM3D / Social-MP3D](#social-nav) | Social navigation | 12 | [NavThinker](https://arxiv.org/abs/2603.15359) · Social-HM3D | SR 59.46 |
| [⑭ R4R · Val Unseen](#r4r) | Long routes | 7 | [HAMT](https://arxiv.org/pdf/2110.13309) | SR 44.6 |
| [⑮ RxR · Test](#rxr) | Multilingual routes | 5 | [Multilingual HAMT](https://arxiv.org/pdf/2110.13309) | SR 53.12 |
| [⑯ CVDN · Test Unseen](#cvdn) | Dialog navigation | 4 | [HAMT](https://arxiv.org/pdf/2110.13309) | GP 5.58 |
| [⑰ DDN · Unseen Scene / Unseen Ins.](#ddn) | Demand-driven navigation | 3 | [Find What You Want](https://arxiv.org/pdf/2309.08138) | NSR 16.1 |
| [⑱ AerialVLN / AerialVLN-S · Test Unseen](#aerialvln) | Aerial navigation | 8 | [CMA](https://arxiv.org/pdf/2308.06735) · AerialVLN | SR 1.6 |
| [⑲ OpenFly · Test Unseen](#openfly) | Aerial navigation | 7 | [OpenFly-Agent](https://arxiv.org/pdf/2502.18041) | SR 22.6 |
| [⑳ GOAT-Bench · Multimodal lifelong navigation](#goat-bench) | Multimodal lifelong navigation | 27 | [GSMem (monocular)](/en/Agentic-Navigation-Papers/#gsmem) · Val Unseen | SR 67.2 |

<!-- /leaderboard:summary -->

# 2. Leaderboards
{: id="leaderboards"}

The reading rules (paradigm, Closed API badge, gray rows, bold) are in [How to read the tables](#how-to-read) near the end.

<div id="lb-filter-bar" class="lb-filter-bar"></div>

## 2.1 Instruction following
{: id="instruction-following"}

The agent follows a route description to the destination. ①② use VLN-CE continuous environments; ③ uses Matterport3D discrete navigation graphs.

### ① R2R-CE
{: id="r2r-ce"}

<!-- leaderboard:r2r-ce generated from _data/leaderboards/r2r-ce.json by scripts/leaderboards.py; do not edit -->

Continuous environment · English commands · val-unseen (1839 items in total)

| Model | Year | Paradigm | Base model | SR ↑ | SPL ↑ | NE ↓ | OSR ↑ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [TERN (four views)](/en/Agentic-Navigation-Papers/#tern) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100 episodes · simulator navmesh</span> | 2026 | Training-free | GPT-6-Astra | 90.0 | 75.5 | 1.80 | 93.0 | – |
| [TERN (four views)](/en/Agentic-Navigation-Papers/#tern) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">Full split · simulator navmesh</span> | 2026 | Training-free | GPT-6.1-Sol | 87.8 | 72.1 | 1.97 | 90.8 | – |
| [ScoutNav (four views · Astra)](/en/Agentic-Navigation-Papers/#scoutnav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset</span> | 2026 | Training-free | GPT-6-Astra + Qwen3.8-27B | 86.0 | 66.1 | 2.8 | 88.0 | [Yes](https://github.com/BBYL9413/ScoutNav) |
| [ATHENA](/en/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset</span> | 2026 | Training-free | GPT-6-Astra | 86.0 | 70.0 | – | – | – |
| [Navigent (multi-view)](/en/Agentic-Navigation-Papers/#navigent) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Training-free | GPT-6 | **84.0** | 72.9 | 2.22 | 86.1 | [Yes](https://github.com/MarsLab-Navigent/Navigent) |
| [NavBrain-VLN (panoramic)](/en/VLN-Papers/#navbrain-vln) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span><sup>†</sup> | 2026 | Trained | Qwen3.5-9B | 82.5 | **75.9** | **1.55** | 86.4 | No |
| [NavGPT-3 (four views · Astra)](/en/Agentic-Navigation-Papers/#navgpt-3) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Trained | GPT-6-Astra/Qwen3-VL-8B | 81.51 | 70.42 | 2.18 | **86.99** | [Yes](https://github.com/metacognitionai/NavGPT-3) |
| [GPT-6-Astra (monocular · ultra)](/en/Agentic-Navigation-Papers/#gpt-6-astra) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset</span> | 2026 | Training-free | GPT-6-Astra | 81.3 | 71.5 | 2.9 | 83.7 | No |
| [NavBrain-VLN (monocular)](/en/VLN-Papers/#navbrain-vln) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span><sup>†</sup> | 2026 | Trained | Qwen3.5-9B | 79.5 | 69.8 | 1.94 | 85.1 | No |
| [NavBrain-VLN (panoramic)](/en/VLN-Papers/#navbrain-vln) | 2026 | Trained | Qwen3.5-9B | 79.3 | 73.1 | 2.50 | 83.9 | No |
| [ScoutNav (four views · Gemini)](/en/Agentic-Navigation-Papers/#scoutnav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset</span> | 2026 | Training-free | Gemini-3.8-Flash + Qwen3.8-27B | 79.0 | 57.7 | 3.6 | 86.0 | [Yes](https://github.com/BBYL9413/ScoutNav) |
| [Robostral Navigate (monocular)](/en/VLN-Papers/#robostral-navigate) | 2026 | Trained | Mistral-8B | 77.4 | 74.2 | 3.20 | 81.3 | No |
| [SimpleVLN (monocular)](/en/VLN-Papers/#simplevln) | 2026 | Trained | Qwen3.5-9B | 76.7 | 72.6 | 2.63 | 84.1 | No |
| [NavBrain-VLN (monocular)](/en/VLN-Papers/#navbrain-vln) | 2026 | Trained | Qwen3.5-9B | 76.5 | 67.0 | 2.82 | 83.0 | No |
| [HeadFreeVLN (panoramic)](/en/VLN-Papers/#headfreevln) <span class="lb-flag">Virtual heading</span> | 2026 | Trained | PanoVLN | 75.9 | 69.6 | 2.80 | 81.5 | – |
| [GPT-6-Astra (monocular · medium)](/en/Agentic-Navigation-Papers/#gpt-6-astra) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset</span> | 2026 | Training-free | GPT-6-Astra | 75.7 | 65.6 | 3.0 | 80.7 | No |
| [NavGPT VLA 8B (four views)](/en/Agentic-Navigation-Papers/#navgpt-3) | 2026 | Trained | Qwen3-VL-8B | 74.51 | 68.54 | 3.29 | 80.19 | [Yes](https://github.com/metacognitionai/NavGPT-3) |
| [Efficient-VLN (monocular)](/en/VLN-Papers/#efficient-vln) | 2025 | Trained | Qwen3-VL-8B | 73.2 | 65.0 | 3.29 | 78.2 | No |
| [Qwen-RobotNav (panoramic)](/en/VLN-Papers/#qwen-robotnav) | 2026 | Trained | Qwen3-VL-8B | 72.1 | 66.6 | 3.53 | 78.5 | No |
| [Talk2Escape + GTA (four views)](/en/Agentic-Navigation-Papers/#talk2escape) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset</span> | 2026 | Training-free | Gemini 3.1 Pro | 72.0 | 49.4 | 4.80 | 66.0 | No |
| [ABot-N1 (three cameras)](/en/VLN-Papers/#abot-n1) | 2026 | Trained | Qwen-3.5-4B + 2B | 70.9 | 67.5 | 3.32 | 75.2 | No |
| [Image2Nav (180° FOV)](/en/VLN-Papers/#image2sim) | 2026 | Trained | Qwen3-VL-4B | 70.3 | 65.6 | 3.71 | 76.1 | [Yes](https://github.com/MrZihan/Image2Sim) |
| [GroundingVLN (three cameras)](/en/VLN-Papers/#groundingvln) | 2026 | Trained | Qwen3.5-4B | 69.9 | 64.1 | 3.66 | 74.8 | No |
| [OmniNav (multi-view)](/en/VLN-Papers/#omninav) | 2026 | Trained | Qwen2.5-VL-3B | 69.5 | 66.1 | 3.74 | 74.6 | [Yes](https://github.com/amap-cvlab/OmniNav) |
| [RSI-Nav (monocular)](/en/VLN-Papers/#rsi-nav) | 2026 | Trained | Qwen3.5-9B | 68.6 | 58.6 | 3.70 | 78.0 | [Yes](https://github.com/OpenGVLab/RSI-Nav) |
| [LightNav-0 (monocular)](/en/VLN-Papers/#lightnav-0) | 2026 | Trained | Qwen3-VL-4B | 68.5 | 62.8 | 3.91 | 73.7 | [Yes](https://github.com/lightorigins/LightNav-0) |
| [AstraNav-World (multi-view)](/en/VLN-Papers/#astranav-world) | 2025 | Trained | Qwen2.5-VL-3B | 67.9 | 65.4 | 3.86 | 73.9 | [Yes](https://github.com/amap-cvlab/AstraNav-World) |
| [SeekVLN (monocular, three views on demand)](/en/VLN-Papers/#seekvln) | 2026 | Trained | Aux-Think / NVILA-lite-8B | 67.5 | 61.4 | 3.7 | 75.2 | No |
| [SEDualVLN (monocular)](/en/VLN-Papers/#sedualvln) | 2026 | Trained | LLaVA-Video-7B | 67.3 | 62.5 | 3.75 | 73.7 | No |
| [AgentVLN (monocular)](/en/Agentic-Navigation-Papers/#agentvln) | 2026 | Trained | Qwen2.5-VL-3B | 67.2 | 64.7 | 3.88 | 73.5 | [Yes](https://github.com/Allenxinn/AgentVLN) |
| [Qwen-RobotNav (monocular)](/en/VLN-Papers/#qwen-robotnav) | 2026 | Trained | Qwen3-VL-4B | 66.9 | 60.5 | 4.22 | 73.6 | No |
| [TAMP-Nav (multi-view)](/en/VLN-Papers/#tamp-nav) | 2026 | Trained | Qwen2.5-VL-7B | 66.2 | 58.8 | 3.85 | 74.5 | [Yes](https://github.com/ZJU-OmniAI/Embodied-Omni) |
| [Qwen-RobotNav (monocular)](/en/VLN-Papers/#qwen-robotnav) | 2026 | Trained | Qwen3-VL-8B | 65.7 | 59.6 | 4.36 | 72.7 | No |
| [Dual-Anchoring (monocular)](/en/VLN-Papers/#dual-anchoring) | 2026 | Trained | LLaVA-Video-7B | 65.6 | 62.1 | – | – | No |
| [AwareVLN (monocular)](/en/VLN-Papers/#awarevln) | 2026 | Trained | Vicuna-7B | 65.4 | 55.1 | 4.02 | 73.5 | [Yes](https://github.com/GWxuan/AwareVLN) |
| [CorrectNav (monocular)](/en/VLN-Papers/#correctnav) | 2025 | Trained | – | 65.1 | 62.3 | 4.24 | 67.5 | [Yes](https://github.com/owlet914/CorrectNav) |
| [DualVLN (monocular)](/en/VLN-Papers/#dualvln) | 2025 | Trained | Qwen2.5-VL-7B | 64.3 | 58.5 | 4.05 | 70.7 | [Yes](https://github.com/InternRobotics/InternNav) |
| [Talk2Escape + NavGPT (four views)](/en/Agentic-Navigation-Papers/#talk2escape) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset</span> | 2026 | Training-free | Gemini 3.1 Pro | 64.0 | 46.4 | 4.84 | 60.0 | No |
| [VLN-Cache (monocular)](/en/VLN-Papers/#vln-cache) | 2026 | Trained | Qwen2.5-VL-7B | 63.1 | 57.6 | – | – | No |
| [Nav-RUA](/en/Agentic-Navigation-Papers/#nav-rua) <span class="lb-flag">100-episode subset</span> | 2026 | Training-free | DeepSeek-V4.1-Flash | 63.0 | 40.2 | 3.84 | – | [Yes](https://github.com/leilegelei1/nav-rua) |
| [ReflectVLN (monocular)](/en/Agentic-Navigation-Papers/#reflectvln) | 2026 | Trained | Qwen2.5-VL-3B | 62.8 | 58.5 | 4.19 | 67.3 | No |
| [NavFoM (multi-view)](/en/VLN-Papers/#navfom) | 2025 | Trained | Qwen2-7B | 61.7 | 55.3 | 4.61 | 72.1 | No |
| [GA-VLN (monocular)](/en/VLN-Papers/#ga-vln) | 2026 | Trained | LLaVA-Video-7B | 61.0 | 55.2 | 4.80 | 67.6 | [Yes](https://github.com/jahhaoyang/GA-VLN) |
| [HarnessVLN (monocular)](/en/Agentic-Navigation-Papers/#harnessvln) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Training-free | GPT-5.5 | 60.8 | 43.5 | 4.01 | 72.7 | No |
| [JanusVLN (monocular)](/en/VLN-Papers/#janusvln) | 2026 | Trained | Janus-Pro-7B | 60.5 | 56.8 | 4.78 | 65.2 | [Yes](https://github.com/MIV-XJTU/JanusVLN) |
| [NaviWAM (monocular)](/en/VLN-Papers/#naviwam) | 2026 | Trained | Qwen3-VL-4B | 59.8 | 54.7 | 5.01 | 67.4 | No |
| [RynnBrain-Nav (monocular)](/en/VLN-Papers/#rynnbrain) | 2026 | Trained | – | 58.6 | 49.6 | 4.92 | 71.6 | [Yes](https://github.com/alibaba-damo-academy/RynnBrain) |
| [DGNav (panoramic)](/en/VLN-Papers/#dgnav) | 2026 | Trained | – | 58.56 | 50.08 | 4.66 | 64.82 | [Yes](https://github.com/shannanshouyin/DGNav) |
| [MemVLN-8B (monocular)](/en/VLN-Papers/#memvln) | 2026 | Trained | Qwen3-VL-8B | 58.4 | 51.2 | 4.98 | 65.3 | No |
| [BudVLN (monocular)](/en/VLN-Papers/#budvln) | 2026 | Trained | LLaVA-1.5-7B | 57.6 | 51.1 | – | – | No |
| [StreamVLN (monocular)](/en/VLN-Papers/#streamvln) | 2025 | Trained | LLaVA-Video-7B | 56.4 | 50.2 | 4.90 | 63.6 | [Yes](https://github.com/OpenRobotLab/StreamVLN) |
| [DecoVLN (monocular)](/en/VLN-Papers/#decovln) | 2026 | Trained | LLaVA-Video-7B | 56.3 | 50.5 | 5.01 | 63.5 | No |
| [AgenticNav (panoramic)](/en/Agentic-Navigation-Papers/#agenticnav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset</span> | 2026 | Training-free | GPT-5.5 | 55.0 | 48.41 | 5.19 | 65.0 | No |
| [Goal2Pixel (monocular)](/en/VLN-Papers/#goal2pixel) | 2025 | Trained | LLaVA-1.5-7B | 54.1 | 52.5 | 4.85 | 59.9 | No |
| [Canvas-VLN (two views)](/en/VLN-Papers/#canvas-vln) | 2026 | Trained | Qwen3-VL-8B | 53.83 | 48.03 | 5.45 | 61.2 | [Yes](https://github.com/Haidarshow/Canvas-VLN) |
| [HSGM (monocular)](/en/VLN-Papers/#hsgm) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Training-free | GPT-5 | 47.9 | 32.8 | 5.42 | 58.7 | [Yes](https://github.com/Teacher-Tom/HSGM_public) |
| [SparseNav (monocular)](/en/Agentic-Navigation-Papers/#sparsenav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Training-free | GPT-5 | 42.8 | 35.2 | 5.96 | 53.4 | No |
| [MapNav (monocular)](/en/VLN-Papers/#mapnav) | 2025 | Trained | LLaVA-Onevision-7B | 39.7 | 37.2 | 5.43 | 53.0 | [Yes](https://github.com/linglingxiansen/MapNav) |
| [NaVid (monocular)](/en/VLN-Papers/#navid) | 2024 | Trained | – | 37.4 | 35.9 | 5.47 | 49.1 | [Yes](https://github.com/jzhzhang/NaVid-VLN-CE) |
| [VLN-R1 (monocular)](/en/VLN-Papers/#vln-r1) | 2025 | Trained | Qwen2-VL-7B | 30.2 | 21.8 | 7.0 | 41.2 | No |
| [VLN-R1 (monocular)](/en/VLN-Papers/#vln-r1) | 2025 | Trained | Qwen2-VL-2B | 25.6 | 20.5 | 10.2 | 37.5 | No |
| [OneVLA (monocular)](/en/VLN-Papers/#onevla-a-unified-framework-for-embodied-tasks) | 2026 | Trained | Qwen2.5-VL-3B | – | – | – | 68.6 | [Yes](https://github.com/linglingxiansen/OneVLA) |

Note: NavFoM uses four views (the single-view result is SR 56.2 / SPL 51.2); DGNav follows the panoramic RGB-D input of ETPNav; DualVLN and StreamVLN are single-view comparisons under the same evaluation protocol; VLN-Cache is an acceleration scheme for DualVLN that is almost lossless (baseline 64.3 / 58.5).

StreamVLN uses the StreamVLN† numbers from arXiv v2 (the ICRA 2026 version), which rely on additional data such as a ScaleVLN subset; v1 reports 56.9 / 51.9, and most other papers quote the v1 numbers as their baseline.

Qwen-RobotNav uses arXiv v3: the panoramic row is the 8B model, and the monocular 4B and 8B models are listed separately (in the monocular setting the 4B result of 66.9 is actually higher than the 8B result of 65.7).

The gray rows tagged as 100-episode subsets (GPT-6-Astra, ScoutNav, Talk2Escape, AgenticNav) are evaluated only on R2R-CE-100: 100 episodes (covering 10 scenes) drawn by Open-Nav from val-unseen. Training-free methods generally report only this subset to control the cost of large-model calls. One episode equals one percentage point.

Navigent runs a frozen GPT-6 and uses training routes to select prompt and execution-critic patches offline. Navigation model weights stay fixed, so the table classifies it as training-free. Its 84.0 SR comes from the full split, and its 82.0 SR comes from the Open-Nav100 ablation subset.

At an SR around 81%, the standard error is about 4 points (a 95% interval of roughly 73-89), versus about 1 point on the full 1839 episodes. GPT-6-Astra reports the mean of three runs from arXiv v2 (v1 is a single run at 79.0 / 76.0); the standard deviation across the three runs is only 1.5-2.5 points, which reflects run-to-run variation only and does not include the sampling error of the 100 tasks themselves.

These rows are placed in the table by SR and are not bolded. They are for reference against the full-split rows only.

Supplement: the two NavGPT-3 rows are the full system (a GPT-6 Astra Planner + 8B VLA) and the standalone NavGPT VLA 8B; both use four views and the full Val-Unseen split. Their VLA is trained on navigation data, so both rows are classified as "Trained"; the Planner having no navigation fine-tuning does not make the system training-free. 81.51 is the full system's SR, while its SPL of 70.42 is still below Robostral Navigate's 74.2. The released code covers VLA inference, the Harness, and simulation evaluation; the real-robot deployment runtime is still to be released separately.

The two ScoutNav rows are likewise single runs on R2R-CE-100: a local Qwen3.8-27B gathers evidence and the API model selects actions; the Astra row uses GPT-6-Astra at maximum reasoning effort and the Gemini row uses Gemini-3.8-Flash. The authors state that the SR gap to the API-only baseline with the same model (82.0 / 77.0) is not significant; the main contribution is cutting API cost roughly in half.

Training data and views. Canvas-VLN uses only official demonstrations from both tasks, with horizontal RGB and RGB-D pitched down 35°. NaviWAM uses monocular input and additional videos for next-frame feature supervision.

<!-- /leaderboard:r2r-ce -->

### ② RxR-CE
{: id="rxr-ce"}

<!-- leaderboard:rxr-ce generated from _data/leaderboards/rxr-ce.json by scripts/leaderboards.py; do not edit -->

Continuous environment · Multilingual commands (English/Hindi/Telugu) · val-unseen

| Model | Year | Paradigm | Base model | SR ↑ | SPL ↑ | NE ↓ | OSR ↑ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [TERN (four views)](/en/Agentic-Navigation-Papers/#tern) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">English · simulator navmesh</span> | 2026 | Training-free | GPT-6.1-Sol | 93.9 | 69.2 | 1.41 | – | – |
| [NavGPT-3 (four views · Astra)](/en/Agentic-Navigation-Papers/#navgpt-3) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Trained | GPT-6-Astra/Qwen3-VL-8B | **90.43** | 74.31 | **1.56** | – | [Yes](https://github.com/metacognitionai/NavGPT-3) |
| [NavBrain-VLN (panoramic)](/en/VLN-Papers/#navbrain-vln) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span><sup>†</sup> | 2026 | Trained | Qwen3.5-9B | 87.7 | 74.7 | 1.65 | – | No |
| [Navigent (multi-view)](/en/Agentic-Navigation-Papers/#navigent) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Training-free | GPT-6 | 86.0 | 69.1 | 1.92 | – | [Yes](https://github.com/MarsLab-Navigent/Navigent) |
| [NavBrain-VLN (panoramic)](/en/VLN-Papers/#navbrain-vln) | 2026 | Trained | Qwen3.5-9B | 83.8 | **75.9** | 2.08 | – | No |
| [NavBrain-VLN (monocular)](/en/VLN-Papers/#navbrain-vln) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span><sup>†</sup> | 2026 | Trained | Qwen3.5-9B | 82.2 | 63.5 | 2.14 | – | No |
| [ATHENA](/en/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">MIP 100-episode subset</span> | 2026 | Training-free | GPT-6-Astra | 82.0 | 59.9 | 2.47 | 87.0 | – |
| [SimpleVLN (monocular)](/en/VLN-Papers/#simplevln) | 2026 | Trained | Qwen3.5-9B | 80.1 | 69.9 | 2.51 | – | No |
| [NavBrain-VLN (monocular)](/en/VLN-Papers/#navbrain-vln) | 2026 | Trained | Qwen3.5-9B | 78.7 | 61.0 | 2.60 | – | No |
| [NavGPT VLA 8B (four views)](/en/Agentic-Navigation-Papers/#navgpt-3) | 2026 | Trained | Qwen3-VL-8B | 78.19 | 68.98 | 3.05 | – | [Yes](https://github.com/metacognitionai/NavGPT-3) |
| [Qwen-RobotNav (panoramic)](/en/VLN-Papers/#qwen-robotnav) | 2026 | Trained | Qwen3-VL-8B | 76.5 | 65.7 | 3.58 | – | No |
| [HeadFreeVLN (panoramic)](/en/VLN-Papers/#headfreevln) <span class="lb-flag">Virtual heading</span> | 2026 | Trained | PanoVLN | 75.9 | 65.9 | 2.90 | – | – |
| [Efficient-VLN (monocular)](/en/VLN-Papers/#efficient-vln) | 2025 | Trained | Qwen3-VL-8B | 75.6 | 60.0 | 3.18 | – | No |
| [Robostral Navigate (monocular)](/en/VLN-Papers/#robostral-navigate) | 2026 | Trained | Mistral-8B | 75.1 | 68.7 | 3.47 | – | No |
| [GroundingVLN (three cameras)](/en/VLN-Papers/#groundingvln) | 2026 | Trained | Qwen3.5-4B | 75.1 | 62.0 | 3.54 | – | No |
| [ABot-N1 (three cameras)](/en/VLN-Papers/#abot-n1) | 2026 | Trained | Qwen-3.5-4B + 2B | 73.9 | 63.9 | 3.13 | – | No |
| [OmniNav (multi-view)](/en/VLN-Papers/#omninav) | 2026 | Trained | Qwen2.5-VL-3B | 73.6 | 62.0 | 3.77 | – | [Yes](https://github.com/amap-cvlab/OmniNav) |
| [LightNav-0 (monocular)](/en/VLN-Papers/#lightnav-0) | 2026 | Trained | Qwen3-VL-4B | 73.6 | 64.5 | 3.66 | – | [Yes](https://github.com/lightorigins/LightNav-0) |
| [Qwen-RobotNav (monocular)](/en/VLN-Papers/#qwen-robotnav) | 2026 | Trained | Qwen3-VL-8B | 73.4 | 63.5 | 4.16 | – | No |
| [AstraNav-World (multi-view)](/en/VLN-Papers/#astranav-world) | 2025 | Trained | Qwen2.5-VL-3B | 72.9 | 61.5 | 3.82 | – | [Yes](https://github.com/amap-cvlab/AstraNav-World) |
| [RSI-Nav (monocular)](/en/VLN-Papers/#rsi-nav) | 2026 | Trained | Qwen3.5-9B | 72.4 | 56.5 | 3.53 | – | [Yes](https://github.com/OpenGVLab/RSI-Nav) |
| [Image2Nav (180° FOV)](/en/VLN-Papers/#image2sim) | 2026 | Trained | Qwen3-VL-4B | 70.7 | 59.1 | 3.74 | – | [Yes](https://github.com/MrZihan/Image2Sim) |
| [AgentVLN (monocular)](/en/Agentic-Navigation-Papers/#agentvln) | 2026 | Trained | Qwen2.5-VL-3B | 69.5 | 61.3 | 3.92 | – | [Yes](https://github.com/Allenxinn/AgentVLN) |
| [CorrectNav (monocular)](/en/VLN-Papers/#correctnav) | 2025 | Trained | – | 69.3 | 63.3 | 4.09 | – | [Yes](https://github.com/owlet914/CorrectNav) |
| [AwareVLN (monocular)](/en/VLN-Papers/#awarevln) | 2026 | Trained | Vicuna-7B | 67.6 | 56.1 | 3.95 | – | [Yes](https://github.com/GWxuan/AwareVLN) |
| [MemVLN-4B (monocular)](/en/VLN-Papers/#memvln) | 2026 | Trained | Qwen3-VL-4B | 66.5 | 57.4 | 4.22 | – | No |
| [ReflectVLN (monocular)](/en/Agentic-Navigation-Papers/#reflectvln) | 2026 | Trained | Qwen2.5-VL-3B | 66.0 | 57.2 | 3.98 | – | No |
| [TAMP-Nav (multi-view)](/en/VLN-Papers/#tamp-nav) | 2026 | Trained | Qwen2.5-VL-7B | 65.7 | 56.9 | 4.32 | – | [Yes](https://github.com/ZJU-OmniAI/Embodied-Omni) |
| [NavFoM (multi-view)](/en/VLN-Papers/#navfom) | 2025 | Trained | Qwen2-7B | 64.4 | 56.2 | 4.74 | – | No |
| [SEDualVLN (monocular)](/en/VLN-Papers/#sedualvln) | 2026 | Trained | LLaVA-Video-7B | 63.9 | 52.4 | 4.12 | – | No |
| [NaviWAM (monocular)](/en/VLN-Papers/#naviwam) | 2026 | Trained | Qwen3-VL-4B | 63.6 | 52.5 | 5.35 | – | No |
| [Talk2Escape + GTA (four views)](/en/Agentic-Navigation-Papers/#talk2escape) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">260-episode subset</span> | 2026 | Training-free | Gemini 3.1 Pro | 62.9 | 34.2 | 5.89 | – | No |
| [Dual-Anchoring (monocular)](/en/VLN-Papers/#dual-anchoring) | 2026 | Trained | LLaVA-Video-7B | 61.7 | 53.3 | – | – | No |
| [DualVLN (monocular)](/en/VLN-Papers/#dualvln) | 2025 | Trained | Qwen2.5-VL-7B | 61.4 | 51.8 | 4.58 | – | [Yes](https://github.com/InternRobotics/InternNav) |
| [Canvas-VLN (two views)](/en/VLN-Papers/#canvas-vln) | 2026 | Trained | Qwen3-VL-8B | 60.56 | 49.77 | 5.16 | – | [Yes](https://github.com/Haidarshow/Canvas-VLN) |
| [SeekVLN (monocular, three views on demand)](/en/VLN-Papers/#seekvln) | 2026 | Trained | Aux-Think / NVILA-lite-8B | 59.7 | 50.3 | 4.9 | – | No |
| [JanusVLN (monocular)](/en/VLN-Papers/#janusvln) | 2026 | Trained | Janus-Pro-7B | 56.2 | 47.5 | 6.06 | – | [Yes](https://github.com/MIV-XJTU/JanusVLN) |
| [RynnBrain-Nav (monocular)](/en/VLN-Papers/#rynnbrain) | 2026 | Trained | – | 56.1 | 49.6 | 6.20 | – | [Yes](https://github.com/alibaba-damo-academy/RynnBrain) |
| [GA-VLN (monocular)](/en/VLN-Papers/#ga-vln) | 2026 | Trained | LLaVA-Video-7B | 55.4 | 45.2 | 5.88 | **67.0** | [Yes](https://github.com/jahhaoyang/GA-VLN) |
| [StreamVLN (monocular)](/en/VLN-Papers/#streamvln) | 2025 | Trained | LLaVA-Video-7B | 54.4 | 45.4 | 5.65 | – | [Yes](https://github.com/OpenRobotLab/StreamVLN) |
| [DecoVLN (monocular)](/en/VLN-Papers/#decovln) | 2026 | Trained | LLaVA-Video-7B | 54.2 | 46.3 | 5.73 | – | No |
| [HarnessVLN (monocular)](/en/Agentic-Navigation-Papers/#harnessvln) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Training-free | GPT-5.5 | 53.9 | 38.0 | 6.42 | – | No |
| [DGNav (panoramic)](/en/VLN-Papers/#dgnav) | 2026 | Trained | – | 53.78 | 44.37 | 6.00 | – | [Yes](https://github.com/shannanshouyin/DGNav) |
| [Talk2Escape + NavGPT (four views)](/en/Agentic-Navigation-Papers/#talk2escape) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">260-episode subset</span> | 2026 | Training-free | Gemini 3.1 Pro | 50.4 | 27.2 | 6.01 | – | No |
| [Goal2Pixel (monocular)](/en/VLN-Papers/#goal2pixel) | 2025 | Trained | LLaVA-1.5-7B | 43.8 | 40.4 | 7.50 | – | No |
| [HSGM (monocular)](/en/VLN-Papers/#hsgm) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Training-free | GPT-5 | 41.8 | 25.1 | 7.43 | – | [Yes](https://github.com/Teacher-Tom/HSGM_public) |
| [SparseNav (monocular)](/en/Agentic-Navigation-Papers/#sparsenav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Training-free | GPT-5 | 40.7 | 24.1 | 7.82 | – | No |
| [MapNav (monocular)](/en/VLN-Papers/#mapnav) | 2025 | Trained | LLaVA-Onevision-7B | 32.6 | 27.7 | 7.62 | – | [Yes](https://github.com/linglingxiansen/MapNav) |
| [NaVid (monocular)](/en/VLN-Papers/#navid) | 2024 | Trained | – | 23.8 | 21.2 | 8.41 | 34.5 | [Yes](https://github.com/jzhzhang/NaVid-VLN-CE) |
| [VLN-R1 (monocular)](/en/VLN-Papers/#vln-r1) | 2025 | Trained | Qwen2-VL-7B | 22.7 | 17.6 | 9.1 | 30.4 | No |
| [VLN-R1 (monocular)](/en/VLN-Papers/#vln-r1) | 2025 | Trained | Qwen2-VL-2B | 20.7 | 16.9 | 10.2 | 30.1 | No |
| [OneVLA (monocular)](/en/VLN-Papers/#onevla-a-unified-framework-for-embodied-tasks) | 2026 | Trained | Qwen2.5-VL-3B | – | – | – | 58.2 | [Yes](https://github.com/linglingxiansen/OneVLA) |

Note: StreamVLN uses the arXiv v2 numbers (v1 is 52.9 / 46.0); the comparison between Dual-Anchoring and the StreamVLN baseline (52.9%) comes from the original Dual-Anchoring paper. Both Qwen-RobotNav rows are 8B (the 8B monocular result of 73.4 is higher than the 4B result of 71.3).

Supplement: the nDTW of the NavGPT-3 full system and the standalone VLA 8B is 78.47 and 74.85; the paper does not report RxR-CE OSR for these rows, so they are marked –. Its [public evaluation code](https://github.com/metacognitionai/NavGPT-3) selects English guide instructions by default. A benchmark that supports multiple languages does not mean every row aggregates all three, so cross-paper comparisons should check the language and instruction split. The English human followers the paper compares against (SR 90.4 / nDTW 77.7) used a discrete environment, while the system runs in a continuous environment; approaching that historical baseline is not a human comparison under the same real-robot control protocol.

Training data and views. Canvas-VLN uses only official demonstrations from both tasks, with horizontal RGB and RGB-D pitched down 35°. NaviWAM uses monocular input and additional videos for next-frame feature supervision. Both papers report RxR-CE nDTW in Table 1 and omit OSR.

<!-- /leaderboard:rxr-ce -->

### ③ R2R · REVERIE · SOON
{: id="r2r-reverie"}

<!-- leaderboard:r2r-reverie generated from _data/leaderboards/r2r-reverie.json by scripts/leaderboards.py; do not edit -->

Discrete navigation graph · panoramic observation; residential (ID) / non-residential (OOD) scene division with GSA-R2R; SOON specifies the target object with a scene-style description over longer routes

| Model | Year | Benchmark | Paradigm | Base model | SR ↑ | SPL ↑ | NE ↓ | OSR ↑ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [UAGM (panoramic)](/en/VLN-Papers/#uncertainty-aware-gaussian-map) | 2026 | R2R | Trained | – | **78.3** | **66** | – | – | No |
| [R³ (panoramic)](/en/VLN-Papers/#r3) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | R2R | Trained | GPT-4o | 77 | **66** | **2.76** | – | No |
| [CA-VLN (panoramic)](/en/Agentic-Navigation-Papers/#ca-vln) | 2026 | R2R | Trained | LLaVA-7B | 73.3 | 62.0 | 3.03 | – | No |
| [VLN-Imagine (DUET) (panoramic)](/en/VLN-Papers/#vln-imagine) | 2025 | R2R | Trained | – | 72.12 | 60.48 | 3.19 | – | [Yes](https://github.com/akhilperincherry/VLN-Imagine) |
| [NavGPT-2 (panoramic)](/en/VLN-Papers/#navgpt-2) | 2024 | R2R | Trained | Vicuna-7B | 71 | 60 | 3.18 | **80** | [Yes](https://github.com/GengzeZhou/NavGPT-2) |
| [DUET (panoramic)](/en/VLN-Papers/#duet) | 2022 | R2R | Trained | – | 69.0 | 59.0 | 3.65 | – | [Yes](https://github.com/cshizhe/VLN-DUET) |
| [R2R (panoramic)](/en/VLN-Papers/#r2r) | 2018 | R2R | Trained | – | 20.4 | 18.0 | 7.85 | 26.6 | No |
| [Slow4fast-VLN (panoramic)](/en/VLN-Papers/#slow4fast-vln) | 2026 | GSA-R2R (ID) | Trained | – | **70.8** | **65.0** | **2.9** | – | [Yes](https://github.com/yl6017339/Slow4Fast-VLN) |
| GR-DUET (panoramic) | 2025 | GSA-R2R (ID) | Trained | – | 69.3 | 64.3 | 3.1 | – | [Yes](https://github.com/honghd16/GSA-VLN) |
| [Slow4fast-VLN (panoramic)](/en/VLN-Papers/#slow4fast-vln) | 2026 | GSA-R2R (OOD) | Trained | – | **58.4** | **52.9** | **4.2** | – | [Yes](https://github.com/yl6017339/Slow4Fast-VLN) |
| GR-DUET (panoramic) | 2025 | GSA-R2R (OOD) | Trained | – | 56.6 | 51.5 | 4.4 | – | [Yes](https://github.com/honghd16/GSA-VLN) |
| [R³ (panoramic)](/en/VLN-Papers/#r3) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | REVERIE | Trained | GPT-4o | **53.76** | **42.14** | – | – | No |
| [CA-VLN (panoramic)](/en/Agentic-Navigation-Papers/#ca-vln) | 2026 | REVERIE | Trained | LLaVA-7B | 51.0 | 35.5 | – | **56.3** | No |
| [DUET (panoramic)](/en/VLN-Papers/#duet) | 2022 | REVERIE | Trained | – | 46.98 | 33.73 | – | 51.07 | [Yes](https://github.com/cshizhe/VLN-DUET) |
| [GridMM (panoramic)](https://arxiv.org/abs/2307.12907) | 2023 | SOON | Trained | – | **37.46** | **24.81** | – | **53.39** | – |
| [CA-VLN (panoramic)](/en/Agentic-Navigation-Papers/#ca-vln) | 2026 | SOON | Trained | LLaVA-7B | 37.32 | – | – | – | No |
| [DUET (panoramic)](/en/VLN-Papers/#duet) | 2022 | SOON | Trained | – | 36.28 | 22.58 | – | 50.91 | [Yes](https://github.com/cshizhe/VLN-DUET) |
| [GBE (panoramic)](https://arxiv.org/abs/2103.17138) | 2021 | SOON | Trained | – | 19.52 | 13.34 | – | 28.54 | – |

Note: the SOON group uses val-unseen throughout; RGSPL (object grounding) is 3.75 for DUET, 3.91 for GridMM and 1.16 for GBE. In the R2R group, DUET and the R2R baseline report the Test-Unseen split from their papers, while the other rows report val-unseen; they are merged and compared as one benchmark. The REVERIE group uses val-unseen throughout (DUET on Test-Unseen: SR 52.51 / SPL 36.06 / OSR 56.91). VLN-Imagine is the R2R val-unseen result of DUET-Imagine (DUET baseline 71.52 / 60.41). GSA-R2R distinguishes between residential (ID, Test-R-Basic) and non-residential (OOD, Test-N-Basic) scenarios, and Slow4fast-VLN improves performance relative to GR-DUET. REVERIE also measures object grounding with RGS / RGSPL: 37.94 / 29.86 for R³ and 32.15 / 23.03 for DUET. Uncertainty-Aware Gaussian Map reports only RGS / RGSPL (37.65 / 27.01) and no SR, so it is not listed in the REVERIE group. Two papers currently report the continuous-environment version REVERIE-CE, both on val-unseen: Image2Nav (180° FOV) SR 53.7 / SPL 42.7 / NE 5.08 / OSR 59.5; [H2E](/en/Agentic-Navigation-Papers/#h2e) (four RGB views, all 3,189 episodes, the VLA must stop on its own) SR 44.9 / SPL 38.4 / NE 6.90 / OSR 50.1. Their observation and evaluation settings differ, and the action space also differs from discrete REVERIE, so they are not merged into this table.

<!-- /leaderboard:r2r-reverie -->

## 2.2 Goal navigation
{: id="goal-navigation"}

Only the goal is given, not the route: an object category, an open-vocabulary description, a goal image, or coordinates. ObjectNav benchmarks do not define NE / OSR; [⑳ GOAT-Bench](#goat-bench) SR is subtask success.

### ④ Closed-set object goals · ObjectNav (HM3D · MP3D · Gibson)
{: id="objectnav"}

<!-- leaderboard:objectnav generated from _data/leaderboards/objectnav.json by scripts/leaderboards.py; do not edit -->

Closed-set object navigation: given an object category, find any instance in an unseen scene and stop near it

| Model | Year | Benchmark | Paradigm | Base model | SR ↑ | SPL ↑ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [EvoLife (four views)](/en/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset; privileged guide</span> | 2026 | HM3D-v2 | Training-free | GPT-6 Astra (ultra) | 100 | 64.3 | – |
| [SuperNav-Geo (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">1 m, protocol differences</span> | 2026 | HM3D-v2 | Training-free | GPT-5.6 Terra (high) | 86.50 | 36.38 | – |
| [ATHENA](/en/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset</span> | 2026 | HM3D-v2 | Training-free | GPT-6-Astra | 86.0 | 42.3 | – |
| [SuperNav-Learned (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">1 m, protocol differences</span> | 2026 | HM3D-v2 | Trained | GPT-5.6 Terra (high) | 85.40 | 13.83 | – |
| [Hydra-Nav (monocular)](/en/VLN-Papers-Extended/#hydra-nav) | 2026 | HM3D-v2 | Trained | Qwen2.5-VL-7B | **84.8** | 41.1 | No |
| [AECNav (monocular)](/en/VLN-Papers-Extended/#aecnav) | 2026 | HM3D-v2 | Training-free | DeepSeek-V4-Flash | 84.7 | **45.3** | No |
| [VLingNav (monocular)](/en/VLN-Papers/#vlingnav) | 2026 | HM3D-v2 | Trained | LLaVA-Video-7B | 83.0 | 40.5 | No |
| [SysNav (monocular)](/en/Agentic-Navigation-Papers/#sysnav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | HM3D-v2 | Training-free | Gemini-2.5-Flash | 80.8 | 37.2 | [Yes](https://github.com/zwandering/SysNav) |
| [SuperNav-Geo (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">0.2 m, protocol differences</span> | 2026 | HM3D-v2 | Training-free | GPT-5.6 Terra (high) | 80.30 | 33.38 | – |
| [Frontier-as-Token (monocular)](/en/VLN-Papers-Extended/#frontier-as-token) | 2026 | HM3D-v2 | Training-free | Qwen3-VL-8B | 79.1 | 40.1 | No |
| [SuperNav-Learned (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">0.2 m, protocol differences</span> | 2026 | HM3D-v2 | Trained | GPT-5.6 Terra (high) | 79.00 | 12.88 | – |
| [LightNav-0 (monocular)](/en/VLN-Papers/#lightnav-0) | 2026 | HM3D-v2 | Trained | Qwen3-VL-4B | 77.2 | 41.5 | [Yes](https://github.com/lightorigins/LightNav-0) |
| [HarnessVLN (monocular)](/en/Agentic-Navigation-Papers/#harnessvln) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | HM3D-v2 | Training-free | GPT-5.6-luna | 76.0 | 37.9 | No |
| [Qwen-RobotNav (monocular)](/en/VLN-Papers/#qwen-robotnav) | 2026 | HM3D-v2 | Trained | Qwen3-VL-4B | 75.6 | 30.6 | No |
| [NavGPT-3 (four views · Opus 5)](/en/Agentic-Navigation-Papers/#navgpt-3) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">500-episode subset, stop facing the goal</span> | 2026 | HM3D-v2 | Trained | Claude Opus 5 + Qwen3-VL-8B | 75.3 | 40.8 | [Yes](https://github.com/metacognitionai/NavGPT-3) |
| [3DGSNav (monocular)](/en/VLN-Papers-Extended/#nav-3dgs) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | HM3D-v2 | Training-free | Gemini 3 Pro + GLM-4.5V | 75.0 | 44.2 | No |
| [Qwen-RobotNav (monocular)](/en/VLN-Papers/#qwen-robotnav) | 2026 | HM3D-v2 | Trained | Qwen3-VL-8B | 71.2 | 33.0 | No |
| [EvoMemNav (monocular)](/en/Agentic-Navigation-Papers/#evomemnav) | 2026 | HM3D-v2 | Training-free | Qwen-8B | 63.8 | 39.4 | No |
| [3DGSNav (monocular)](/en/VLN-Papers-Extended/#nav-3dgs) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | HM3D-v1 | Training-free | Gemini 3 Pro + GLM-4.5V | **80.0** | **51.8** | No |
| [VLingNav (monocular)](/en/VLN-Papers/#vlingnav) | 2026 | HM3D-v1 | Trained | LLaVA-Video-7B | 79.1 | 42.9 | No |
| [SysNav (monocular)](/en/Agentic-Navigation-Papers/#sysnav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | HM3D-v1 | Training-free | Gemini-2.5-Flash | 63.7 | 30.5 | [Yes](https://github.com/zwandering/SysNav) |
| [Frontier-as-Token (monocular)](/en/VLN-Papers-Extended/#frontier-as-token) | 2026 | HM3D-v1 | Training-free | Qwen3-VL-8B | 63.2 | 34.8 | No |
| [EvoMemNav (monocular)](/en/Agentic-Navigation-Papers/#evomemnav) | 2026 | HM3D-v1 | Training-free | Qwen-8B | 59.2 | 33.6 | No |
| [VLFM (monocular)](/en/VLN-Papers-Extended/#vlfm) | 2023 | HM3D-v1 | Training-free | – | 52.5 | 30.4 | [Yes](https://github.com/rai-opensource/vlfm) |
| [PanoNav (panoramic)](/en/Agentic-Navigation-Papers/#panonav) <span class="lb-flag">200-episode subset</span> | 2025 | HM3D (version unspecified) | Training-free | Qwen2.5-VL + DeepSeek-V3 | 43.5 | 23.7 | No |
| [Hydra-Nav (monocular)](/en/VLN-Papers-Extended/#hydra-nav) | 2026 | MP3D | Trained | Qwen2.5-VL-7B | **64.0** | **29.6** | No |
| [NavGPT-3 (four views · Opus 5)](/en/Agentic-Navigation-Papers/#navgpt-3) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">500-episode subset, stop facing the goal</span> | 2026 | MP3D | Trained | Claude Opus 5 + Qwen3-VL-8B | 59.2 | 25.2 | [Yes](https://github.com/metacognitionai/NavGPT-3) |
| [VLingNav (monocular)](/en/VLN-Papers/#vlingnav) | 2026 | MP3D | Trained | LLaVA-Video-7B | 58.9 | 26.5 | No |
| [Nav-RUA](/en/Agentic-Navigation-Papers/#nav-rua) <span class="lb-flag">Custom 100 episodes</span> | 2026 | MP3D | Training-free | DeepSeek-V4.1-Flash | 58.0 | 24.8 | [Yes](https://github.com/leilegelei1/nav-rua) |
| [Qwen-RobotNav (monocular)](/en/VLN-Papers/#qwen-robotnav) | 2026 | MP3D | Trained | Qwen3-VL-4B | 52.2 | 16.0 | No |
| [AECNav (monocular)](/en/VLN-Papers-Extended/#aecnav) | 2026 | MP3D | Training-free | DeepSeek-V4-Flash | 51.3 | 25.9 | No |
| [SysNav (monocular)](/en/Agentic-Navigation-Papers/#sysnav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | MP3D | Training-free | Gemini-2.5-Flash | 50.7 | 18.1 | [Yes](https://github.com/zwandering/SysNav) |
| [Qwen-RobotNav (monocular)](/en/VLN-Papers/#qwen-robotnav) | 2026 | MP3D | Trained | Qwen3-VL-8B | 48.8 | 17.7 | No |
| [3DGSNav (monocular)](/en/VLN-Papers-Extended/#nav-3dgs) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | MP3D | Training-free | Gemini 3 Pro + GLM-4.5V | 43.6 | 21.3 | No |
| [Frontier-as-Token (monocular)](/en/VLN-Papers-Extended/#frontier-as-token) | 2026 | MP3D | Training-free | Qwen3-VL-8B | 41.8 | 19.6 | No |
| [VLFM (monocular)](/en/VLN-Papers-Extended/#vlfm) | 2023 | MP3D | Training-free | – | 36.4 | 17.5 | [Yes](https://github.com/rai-opensource/vlfm) |
| [VLFM (monocular)](/en/VLN-Papers-Extended/#vlfm) | 2023 | Gibson | Training-free | – | 84.0 | 52.2 | [Yes](https://github.com/rai-opensource/vlfm) |

Note: HM3D-v1 is the val of the Habitat 2022 Challenge (2000 items/20 scenes/6 categories), and HM3D-v2 is the val of the 2023 Challenge (1000 items/36 scenes/6 categories). The scenes and annotations of the two are different. The original text of VLFM only writes HM3D, but the 2000 items/20 scenes/6 categories given are consistent with v1; the original text of Hydra-Nav does not specify a version, but its baseline WMNav in Table 2 is 72.2, which is consistent with the HM3D-v2 score of the original WMNav text, and is therefore classified into v2; the original text of PanoNav does not specify the version, and is listed in a separate group. PanoNav evaluates only 200 randomly sampled HM3D validation episodes, listed in gray. Hydra-Nav takes the IRFT (Stage 3) results of the original Table 2. Qwen-RobotNav takes arXiv v3, divided into two sizes of 4B / 8B; LightNav-0 takes arXiv v2 numbers (HM3D-v2 of v1 is 79.5 / 43.7).

Additional note: SuperNav-Geo executes movement using depth and navigation geometry and is classified as training-free; SuperNav-Learned trains its low-level motion policy on navigation expert trajectories and is classified as trained. Neither high-level MLLM receives navigation-specific fine-tuning. HM3D-v2 rows report two success thresholds; differences in budgets, STOP rules, and execution resources across published methods make these rows nonstandard, so they remain gray and do not participate in bolding. SuperNav SPL is converted from the paper's 0–1 scale to the percentages used in this table. The open-source value “–” means that the summary supplies no verified code-repository link.

Additional note: NavGPT-3 uses a Claude Opus 5 Planner + 8B VLA and evaluates 500-episode validation subsets of MP3D and HM3D-v2, where success also requires facing the goal when stopping, so its rows are gray and excluded from bolding. Appendix Table 16 re-evaluates Qwen-RobotNav 8B on exactly the same subsets and protocol, giving SR/SPL of 47.8/17.5 on MP3D and 72.4/33.1 on HM3D-v2; the Qwen-RobotNav rows in this table remain the original paper's full-set results and cannot be read as that matched comparison. The full system has no corresponding full-set ObjectNav result yet.

<!-- /leaderboard:objectnav -->

### ⑤ Open-vocabulary object goals · HM3D-OVON
{: id="hm3d-ovon"}

<!-- leaderboard:hm3d-ovon generated from _data/leaderboards/hm3d-ovon.json by scripts/leaderboards.py; do not edit -->

Open-vocabulary object navigation; val-unseen unless otherwise noted, lines marked † are unspecified in the original text

| Model | Year | Paradigm | Base model | SR ↑ | SPL ↑ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|
| [EvoLife (four views)](/en/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset; privileged guide</span> | 2026 | Training-free | GPT-6 Astra (ultra) | 100 | 71.4 | – |
| [Etak](/en/Agentic-Navigation-Papers/#etak) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">300 cleaned tasks, 0.25 m</span> | 2026 | Training-free | Gemini 4 Carbon/LightNav-0 | 82.7 | 50.8 | – |
| [SuperNav-1.5 (four views)](/en/Agentic-Navigation-Papers/#supernav-1-5) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">120-episode subset, 1 m, 3600 s</span> | 2026 | Training-free | GPT-5.6-terra (high) | 80.00 | 43.17 | – |
| [SuperNav-Geo-Astra (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">120-episode subset, 1 m</span> | 2026 | Training-free | GPT-6 Astra (medium) | 79.17 | 49.74 | – |
| [SuperNav-1.5 (four views)](/en/Agentic-Navigation-Papers/#supernav-1-5) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">120-episode subset, 1 m, 500 steps</span> | 2026 | Training-free | GPT-5.6-terra (high) | 78.33 | 43.54 | – |
| [SuperNav-Geo (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">120-episode subset, 1 m</span> | 2026 | Training-free | GPT-5.6 Terra (high) | 73.33 | 41.05 | – |
| [SuperNav-Geo-Astra (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">120-episode subset, 0.25 m</span> | 2026 | Training-free | GPT-6 Astra (medium) | 71.67 | 45.79 | – |
| [SuperNav-Learned (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">120-episode subset, 1 m</span> | 2026 | Trained | GPT-5.6 Terra (high) | 70.83 | 14.43 | – |
| [SuperNav-Geo (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">120-episode subset, 0.25 m</span> | 2026 | Training-free | GPT-5.6 Terra (high) | 68.33 | 38.37 | – |
| [Hydra-Nav (monocular)](/en/VLN-Papers-Extended/#hydra-nav) | 2026 | Trained | Qwen2.5-VL-7B | **66.3** | **37.4** | No |
| [ATHENA](/en/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">300-episode subset</span> | 2026 | Training-free | GPT-6-Astra | 66.0 | 34.0 | – |
| [SuperNav-Learned (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">120-episode subset, 0.25 m</span> | 2026 | Trained | GPT-5.6 Terra (high) | 65.00 | 13.55 | – |
| [HarnessVLN (monocular)](/en/Agentic-Navigation-Papers/#harnessvln) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Training-free | GPT-5.6-luna | 59.3 | 36.6 | No |
| [OmniNav (multi-view)](/en/VLN-Papers/#omninav) | 2026 | Trained | Qwen2.5-VL-3B | 59.2 | 33.2 | [Yes](https://github.com/amap-cvlab/OmniNav) |
| [AECNav (monocular)](/en/VLN-Papers-Extended/#aecnav) | 2026 | Training-free | DeepSeek-V4-Flash | 57.3 | 30.5 | No |
| [SysNav (monocular)](/en/Agentic-Navigation-Papers/#sysnav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span><sup>†</sup> | 2026 | Training-free | Gemini-2.5-Flash | 54.9 | 26.1 | [Yes](https://github.com/zwandering/SysNav) |
| [Qwen-RobotNav (monocular)](/en/VLN-Papers/#qwen-robotnav) | 2026 | Trained | Qwen3-VL-4B | 53.1 | 20.9 | No |
| [Qwen-RobotNav (monocular)](/en/VLN-Papers/#qwen-robotnav) | 2026 | Trained | Qwen3-VL-8B | 51.2 | 24.0 | No |
| [VLingNav (monocular)](/en/VLN-Papers/#vlingnav) | 2026 | Trained | LLaVA-Video-7B | 50.1 | 24.6 | No |
| [LightNav-0 (monocular)](/en/VLN-Papers/#lightnav-0) | 2026 | Trained | Qwen3-VL-4B | 47.0 | 24.2 | [Yes](https://github.com/lightorigins/LightNav-0) |
| [AstraNav-World (multi-view)](/en/VLN-Papers/#astranav-world)<sup>†</sup> | 2025 | Trained | Qwen2.5-VL-3B | 45.7 | 28.7 | [Yes](https://github.com/amap-cvlab/AstraNav-World) |
| [NavFoM (multi-view)](/en/VLN-Papers/#navfom) | 2025 | Trained | Qwen2-7B | 45.2 | 31.9 | No |
| [JanusVLN (monocular)](/en/VLN-Papers/#janusvln)<sup>†</sup> | 2026 | Trained | Janus-Pro-7B | 44.9 | 31.7 | [Yes](https://github.com/MIV-XJTU/JanusVLN) |
| [LocalNav-Claude (monocular)](/en/VLN-Papers-Extended/#localnav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Training-free | Claude Sonnet 4.6 | 39.7 | 19.7 | No |
| [LocalNav-Qwen (monocular)](/en/VLN-Papers-Extended/#localnav) | 2026 | Trained | Qwen3.5-4B | 34.5 | 17.2 | No |

Note: † The original text of SysNav, AstraNav-World and JanusVLN only gives one column of HM3D-OVON results, without specifying the division; NavFoM is four views setting (single viewing angle is 43.6 / 31.3); OmniNav is OmniNav* with slow thinking system enabled. LocalNav-Claude is a training-free version that directly uses Claude Sonnet 4.6 to make decisions. LocalNav-Qwen is Qwen3.5-4B that uses Claude trajectories for SFT distillation.

Additional note: SuperNav uses a 120-episode val-unseen subset, reporting 0.25 m and 1 m thresholds separately; all these rows are gray. Scoring does not additionally require Habitat STOP, and two designated unreachable-goal episodes per configuration contribute one to SR and SPL under the adopted rule. SuperNav-Geo-Astra uses GPT-6 Astra (medium) with the same geometric backend and full harness; the other SuperNav rows use GPT-5.6 Terra (high), changing both the model and reasoning setting.

SuperNav-1.5 reports the 120-episode val-unseen subset with a strict threshold below 1 m and an explicit STOP. The paper counts three episodes whose goals are unreachable on the navigation mesh as successful with SPL 1. The 3600-second and 500-step rows are shown separately in gray and excluded from the best-score highlighting.

<!-- /leaderboard:hm3d-ovon -->

### ⑥ Image goals · HM3D-IIN / Image-Goal
{: id="image-goal"}

<!-- leaderboard:image-goal generated from _data/leaderboards/image-goal.json by scripts/leaderboards.py; do not edit -->

The target is given in an image: HM3D-IIN is an instance image navigation (given a photo of the target object, find the same instance), Image-Goal is given an image taken at the target location

| Model | Year | Benchmark | Paradigm | Base model | SR ↑ | SPL ↑ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [ATHENA](/en/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">300-episode subset</span> | 2026 | HM3D-IIN | Training-free | GPT-6-Astra | 86.3 | 43.7 | – |
| [GaussNav (monocular)](/en/VLN-Papers-Extended/#gaussnav) | 2025 | HM3D-IIN | Trained | – | **72.5** | **57.8** | [Yes](https://github.com/XiaohanLei/GaussNav) |
| [VLingNav (monocular)](/en/VLN-Papers/#vlingnav) | 2026 | HM3D-IIN | Trained | LLaVA-Video-7B | 60.8 | 37.4 | No |
| [WAM-Nav (monocular)](/en/VLN-Papers-Extended/#wam-nav) | 2026 | Clutter/Intern (Image-Goal) | Trained | – | **50.2** | **48.2** | No |
| [NavDP (monocular)](/en/VLN-Papers-Extended/#navdp) | 2025 | Clutter/Intern (Image-Goal) | Trained | – | 43.4 | 41.4 | [Yes](https://github.com/InternRobotics/NavDP) |

Note: Clutter/Intern is the average of the four groups of ClutterScenes (Easy/Hard) and InternScenes (Home/Commercial); WAM-Nav and NavDP are both end-to-end diffusion/world model strategies and high-frequency output trajectories. The lines of NavDP are taken from the baseline reproduction of Table 3 of the WAM-Nav original text (arXiv v2). The original NavDP text does not report this benchmark.

<!-- /leaderboard:image-goal -->

### ⑦ Point goals · Point-Goal
{: id="point-goal"}

<!-- leaderboard:point-goal generated from _data/leaderboards/point-goal.json by scripts/leaderboards.py; do not edit -->

The target is given in coordinates relative to the starting point, and does not involve semantic recognition. It mainly examines obstacle avoidance and local path planning.

| Model | Year | Benchmark | Paradigm | Base model | SR ↑ | SPL ↑ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [WAM-Nav (monocular)](/en/VLN-Papers-Extended/#wam-nav) | 2026 | Clutter/Intern (Point-Goal) | Trained | – | **80.4** | **78.0** | No |
| [NavDP (monocular)](/en/VLN-Papers-Extended/#navdp) | 2025 | Clutter/Intern (Point-Goal) | Trained | – | 77.8 | 74.8 | [Yes](https://github.com/InternRobotics/NavDP) |

Note: The scene composition of Clutter/Intern is the same as the source of NavDP line in table ⑥. Only one paper reported point-goal benchmark (IsaacLab 40-Scenes, ABotN-PointBench) listed in Table ⑧.

<!-- /leaderboard:point-goal -->

### ⑧ Multimodal goals and custom benchmarks
{: id="multimodal-goal"}

<!-- leaderboard:multimodal-goal generated from _data/leaderboards/multimodal-goal.json by scripts/leaderboards.py; do not edit -->

Interactive instance navigation, multi-stage tasks and custom benchmarks. See [⑳ GOAT-Bench](#goat-bench) for multimodal lifelong navigation.

| Model | Year | Benchmark | Paradigm | Base model | SR ↑ | SPL ↑ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [X-NavDP (monocular)](/en/VLN-Papers-Extended/#x-navdp) | 2026 | IsaacLab 40-Scenes (Point-Goal) | Trained | – | 84.28 | 77.19 | [Yes](https://github.com/InternRobotics/NavDP) |
| [ABot-N1 (three cameras)](/en/VLN-Papers/#abot-n1) | 2026 | ABotN-PointBench (Indoor) | Trained | Qwen-3.5-4B + 2B | 95.4 | 93.7 | No |
| [ABot-N1 (three cameras)](/en/VLN-Papers/#abot-n1) | 2026 | ABotN-PointBench (Outdoor) | Trained | Qwen-3.5-4B + 2B | 92.9 | 91.4 | No |
| [ABot-N1 (three cameras)](/en/VLN-Papers/#abot-n1) | 2026 | Short-Horizon OVON | Trained | Qwen-3.5-4B + 2B | 84.9 | 51.8 | No |
| [ABot-N1 (three cameras)](/en/VLN-Papers/#abot-n1) | 2026 | ABotN-POIBench | Trained | Qwen-3.5-4B + 2B | 77.3 | 72.6 | No |
| [VNT-PA (monocular)](/en/VLN-Papers-Extended/#vnt-pa) | 2026 | HM3D (Point-Goal, prior exploration frames) | Trained | – | 93.3 | 90.4 | No |
| [SuperNav-1.5 (four views)](/en/Agentic-Navigation-Papers/#supernav-1-5) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | InteriorGS (Single-Object) | Training-free | GPT-5.6-terra (high) | **79.33** | **42.46** | – |
| [SuperNav-Geo (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | InteriorGS (Single-Object) | Training-free | GPT-5.6 Terra (high) | 78.00 | 41.27 | – |
| [SuperNav-Learned (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | InteriorGS (Single-Object) | Trained | GPT-5.6 Terra (high) | 68.00 | 20.59 | – |
| [SuperNav-1.5 (four views)](/en/Agentic-Navigation-Papers/#supernav-1-5) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | InteriorGS (Ordered Multi-Object) | Training-free | GPT-5.6-terra (high) | **52.00** | **24.94** | – |
| [SuperNav-Geo (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | InteriorGS (Ordered Multi-Object) | Training-free | GPT-5.6 Terra (high) | 34.00 | 13.88 | – |
| [SuperNav-Learned (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | InteriorGS (Ordered Multi-Object) | Trained | GPT-5.6 Terra (high) | 34.00 | 8.62 | – |
| [SuperNav-1.5 (four views)](/en/Agentic-Navigation-Papers/#supernav-1-5) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Demand-Bench (Ordered Navigation) | Training-free | GPT-5.6-terra (high) | **61.00** | **38.67** | – |
| [SuperNav-Geo (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Demand-Bench (Ordered Navigation) | Training-free | GPT-5.6 Terra (high) | 59.50 | 18.01 | – |
| [SuperNav-Learned (four views)](/en/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Demand-Bench (Ordered Navigation) | Trained | GPT-5.6 Terra (high) | 45.00 | 16.03 | – |
| [EvoLife (four views)](/en/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset; privileged guide</span> | 2026 | VL-LN | Training-free | GPT-6 Astra (ultra) | 99 | 76.2 | – |
| [EvoLife (four views)](/en/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">100-episode subset; privileged guide</span> | 2026 | CoIN | Training-free | GPT-6 Astra (ultra) | 100 | 73.5 | – |
| [EvoLife (four views)](/en/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">50 sequences; privileged guide</span> | 2026 | LHPR-VLN | Training-free | GPT-6 Astra (ultra) | 98 | – | – |
| [AgenticJevNav (monocular)](/en/Agentic-Navigation-Papers/#agenticjevnav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | AgenticJevNav (six-task simulation) | Training-free | GPT-6 Astra (low) | 73.33 | 59.1 | – |
| [Etak](/en/Agentic-Navigation-Papers/#etak) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | MMI-Nav (Image) | Training-free | Gemini 4 Carbon/LightNav-0 | 93.4 | 63.8 | – |
| [Etak](/en/Agentic-Navigation-Papers/#etak) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | MMI-Nav (Text) | Training-free | Gemini 4 Carbon/LightNav-0 | 87.5 | 57.8 | – |
| [Etak](/en/Agentic-Navigation-Papers/#etak) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | MMI-Nav (Human) | Training-free | Gemini 4 Carbon/LightNav-0 | 87.6 | 60.2 | – |

Note: IsaacLab 40-Scenes is the point-goal evaluation of X-NavDP; ABotN-PointBench, Short-Horizon OVON and ABotN-POIBench are the self-built settings of ABot-N1. PointBench uses a zero-collision success rate indoors (SR&lt;1col) and a three-collision success rate (SR&lt;3col) outdoors. The two judgments are different; POIBench counts arrival within 2 m of the entrance as success. HM3D (Point-Goal, a priori exploration frame) is the setting of VNT-PA: the planner only reads the depth frame and pose of a segment of the a priori exploration trajectory, without looking at the current view, and stops within 0.2 m of the target as success. Benchmarks with a single row are not bolded; custom-benchmark results should not be compared with scores in other tables.

SuperNav's InteriorGS (Single-Object) and InteriorGS (Ordered Multi-Object) are custom Habitat-GS instance-navigation benchmarks with 150 tasks each. Multi-object tasks contain 2–5 goals and require ordered arrivals within a 1 m navigable distance of approved viewpoints and explicit STOP. Demand-Bench (Ordered Navigation) adapts 200 demand-driven tasks to ordered arrivals within 2 m of objects' horizontal bounding boxes, without reusing objects and with explicit STOP, but without additional visibility checks. These scores cannot be directly compared to DemandAgent's original protocol and do not show completion of moving or organizing objects. Each group compares SuperNav's geometric and learned backends, whose low-level geometric resources differ.

For AgenticJevNav, SR covers 60 trials across six simulated task families, and SPL covers the 40 trials in the four static families T1–T4.

<!-- /leaderboard:multimodal-goal -->

## 2.3 Long-horizon multi-stage instruction navigation
{: id="long-horizon"}

Each instruction contains 2–4 subtasks that must be completed in order. Full-task success remains very low for every method, so the subtask metrics (ISR / CSR / CGT) separate methods more clearly.

### ⑨ LHPR-VLN · Long-horizon multi-stage navigation
{: id="lhpr-vln"}

<!-- leaderboard:lhpr-vln generated from _data/leaderboards/lhpr-vln.json by scripts/leaderboards.py; do not edit -->

Continuous environments · Habitat 3 / HM3D · multi-view RGB (forward and ±60°) · 2–4 sequential subtasks

**LH-VLN** names the task; **LHPR-VLN** (Long-Horizon Planning and Reasoning in VLN) is its benchmark. Generated with NavGen, it contains 3,260 tasks across 216 scenes, averaging 150.95 action steps. Sources: [paper (CVPR 2025)](https://arxiv.org/abs/2412.09082) · [project and code](https://github.com/HCPLab-SYSU/LH-VLN).

Rows are grouped by evaluation setting: the [B] aggregate results first, then the [A] 3–4 and 2–3 subtask groups, and finally the 114-episode subset [D]. Within a group, rows are sorted by SR, then CGT (descending), then NE (ascending), with gray rows last. Gray rows use a filtered subset or additional inputs and are reference-only; bold values mark nonzero best success scores (or lowest NE) within the same evaluation setting, excluding gray rows. Year refers to the result source; – means unreported or unverified.

| Model | Year | Paradigm | Base model | Evaluation setting | SR ↑ | ISR ↑ | CSR ↑ | CGT ↑ | NE ↓ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [FantasyVLN](https://github.com/Fantasy-AMAP/fantasy-vln) [B] | 2026 | Trained | – | Aggregate | **2.44** | **11.01** | **9.64** | **8.99** | – | [Yes](https://github.com/Fantasy-AMAP/fantasy-vln) |
| Aux-Think [B] | 2026 | Trained | – | Aggregate | 0.65 | 3.16 | 2.04 | 1.47 | – | – |
| MGDM [B] | 2026 | Trained | Vicuna-7B v0 | Aggregate | 0.00 | 2.34 | 1.65 | 2.91 | – | [Yes](https://github.com/HCPLab-SYSU/LH-VLN) |
| GPT-4 + NaviLLM <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> [B] | 2026 | Trained | – | Aggregate | 0.00 | 2.19 | 1.45 | 2.61 | – | – |
| CoT-VLA [B] | 2026 | Trained | – | Aggregate | 0.00 | 0.00 | 0.00 | 0.00 | – | – |
| WorldVLA [B] | 2026 | Trained | – | Aggregate | 0.00 | 0.00 | 0.00 | 0.00 | – | – |
| [MGDM (multi-view)](https://github.com/HCPLab-SYSU/LH-VLN) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> (Finetuned) [A] | 2025 | Trained | Vicuna-7B v0 | 3–4 subtasks | 0.0 | **4.69** | **3.30** | **5.83** | **1.23** | [Yes](https://github.com/HCPLab-SYSU/LH-VLN) |
| NaviLLM (multi-view) (Finetuned) [A] | 2025 | Trained | – | 3–4 subtasks | 0.0 | 3.54 | 2.53 | 5.24 | 9.79 | – |
| GPT-4 + NaviLLM (multi-view) (Pretrain) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> [A] | 2025 | Trained | – | 3–4 subtasks | 0.0 | 4.37 | 2.91 | 5.23 | 10.00 | – |
| NaviLLM (multi-view) (Pretrain) [A] | 2025 | Trained | – | 3–4 subtasks | 0.0 | 0.0 | 0.0 | 0.0 | 10.04 | – |
| Random [A] | 2025 | – | – | 3–4 subtasks | 0.0 | 0.0 | 0.0 | 0.0 | 10.91 | – |
| GLM-4v prompt (multi-view) (Zero-shot) [A] | 2025 | Training-free | GLM-4v | 3–4 subtasks | 0.0 | 0.0 | 0.0 | 0.0 | 10.97 | – |
| [InstructNav](https://arxiv.org/abs/2406.04882) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">extra depth / map / pathfinding interfaces</span> [C] | 2025 | Training-free | – | 3–4 subtasks | 0.00 | 0.00 | 0.00 | 0.00 | 8.38 | – |
| [MGDM (multi-view)](https://github.com/HCPLab-SYSU/LH-VLN) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> (Finetuned) [A] | 2025 | Trained | Vicuna-7B v0 | 2–3 subtasks | 0.0 | 0.0 | 0.0 | 0.0 | **3.54** | [Yes](https://github.com/HCPLab-SYSU/LH-VLN) |
| NaviLLM (multi-view) (Pretrain) [A] | 2025 | Trained | – | 2–3 subtasks | 0.0 | 0.0 | 0.0 | 0.0 | 12.11 | – |
| GPT-4 + NaviLLM (multi-view) (Pretrain) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> [A] | 2025 | Trained | – | 2–3 subtasks | 0.0 | 0.0 | 0.0 | 0.0 | 12.23 | – |
| NaviLLM (multi-view) (Finetuned) [A] | 2025 | Trained | – | 2–3 subtasks | 0.0 | 0.0 | 0.0 | 0.0 | 12.24 | – |
| Random [A] | 2025 | – | – | 2–3 subtasks | 0.0 | 0.0 | 0.0 | 0.0 | 14.09 | – |
| GLM-4v prompt (multi-view) (Zero-shot) [A] | 2025 | Training-free | GLM-4v | 2–3 subtasks | 0.0 | 0.0 | 0.0 | 0.0 | 15.63 | – |
| [InstructNav](https://arxiv.org/abs/2406.04882) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">extra depth / map / pathfinding interfaces</span> [C] | 2025 | Training-free | – | 2–3 subtasks | 0.00 | 0.00 | 0.00 | 0.00 | 10.80 | – |
| GPT-6-Astra Max + ICL (multi-view) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">114-episode subset · 10× budget</span> [D] | 2026 | Training-free | GPT-6-Astra | 114-episode subset · 5,000 steps | 28.95 | 62.87 | 52.97 | 52.58 | – | – |
| GPT-6-Astra Max + ICL (multi-view) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">114-episode subset · 1× budget</span> [D] | 2026 | Training-free | GPT-6-Astra | 114-episode subset · 500 steps | 21.05 | 54.68 | 44.55 | 43.91 | – | – |
| Claude Code Opus-5 <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">agent comparison in the report</span> [D] | 2026 | Training-free | Opus-5 | 114-episode subset · – steps | 5.26 | 26.87 | 17.82 | 17.84 | – | – |

**[A] Original LH-VLN paper**: reproduces the multi-stage results from [v3 Table 2](https://arxiv.org/html/2412.09082v3#S5.T2), preserving its “2–3 / 3–4 Subtasks” groups. SR requires completing every subtask in the instructed order; ISR measures independent subtask success, CSR accounts for dependencies between successive successes, and CGT adds ground-truth path-length weighting to CSR. Success metrics retain the paper's percentages; NE is in meters. All models in the original table have zero full-task SR; MGDM's 4.69 / 3.30 / 5.83 are ISR / CSR / CGT for the 3–4-subtask group, not full-task SR. Adaptation labels follow the paper: Pretrain uses a pretrained model, Finetuned adapts it to this dataset, and Zero-shot uses prompting. MGDM uses Vicuna-7B v0, calls GPT-4 for chain-of-thought feedback during navigation, and adds multi-granularity dynamic memory, so it carries the Closed API badge. The paper's Table 3 evaluates step-by-step instructions at a different granularity and is excluded here.

**[B] FantasyVLN aggregate results**: source [FantasyVLN (CVPR 2026), Table 2 and §4.1](https://arxiv.org/html/2601.13976#S4.SS1) · [code and model links](https://github.com/Fantasy-AMAP/fantasy-vln). Evaluation uses unseen tasks and scenes and reports aggregate results, which are not directly comparable to the task-length groups in [A]. The FantasyVLN authors reimplemented Aux-Think and CoT-VLA from their papers and adapted WorldVLA's official implementation to LH-VLN; these are not results reported by those methods' original authors. MGDM's aggregate scores are preserved as reported; FantasyVLN uses the public LH-VLN implementation, which has no GPT-4 CoT module, so the [B] MGDM row carries no Closed API badge.

**[C] InstructNav**: from the [LH-VLN appendix, §9.3 / Table 8](https://arxiv.org/html/2412.09082v3#S9.SS3). It uses additional depth images, top-down maps, and parts of Habitat's greedy pathfinding interface, so its rows are gray reference entries.

**[D] GPT-6-Astra report**: source [Has GPT-6-Astra Achieved Embodied Intelligence?, §9.7 / Table 9](https://arxiv.org/html/2610.22471#S9.SS7). The study filters 205 unseen test episodes by target visibility along reference trajectories, retaining 114 episodes across 25 scenes. It uses three RGB views and accepts a matching target object in the specified room, which differs from the [A] and [B] protocols, so these rows are gray. ICL uses a frozen knowledge package prepared from training scenes without updating model weights. The 10× setting retains successful 1× outcomes, extends only unsuccessful episodes, and preserves earlier scores when higher. This section does not specify Claude's separate action budget, so it is marked – rather than assumed identical to GPT's. The report's cited FantasyVLN / Aux-Think scores are not evidence of reevaluation on this 114-episode subset.

Note: the Open column refers to the benchmark-specific implementation; – means its public availability has not been verified. The [official MMSP 2025 challenge](https://hcplab-sysu.github.io/LH-VLN/contest/) provides evaluation and submission instructions, but as of a 2026-10-20 check its public page lists no verifiable participant scores; the [EASI dataset adaptation](https://huggingface.co/datasets/oscarqjh/LHPR-VLN_easi) provides data splits but no model scores. Neither is added as an entry.

<!-- /leaderboard:lhpr-vln -->

## 2.4 Instruction navigation in physically realistic simulation
{: id="physical-simulation"}

The same R2R instructions, but the robot is driven by a physics engine and a locomotion controller, so it can fall or get stuck, which is closer to real deployment.

### ⑩ Physically realistic simulation · VLN-PE (R2R · humanoid)
{: id="vln-pe"}

<!-- leaderboard:vln-pe generated from _data/leaderboards/vln-pe.json by scripts/leaderboards.py; do not edit -->

R2R instructions run in the GRUTopia / Isaac Sim physics engine and are executed by a Unitree H1 humanoid through an RL locomotion controller, so the robot can fall or get stuck; val-unseen split (stair episodes removed). FR is the fall rate and StR the stuck rate

| Model | Year | Training source | Paradigm | Base model | SR ↑ | SPL ↑ | NE ↓ | OSR ↑ | FR ↓ | StR ↓ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [DualVLN (monocular)](/en/VLN-Papers/#dualvln) | 2025 | Zero-shot from VLN-CE | Trained | Qwen2.5-VL-7B | **51.60** | **42.49** | **4.66** | **55.9** | 12.32 | 2.23 | [Yes](https://github.com/InternRobotics/InternNav) |
| [CMA+ (monocular)](/en/VLN-Papers/#vln-pe) | 2025 | VLN-CE, then VLN-PE fine-tuning | Trained | – | 23.31 | 19.66 | 7.11 | 31.55 | 18.63 | 4.83 | – |
| [NaVid (monocular)](/en/VLN-Papers/#navid) | 2024 | Zero-shot from VLN-CE | Trained | – | 22.42 | 18.58 | 5.94 | 27.32 | **8.61** | **0.45** | [Yes](https://github.com/jzhzhang/NaVid-VLN-CE) |
| [RDP (monocular)](/en/VLN-Papers/#vln-pe) | 2025 | Trained on VLN-PE | Trained | – | 21.98 | 16.44 | 6.97 | 34.06 | 18.75 | 4.58 | – |
| [CMA (monocular)](/en/VLN-Papers/#vln-pe) | 2025 | Trained on VLN-PE | Trained | – | 18.78 | 14.56 | 7.43 | 31.33 | 18.63 | 3.12 | – |
| [Seq2Seq+ (monocular)](/en/VLN-Papers/#vln-pe) | 2025 | VLN-CE, then VLN-PE fine-tuning | Trained | – | 18.13 | 14.06 | 7.64 | 30.47 | 21.82 | 5.12 | – |
| [CMA-Full (monocular)](/en/VLN-Papers/#vln-pe) | 2025 | Zero-shot from VLN-CE | Trained | – | 16.04 | 14.63 | 7.02 | 19.82 | 15.07 | 4.31 | – |
| [Seq2Seq (monocular)](/en/VLN-Papers/#vln-pe) | 2025 | Trained on VLN-PE | Trained | – | 15.89 | 12.58 | 7.91 | 27.62 | 19.67 | 3.71 | – |
| [Seq2Seq-Full (monocular)](/en/VLN-Papers/#vln-pe) | 2025 | Zero-shot from VLN-CE | Trained | – | 15.00 | 11.99 | 6.99 | 21.83 | 13.88 | 3.79 | – |
| [CMA (monocular)](/en/VLN-Papers/#vln-pe) | 2025 | Zero-shot from VLN-CE | Trained | – | 10.31 | 10.04 | 7.39 | 15.23 | 15.21 | 3.41 | – |
| [VLMaps](/en/VLN-Papers/#vln-pe) <span class="lb-flag">200-episode subset</span> | 2025 | – | Training-free | – | 20.00 | 12.70 | 6.98 | 20.00 | 23.00 | 0.00 | – |

Note: all rows except DualVLN come from Table 1 of the VLN-PE paper. The Training source column separates three settings: trained on VLN-CE (Habitat) and transferred zero-shot, trained on VLN-PE only, and trained on VLN-CE then fine-tuned on VLN-PE; Seq2Seq-Full / CMA-Full use about 175K augmented samples. DualVLN comes from Table 2 of its own paper and is zero-shot; the CMA / RDP re-runs in that table differ slightly from the original (e.g. RDP val-unseen SR 25.24), and this table keeps the original numbers. VLMaps is a training-free map-based method evaluated on 200 episodes only. VLN-PE also reports GRU-VLN10 and 3DGS-Lab-VLN scenes and quadruped / wheeled robots under different protocols, which are not merged here.

<!-- /leaderboard:vln-pe -->

## 2.5 Embodied visual tracking
{: id="visual-tracking"}

The goal is a moving person: the agent must recognize the target from a language description and keep following it while avoiding distractors and obstacles.

### ⑪ Embodied visual tracking · EVT-Bench
{: id="evt-bench"}

<!-- leaderboard:evt-bench generated from _data/leaderboards/evt-bench.json by scripts/leaderboards.py; do not edit -->

Follow a moving person described in language in Habitat 3.0; STT has the target alone, DT adds look-alike distractors, and AT uses ambiguous instructions. TR is the tracking rate (share of steps with the target within following range) and CR the collision rate

| Model | Year | Evaluation setting | Paradigm | Base model | SR ↑ | TR ↑ | CR ↓ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [CoMaTrack (multi-view)](https://arxiv.org/abs/2603.22846) | 2026 | Single-target STT | Trained | – | **92.1** | 90.3 | **0.9** | – |
| [LightNav-0 (monocular)](/en/VLN-Papers/#lightnav-0) | 2026 | Single-target STT | Trained | Qwen3-VL-4B | 91.7 | 87.7 | 1.87 | [Yes](https://github.com/lightorigins/LightNav-0) |
| [TrackVLA++ (four views)](https://arxiv.org/abs/2510.07134) | 2025 | Single-target STT | Trained | – | 90.9 | 82.7 | 1.50 | – |
| [ABot-N1 (three views)](/en/VLN-Papers/#abot-n1) | 2026 | Single-target STT | Trained | Qwen-3.5-4B + 2B | 90.1 | 89.8 | 4.27 | No |
| [ReferTrack (monocular)](https://arxiv.org/abs/2607.20061) | 2026 | Single-target STT | Trained | – | 89.4 | **92.5** | 1.6 | [Yes](https://github.com/MedlarTea/referTrack) |
| [NavFoM (four views)](/en/VLN-Papers/#navfom) | 2025 | Single-target STT | Trained | Qwen2-7B | 88.4 | 80.7 | – | No |
| [VLingNav (monocular)](/en/VLN-Papers/#vlingnav) | 2026 | Single-target STT | Trained | LLaVA-Video-7B | 88.4 | 81.2 | 2.07 | No |
| [ABot-N0 (multi-view)](https://arxiv.org/abs/2602.11598) | 2026 | Single-target STT | Trained | – | 86.9 | 87.6 | 8.54 | – |
| [TrackVLA++ (monocular)](https://arxiv.org/abs/2510.07134) | 2025 | Single-target STT | Trained | – | 86.0 | 81.0 | 2.10 | – |
| [TrackVLA (monocular)](https://arxiv.org/abs/2505.23189) | 2025 | Single-target STT | Trained | – | 85.1 | 78.6 | 1.65 | – |
| [NavFoM (monocular)](/en/VLN-Papers/#navfom) | 2025 | Single-target STT | Trained | Qwen2-7B | 85.0 | 80.5 | – | No |
| [Qwen-RobotNav-8B (monocular)](/en/VLN-Papers/#qwen-robotnav) | 2026 | Single-target STT | Trained | Qwen3-VL-8B | 78.6 | 89.7 | 5.70 | No |
| [Qwen-RobotNav-4B (monocular)](/en/VLN-Papers/#qwen-robotnav) | 2026 | Single-target STT | Trained | – | 77.4 | 90.0 | 6.40 | No |
| [IBVS + GroundingDINO (monocular)](https://arxiv.org/abs/2505.23189) | – | Single-target STT | Training-free | – | 42.9 | 56.2 | 3.75 | – |
| [EVT + GPT-4o (monocular)](https://arxiv.org/abs/2505.23189) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2024 | Single-target STT | Trained | – | 32.5 | 49.9 | 40.5 | – |
| [Uni-NaVid (monocular)](https://arxiv.org/abs/2412.06224) | 2024 | Single-target STT | Trained | – | 25.7 | 39.5 | 41.9 | – |
| [EVT (monocular)](https://arxiv.org/abs/2505.23189) | 2024 | Single-target STT | Trained | – | 24.4 | 39.1 | 42.5 | – |
| [PoliFormer + GroundingDINO (monocular)](https://arxiv.org/abs/2505.23189) | 2024 | Single-target STT | Trained | – | 4.67 | 15.5 | 40.1 | – |
| [LightNav-0 (monocular)](/en/VLN-Papers/#lightnav-0) | 2026 | Distracted DT | Trained | Qwen3-VL-4B | **82.6** | 80.1 | 4.62 | [Yes](https://github.com/lightorigins/LightNav-0) |
| [CoMaTrack (multi-view)](https://arxiv.org/abs/2603.22846) | 2026 | Distracted DT | Trained | – | 74.2 | 80.5 | **2.1** | – |
| [TrackVLA++ (four views)](https://arxiv.org/abs/2510.07134) | 2025 | Distracted DT | Trained | – | 74.0 | 73.7 | 3.51 | – |
| [ReferTrack (monocular)](https://arxiv.org/abs/2607.20061) | 2026 | Distracted DT | Trained | – | 73.3 | 81.8 | 7.6 | [Yes](https://github.com/MedlarTea/referTrack) |
| [VLingNav (monocular)](/en/VLN-Papers/#vlingnav) | 2026 | Distracted DT | Trained | LLaVA-Video-7B | 67.6 | 73.5 | 5.51 | No |
| [ABot-N1 (three views)](/en/VLN-Papers/#abot-n1) | 2026 | Distracted DT | Trained | Qwen-3.5-4B + 2B | 67.4 | **84.4** | 17.9 | No |
| [ABot-N0 (multi-view)](https://arxiv.org/abs/2602.11598) | 2026 | Distracted DT | Trained | – | 66.7 | 75.4 | 11.6 | – |
| [TrackVLA++ (monocular)](https://arxiv.org/abs/2510.07134) | 2025 | Distracted DT | Trained | – | 66.5 | 68.8 | 4.71 | – |
| [NavFoM (four views)](/en/VLN-Papers/#navfom) | 2025 | Distracted DT | Trained | Qwen2-7B | 62.0 | 67.9 | – | No |
| [NavFoM (monocular)](/en/VLN-Papers/#navfom) | 2025 | Distracted DT | Trained | Qwen2-7B | 61.4 | 68.2 | – | No |
| [TrackVLA (monocular)](https://arxiv.org/abs/2505.23189) | 2025 | Distracted DT | Trained | – | 57.6 | 63.2 | 5.80 | – |
| [EVT + GPT-4o (monocular)](https://arxiv.org/abs/2505.23189) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2024 | Distracted DT | Trained | – | 15.7 | 35.7 | 53.3 | – |
| [Uni-NaVid (monocular)](https://arxiv.org/abs/2412.06224) | 2024 | Distracted DT | Trained | – | 11.3 | 27.4 | 43.5 | – |
| [IBVS + GroundingDINO (monocular)](https://arxiv.org/abs/2505.23189) | – | Distracted DT | Training-free | – | 10.6 | 28.4 | 6.14 | – |
| [EVT (monocular)](https://arxiv.org/abs/2505.23189) | 2024 | Distracted DT | Trained | – | 3.23 | 11.2 | 47.9 | – |
| [PoliFormer + GroundingDINO (monocular)](https://arxiv.org/abs/2505.23189) | 2024 | Distracted DT | Trained | – | 2.62 | 13.2 | 44.5 | – |
| [ReferTrack (monocular)](https://arxiv.org/abs/2607.20061) | 2026 | Ambiguity AT | Trained | – | **74.1** | 85.7 | 7.7 | [Yes](https://github.com/MedlarTea/referTrack) |
| [ABot-N1 (three views)](/en/VLN-Papers/#abot-n1) | 2026 | Ambiguity AT | Trained | Qwen-3.5-4B + 2B | 70.0 | **87.8** | 17.9 | No |
| [ABot-N0 (multi-view)](https://arxiv.org/abs/2602.11598) | 2026 | Ambiguity AT | Trained | – | 67.3 | 79.5 | 7.05 | – |
| [CoMaTrack (multi-view)](https://arxiv.org/abs/2603.22846) | 2026 | Ambiguity AT | Trained | – | 57.5 | 73.4 | 12.0 | – |
| [TrackVLA++ (four views)](https://arxiv.org/abs/2510.07134) | 2025 | Ambiguity AT | Trained | – | 55.9 | 63.8 | 15.1 | – |
| [TrackVLA++ (monocular)](https://arxiv.org/abs/2510.07134) | 2025 | Ambiguity AT | Trained | – | 51.2 | 63.4 | 15.9 | – |
| [TrackVLA (monocular)](https://arxiv.org/abs/2505.23189) | 2025 | Ambiguity AT | Trained | – | 50.2 | 63.7 | 17.1 | – |
| [EVT + GPT-4o (monocular)](https://arxiv.org/abs/2505.23189) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2024 | Ambiguity AT | Trained | – | 18.3 | 21.0 | 44.9 | – |
| [EVT (monocular)](https://arxiv.org/abs/2505.23189) | 2024 | Ambiguity AT | Trained | – | 17.4 | 21.1 | 45.6 | – |
| [IBVS + GroundingDINO (monocular)](https://arxiv.org/abs/2505.23189) | – | Ambiguity AT | Training-free | – | 15.2 | 39.5 | **4.90** | – |
| [Uni-NaVid (monocular)](https://arxiv.org/abs/2412.06224) | 2024 | Ambiguity AT | Trained | – | 8.26 | 28.6 | 43.7 | – |
| [PoliFormer + GroundingDINO (monocular)](https://arxiv.org/abs/2505.23189) | 2024 | Ambiguity AT | Trained | – | 3.04 | 15.4 | 41.5 | – |

Note: each row uses the numbers reported in its own paper; the IBVS, PoliFormer, EVT and Uni-NaVid baselines come from the EVT-Bench paper (TrackVLA). IBVS and PoliFormer use GroundingDINO for detection, and EVT + GPT-4o identifies the target with SoM + GPT-4o. The comparison tables in VLingNav, ReferTrack and LightNav-0 list Uni-NaVid as STT 53.3 / 67.2 / 12.6 and DT 31.9 / 50.1 / 21.3, marked as a version co-trained with general navigation data; this table keeps the original numbers. NavFoM reports neither CR nor AT; its four-view row is trained single-view and evaluated zero-shot with four views. ABot-N1 is the three-view main result (ABot-N1†, fine-tuned per task, scores STT 87.0 / 86.9 / 6.83). CoMaTrack and ABot-N0 are quoted from the comparison tables of ReferTrack / ABot-N1; the CoMaTrack AT result appears only in ReferTrack. Multi-view, four-view and three-view rows use different inputs from monocular rows; use the Input filter above to show monocular rows only.

<!-- /leaderboard:evt-bench -->

## 2.6 Aerial navigation
{: id="aerial-navigation"}

A UAV flies through 3D urban and natural scenes following a language description, with variable altitude and routes of several hundred metres, so it is not comparable with ground robots.

### ⑫ Aerial navigation · OpenUAV (TravelUAV)
{: id="openuav"}

<!-- leaderboard:openuav generated from _data/leaderboards/openuav.json by scripts/leaderboards.py; do not edit -->

A UAV flies to a target object described in language in UE4 / AirSim urban and natural scenes; landing within 20 m of the target counts as success, and NE is in metres. Unless noted, rows use the Full subset with the L1 assistant (frequent cruise / turn / land hints from the nearest ground-truth point); Test Unseen Object swaps in 13 unseen object classes and Test Unseen Map 2 unseen scenes

| Model | Year | Evaluation setting | Paradigm | Base model | SR ↑ | SPL ↑ | NE ↓ | OSR ↑ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [FreqNav (front + down views)](https://arxiv.org/abs/2608.00970) | 2026 | Test Seen | Trained | Qwen2.5-VL-3B | **51.55** | 41.67 | 64.16 | 60.79 | – |
| [ProtoVis-Nav (front + down views)](https://arxiv.org/abs/2611.17330) | 2026 | Test Seen | Trained | Qwen3-VL-2B | 50.78 | **44.68** | **51.77** | **66.50** | [Yes](https://github.com/ygs0002/protovis-nav) |
| [AerialVLA (front + down views)](https://arxiv.org/abs/2603.14363) <span class="lb-flag">no L1 assistant</span> | 2026 | Test Seen | Trained | OpenVLA-7B | 47.96 | 38.54 | 65.88 | 57.69 | [Yes](https://github.com/XuPeng23/AerialVLA) |
| [LongFly (five views)](https://arxiv.org/abs/2512.22010) | 2025 | Test Seen | Trained | Qwen2.5-3B | 36.39 | 31.07 | 60.02 | 65.87 | – |
| [NavFoM (four views)](/en/VLN-Papers/#navfom) | 2025 | Test Seen | Trained | Qwen2-7B | 29.17 | 25.03 | 93.05 | 49.24 | No |
| [TravelUAV-DA](https://arxiv.org/abs/2410.07087) | 2024 | Test Seen | Trained | Vicuna-7B | 17.45 | 15.76 | 98.66 | 48.87 | – |
| [TravelUAV](https://arxiv.org/abs/2410.07087) | 2024 | Test Seen | Trained | Vicuna-7B | 16.10 | 14.30 | 106.28 | 44.26 | – |
| [CMA](https://arxiv.org/abs/2410.07087) | 2024 | Test Seen | Trained | – | 8.37 | 7.90 | 135.73 | 18.72 | – |
| [FreqNav (front + down views)](https://arxiv.org/abs/2608.00970) | 2026 | Test Unseen Object | Trained | Qwen2.5-VL-3B | **57.23** | **47.00** | **58.39** | **70.75** | – |
| [AerialVLA (front + down views)](https://arxiv.org/abs/2603.14363) <span class="lb-flag">no L1 assistant</span> | 2026 | Test Unseen Object | Trained | OpenVLA-7B | 56.60 | 46.61 | 61.45 | 64.86 | [Yes](https://github.com/XuPeng23/AerialVLA) |
| [LongFly (five views)](https://arxiv.org/abs/2512.22010) | 2025 | Test Unseen Object | Trained | Qwen2.5-3B | 43.87 | 38.39 | 66.74 | 64.56 | – |
| [NavFoM (four views)](/en/VLN-Papers/#navfom) | 2025 | Test Unseen Object | Trained | Qwen2-7B | 29.83 | 27.20 | 108.04 | 47.99 | No |
| [TravelUAV](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen Object | Trained | Vicuna-7B | 22.42 | 20.51 | 118.11 | 46.90 | – |
| [CMA](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen Object | Trained | – | 9.06 | 8.68 | 155.79 | 16.06 | – |
| [FreqNav (front + down views)](https://arxiv.org/abs/2608.00970) | 2026 | Test Unseen Map | Trained | Qwen2.5-VL-3B | **39.04** | **30.50** | **72.91** | **55.11** | – |
| [AerialVLA (front + down views)](https://arxiv.org/abs/2603.14363) <span class="lb-flag">no L1 assistant</span> | 2026 | Test Unseen Map | Trained | OpenVLA-7B | 37.58 | 28.22 | 67.42 | 52.92 | [Yes](https://github.com/XuPeng23/AerialVLA) |
| [LongFly (five views)](https://arxiv.org/abs/2512.22010) | 2025 | Test Unseen Map | Trained | Qwen2.5-3B | 11.27 | 9.32 | 108.32 | 30.27 | – |
| [NavFoM (four views)](/en/VLN-Papers/#navfom) | 2025 | Test Unseen Map | Trained | Qwen2-7B | 6.30 | 5.68 | 125.10 | 18.95 | No |
| [TravelUAV](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen Map | Trained | Vicuna-7B | 4.18 | 3.84 | 138.80 | 20.77 | – |
| [CMA](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen Map | Trained | – | 2.30 | 2.16 | 141.68 | 10.02 | – |
| [ProtoVis-Nav (front + down views)](https://arxiv.org/abs/2611.17330) | 2026 | Test Unseen (UO + UM) | Trained | Qwen3-VL-2B | **30.12** | **27.53** | **90.85** | 41.52 | [Yes](https://github.com/ygs0002/protovis-nav) |
| [LongFly (five views)](https://arxiv.org/abs/2512.22010) | 2025 | Test Unseen (UO + UM) | Trained | Qwen2.5-3B | 24.19 | 20.84 | 91.84 | **43.86** | – |
| [NavFoM (four views)](/en/VLN-Papers/#navfom) | 2025 | Test Unseen (UO + UM) | Trained | Qwen2-7B | 15.63 | 14.21 | 118.34 | 30.46 | No |
| [TravelUAV](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen (UO + UM) | Trained | Vicuna-7B | 11.41 | 10.45 | 130.60 | 31.13 | – |
| [CMA](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen (UO + UM) | Trained | – | 4.98 | 4.74 | 147.27 | 12.41 | – |

Note: each row uses the numbers reported in its own paper; CMA is the baseline that the TravelUAV paper modified to output trajectories. Humans score SR 94.51 / SPL 77.84 / NE 14.15 on the Test Seen Full subset, an upper reference. Table 2 of the TravelUAV paper gives SPL 14.30, while its Table 4 and appendix give 39.66; this table follows Table 2. Test Unseen (UO + UM) pools the 1,587 trajectories of both unseen splits. LongFly introduced it and pooled the TravelUAV, NavFoM and CMA numbers from their original results; ProtoVis-Nav reports on the same basis. [AerialVLA](https://arxiv.org/abs/2603.14363) (listed as AeroVLA in FreqNav's comparison table) does not use the L1 assistant's ground-truth hints; it only receives coarse directional prompts derived from the onboard IMU (such as “straight ahead” or “to your right”) and stacks the front and downward views into one image. Its protocol differs from the other rows, so it is shown in gray; the stricter setting does not make it a weaker result. [No Training, Better Flights](https://arxiv.org/abs/2607.19288) applies test-time scaling to TravelUAV (Test Seen SR 24.96) but compares against the authors' own TravelUAV replication (SR 22.94, above the original 16.10), so it is not merged here. Camera setups differ: TravelUAV and the other baselines use several cameras including a downward view, NavFoM uses four views without the downward camera, and LongFly uses five (front, back, left, right, down).

<!-- /leaderboard:openuav -->

## 2.7 Social navigation
{: id="social-navigation"}

Reach a point goal while giving way to people walking through the scene; the score covers both arrival and whether the robot intrudes on personal space or hits anyone.

### ⑬ Social navigation · Social-HM3D / Social-MP3D
{: id="social-nav"}

<!-- leaderboard:social-nav generated from _data/leaderboards/social-nav.json by scripts/leaderboards.py; do not edit -->

Up to six people walk around Habitat 3.0 scenes while the robot reaches a point goal from depth and GPS + compass alone, keeping its distance from them. PSC is personal-space compliance and H-Coll the human collision rate; Social-MP3D is a zero-shot test after training on Social-HM3D

| Model | Year | Evaluation setting | Paradigm | Base model | SR ↑ | SPL ↑ | PSC ↑ | H-Coll ↓ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [NavThinker](https://arxiv.org/abs/2603.15359) | 2026 | Social-HM3D | Trained | – | **59.46** | 55.00 | 89.91 | 39.09 | – |
| [Falcon](https://arxiv.org/abs/2409.13244) | 2024 | Social-HM3D | Trained | – | 55.15 | **55.15** | 89.56 | 42.96 | – |
| [A*](https://arxiv.org/abs/2409.13244) | – | Social-HM3D | Training-free | – | 46.14 | 46.14 | 90.56 | 53.50 | – |
| [ORCA](https://arxiv.org/abs/2409.13244) <span class="lb-flag">oracle pedestrian positions and velocities</span> | – | Social-HM3D | Training-free | – | 38.91 | 38.91 | 90.55 | 47.52 | – |
| [Proximity-Aware](https://arxiv.org/abs/2409.13244) | 2023 | Social-HM3D | Trained | – | 20.11 | 18.57 | **92.91** | **33.99** | – |
| [Falcon](https://arxiv.org/abs/2409.13244) | 2024 | Social-MP3D (zero-shot) | Trained | – | **55.05** | **55.04** | 90.01 | 42.19 | – |
| [NavThinker](https://arxiv.org/abs/2603.15359) | 2026 | Social-MP3D (zero-shot) | Trained | – | 47.33 | 41.71 | **93.68** | 37.67 | – |
| [A*](https://arxiv.org/abs/2409.13244) | – | Social-MP3D (zero-shot) | Training-free | – | 43.85 | 43.85 | 86.74 | 57.94 | – |
| [ORCA](https://arxiv.org/abs/2409.13244) <span class="lb-flag">oracle pedestrian positions and velocities</span> | – | Social-MP3D (zero-shot) | Training-free | – | 40.38 | 40.38 | 91.76 | 47.16 | – |
| [Proximity-Aware](https://arxiv.org/abs/2409.13244) | 2023 | Social-MP3D (zero-shot) | Trained | – | 18.45 | 17.09 | 93.37 | **32.18** | – |
| [Proactive Risk Perception](https://arxiv.org/abs/2510.07871) | 2025 | RoboSense 2025 (private test) | Trained | – | **65.60** | **59.58** | 86.08 | **33.00** | – |
| [Falcon](https://arxiv.org/abs/2409.13244) | 2024 | RoboSense 2025 (private test) | Trained | – | 54.00 | 49.97 | **86.30** | 39.20 | – |

Note: the Social-HM3D and Social-MP3D groups use the numbers reported in the Falcon and NavThinker papers themselves; A*, ORCA and Proximity-Aware come from the Falcon paper (PSC threshold 1.0 m). NavThinker's re-run of Falcon gives SR 56.26 on Social-HM3D and 51.67 on Social-MP3D, unlike the 55.15 / 55.05 in the Falcon paper, so cross-paper comparisons are only indicative; on Social-MP3D NavThinker has lower SR and SPL than Falcon but better PSC and H-Coll. ORCA reads pedestrian positions and velocities directly at evaluation time, so it is grayed out. The RoboSense 2025 group comes from the private test set of the IROS 2025 RoboSense Challenge social navigation track (about 500 episodes, success within 1.0 m of the goal, PSC threshold 0.5 m) and is not comparable with the other two groups; Proactive Risk Perception is the technical report of the second-placed team, and the winning team (Are Ivan: SR 66.00 / SPL 59.77 / PSC 86.29 / H-Coll 32.40) has no public paper, so it is not listed. NavThinker also reports a multi-robot setting (SR 30.04), which is not merged here.

<!-- /leaderboard:social-nav -->

## 2.8 Long and multilingual routes on discrete graphs
{: id="discrete-routes"}

### ⑭ R4R · Val Unseen
{: id="r4r"}

<!-- leaderboard:r4r generated from _data/leaderboards/r4r.json by scripts/leaderboards.py; do not edit -->

Follow long instructions on discrete graphs in unseen environments. SR measures arrival, CLS rewards route coverage and length fidelity, nDTW measures ordered path alignment, and SDTW scores only successful runs.

| Model | Paradigm | SR ↑ | CLS ↑ | nDTW ↑ | SDTW ↑ | NE ↓ |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|
| [HAMT](https://arxiv.org/pdf/2110.13309) | Trained | **44.6** | **57.7** | **50.3** | 31.8 | **6.09** |
| [RecBERT](https://arxiv.org/pdf/2110.13309) | Trained | 43.6 | 51.4 | 45.1 | 29.9 | 6.67 |
| [RelGraph](https://arxiv.org/pdf/2110.13309) | Trained | 36 | 41 | 47 | **34** | 7.43 |
| [EGP](https://arxiv.org/pdf/2110.13309) | Trained | 30.2 | 44.4 | 37.4 | 17.5 | 8.0 |
| [RCM](https://arxiv.org/pdf/2110.13309) | Trained | 29 | 35 | 30 | 13 | – |
| [PTA](https://arxiv.org/pdf/2110.13309) | Trained | 24 | 37 | 32 | 10 | 8.25 |
| [SF](https://arxiv.org/pdf/2110.13309) | Trained | 24 | 30 | – | – | 8.47 |

[Source, Table 6](https://arxiv.org/pdf/2110.13309). NE is in meters. Other metrics use a 0–100 scale. The HAMT authors reran RecBERT. RelGraph trails RecBERT on SR but leads it on SDTW.

<!-- /leaderboard:r4r -->

### ⑮ RxR · Test
{: id="rxr"}

<!-- leaderboard:rxr generated from _data/leaderboards/rxr.json by scripts/leaderboards.py; do not edit -->

RxR covers English, Hindi and Telugu. This table evaluates route choices on a discrete graph. See [② RxR-CE](/en/VLN-Leaderboard/#rxr-ce) for continuous actions.

| Model | Paradigm | SR ↑ | SPL ↑ | nDTW ↑ | SDTW ↑ |
|:-----|:----:|:----:|:----:|:----:|:----:|
| [Multilingual HAMT](https://arxiv.org/pdf/2110.13309) | Trained | **53.12** | **46.62** | **59.94** | **45.19** |
| [CLEAR-CLIP](https://arxiv.org/pdf/2110.13309) | Trained | 40.29 | 36.57 | 53.69 | 34.86 |
| [CLIP-ViL](https://arxiv.org/pdf/2110.13309) | Trained | 38.34 | 35.17 | 51.10 | 32.42 |
| [Monolingual Baseline](https://arxiv.org/pdf/2110.13309) | Trained | 25.40 | 22.59 | 41.05 | 20.59 |
| [Multilingual Baseline](https://arxiv.org/pdf/2110.13309) | Trained | 20.98 | 18.55 | 41.05 | 20.59 |

[Source, Table 12](https://arxiv.org/pdf/2110.13309). These are aggregate test scores on a 0–100 scale. Compare SR with nDTW to distinguish reaching the goal from following the specified route.

<!-- /leaderboard:rxr -->

## 2.9 Dialog and demand-driven navigation
{: id="dialog-and-demand"}

### ⑯ CVDN · Test Unseen
{: id="cvdn"}

<!-- leaderboard:cvdn generated from _data/leaderboards/cvdn.json by scripts/leaderboards.py; do not edit -->

The agent follows dialog history to find the goal. Goal Progress (GP) is the initial distance to the goal minus the remaining distance at the end, in meters. Higher is better.

| Model | Paradigm | GP ↑ |
|:-----|:----:|:----:|
| [HAMT](https://arxiv.org/pdf/2110.13309) | Trained | **5.58** |
| [MT-RCM+EnvAg](https://arxiv.org/pdf/2110.13309) | Trained | 3.91 |
| [VISITRON](https://arxiv.org/pdf/2110.13309) | Trained | 3.11 |
| [PREVALENT](https://arxiv.org/pdf/2110.13309) | Trained | 2.44 |

[Source, Table 8](https://arxiv.org/pdf/2110.13309). Only the unseen test split is shown. Mean progress cannot be converted to a success rate.

<!-- /leaderboard:cvdn -->

### ⑰ DDN · Unseen Scene / Unseen Ins.
{: id="ddn"}

<!-- leaderboard:ddn generated from _data/leaderboards/ddn.json by scripts/leaderboards.py; do not edit -->

The agent infers which object can meet a need, navigates to it and selects it. NSR measures navigation success, NSPL weights it by path length, and SSR measures selection success.

| Model | Paradigm | NSR ↑ | NSPL ↑ | SSR ↑ |
|:-----|:----:|:----:|:----:|:----:|
| [Find What You Want](https://arxiv.org/pdf/2309.08138) | Trained | **16.1** | **8.4** | **6.0** |
| [VTN-CLIP-demand](https://arxiv.org/pdf/2309.08138) | Trained | 9.3 | 3.9 | 4.0 |
| [VTN-demand](https://arxiv.org/pdf/2309.08138) | Trained | 6.6 | 4.0 | 3.3 |

[Source, Table 1](https://arxiv.org/pdf/2309.08138). Means (%) from the unseen-scene, unseen-instruction column on ProcTHOR. Find What You Want is the row labeled Ours. See the paper for standard deviations.

<!-- /leaderboard:ddn -->

## 2.10 Aerial navigation in unseen scenes
{: id="aerial-unseen"}

### ⑱ AerialVLN / AerialVLN-S · Test Unseen
{: id="aerialvln"}

<!-- leaderboard:aerialvln generated from _data/leaderboards/aerialvln.json by scripts/leaderboards.py; do not edit -->

A drone follows flight instructions. The standard benchmark has 25 scenes. AerialVLN-S has 17 smaller scenes and shorter routes on average. Each group is ranked separately.

| Model | Benchmark | Paradigm | SR ↑ | OSR ↑ | SDTW ↑ | NE ↓ |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|
| [CMA](https://arxiv.org/pdf/2308.06735) | AerialVLN | Trained | **1.6** | 4.1 | **0.5** | **358.6** |
| [Seq2Seq](https://arxiv.org/pdf/2308.06735) | AerialVLN | Trained | 1.0 | **4.9** | 0.3 | 558.8 |
| [LAG](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | Trained | **4.5** | 11.6 | 1.3 | 128.3 |
| [CMA-DA](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | Trained | 4.3 | **14.8** | 1.2 | **125.4** |
| [CMA](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | Trained | 3.9 | 13.1 | **1.4** | 178.5 |
| [Seq2Seq-DA](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | Trained | 3.5 | 9.5 | 0.6 | 140.2 |
| [Seq2Seq](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | Trained | 2.2 | 9.4 | 0.7 | 214.6 |
| [LingUNet](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | Trained | 0.1 | 3.1 | 0.1 | 399.8 |

[Source, Table 4](https://arxiv.org/pdf/2308.06735). Both groups use Test Unseen. NE is in meters and SR, OSR and SDTW are percentages. The paper reports LAG only on the small-scene variant.

<!-- /leaderboard:aerialvln -->

### ⑲ OpenFly · Test Unseen
{: id="openfly"}

<!-- leaderboard:openfly generated from _data/leaderboards/openfly.json by scripts/leaderboards.py; do not edit -->

This split measures generalization to unseen flight scenes. OSR credits entering the success region at any point, while SR requires stopping there.

| Model | Paradigm | SR ↑ | SPL ↑ | OSR ↑ | NE ↓ |
|:-----|:----:|:----:|:----:|:----:|:----:|
| [OpenFly-Agent](https://arxiv.org/pdf/2502.18041) | Trained | **22.6** | **19.1** | **56.2** | **154** |
| [NaVILA](https://arxiv.org/pdf/2502.18041) | Trained | 14.7 | 9.6 | 42.1 | 202 |
| [NaVid](https://arxiv.org/pdf/2502.18041) | Trained | 10.8 | 5.0 | 27.2 | 210 |
| [See-Point-Fly](https://arxiv.org/pdf/2502.18041) | Trained | 8.2 | 6.3 | 12.7 | 191 |
| [AerialVLN](https://arxiv.org/pdf/2502.18041) | Trained | 7.3 | 4.4 | 28.1 | 214 |
| [CMA](https://arxiv.org/pdf/2502.18041) | Trained | 4.6 | 2.1 | 24.4 | 217 |
| [Seq2Seq](https://arxiv.org/pdf/2502.18041) | Trained | 2.1 | 1.1 | 20.6 | 229 |

[Source, Table 2](https://arxiv.org/pdf/2502.18041). The OpenFly authors retrained the models on their dataset. NE is in meters and other scores are percentages. AerialVLN here names a method.

<!-- /leaderboard:openfly -->

## 2.11 Multimodal lifelong navigation
{: id="lifelong-navigation"}

### ⑳ GOAT-Bench
{: id="goat-bench"}

<!-- leaderboard:goat-bench generated from _data/leaderboards/goat-bench.json by scripts/leaderboards.py; do not edit -->

Each episode presents 5–10 goals as categories, descriptions or reference images. The scene persists between goals, so the agent can reuse routes it explored earlier. Each subtask allows up to 500 actions and requires stopping within 1 m of the goal. SR measures subtask success and SPL weights success by path length. Both are percentages.

| Model | Year | Evaluation setting | Paradigm | Base model | SR ↑ | SPL ↑ | Open source |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [GSMem (monocular)](/en/Agentic-Navigation-Papers/#gsmem) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2026 | Val Unseen | Training-free | GPT-4o | **67.2** | **46.9** | No |
| [3D-Mem](https://arxiv.org/html/2411.17735v5) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> | 2025 | Val Unseen | Training-free | GPT-4o | 62.9 | 44.7 | [Yes](https://github.com/UMass-Embodied-AGI/3D-Mem) |
| [EvoMemNav (monocular)](/en/Agentic-Navigation-Papers/#evomemnav) | 2026 | Val Unseen | Training-free | Qwen3-VL-8B | 59.6 | 38.9 | No |
| [GOAT-GTSem](https://arxiv.org/html/2404.06609v1) <span class="lb-flag">Ground-truth semantics</span> | 2024 | Val Unseen | Training-free | – | 54.3 | 41.0 | – |
| [MTU3D](https://buzz-beater.github.io/assets/publications/2025_mtu3d_iccv/paper.pdf#page=7) | 2025 | Val Unseen | Trained | – | 47.2 | 27.7 | [Yes](https://github.com/MTU3D/MTU3D) |
| [SenseAct-NN Skill Chain](https://arxiv.org/html/2404.06609v1) | 2024 | Val Unseen | Trained | – | 29.5 | 11.3 | [Yes](https://github.com/Ram81/goat-bench) |
| [Modular GOAT](https://arxiv.org/html/2404.06609v1) | 2024 | Val Unseen | Training-free | – | 24.9 | 17.2 | – |
| [Modular CLIP on Wheels](https://arxiv.org/html/2404.06609v1) | 2024 | Val Unseen | Training-free | – | 16.1 | 10.4 | – |
| [SenseAct-NN Monolithic](https://arxiv.org/html/2404.06609v1) | 2024 | Val Unseen | Trained | – | 12.3 | 6.8 | [Yes](https://github.com/Ram81/goat-bench) |
| [GOAT-GTSem](https://arxiv.org/html/2404.06609v1) <span class="lb-flag">Ground-truth semantics</span> | 2024 | Val Seen | Training-free | – | 56.7 | 40.3 | – |
| [MTU3D](https://buzz-beater.github.io/assets/publications/2025_mtu3d_iccv/paper.pdf#page=7) | 2025 | Val Seen | Trained | – | **52.2** | **30.5** | [Yes](https://github.com/MTU3D/MTU3D) |
| [SenseAct-NN Skill Chain](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen | Trained | – | 29.2 | 12.8 | [Yes](https://github.com/Ram81/goat-bench) |
| [Modular GOAT](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen | Training-free | – | 26.3 | 17.5 | – |
| [SenseAct-NN Monolithic](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen | Trained | – | 16.8 | 9.4 | [Yes](https://github.com/Ram81/goat-bench) |
| [Modular CLIP on Wheels](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen | Training-free | – | 14.8 | 8.71 | – |
| [GOAT-GTSem](https://arxiv.org/html/2404.06609v1) <span class="lb-flag">Ground-truth semantics</span> | 2024 | Val Seen Synonyms | Training-free | – | 58.4 | 43.5 | – |
| [MTU3D](https://buzz-beater.github.io/assets/publications/2025_mtu3d_iccv/paper.pdf#page=7) | 2025 | Val Seen Synonyms | Trained | – | **48.4** | **30.3** | [Yes](https://github.com/MTU3D/MTU3D) |
| [SenseAct-NN Skill Chain](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen Synonyms | Trained | – | 38.2 | 15.2 | [Yes](https://github.com/Ram81/goat-bench) |
| [Modular GOAT](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen Synonyms | Training-free | – | 33.8 | 24.4 | – |
| [Modular CLIP on Wheels](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen Synonyms | Training-free | – | 18.5 | 11.5 | – |
| [SenseAct-NN Monolithic](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen Synonyms | Trained | – | 18.5 | 10.1 | [Yes](https://github.com/Ram81/goat-bench) |
| [ATHENA](/en/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">Subset</span> | 2026 | Val Unseen · 278 subtasks | Training-free | GPT-6-Astra | 73.0 | 54.4 | – |
| [HSGNav (monocular)](/en/Agentic-Navigation-Papers/#hsgnav) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">Subset</span> | 2026 | Val Unseen · 278 subtasks | Training-free | GPT-4o | 71.2 | 50.3 | No |
| [3D-Mem](https://arxiv.org/html/2411.17735v5) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">Subset</span> | 2025 | Val Unseen · 278 subtasks | Training-free | GPT-4o | 69.1 | 48.9 | [Yes](https://github.com/UMass-Embodied-AGI/3D-Mem) |
| [CGFM-Nav](/en/Agentic-Navigation-Papers/#cgfm-nav) <span class="lb-flag">Subset</span> | 2026 | Val Unseen · 278 subtasks | Training-free | Qwen3-VL-8B | 63.0 | 39.6 | – |
| [EvoLife (four views)](/en/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span> <span class="lb-flag">50 sequences; privileged guide</span> | 2026 | Other protocols | Training-free | GPT-6 Astra (ultra) | 99.3 | 81.9 | – |
| [LoopNav](/en/VLN-Papers-Extended/#loopnav) <span class="lb-flag">Author protocol</span> | 2026 | Other protocols | Training-free | Qwen3-8B | 83.0 | 45.7 | – |

The overview uses **full Val Unseen** only (36 scenes, 10 episodes per scene). The splits distinguish goal categories. Val Seen uses familiar categories, Val Seen Synonyms uses synonyms for them, and Val Unseen uses novel categories. Gray rows are for reference only. They cover GOAT-GTSem with ground-truth semantics, the 278-subtask sample with one episode per scene, and other protocols.

[3D-Mem](https://arxiv.org/html/2411.17735v5) reports both evaluations. Its subset SR exceeds its full-split SR by 6.2 percentage points. [HSGNav §4.1.1](https://arxiv.org/pdf/2611.10547) also evaluates just 278 subtasks. Papers may sample different episodes. ATHENA succeeds on 73.0% of subtasks and completes 25.0% of episodes.

For the three validation splits see [GOAT-Bench Table 2](https://arxiv.org/html/2404.06609v1) and [MTU3D Table 5](https://buzz-beater.github.io/assets/publications/2025_mtu3d_iccv/paper.pdf#page=7). Additional full-split results come from [GSMem Table 2](https://arxiv.org/pdf/2603.19137) and [EvoMemNav Table 1](https://arxiv.org/pdf/2606.03509).

<!-- /leaderboard:goat-bench -->

# 3. Cross-benchmark view
{: id="cross-benchmark"}

SR of the same method on four common benchmarks. Only non-gray rows count; two rows are the same method only when the model name, including its input configuration, and the base model both match. Methods appear only if they report at least two of these benchmarks, and the highest value is used when a benchmark has several rows. Rows are sorted by the number of benchmarks covered, then by the highest SR. The benchmarks differ in difficulty, so this view shows how one method fares across tasks; it does not support comparing numbers from different columns.

<!-- leaderboard:cross generated from _data/leaderboards/*.json by scripts/leaderboards.py; do not edit -->

| Method | Base model | R2R-CE SR | RxR-CE SR | ObjectNav HM3D-v2 SR | HM3D-OVON SR |
|:-----|:----:|:----:|:----:|:----:|:----:|
| [LightNav-0 (monocular)](/en/VLN-Papers/#lightnav-0) | Qwen3-VL-4B | 68.5 | 73.6 | 77.2 | 47.0 |
| [Qwen-RobotNav (monocular)](/en/VLN-Papers/#qwen-robotnav) | Qwen3-VL-8B | 65.7 | 73.4 | 71.2 | 51.2 |
| [Qwen-RobotNav (monocular)](/en/VLN-Papers/#qwen-robotnav) | Qwen3-VL-4B | 66.9 | – | 75.6 | 53.1 |
| [OmniNav (multi-view)](/en/VLN-Papers/#omninav) | Qwen2.5-VL-3B | 69.5 | 73.6 | – | 59.2 |
| [AstraNav-World (multi-view)](/en/VLN-Papers/#astranav-world) | Qwen2.5-VL-3B | 67.9 | 72.9 | – | 45.7 |
| [NavFoM (multi-view)](/en/VLN-Papers/#navfom) | Qwen2-7B | 61.7 | 64.4 | – | 45.2 |
| [JanusVLN (monocular)](/en/VLN-Papers/#janusvln) | Janus-Pro-7B | 60.5 | 56.2 | – | 44.9 |
| [NavGPT-3 (four views · Astra)](/en/Agentic-Navigation-Papers/#navgpt-3) | GPT-6-Astra/Qwen3-VL-8B | 81.51 | 90.43 | – | – |
| [NavBrain-VLN (panoramic)](/en/VLN-Papers/#navbrain-vln) | Qwen3.5-9B | 82.5 | 87.7 | – | – |
| [Navigent (multi-view)](/en/Agentic-Navigation-Papers/#navigent) | GPT-6 | 84.0 | 86.0 | – | – |
| [Hydra-Nav (monocular)](/en/VLN-Papers-Extended/#hydra-nav) | Qwen2.5-VL-7B | – | – | 84.8 | 66.3 |
| [AECNav (monocular)](/en/VLN-Papers-Extended/#aecnav) | DeepSeek-V4-Flash | – | – | 84.7 | 57.3 |
| [VLingNav (monocular)](/en/VLN-Papers/#vlingnav) | LLaVA-Video-7B | – | – | 83.0 | 50.1 |
| [NavBrain-VLN (monocular)](/en/VLN-Papers/#navbrain-vln) | Qwen3.5-9B | 79.5 | 82.2 | – | – |
| [SysNav (monocular)](/en/Agentic-Navigation-Papers/#sysnav) | Gemini-2.5-Flash | – | – | 80.8 | 54.9 |
| [SimpleVLN (monocular)](/en/VLN-Papers/#simplevln) | Qwen3.5-9B | 76.7 | 80.1 | – | – |
| [NavGPT VLA 8B (four views)](/en/Agentic-Navigation-Papers/#navgpt-3) | Qwen3-VL-8B | 74.51 | 78.19 | – | – |
| [Robostral Navigate (monocular)](/en/VLN-Papers/#robostral-navigate) | Mistral-8B | 77.4 | 75.1 | – | – |
| [Qwen-RobotNav (panoramic)](/en/VLN-Papers/#qwen-robotnav) | Qwen3-VL-8B | 72.1 | 76.5 | – | – |
| [HarnessVLN (monocular)](/en/Agentic-Navigation-Papers/#harnessvln) | GPT-5.6-luna | – | – | 76.0 | 59.3 |
| [Efficient-VLN (monocular)](/en/VLN-Papers/#efficient-vln) | Qwen3-VL-8B | 73.2 | 75.6 | – | – |
| [GroundingVLN (three cameras)](/en/VLN-Papers/#groundingvln) | Qwen3.5-4B | 69.9 | 75.1 | – | – |
| [ABot-N1 (three cameras)](/en/VLN-Papers/#abot-n1) | Qwen-3.5-4B + 2B | 70.9 | 73.9 | – | – |
| [RSI-Nav (monocular)](/en/VLN-Papers/#rsi-nav) | Qwen3.5-9B | 68.6 | 72.4 | – | – |
| [Image2Nav (180° FOV)](/en/VLN-Papers/#image2sim) | Qwen3-VL-4B | 70.3 | 70.7 | – | – |
| [AgentVLN (monocular)](/en/Agentic-Navigation-Papers/#agentvln) | Qwen2.5-VL-3B | 67.2 | 69.5 | – | – |
| [CorrectNav (monocular)](/en/VLN-Papers/#correctnav) | – | 65.1 | 69.3 | – | – |
| [AwareVLN (monocular)](/en/VLN-Papers/#awarevln) | Vicuna-7B | 65.4 | 67.6 | – | – |
| [SeekVLN (monocular, three views on demand)](/en/VLN-Papers/#seekvln) | Aux-Think / NVILA-lite-8B | 67.5 | 59.7 | – | – |
| [SEDualVLN (monocular)](/en/VLN-Papers/#sedualvln) | LLaVA-Video-7B | 67.3 | 63.9 | – | – |
| [TAMP-Nav (multi-view)](/en/VLN-Papers/#tamp-nav) | Qwen2.5-VL-7B | 66.2 | 65.7 | – | – |
| [ReflectVLN (monocular)](/en/Agentic-Navigation-Papers/#reflectvln) | Qwen2.5-VL-3B | 62.8 | 66.0 | – | – |
| [Dual-Anchoring (monocular)](/en/VLN-Papers/#dual-anchoring) | LLaVA-Video-7B | 65.6 | 61.7 | – | – |
| [DualVLN (monocular)](/en/VLN-Papers/#dualvln) | Qwen2.5-VL-7B | 64.3 | 61.4 | – | – |
| [NaviWAM (monocular)](/en/VLN-Papers/#naviwam) | Qwen3-VL-4B | 59.8 | 63.6 | – | – |
| [GA-VLN (monocular)](/en/VLN-Papers/#ga-vln) | LLaVA-Video-7B | 61.0 | 55.4 | – | – |
| [HarnessVLN (monocular)](/en/Agentic-Navigation-Papers/#harnessvln) | GPT-5.5 | 60.8 | 53.9 | – | – |
| [Canvas-VLN (two views)](/en/VLN-Papers/#canvas-vln) | Qwen3-VL-8B | 53.83 | 60.56 | – | – |
| [RynnBrain-Nav (monocular)](/en/VLN-Papers/#rynnbrain) | – | 58.6 | 56.1 | – | – |
| [DGNav (panoramic)](/en/VLN-Papers/#dgnav) | – | 58.56 | 53.78 | – | – |
| [StreamVLN (monocular)](/en/VLN-Papers/#streamvln) | LLaVA-Video-7B | 56.4 | 54.4 | – | – |
| [DecoVLN (monocular)](/en/VLN-Papers/#decovln) | LLaVA-Video-7B | 56.3 | 54.2 | – | – |
| [Goal2Pixel (monocular)](/en/VLN-Papers/#goal2pixel) | LLaVA-1.5-7B | 54.1 | 43.8 | – | – |
| [HSGM (monocular)](/en/VLN-Papers/#hsgm) | GPT-5 | 47.9 | 41.8 | – | – |
| [SparseNav (monocular)](/en/Agentic-Navigation-Papers/#sparsenav) | GPT-5 | 42.8 | 40.7 | – | – |
| [MapNav (monocular)](/en/VLN-Papers/#mapnav) | LLaVA-Onevision-7B | 39.7 | 32.6 | – | – |
| [NaVid (monocular)](/en/VLN-Papers/#navid) | – | 37.4 | 23.8 | – | – |
| [VLN-R1 (monocular)](/en/VLN-Papers/#vln-r1) | Qwen2-VL-7B | 30.2 | 22.7 | – | – |
| [VLN-R1 (monocular)](/en/VLN-Papers/#vln-r1) | Qwen2-VL-2B | 25.6 | 20.7 | – | – |

<!-- /leaderboard:cross -->

# 4. How to read the tables
{: id="how-to-read"}

- **Do not compare scores across benchmarks.** ①② use continuous environments with step-by-step first-person control; ③ uses panoramic decisions on discrete navigation graphs; ④–⑧ give only a goal (an object category, a goal image, or coordinates), not a route description; ⑨ evaluates long-horizon multi-stage instructions in continuous environments; ⑩ runs R2R instructions in a physics simulation with a locomotion controller and is not comparable with ①; ⑪ tracks a moving person, where SR also means something different; ⑫ is UAV flight in 3D space, with NE in metres on a far larger scale than ground tasks; ⑬ adds pedestrians to point-goal navigation and also scores personal space and collisions. Task definitions, sensors, and success criteria differ, so SR is not comparable across tables. Tables with a Benchmark or Evaluation setting column are grouped by that column, with thick separators; compare only within a group.
- **Paradigm.** **Trained** means trained or fine-tuned on navigation data, including navigation foundation models evaluated through cross-task zero-shot transfer. **Training-free** means no navigation model is trained: the system combines existing large models, detection or segmentation models, and rules or planners. Calling a pretrained low-level point-goal controller does not change this classification.
- **The Closed API badge** marks methods that call a closed model such as GPT, Gemini or Claude through an API at inference time. This is separate from the paradigm: a trained model can still call one at inference time, as NavGPT-3's planner and SuperNav-Learned do, while using a large model only to build training data or for offline preprocessing does not count, as with AECNav's offline DeepSeek distractor lists. In the chart view, bar colors show whether a method calls a closed API.
- **Gray rows** use nonstandard protocols, such as validation subsets, guides with privileged information, or success criteria that differ from the original protocol; the gray label after the model name gives the reason. Gray rows are excluded from bolding and ranking, and comparisons with full-set rows are only indicative. EvoLife's gray rows use sampled tasks and a guide with privileged target and route information, so they describe assisted navigation.
- **Bold values** are the best among non-gray rows within the same benchmark or evaluation setting, with ties all bolded. Groups with only one row are not bolded, and neither are higher-is-better metrics whose best value is 0.
- **Filters and chart view.** The filters above the tables select paradigm, inference, input configuration, and open-source availability, and can hide gray rows. Larger tables open as bar charts and can be switched back to tables.

# 5. Evaluations not included
{: id="not-included"}

- **Real-world, custom, or nonstandard benchmarks**, such as Open-Nav, SparseVideoNav, CausalNav, and VL-Nav, are reported in their paper readings. The exception is custom benchmarks reported by a single paper, which are collected in table ⑧.
- **Tasks without navigation metrics**: locomotion control, manipulation, and generation work (Skill-Nav, RoboClaw, ABot-Claw, etc.), as well as foundational work that reports no navigation metrics.
- **Outdoor navigation**: street-view, sidewalk, and trail evaluations differ too much to merge into a leaderboard; they are recorded under their own protocols in [Outdoor Navigation](/en/VLN-Papers-Outdoor/).
- **Papers focused on agent systems** are read in [Agentic Navigation](/en/Agentic-Navigation-Papers/); their results on standard benchmarks still appear in the tables above.

<script src="/assets/js/leaderboard.js?v={{ site.time | date: '%Y%m%d%H%M%S' }}"></script>
