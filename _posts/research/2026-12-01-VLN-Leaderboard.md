---
layout: post
lang: zh-CN
translation_id: vln-leaderboard
permalink: /VLN-Leaderboard/
title: "具身导航排行榜"
date: 2026-12-26
tags: [VLN, Embodied Navigation, Benchmark, Robotics]
categories: research
comments: true
author: Tingde Liu
toc: true
toc_expand: 2
excerpt: "20 张具身导航榜单，覆盖连续与离散路线跟随、目标导航、对话与需求导航、视觉追踪、空中和社交导航，支持筛选与跨基准对照。"
---


* 目录
{:toc}

> 本页收录 20 张榜单。多模态终身导航见 [⑳ GOAT-Bench](#goat-bench)。与 [VLN 综述第 6 节](/VLN-Survey/#6-vln-主流数据集) 对照时，长路线与多语言导航见 ⑭ R4R、⑮ RxR，对话与需求导航见 ⑯ CVDN、⑰ DDN，空中导航见 ⑫ OpenUAV、⑱ AerialVLN 和 ⑲ OpenFly。
>
> 表格与[指令跟随篇](/VLN-Papers/#性能排行榜)、[目标导航篇](/VLN-Papers-Extended/#goal-nav-leaderboard)里的榜单出自同一份数据，两边始终一致。点模型名可查看论文精读或成绩来源；方法综述见 [VLN 综述](/VLN-Survey/)。

# 1. 各榜速览
{: id="overview"}

速览只比较各表收录的非灰色行，分组表取第一组，组名列在方法后。⑯ CVDN 按 GP（米）排序，⑰ DDN 按 NSR（%）排序，其余按 SR（%）排序。各榜成绩仅代表已收录的方法。

<!-- leaderboard:summary generated from _data/leaderboards/*.json by scripts/leaderboards.py; do not edit -->

| 榜单 | 任务 | 收录 | 领先方法（非灰色行） | 最佳成绩 |
|:-----|:-----|:----:|:-----|:----:|
| [① R2R-CE](#r2r-ce) | 指令跟随 | 62 | [Navigent (多目)](/Agentic-Navigation-Papers/#navigent) | SR 84.0 |
| [② RxR-CE](#rxr-ce) | 指令跟随 | 52 | [NavGPT-3 (四视角 · Astra)](/Agentic-Navigation-Papers/#navgpt-3) | SR 90.43 |
| [③ R2R · REVERIE · SOON](#r2r-reverie) | 指令跟随 | 18 | [UAGM (全景)](/VLN-Papers/#uncertainty-aware-gaussian-map) · R2R | SR 78.3 |
| [④ 封闭类别物体目标 · ObjectNav（HM3D · MP3D · Gibson）](#objectnav) | 目标导航 | 37 | [Hydra-Nav (单目)](/VLN-Papers-Extended/#hydra-nav) · HM3D-v2 | SR 84.8 |
| [⑤ 开放词汇物体目标 · HM3D-OVON](#hm3d-ovon) | 目标导航 | 25 | [Hydra-Nav (单目)](/VLN-Papers-Extended/#hydra-nav) | SR 66.3 |
| [⑥ 图像目标 · HM3D-IIN / Image-Goal](#image-goal) | 目标导航 | 5 | [GaussNav (单目)](/VLN-Papers-Extended/#gaussnav) · HM3D-IIN | SR 72.5 |
| [⑦ 点目标 · Point-Goal](#point-goal) | 目标导航 | 2 | [WAM-Nav (单目)](/VLN-Papers-Extended/#wam-nav) · Clutter/Intern (Point-Goal) | SR 80.4 |
| [⑧ 多模态目标与自建基准](#multimodal-goal) | 目标导航 | 22 | [X-NavDP (单目)](/VLN-Papers-Extended/#x-navdp) · IsaacLab 40-Scenes (Point-Goal) | SR 84.28 |
| [⑨ LHPR-VLN · 长程多阶段导航](#lhpr-vln) | 长程多阶段指令 | 23 | [FantasyVLN](https://github.com/Fantasy-AMAP/fantasy-vln) · 汇总 | SR 2.44 |
| [⑩ 物理真实仿真 · VLN-PE（R2R · 人形机器人）](#vln-pe) | 指令跟随 | 11 | [DualVLN (单目)](/VLN-Papers/#dualvln) | SR 51.60 |
| [⑪ 具身视觉追踪 · EVT-Bench](#evt-bench) | 目标追踪 | 46 | [CoMaTrack (多目)](https://arxiv.org/abs/2603.22846) · 单目标 STT | SR 92.1 |
| [⑫ 空中导航 · OpenUAV（TravelUAV）](#openuav) | 无人机指令导航 | 25 | [FreqNav (前视 + 下视)](https://arxiv.org/abs/2608.00970) · Test Seen | SR 51.55 |
| [⑬ 社交导航 · Social-HM3D / Social-MP3D](#social-nav) | 社交导航 | 12 | [NavThinker](https://arxiv.org/abs/2603.15359) · Social-HM3D | SR 59.46 |
| [⑭ R4R · Val Unseen](#r4r) | 长路线跟随 | 7 | [HAMT](https://arxiv.org/pdf/2110.13309) | SR 44.6 |
| [⑮ RxR · Test](#rxr) | 多语言路线跟随 | 5 | [Multilingual HAMT](https://arxiv.org/pdf/2110.13309) | SR 53.12 |
| [⑯ CVDN · Test Unseen](#cvdn) | 对话导航 | 4 | [HAMT](https://arxiv.org/pdf/2110.13309) | GP 5.58 |
| [⑰ DDN · Unseen Scene / Unseen Ins.](#ddn) | 需求导向导航 | 3 | [Find What You Want](https://arxiv.org/pdf/2309.08138) | NSR 16.1 |
| [⑱ AerialVLN / AerialVLN-S · Test Unseen](#aerialvln) | 空中导航 | 8 | [CMA](https://arxiv.org/pdf/2308.06735) · AerialVLN | SR 1.6 |
| [⑲ OpenFly · Test Unseen](#openfly) | 空中导航 | 7 | [OpenFly-Agent](https://arxiv.org/pdf/2502.18041) | SR 22.6 |
| [⑳ GOAT-Bench · 多模态终身导航](#goat-bench) | 多模态终身导航 | 27 | [GSMem (单目)](/Agentic-Navigation-Papers/#gsmem) · Val Unseen | SR 67.2 |

<!-- /leaderboard:summary -->

# 2. 排行榜
{: id="leaderboards"}

读表规则（范式、闭源 API 角标、灰色行、加粗）见文末的[读表说明](#how-to-read)。

<div id="lb-filter-bar" class="lb-filter-bar"></div>

## 2.1 指令跟随
{: id="instruction-following"}

按路线描述逐步导航到终点。①② 为 VLN-CE 连续环境，③ 为 Matterport3D 离散导航图。

### ① R2R-CE
{: id="r2r-ce"}

<!-- leaderboard:r2r-ce generated from _data/leaderboards/r2r-ce.json by scripts/leaderboards.py; do not edit -->

连续环境 · 英文指令 · val-unseen（全量 1839 条）

| 模型 | 年份 | 范式 | 基模 | SR ↑ | SPL ↑ | NE ↓ | OSR ↑ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [TERN (四视角)](/Agentic-Navigation-Papers/#tern) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条 · 真值导航网格</span> | 2026 | 免训练 | GPT-6-Astra | 90.0 | 75.5 | 1.80 | 93.0 | – |
| [TERN (四视角)](/Agentic-Navigation-Papers/#tern) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">全量 · 真值导航网格</span> | 2026 | 免训练 | GPT-6.1-Sol | 87.8 | 72.1 | 1.97 | 90.8 | – |
| [ScoutNav (四视角 · Astra)](/Agentic-Navigation-Papers/#scoutnav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集</span> | 2026 | 免训练 | GPT-6-Astra + Qwen3.8-27B | 86.0 | 66.1 | 2.8 | 88.0 | [是](https://github.com/BBYL9413/ScoutNav) |
| [ATHENA](/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集</span> | 2026 | 免训练 | GPT-6-Astra | 86.0 | 70.0 | – | – | – |
| [Navigent (多目)](/Agentic-Navigation-Papers/#navigent) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 免训练 | GPT-6 | **84.0** | 72.9 | 2.22 | 86.1 | [是](https://github.com/MarsLab-Navigent/Navigent) |
| [NavBrain-VLN (全景)](/VLN-Papers/#navbrain-vln) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span><sup>†</sup> | 2026 | 训练 | Qwen3.5-9B | 82.5 | **75.9** | **1.55** | 86.4 | 否 |
| [NavGPT-3 (四视角 · Astra)](/Agentic-Navigation-Papers/#navgpt-3) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 训练 | GPT-6-Astra/Qwen3-VL-8B | 81.51 | 70.42 | 2.18 | **86.99** | [是](https://github.com/metacognitionai/NavGPT-3) |
| [GPT-6-Astra (单目 · ultra)](/Agentic-Navigation-Papers/#gpt-6-astra) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集</span> | 2026 | 免训练 | GPT-6-Astra | 81.3 | 71.5 | 2.9 | 83.7 | 否 |
| [NavBrain-VLN (单目)](/VLN-Papers/#navbrain-vln) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span><sup>†</sup> | 2026 | 训练 | Qwen3.5-9B | 79.5 | 69.8 | 1.94 | 85.1 | 否 |
| [NavBrain-VLN (全景)](/VLN-Papers/#navbrain-vln) | 2026 | 训练 | Qwen3.5-9B | 79.3 | 73.1 | 2.50 | 83.9 | 否 |
| [ScoutNav (四视角 · Gemini)](/Agentic-Navigation-Papers/#scoutnav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集</span> | 2026 | 免训练 | Gemini-3.8-Flash + Qwen3.8-27B | 79.0 | 57.7 | 3.6 | 86.0 | [是](https://github.com/BBYL9413/ScoutNav) |
| [Robostral Navigate (单目)](/VLN-Papers/#robostral-navigate) | 2026 | 训练 | Mistral-8B | 77.4 | 74.2 | 3.20 | 81.3 | 否 |
| [SimpleVLN (单目)](/VLN-Papers/#simplevln) | 2026 | 训练 | Qwen3.5-9B | 76.7 | 72.6 | 2.63 | 84.1 | 否 |
| [NavBrain-VLN (单目)](/VLN-Papers/#navbrain-vln) | 2026 | 训练 | Qwen3.5-9B | 76.5 | 67.0 | 2.82 | 83.0 | 否 |
| [HeadFreeVLN (全景)](/VLN-Papers/#headfreevln) <span class="lb-flag">虚拟航向</span> | 2026 | 训练 | PanoVLN | 75.9 | 69.6 | 2.80 | 81.5 | – |
| [GPT-6-Astra (单目 · medium)](/Agentic-Navigation-Papers/#gpt-6-astra) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集</span> | 2026 | 免训练 | GPT-6-Astra | 75.7 | 65.6 | 3.0 | 80.7 | 否 |
| [NavGPT VLA 8B (四视角)](/Agentic-Navigation-Papers/#navgpt-3) | 2026 | 训练 | Qwen3-VL-8B | 74.51 | 68.54 | 3.29 | 80.19 | [是](https://github.com/metacognitionai/NavGPT-3) |
| [Efficient-VLN (单目)](/VLN-Papers/#efficient-vln) | 2025 | 训练 | Qwen3-VL-8B | 73.2 | 65.0 | 3.29 | 78.2 | 否 |
| [Qwen-RobotNav (全景)](/VLN-Papers/#qwen-robotnav) | 2026 | 训练 | Qwen3-VL-8B | 72.1 | 66.6 | 3.53 | 78.5 | 否 |
| [Talk2Escape + GTA (四视角)](/Agentic-Navigation-Papers/#talk2escape) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集</span> | 2026 | 免训练 | Gemini 3.1 Pro | 72.0 | 49.4 | 4.80 | 66.0 | 否 |
| [ABot-N1 (三相机)](/VLN-Papers/#abot-n1) | 2026 | 训练 | Qwen-3.5-4B + 2B | 70.9 | 67.5 | 3.32 | 75.2 | 否 |
| [Image2Nav (180° FOV)](/VLN-Papers/#image2sim) | 2026 | 训练 | Qwen3-VL-4B | 70.3 | 65.6 | 3.71 | 76.1 | [是](https://github.com/MrZihan/Image2Sim) |
| [GroundingVLN (三相机)](/VLN-Papers/#groundingvln) | 2026 | 训练 | Qwen3.5-4B | 69.9 | 64.1 | 3.66 | 74.8 | 否 |
| [OmniNav (多目)](/VLN-Papers/#omninav) | 2026 | 训练 | Qwen2.5-VL-3B | 69.5 | 66.1 | 3.74 | 74.6 | [是](https://github.com/amap-cvlab/OmniNav) |
| [RSI-Nav (单目)](/VLN-Papers/#rsi-nav) | 2026 | 训练 | Qwen3.5-9B | 68.6 | 58.6 | 3.70 | 78.0 | [是](https://github.com/OpenGVLab/RSI-Nav) |
| [LightNav-0 (单目)](/VLN-Papers/#lightnav-0) | 2026 | 训练 | Qwen3-VL-4B | 68.5 | 62.8 | 3.91 | 73.7 | [是](https://github.com/lightorigins/LightNav-0) |
| [AstraNav-World (多目)](/VLN-Papers/#astranav-world) | 2025 | 训练 | Qwen2.5-VL-3B | 67.9 | 65.4 | 3.86 | 73.9 | [是](https://github.com/amap-cvlab/AstraNav-World) |
| [SeekVLN (单目，按需三视角)](/VLN-Papers/#seekvln) | 2026 | 训练 | Aux-Think / NVILA-lite-8B | 67.5 | 61.4 | 3.7 | 75.2 | 否 |
| [SEDualVLN (单目)](/VLN-Papers/#sedualvln) | 2026 | 训练 | LLaVA-Video-7B | 67.3 | 62.5 | 3.75 | 73.7 | 否 |
| [AgentVLN (单目)](/Agentic-Navigation-Papers/#agentvln) | 2026 | 训练 | Qwen2.5-VL-3B | 67.2 | 64.7 | 3.88 | 73.5 | [是](https://github.com/Allenxinn/AgentVLN) |
| [Qwen-RobotNav (单目)](/VLN-Papers/#qwen-robotnav) | 2026 | 训练 | Qwen3-VL-4B | 66.9 | 60.5 | 4.22 | 73.6 | 否 |
| [TAMP-Nav (多目)](/VLN-Papers/#tamp-nav) | 2026 | 训练 | Qwen2.5-VL-7B | 66.2 | 58.8 | 3.85 | 74.5 | [是](https://github.com/ZJU-OmniAI/Embodied-Omni) |
| [Qwen-RobotNav (单目)](/VLN-Papers/#qwen-robotnav) | 2026 | 训练 | Qwen3-VL-8B | 65.7 | 59.6 | 4.36 | 72.7 | 否 |
| [Dual-Anchoring (单目)](/VLN-Papers/#dual-anchoring) | 2026 | 训练 | LLaVA-Video-7B | 65.6 | 62.1 | – | – | 否 |
| [AwareVLN (单目)](/VLN-Papers/#awarevln) | 2026 | 训练 | Vicuna-7B | 65.4 | 55.1 | 4.02 | 73.5 | [是](https://github.com/GWxuan/AwareVLN) |
| [CorrectNav (单目)](/VLN-Papers/#correctnav) | 2025 | 训练 | – | 65.1 | 62.3 | 4.24 | 67.5 | [是](https://github.com/owlet914/CorrectNav) |
| [DualVLN (单目)](/VLN-Papers/#dualvln) | 2025 | 训练 | Qwen2.5-VL-7B | 64.3 | 58.5 | 4.05 | 70.7 | [是](https://github.com/InternRobotics/InternNav) |
| [Talk2Escape + NavGPT (四视角)](/Agentic-Navigation-Papers/#talk2escape) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集</span> | 2026 | 免训练 | Gemini 3.1 Pro | 64.0 | 46.4 | 4.84 | 60.0 | 否 |
| [VLN-Cache (单目)](/VLN-Papers/#vln-cache) | 2026 | 训练 | Qwen2.5-VL-7B | 63.1 | 57.6 | – | – | 否 |
| [Nav-RUA](/Agentic-Navigation-Papers/#nav-rua) <span class="lb-flag">100 条子集</span> | 2026 | 免训练 | DeepSeek-V4.1-Flash | 63.0 | 40.2 | 3.84 | – | [是](https://github.com/leilegelei1/nav-rua) |
| [ReflectVLN (单目)](/Agentic-Navigation-Papers/#reflectvln) | 2026 | 训练 | Qwen2.5-VL-3B | 62.8 | 58.5 | 4.19 | 67.3 | 否 |
| [NavFoM (多目)](/VLN-Papers/#navfom) | 2025 | 训练 | Qwen2-7B | 61.7 | 55.3 | 4.61 | 72.1 | 否 |
| [GA-VLN (单目)](/VLN-Papers/#ga-vln) | 2026 | 训练 | LLaVA-Video-7B | 61.0 | 55.2 | 4.80 | 67.6 | [是](https://github.com/jahhaoyang/GA-VLN) |
| [HarnessVLN (单目)](/Agentic-Navigation-Papers/#harnessvln) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 免训练 | GPT-5.5 | 60.8 | 43.5 | 4.01 | 72.7 | 否 |
| [JanusVLN (单目)](/VLN-Papers/#janusvln) | 2026 | 训练 | Janus-Pro-7B | 60.5 | 56.8 | 4.78 | 65.2 | [是](https://github.com/MIV-XJTU/JanusVLN) |
| [NaviWAM (单目)](/VLN-Papers/#naviwam) | 2026 | 训练 | Qwen3-VL-4B | 59.8 | 54.7 | 5.01 | 67.4 | 否 |
| [RynnBrain-Nav (单目)](/VLN-Papers/#rynnbrain) | 2026 | 训练 | – | 58.6 | 49.6 | 4.92 | 71.6 | [是](https://github.com/alibaba-damo-academy/RynnBrain) |
| [DGNav (全景)](/VLN-Papers/#dgnav) | 2026 | 训练 | – | 58.56 | 50.08 | 4.66 | 64.82 | [是](https://github.com/shannanshouyin/DGNav) |
| [MemVLN-8B (单目)](/VLN-Papers/#memvln) | 2026 | 训练 | Qwen3-VL-8B | 58.4 | 51.2 | 4.98 | 65.3 | 否 |
| [BudVLN (单目)](/VLN-Papers/#budvln) | 2026 | 训练 | LLaVA-1.5-7B | 57.6 | 51.1 | – | – | 否 |
| [StreamVLN (单目)](/VLN-Papers/#streamvln) | 2025 | 训练 | LLaVA-Video-7B | 56.4 | 50.2 | 4.90 | 63.6 | [是](https://github.com/OpenRobotLab/StreamVLN) |
| [DecoVLN (单目)](/VLN-Papers/#decovln) | 2026 | 训练 | LLaVA-Video-7B | 56.3 | 50.5 | 5.01 | 63.5 | 否 |
| [AgenticNav (全景)](/Agentic-Navigation-Papers/#agenticnav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集</span> | 2026 | 免训练 | GPT-5.5 | 55.0 | 48.41 | 5.19 | 65.0 | 否 |
| [Goal2Pixel (单目)](/VLN-Papers/#goal2pixel) | 2025 | 训练 | LLaVA-1.5-7B | 54.1 | 52.5 | 4.85 | 59.9 | 否 |
| [Canvas-VLN (双视角)](/VLN-Papers/#canvas-vln) | 2026 | 训练 | Qwen3-VL-8B | 53.83 | 48.03 | 5.45 | 61.2 | [是](https://github.com/Haidarshow/Canvas-VLN) |
| [HSGM (单目)](/VLN-Papers/#hsgm) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 免训练 | GPT-5 | 47.9 | 32.8 | 5.42 | 58.7 | [是](https://github.com/Teacher-Tom/HSGM_public) |
| [SparseNav (单目)](/Agentic-Navigation-Papers/#sparsenav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 免训练 | GPT-5 | 42.8 | 35.2 | 5.96 | 53.4 | 否 |
| [MapNav (单目)](/VLN-Papers/#mapnav) | 2025 | 训练 | LLaVA-Onevision-7B | 39.7 | 37.2 | 5.43 | 53.0 | [是](https://github.com/linglingxiansen/MapNav) |
| [NaVid (单目)](/VLN-Papers/#navid) | 2024 | 训练 | – | 37.4 | 35.9 | 5.47 | 49.1 | [是](https://github.com/jzhzhang/NaVid-VLN-CE) |
| [VLN-R1 (单目)](/VLN-Papers/#vln-r1) | 2025 | 训练 | Qwen2-VL-7B | 30.2 | 21.8 | 7.0 | 41.2 | 否 |
| [VLN-R1 (单目)](/VLN-Papers/#vln-r1) | 2025 | 训练 | Qwen2-VL-2B | 25.6 | 20.5 | 10.2 | 37.5 | 否 |
| [OneVLA (单目)](/VLN-Papers/#onevla-a-unified-framework-for-embodied-tasks) | 2026 | 训练 | Qwen2.5-VL-3B | – | – | – | 68.6 | [是](https://github.com/linglingxiansen/OneVLA) |

注：NavFoM 为四视角结果（单视角为 SR 56.2 / SPL 51.2）；DGNav 沿用 ETPNav 的全景 RGB-D 输入；DualVLN 与 StreamVLN 为同口径单视角对比；VLN-Cache 为对 DualVLN 的加速方案，几乎无损（基线 64.3 / 58.5）。 StreamVLN 取 arXiv v2（ICRA 2026 版）的 StreamVLN† 数字（用了 ScaleVLN 子集等额外数据），v1 为 56.9 / 51.9，其他论文作为基线引用的多是 v1 数字。 Qwen-RobotNav 取 arXiv v3：全景行是 8B，单目 4B 与 8B 分列（单目下 4B 的 66.9 反而高于 8B 的 65.7）。标「100 条子集」的灰色行（GPT-6-Astra、ScoutNav、Talk2Escape、AgenticNav）只在 R2R-CE-100 上评测：这是 Open-Nav 从 val-unseen 中固定抽取的 100 条 episode（覆盖 10 个场景），免训练方法为控制大模型调用成本普遍只报这一子集。1 条 episode 就是 1 个百分点，SR 在 81% 附近时标准误约 4 个点（95% 区间约 73–89），全量 1839 条时约 1 个点；GPT-6-Astra 取 arXiv v2 的三次运行均值（v1 为单次 79.0 / 76.0），三次运行的标准差仅 1.5–2.5 个点，只反映运行间波动，不含这 100 个任务本身的抽样误差。这几行按 SR 排在表里、不参与加粗，与全量行的高低只作参考。

补充：NavGPT-3 两行分别为 GPT-6 Astra Planner + 8B VLA 的完整系统，以及独立的 NavGPT VLA 8B，均使用四视角与全量 Val-Unseen；其 VLA 经过导航数据训练，两行均归为“训练”，不能因 Planner 无导航微调就标为免训练。81.51 为完整系统的 SR，SPL 70.42 仍低于 Robostral Navigate 的 74.2；已公开代码包含 VLA 推理、Harness 与仿真评测，实机部署运行时代码仍待另行发布。

Navigent 以冻结的 GPT-6 运行，离线用训练路线筛选提示词和执行检查代码补丁，全程冻结导航模型权重，归为免训练。84.0 SR 为全量结果，82.0 SR 来自 Open-Nav100 消融子集。

ScoutNav 两行同样只在 R2R-CE-100 上单次运行：本地 Qwen3.8-27B 负责取证，API 模型负责选动作，Astra 行为最高推理强度的 GPT-6-Astra，Gemini 行为 Gemini-3.8-Flash。作者说明它与同模型 API-only 基线（82.0 / 77.0）的 SR 差异不显著，主要贡献是 API 费用降到约一半。

训练数据与视角。Canvas-VLN 只使用两套官方示范，输入为水平 RGB 和下俯 35° 的 RGB-D。NaviWAM 使用单目画面，训练时加入额外视频的下一帧特征监督。

<!-- /leaderboard:r2r-ce -->

### ② RxR-CE
{: id="rxr-ce"}

<!-- leaderboard:rxr-ce generated from _data/leaderboards/rxr-ce.json by scripts/leaderboards.py; do not edit -->

连续环境 · 多语言指令（英语 / 印地语 / 泰卢固语）· val-unseen

| 模型 | 年份 | 范式 | 基模 | SR ↑ | SPL ↑ | NE ↓ | OSR ↑ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [TERN (四视角)](/Agentic-Navigation-Papers/#tern) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">英语 · 真值导航网格</span> | 2026 | 免训练 | GPT-6.1-Sol | 93.9 | 69.2 | 1.41 | – | – |
| [NavGPT-3 (四视角 · Astra)](/Agentic-Navigation-Papers/#navgpt-3) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 训练 | GPT-6-Astra/Qwen3-VL-8B | **90.43** | 74.31 | **1.56** | – | [是](https://github.com/metacognitionai/NavGPT-3) |
| [NavBrain-VLN (全景)](/VLN-Papers/#navbrain-vln) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span><sup>†</sup> | 2026 | 训练 | Qwen3.5-9B | 87.7 | 74.7 | 1.65 | – | 否 |
| [Navigent (多目)](/Agentic-Navigation-Papers/#navigent) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 免训练 | GPT-6 | 86.0 | 69.1 | 1.92 | – | [是](https://github.com/MarsLab-Navigent/Navigent) |
| [NavBrain-VLN (全景)](/VLN-Papers/#navbrain-vln) | 2026 | 训练 | Qwen3.5-9B | 83.8 | **75.9** | 2.08 | – | 否 |
| [NavBrain-VLN (单目)](/VLN-Papers/#navbrain-vln) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span><sup>†</sup> | 2026 | 训练 | Qwen3.5-9B | 82.2 | 63.5 | 2.14 | – | 否 |
| [ATHENA](/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">MIP 100 条子集</span> | 2026 | 免训练 | GPT-6-Astra | 82.0 | 59.9 | 2.47 | 87.0 | – |
| [SimpleVLN (单目)](/VLN-Papers/#simplevln) | 2026 | 训练 | Qwen3.5-9B | 80.1 | 69.9 | 2.51 | – | 否 |
| [NavBrain-VLN (单目)](/VLN-Papers/#navbrain-vln) | 2026 | 训练 | Qwen3.5-9B | 78.7 | 61.0 | 2.60 | – | 否 |
| [NavGPT VLA 8B (四视角)](/Agentic-Navigation-Papers/#navgpt-3) | 2026 | 训练 | Qwen3-VL-8B | 78.19 | 68.98 | 3.05 | – | [是](https://github.com/metacognitionai/NavGPT-3) |
| [Qwen-RobotNav (全景)](/VLN-Papers/#qwen-robotnav) | 2026 | 训练 | Qwen3-VL-8B | 76.5 | 65.7 | 3.58 | – | 否 |
| [HeadFreeVLN (全景)](/VLN-Papers/#headfreevln) <span class="lb-flag">虚拟航向</span> | 2026 | 训练 | PanoVLN | 75.9 | 65.9 | 2.90 | – | – |
| [Efficient-VLN (单目)](/VLN-Papers/#efficient-vln) | 2025 | 训练 | Qwen3-VL-8B | 75.6 | 60.0 | 3.18 | – | 否 |
| [Robostral Navigate (单目)](/VLN-Papers/#robostral-navigate) | 2026 | 训练 | Mistral-8B | 75.1 | 68.7 | 3.47 | – | 否 |
| [GroundingVLN (三相机)](/VLN-Papers/#groundingvln) | 2026 | 训练 | Qwen3.5-4B | 75.1 | 62.0 | 3.54 | – | 否 |
| [ABot-N1 (三相机)](/VLN-Papers/#abot-n1) | 2026 | 训练 | Qwen-3.5-4B + 2B | 73.9 | 63.9 | 3.13 | – | 否 |
| [OmniNav (多目)](/VLN-Papers/#omninav) | 2026 | 训练 | Qwen2.5-VL-3B | 73.6 | 62.0 | 3.77 | – | [是](https://github.com/amap-cvlab/OmniNav) |
| [LightNav-0 (单目)](/VLN-Papers/#lightnav-0) | 2026 | 训练 | Qwen3-VL-4B | 73.6 | 64.5 | 3.66 | – | [是](https://github.com/lightorigins/LightNav-0) |
| [Qwen-RobotNav (单目)](/VLN-Papers/#qwen-robotnav) | 2026 | 训练 | Qwen3-VL-8B | 73.4 | 63.5 | 4.16 | – | 否 |
| [AstraNav-World (多目)](/VLN-Papers/#astranav-world) | 2025 | 训练 | Qwen2.5-VL-3B | 72.9 | 61.5 | 3.82 | – | [是](https://github.com/amap-cvlab/AstraNav-World) |
| [RSI-Nav (单目)](/VLN-Papers/#rsi-nav) | 2026 | 训练 | Qwen3.5-9B | 72.4 | 56.5 | 3.53 | – | [是](https://github.com/OpenGVLab/RSI-Nav) |
| [Image2Nav (180° FOV)](/VLN-Papers/#image2sim) | 2026 | 训练 | Qwen3-VL-4B | 70.7 | 59.1 | 3.74 | – | [是](https://github.com/MrZihan/Image2Sim) |
| [AgentVLN (单目)](/Agentic-Navigation-Papers/#agentvln) | 2026 | 训练 | Qwen2.5-VL-3B | 69.5 | 61.3 | 3.92 | – | [是](https://github.com/Allenxinn/AgentVLN) |
| [CorrectNav (单目)](/VLN-Papers/#correctnav) | 2025 | 训练 | – | 69.3 | 63.3 | 4.09 | – | [是](https://github.com/owlet914/CorrectNav) |
| [AwareVLN (单目)](/VLN-Papers/#awarevln) | 2026 | 训练 | Vicuna-7B | 67.6 | 56.1 | 3.95 | – | [是](https://github.com/GWxuan/AwareVLN) |
| [MemVLN-4B (单目)](/VLN-Papers/#memvln) | 2026 | 训练 | Qwen3-VL-4B | 66.5 | 57.4 | 4.22 | – | 否 |
| [ReflectVLN (单目)](/Agentic-Navigation-Papers/#reflectvln) | 2026 | 训练 | Qwen2.5-VL-3B | 66.0 | 57.2 | 3.98 | – | 否 |
| [TAMP-Nav (多目)](/VLN-Papers/#tamp-nav) | 2026 | 训练 | Qwen2.5-VL-7B | 65.7 | 56.9 | 4.32 | – | [是](https://github.com/ZJU-OmniAI/Embodied-Omni) |
| [NavFoM (多目)](/VLN-Papers/#navfom) | 2025 | 训练 | Qwen2-7B | 64.4 | 56.2 | 4.74 | – | 否 |
| [SEDualVLN (单目)](/VLN-Papers/#sedualvln) | 2026 | 训练 | LLaVA-Video-7B | 63.9 | 52.4 | 4.12 | – | 否 |
| [NaviWAM (单目)](/VLN-Papers/#naviwam) | 2026 | 训练 | Qwen3-VL-4B | 63.6 | 52.5 | 5.35 | – | 否 |
| [Talk2Escape + GTA (四视角)](/Agentic-Navigation-Papers/#talk2escape) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">260 条子集</span> | 2026 | 免训练 | Gemini 3.1 Pro | 62.9 | 34.2 | 5.89 | – | 否 |
| [Dual-Anchoring (单目)](/VLN-Papers/#dual-anchoring) | 2026 | 训练 | LLaVA-Video-7B | 61.7 | 53.3 | – | – | 否 |
| [DualVLN (单目)](/VLN-Papers/#dualvln) | 2025 | 训练 | Qwen2.5-VL-7B | 61.4 | 51.8 | 4.58 | – | [是](https://github.com/InternRobotics/InternNav) |
| [Canvas-VLN (双视角)](/VLN-Papers/#canvas-vln) | 2026 | 训练 | Qwen3-VL-8B | 60.56 | 49.77 | 5.16 | – | [是](https://github.com/Haidarshow/Canvas-VLN) |
| [SeekVLN (单目，按需三视角)](/VLN-Papers/#seekvln) | 2026 | 训练 | Aux-Think / NVILA-lite-8B | 59.7 | 50.3 | 4.9 | – | 否 |
| [JanusVLN (单目)](/VLN-Papers/#janusvln) | 2026 | 训练 | Janus-Pro-7B | 56.2 | 47.5 | 6.06 | – | [是](https://github.com/MIV-XJTU/JanusVLN) |
| [RynnBrain-Nav (单目)](/VLN-Papers/#rynnbrain) | 2026 | 训练 | – | 56.1 | 49.6 | 6.20 | – | [是](https://github.com/alibaba-damo-academy/RynnBrain) |
| [GA-VLN (单目)](/VLN-Papers/#ga-vln) | 2026 | 训练 | LLaVA-Video-7B | 55.4 | 45.2 | 5.88 | **67.0** | [是](https://github.com/jahhaoyang/GA-VLN) |
| [StreamVLN (单目)](/VLN-Papers/#streamvln) | 2025 | 训练 | LLaVA-Video-7B | 54.4 | 45.4 | 5.65 | – | [是](https://github.com/OpenRobotLab/StreamVLN) |
| [DecoVLN (单目)](/VLN-Papers/#decovln) | 2026 | 训练 | LLaVA-Video-7B | 54.2 | 46.3 | 5.73 | – | 否 |
| [HarnessVLN (单目)](/Agentic-Navigation-Papers/#harnessvln) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 免训练 | GPT-5.5 | 53.9 | 38.0 | 6.42 | – | 否 |
| [DGNav (全景)](/VLN-Papers/#dgnav) | 2026 | 训练 | – | 53.78 | 44.37 | 6.00 | – | [是](https://github.com/shannanshouyin/DGNav) |
| [Talk2Escape + NavGPT (四视角)](/Agentic-Navigation-Papers/#talk2escape) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">260 条子集</span> | 2026 | 免训练 | Gemini 3.1 Pro | 50.4 | 27.2 | 6.01 | – | 否 |
| [Goal2Pixel (单目)](/VLN-Papers/#goal2pixel) | 2025 | 训练 | LLaVA-1.5-7B | 43.8 | 40.4 | 7.50 | – | 否 |
| [HSGM (单目)](/VLN-Papers/#hsgm) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 免训练 | GPT-5 | 41.8 | 25.1 | 7.43 | – | [是](https://github.com/Teacher-Tom/HSGM_public) |
| [SparseNav (单目)](/Agentic-Navigation-Papers/#sparsenav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 免训练 | GPT-5 | 40.7 | 24.1 | 7.82 | – | 否 |
| [MapNav (单目)](/VLN-Papers/#mapnav) | 2025 | 训练 | LLaVA-Onevision-7B | 32.6 | 27.7 | 7.62 | – | [是](https://github.com/linglingxiansen/MapNav) |
| [NaVid (单目)](/VLN-Papers/#navid) | 2024 | 训练 | – | 23.8 | 21.2 | 8.41 | 34.5 | [是](https://github.com/jzhzhang/NaVid-VLN-CE) |
| [VLN-R1 (单目)](/VLN-Papers/#vln-r1) | 2025 | 训练 | Qwen2-VL-7B | 22.7 | 17.6 | 9.1 | 30.4 | 否 |
| [VLN-R1 (单目)](/VLN-Papers/#vln-r1) | 2025 | 训练 | Qwen2-VL-2B | 20.7 | 16.9 | 10.2 | 30.1 | 否 |
| [OneVLA (单目)](/VLN-Papers/#onevla-a-unified-framework-for-embodied-tasks) | 2026 | 训练 | Qwen2.5-VL-3B | – | – | – | 58.2 | [是](https://github.com/linglingxiansen/OneVLA) |

注：StreamVLN 取 arXiv v2 数字（v1 为 52.9 / 46.0）；Dual-Anchoring 与 StreamVLN 基线（52.9%）对比来自 Dual-Anchoring 原文。 Qwen-RobotNav 两行均为 8B（单目下 8B 的 73.4 高于 4B 的 71.3）。

补充：NavGPT-3 完整系统与独立 VLA 8B 的 nDTW 分别为 78.47 与 74.85，原文未给出这两行的 RxR-CE OSR，故记为 –。其[公开评测代码](https://github.com/metacognitionai/NavGPT-3)默认选择英语 guide 指令；基准支持多语言不代表每行都汇总三种语言，跨论文比较还需核对语种与指令划分。论文对比的英文人类跟随者 SR 90.4 / nDTW 77.7 来自离散环境，系统使用连续环境；接近该历史基线不等同于同一实机控制协议下的人类对照。

训练数据与视角。Canvas-VLN 只使用两套官方示范，输入为水平 RGB 和下俯 35° 的 RGB-D。NaviWAM 使用单目画面，训练时加入额外视频的下一帧特征监督。 两篇表 1 的末组指标包含 nDTW，均未报告 RxR-CE OSR。

<!-- /leaderboard:rxr-ce -->

### ③ R2R · REVERIE · SOON
{: id="r2r-reverie"}

<!-- leaderboard:r2r-reverie generated from _data/leaderboards/r2r-reverie.json by scripts/leaderboards.py; do not edit -->

离散导航图 · 全景观测；含 GSA-R2R 的住宅（ID）/ 非住宅（OOD）场景划分；SOON 用一段场景式描述指定目标物体，路线更长

| 模型 | 年份 | 基准 | 范式 | 基模 | SR ↑ | SPL ↑ | NE ↓ | OSR ↑ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [UAGM (全景)](/VLN-Papers/#uncertainty-aware-gaussian-map) | 2026 | R2R | 训练 | – | **78.3** | **66** | – | – | 否 |
| [R³ (全景)](/VLN-Papers/#r3) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | R2R | 训练 | GPT-4o | 77 | **66** | **2.76** | – | 否 |
| [CA-VLN (全景)](/Agentic-Navigation-Papers/#ca-vln) | 2026 | R2R | 训练 | LLaVA-7B | 73.3 | 62.0 | 3.03 | – | 否 |
| [VLN-Imagine (DUET) (全景)](/VLN-Papers/#vln-imagine) | 2025 | R2R | 训练 | – | 72.12 | 60.48 | 3.19 | – | [是](https://github.com/akhilperincherry/VLN-Imagine) |
| [NavGPT-2 (全景)](/VLN-Papers/#navgpt-2) | 2024 | R2R | 训练 | Vicuna-7B | 71 | 60 | 3.18 | **80** | [是](https://github.com/GengzeZhou/NavGPT-2) |
| [DUET (全景)](/VLN-Papers/#duet) | 2022 | R2R | 训练 | – | 69.0 | 59.0 | 3.65 | – | [是](https://github.com/cshizhe/VLN-DUET) |
| [R2R (全景)](/VLN-Papers/#r2r) | 2018 | R2R | 训练 | – | 20.4 | 18.0 | 7.85 | 26.6 | 否 |
| [Slow4fast-VLN (全景)](/VLN-Papers/#slow4fast-vln) | 2026 | GSA-R2R (ID) | 训练 | – | **70.8** | **65.0** | **2.9** | – | [是](https://github.com/yl6017339/Slow4Fast-VLN) |
| GR-DUET (全景) | 2025 | GSA-R2R (ID) | 训练 | – | 69.3 | 64.3 | 3.1 | – | [是](https://github.com/honghd16/GSA-VLN) |
| [Slow4fast-VLN (全景)](/VLN-Papers/#slow4fast-vln) | 2026 | GSA-R2R (OOD) | 训练 | – | **58.4** | **52.9** | **4.2** | – | [是](https://github.com/yl6017339/Slow4Fast-VLN) |
| GR-DUET (全景) | 2025 | GSA-R2R (OOD) | 训练 | – | 56.6 | 51.5 | 4.4 | – | [是](https://github.com/honghd16/GSA-VLN) |
| [R³ (全景)](/VLN-Papers/#r3) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | REVERIE | 训练 | GPT-4o | **53.76** | **42.14** | – | – | 否 |
| [CA-VLN (全景)](/Agentic-Navigation-Papers/#ca-vln) | 2026 | REVERIE | 训练 | LLaVA-7B | 51.0 | 35.5 | – | **56.3** | 否 |
| [DUET (全景)](/VLN-Papers/#duet) | 2022 | REVERIE | 训练 | – | 46.98 | 33.73 | – | 51.07 | [是](https://github.com/cshizhe/VLN-DUET) |
| [GridMM (全景)](https://arxiv.org/abs/2307.12907) | 2023 | SOON | 训练 | – | **37.46** | **24.81** | – | **53.39** | – |
| [CA-VLN (全景)](/Agentic-Navigation-Papers/#ca-vln) | 2026 | SOON | 训练 | LLaVA-7B | 37.32 | – | – | – | 否 |
| [DUET (全景)](/VLN-Papers/#duet) | 2022 | SOON | 训练 | – | 36.28 | 22.58 | – | 50.91 | [是](https://github.com/cshizhe/VLN-DUET) |
| [GBE (全景)](https://arxiv.org/abs/2103.17138) | 2021 | SOON | 训练 | – | 19.52 | 13.34 | – | 28.54 | – |

注：SOON 组均取 val-unseen，RGSPL（物体定位）DUET 3.75、GridMM 3.91、GBE 1.16。R2R 组里，DUET 与 R2R 基线取原文 Test-Unseen 划分的成绩，其余取 val-unseen，按同一基准合并比较；REVERIE 组全部取 val-unseen（DUET 的 Test-Unseen 为 SR 52.51 / SPL 36.06 / OSR 56.91）。VLN-Imagine 为 DUET-Imagine 的 R2R val-unseen 结果（DUET 基线 71.52 / 60.41）。GSA-R2R 区分住宅（ID，Test-R-Basic）与非住宅（OOD，Test-N-Basic）场景，Slow4fast-VLN 相对 GR-DUET 性能有所提升。REVERIE 另用 RGS / RGSPL 衡量物体定位：R³ 为 37.94 / 29.86，DUET 为 32.15 / 23.03；Uncertainty-Aware Gaussian Map 只报告了 RGS / RGSPL（37.65 / 27.01），没有 SR，未列入 REVERIE 组。连续环境版 REVERIE-CE 目前有两篇报告，均为 val-unseen：Image2Nav（180° FOV）SR 53.7 / SPL 42.7 / NE 5.08 / OSR 59.5；[H2E](/Agentic-Navigation-Papers/#h2e)（四路 RGB，全部 3,189 个回合，VLA 须自行停止）SR 44.9 / SPL 38.4 / NE 6.90 / OSR 50.1。两者的观测与评测设置不同，动作空间也与离散 REVERIE 不同，因此不并入本表。

<!-- /leaderboard:r2r-reverie -->

## 2.2 目标导航
{: id="goal-navigation"}

只给目标，不给路线：物体类别、开放词汇描述、目标图像或坐标。ObjectNav 类基准不定义 NE / OSR；[⑳ GOAT-Bench](#goat-bench) 的 SR 为子任务成功率。

### ④ 封闭类别物体目标 · ObjectNav（HM3D · MP3D · Gibson）
{: id="objectnav"}

<!-- leaderboard:objectnav generated from _data/leaderboards/objectnav.json by scripts/leaderboards.py; do not edit -->

封闭类别物体导航：给出物体类别，在未见过的场景中找到任一实例并在其附近停下

| 模型 | 年份 | 基准 | 范式 | 基模 | SR ↑ | SPL ↑ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [EvoLife (四视角)](/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集、特权向导</span> | 2026 | HM3D-v2 | 免训练 | GPT-6 Astra (ultra) | 100 | 64.3 | – |
| [SuperNav-Geo (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">1 m，协议差异</span> | 2026 | HM3D-v2 | 免训练 | GPT-5.6 Terra (high) | 86.50 | 36.38 | – |
| [ATHENA](/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集</span> | 2026 | HM3D-v2 | 免训练 | GPT-6-Astra | 86.0 | 42.3 | – |
| [SuperNav-Learned (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">1 m，协议差异</span> | 2026 | HM3D-v2 | 训练 | GPT-5.6 Terra (high) | 85.40 | 13.83 | – |
| [Hydra-Nav (单目)](/VLN-Papers-Extended/#hydra-nav) | 2026 | HM3D-v2 | 训练 | Qwen2.5-VL-7B | **84.8** | 41.1 | 否 |
| [AECNav (单目)](/VLN-Papers-Extended/#aecnav) | 2026 | HM3D-v2 | 免训练 | DeepSeek-V4-Flash | 84.7 | **45.3** | 否 |
| [VLingNav (单目)](/VLN-Papers/#vlingnav) | 2026 | HM3D-v2 | 训练 | LLaVA-Video-7B | 83.0 | 40.5 | 否 |
| [SysNav (单目)](/Agentic-Navigation-Papers/#sysnav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | HM3D-v2 | 免训练 | Gemini-2.5-Flash | 80.8 | 37.2 | [是](https://github.com/zwandering/SysNav) |
| [SuperNav-Geo (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">0.2 m，协议差异</span> | 2026 | HM3D-v2 | 免训练 | GPT-5.6 Terra (high) | 80.30 | 33.38 | – |
| [Frontier-as-Token (单目)](/VLN-Papers-Extended/#frontier-as-token) | 2026 | HM3D-v2 | 免训练 | Qwen3-VL-8B | 79.1 | 40.1 | 否 |
| [SuperNav-Learned (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">0.2 m，协议差异</span> | 2026 | HM3D-v2 | 训练 | GPT-5.6 Terra (high) | 79.00 | 12.88 | – |
| [LightNav-0 (单目)](/VLN-Papers/#lightnav-0) | 2026 | HM3D-v2 | 训练 | Qwen3-VL-4B | 77.2 | 41.5 | [是](https://github.com/lightorigins/LightNav-0) |
| [HarnessVLN (单目)](/Agentic-Navigation-Papers/#harnessvln) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | HM3D-v2 | 免训练 | GPT-5.6-luna | 76.0 | 37.9 | 否 |
| [Qwen-RobotNav (单目)](/VLN-Papers/#qwen-robotnav) | 2026 | HM3D-v2 | 训练 | Qwen3-VL-4B | 75.6 | 30.6 | 否 |
| [NavGPT-3 (四视角 · Opus 5)](/Agentic-Navigation-Papers/#navgpt-3) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">500 条子集，面向目标停止</span> | 2026 | HM3D-v2 | 训练 | Claude Opus 5 + Qwen3-VL-8B | 75.3 | 40.8 | [是](https://github.com/metacognitionai/NavGPT-3) |
| [3DGSNav (单目)](/VLN-Papers-Extended/#nav-3dgs) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | HM3D-v2 | 免训练 | Gemini 3 Pro + GLM-4.5V | 75.0 | 44.2 | 否 |
| [Qwen-RobotNav (单目)](/VLN-Papers/#qwen-robotnav) | 2026 | HM3D-v2 | 训练 | Qwen3-VL-8B | 71.2 | 33.0 | 否 |
| [EvoMemNav (单目)](/Agentic-Navigation-Papers/#evomemnav) | 2026 | HM3D-v2 | 免训练 | Qwen-8B | 63.8 | 39.4 | 否 |
| [3DGSNav (单目)](/VLN-Papers-Extended/#nav-3dgs) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | HM3D-v1 | 免训练 | Gemini 3 Pro + GLM-4.5V | **80.0** | **51.8** | 否 |
| [VLingNav (单目)](/VLN-Papers/#vlingnav) | 2026 | HM3D-v1 | 训练 | LLaVA-Video-7B | 79.1 | 42.9 | 否 |
| [SysNav (单目)](/Agentic-Navigation-Papers/#sysnav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | HM3D-v1 | 免训练 | Gemini-2.5-Flash | 63.7 | 30.5 | [是](https://github.com/zwandering/SysNav) |
| [Frontier-as-Token (单目)](/VLN-Papers-Extended/#frontier-as-token) | 2026 | HM3D-v1 | 免训练 | Qwen3-VL-8B | 63.2 | 34.8 | 否 |
| [EvoMemNav (单目)](/Agentic-Navigation-Papers/#evomemnav) | 2026 | HM3D-v1 | 免训练 | Qwen-8B | 59.2 | 33.6 | 否 |
| [VLFM (单目)](/VLN-Papers-Extended/#vlfm) | 2023 | HM3D-v1 | 免训练 | – | 52.5 | 30.4 | [是](https://github.com/rai-opensource/vlfm) |
| [PanoNav (全景)](/Agentic-Navigation-Papers/#panonav) <span class="lb-flag">200 条子集</span> | 2025 | HM3D（未注明版本） | 免训练 | Qwen2.5-VL + DeepSeek-V3 | 43.5 | 23.7 | 否 |
| [Hydra-Nav (单目)](/VLN-Papers-Extended/#hydra-nav) | 2026 | MP3D | 训练 | Qwen2.5-VL-7B | **64.0** | **29.6** | 否 |
| [NavGPT-3 (四视角 · Opus 5)](/Agentic-Navigation-Papers/#navgpt-3) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">500 条子集，面向目标停止</span> | 2026 | MP3D | 训练 | Claude Opus 5 + Qwen3-VL-8B | 59.2 | 25.2 | [是](https://github.com/metacognitionai/NavGPT-3) |
| [VLingNav (单目)](/VLN-Papers/#vlingnav) | 2026 | MP3D | 训练 | LLaVA-Video-7B | 58.9 | 26.5 | 否 |
| [Nav-RUA](/Agentic-Navigation-Papers/#nav-rua) <span class="lb-flag">自选 100 条</span> | 2026 | MP3D | 免训练 | DeepSeek-V4.1-Flash | 58.0 | 24.8 | [是](https://github.com/leilegelei1/nav-rua) |
| [Qwen-RobotNav (单目)](/VLN-Papers/#qwen-robotnav) | 2026 | MP3D | 训练 | Qwen3-VL-4B | 52.2 | 16.0 | 否 |
| [AECNav (单目)](/VLN-Papers-Extended/#aecnav) | 2026 | MP3D | 免训练 | DeepSeek-V4-Flash | 51.3 | 25.9 | 否 |
| [SysNav (单目)](/Agentic-Navigation-Papers/#sysnav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | MP3D | 免训练 | Gemini-2.5-Flash | 50.7 | 18.1 | [是](https://github.com/zwandering/SysNav) |
| [Qwen-RobotNav (单目)](/VLN-Papers/#qwen-robotnav) | 2026 | MP3D | 训练 | Qwen3-VL-8B | 48.8 | 17.7 | 否 |
| [3DGSNav (单目)](/VLN-Papers-Extended/#nav-3dgs) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | MP3D | 免训练 | Gemini 3 Pro + GLM-4.5V | 43.6 | 21.3 | 否 |
| [Frontier-as-Token (单目)](/VLN-Papers-Extended/#frontier-as-token) | 2026 | MP3D | 免训练 | Qwen3-VL-8B | 41.8 | 19.6 | 否 |
| [VLFM (单目)](/VLN-Papers-Extended/#vlfm) | 2023 | MP3D | 免训练 | – | 36.4 | 17.5 | [是](https://github.com/rai-opensource/vlfm) |
| [VLFM (单目)](/VLN-Papers-Extended/#vlfm) | 2023 | Gibson | 免训练 | – | 84.0 | 52.2 | [是](https://github.com/rai-opensource/vlfm) |

注：HM3D-v1 为 Habitat 2022 挑战赛的 val（2000 条 / 20 场景 / 6 类），HM3D-v2 为 2023 挑战赛的 val（1000 条 / 36 场景 / 6 类），两者场景与标注不同。VLFM 原文只写 HM3D，但给出的 2000 条 / 20 场景 / 6 类与 v1 一致；Hydra-Nav 原文也未写版本，但其 Table 2 的基线 WMNav 取 72.2，与 WMNav 原文的 HM3D-v2 成绩一致，据此归入 v2；PanoNav 原文未写明版本，单列一组。PanoNav 只从 HM3D val 随机抽取 200 条评测，列为灰色。Hydra-Nav 取原文 Table 2 的 IRFT（Stage 3）结果。Qwen-RobotNav 取 arXiv v3，4B / 8B 两个尺寸分列；LightNav-0 取 arXiv v2 数字（v1 的 HM3D-v2 为 79.5 / 43.7）。

补充：SuperNav-Geo 使用深度与导航几何执行移动，按免训练归类；SuperNav-Learned 的底层运动策略用导航专家轨迹训练，按训练归类，两者的上层 MLLM 均不做导航专用微调。其 HM3D-v2 两个成功阈值分别列行；论文说明外部方法的预算、STOP 规则与执行资源存在差异，因此这些行以灰色保留，不参与最优值加粗。SuperNav 的 SPL 已从原文的 0–1 数值换算为本表使用的百分数，开源列“–”表示摘要未提供可核实的代码仓库链接。

补充：NavGPT-3 使用 Claude Opus 5 Planner + 8B VLA，MP3D 与 HM3D-v2 各评测 500 条验证子集，成功还要求停止时面向目标，因此灰显且不参与加粗。附录表 16 在完全相同的子集与协议下重评 Qwen-RobotNav 8B，其 MP3D SR/SPL 为 47.8/17.5、HM3D-v2 为 72.4/33.1；表内 Qwen-RobotNav 的历史行仍为原论文全量结果，不能直接当作这个匹配对照。完整系统尚无对应的 ObjectNav 全量结果。

<!-- /leaderboard:objectnav -->

### ⑤ 开放词汇物体目标 · HM3D-OVON
{: id="hm3d-ovon"}

<!-- leaderboard:hm3d-ovon generated from _data/leaderboards/hm3d-ovon.json by scripts/leaderboards.py; do not edit -->

开放词汇物体导航；除注明外均为 val-unseen，标 † 的行原文未写明划分

| 模型 | 年份 | 范式 | 基模 | SR ↑ | SPL ↑ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|
| [EvoLife (四视角)](/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集、特权向导</span> | 2026 | 免训练 | GPT-6 Astra (ultra) | 100 | 71.4 | – |
| [Etak](/Agentic-Navigation-Papers/#etak) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">清洗版 300 条子集，0.25 m</span> | 2026 | 免训练 | Gemini 4 Carbon/LightNav-0 | 82.7 | 50.8 | – |
| [SuperNav-1.5 (四视角)](/Agentic-Navigation-Papers/#supernav-1-5) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">120 条子集，1 m，3600 s</span> | 2026 | 免训练 | GPT-5.6-terra (high) | 80.00 | 43.17 | – |
| [SuperNav-Geo-Astra (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">120 条子集，1 m</span> | 2026 | 免训练 | GPT-6 Astra (medium) | 79.17 | 49.74 | – |
| [SuperNav-1.5 (四视角)](/Agentic-Navigation-Papers/#supernav-1-5) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">120 条子集，1 m，500 步</span> | 2026 | 免训练 | GPT-5.6-terra (high) | 78.33 | 43.54 | – |
| [SuperNav-Geo (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">120 条子集，1 m</span> | 2026 | 免训练 | GPT-5.6 Terra (high) | 73.33 | 41.05 | – |
| [SuperNav-Geo-Astra (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">120 条子集，0.25 m</span> | 2026 | 免训练 | GPT-6 Astra (medium) | 71.67 | 45.79 | – |
| [SuperNav-Learned (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">120 条子集，1 m</span> | 2026 | 训练 | GPT-5.6 Terra (high) | 70.83 | 14.43 | – |
| [SuperNav-Geo (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">120 条子集，0.25 m</span> | 2026 | 免训练 | GPT-5.6 Terra (high) | 68.33 | 38.37 | – |
| [Hydra-Nav (单目)](/VLN-Papers-Extended/#hydra-nav) | 2026 | 训练 | Qwen2.5-VL-7B | **66.3** | **37.4** | 否 |
| [ATHENA](/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">300 条子集</span> | 2026 | 免训练 | GPT-6-Astra | 66.0 | 34.0 | – |
| [SuperNav-Learned (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">120 条子集，0.25 m</span> | 2026 | 训练 | GPT-5.6 Terra (high) | 65.00 | 13.55 | – |
| [HarnessVLN (单目)](/Agentic-Navigation-Papers/#harnessvln) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 免训练 | GPT-5.6-luna | 59.3 | 36.6 | 否 |
| [OmniNav (多目)](/VLN-Papers/#omninav) | 2026 | 训练 | Qwen2.5-VL-3B | 59.2 | 33.2 | [是](https://github.com/amap-cvlab/OmniNav) |
| [AECNav (单目)](/VLN-Papers-Extended/#aecnav) | 2026 | 免训练 | DeepSeek-V4-Flash | 57.3 | 30.5 | 否 |
| [SysNav (单目)](/Agentic-Navigation-Papers/#sysnav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span><sup>†</sup> | 2026 | 免训练 | Gemini-2.5-Flash | 54.9 | 26.1 | [是](https://github.com/zwandering/SysNav) |
| [Qwen-RobotNav (单目)](/VLN-Papers/#qwen-robotnav) | 2026 | 训练 | Qwen3-VL-4B | 53.1 | 20.9 | 否 |
| [Qwen-RobotNav (单目)](/VLN-Papers/#qwen-robotnav) | 2026 | 训练 | Qwen3-VL-8B | 51.2 | 24.0 | 否 |
| [VLingNav (单目)](/VLN-Papers/#vlingnav) | 2026 | 训练 | LLaVA-Video-7B | 50.1 | 24.6 | 否 |
| [LightNav-0 (单目)](/VLN-Papers/#lightnav-0) | 2026 | 训练 | Qwen3-VL-4B | 47.0 | 24.2 | [是](https://github.com/lightorigins/LightNav-0) |
| [AstraNav-World (多目)](/VLN-Papers/#astranav-world)<sup>†</sup> | 2025 | 训练 | Qwen2.5-VL-3B | 45.7 | 28.7 | [是](https://github.com/amap-cvlab/AstraNav-World) |
| [NavFoM (多目)](/VLN-Papers/#navfom) | 2025 | 训练 | Qwen2-7B | 45.2 | 31.9 | 否 |
| [JanusVLN (单目)](/VLN-Papers/#janusvln)<sup>†</sup> | 2026 | 训练 | Janus-Pro-7B | 44.9 | 31.7 | [是](https://github.com/MIV-XJTU/JanusVLN) |
| [LocalNav-Claude (单目)](/VLN-Papers-Extended/#localnav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | 免训练 | Claude Sonnet 4.6 | 39.7 | 19.7 | 否 |
| [LocalNav-Qwen (单目)](/VLN-Papers-Extended/#localnav) | 2026 | 训练 | Qwen3.5-4B | 34.5 | 17.2 | 否 |

注：† SysNav、AstraNav-World 与 JanusVLN 原文只给出一列 HM3D-OVON 结果，未写明划分；NavFoM 为四视角设定（单视角为 43.6 / 31.3）；OmniNav 为启用慢思考系统的 OmniNav*。LocalNav-Claude 是直接用 Claude Sonnet 4.6 做决策的免训练版本，LocalNav-Qwen 是用 Claude 轨迹做 SFT 蒸馏的 Qwen3.5-4B。

补充：SuperNav 使用 120 条 val-unseen 子集，分别报告 0.25 m 与 1 m 阈值，均列为灰色行；评测不额外要求 Habitat STOP，各配置中两项指定的不可达目标任务按采用的规则贡献 SR 与 SPL 为 1。SuperNav-Geo-Astra 为相同几何后端与完整框架上的 GPT-6 Astra（medium）配置，其余 SuperNav 行使用 GPT-5.6 Terra（high）；模型与推理设置同时变化。

SuperNav-1.5 使用 120 条 val-unseen 子集，要求显式 STOP 且到目标视点的可导航距离严格小于 1 m。论文将 3 条目标在导航网格上不可达的任务计为成功，并各赋予 SPL 1。3600 秒和 500 步两种预算分开灰显，不参与最优值加粗。

<!-- /leaderboard:hm3d-ovon -->

### ⑥ 图像目标 · HM3D-IIN / Image-Goal
{: id="image-goal"}

<!-- leaderboard:image-goal generated from _data/leaderboards/image-goal.json by scripts/leaderboards.py; do not edit -->

以一张图像给出目标：HM3D-IIN 为实例图像导航（给出目标物体的照片，找到同一个实例），Image-Goal 给出在目标位置拍摄的图像

| 模型 | 年份 | 基准 | 范式 | 基模 | SR ↑ | SPL ↑ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [ATHENA](/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">300 条子集</span> | 2026 | HM3D-IIN | 免训练 | GPT-6-Astra | 86.3 | 43.7 | – |
| [GaussNav (单目)](/VLN-Papers-Extended/#gaussnav) | 2025 | HM3D-IIN | 训练 | – | **72.5** | **57.8** | [是](https://github.com/XiaohanLei/GaussNav) |
| [VLingNav (单目)](/VLN-Papers/#vlingnav) | 2026 | HM3D-IIN | 训练 | LLaVA-Video-7B | 60.8 | 37.4 | 否 |
| [WAM-Nav (单目)](/VLN-Papers-Extended/#wam-nav) | 2026 | Clutter/Intern (Image-Goal) | 训练 | – | **50.2** | **48.2** | 否 |
| [NavDP (单目)](/VLN-Papers-Extended/#navdp) | 2025 | Clutter/Intern (Image-Goal) | 训练 | – | 43.4 | 41.4 | [是](https://github.com/InternRobotics/NavDP) |

注：Clutter/Intern 为 ClutterScenes（Easy / Hard）与 InternScenes（Home / Commercial）四组场景的平均；WAM-Nav 与 NavDP 均为端到端扩散 / 世界模型策略，高频输出轨迹。NavDP 的行取自 WAM-Nav 原文（arXiv v2）Table 3 的基线复现，NavDP 原文未报告该基准。

<!-- /leaderboard:image-goal -->

### ⑦ 点目标 · Point-Goal
{: id="point-goal"}

<!-- leaderboard:point-goal generated from _data/leaderboards/point-goal.json by scripts/leaderboards.py; do not edit -->

以相对起点的坐标给出目标，不涉及语义识别，主要考察避障与局部路径规划

| 模型 | 年份 | 基准 | 范式 | 基模 | SR ↑ | SPL ↑ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [WAM-Nav (单目)](/VLN-Papers-Extended/#wam-nav) | 2026 | Clutter/Intern (Point-Goal) | 训练 | – | **80.4** | **78.0** | 否 |
| [NavDP (单目)](/VLN-Papers-Extended/#navdp) | 2025 | Clutter/Intern (Point-Goal) | 训练 | – | 77.8 | 74.8 | [是](https://github.com/InternRobotics/NavDP) |

注：Clutter/Intern 的场景构成与 NavDP 行的来源同表 ⑥。只有一篇论文报告的点目标基准（IsaacLab 40-Scenes、ABotN-PointBench）列在表 ⑧。

<!-- /leaderboard:point-goal -->

### ⑧ 多模态目标与自建基准
{: id="multimodal-goal"}

<!-- leaderboard:multimodal-goal generated from _data/leaderboards/multimodal-goal.json by scripts/leaderboards.py; do not edit -->

交互实例、连续多阶段任务与自建基准。多模态终身导航成绩见 [⑳ GOAT-Bench](#goat-bench)。

| 模型 | 年份 | 基准 | 范式 | 基模 | SR ↑ | SPL ↑ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [X-NavDP (单目)](/VLN-Papers-Extended/#x-navdp) | 2026 | IsaacLab 40-Scenes (Point-Goal) | 训练 | – | 84.28 | 77.19 | [是](https://github.com/InternRobotics/NavDP) |
| [ABot-N1 (三相机)](/VLN-Papers/#abot-n1) | 2026 | ABotN-PointBench (Indoor) | 训练 | Qwen-3.5-4B + 2B | 95.4 | 93.7 | 否 |
| [ABot-N1 (三相机)](/VLN-Papers/#abot-n1) | 2026 | ABotN-PointBench (Outdoor) | 训练 | Qwen-3.5-4B + 2B | 92.9 | 91.4 | 否 |
| [ABot-N1 (三相机)](/VLN-Papers/#abot-n1) | 2026 | Short-Horizon OVON | 训练 | Qwen-3.5-4B + 2B | 84.9 | 51.8 | 否 |
| [ABot-N1 (三相机)](/VLN-Papers/#abot-n1) | 2026 | ABotN-POIBench | 训练 | Qwen-3.5-4B + 2B | 77.3 | 72.6 | 否 |
| [VNT-PA (单目)](/VLN-Papers-Extended/#vnt-pa) | 2026 | HM3D (Point-Goal, 先验探索帧) | 训练 | – | 93.3 | 90.4 | 否 |
| [SuperNav-1.5 (四视角)](/Agentic-Navigation-Papers/#supernav-1-5) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | InteriorGS (Single-Object) | 免训练 | GPT-5.6-terra (high) | **79.33** | **42.46** | – |
| [SuperNav-Geo (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | InteriorGS (Single-Object) | 免训练 | GPT-5.6 Terra (high) | 78.00 | 41.27 | – |
| [SuperNav-Learned (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | InteriorGS (Single-Object) | 训练 | GPT-5.6 Terra (high) | 68.00 | 20.59 | – |
| [SuperNav-1.5 (四视角)](/Agentic-Navigation-Papers/#supernav-1-5) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | InteriorGS (Ordered Multi-Object) | 免训练 | GPT-5.6-terra (high) | **52.00** | **24.94** | – |
| [SuperNav-Geo (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | InteriorGS (Ordered Multi-Object) | 免训练 | GPT-5.6 Terra (high) | 34.00 | 13.88 | – |
| [SuperNav-Learned (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | InteriorGS (Ordered Multi-Object) | 训练 | GPT-5.6 Terra (high) | 34.00 | 8.62 | – |
| [SuperNav-1.5 (四视角)](/Agentic-Navigation-Papers/#supernav-1-5) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | Demand-Bench (Ordered Navigation) | 免训练 | GPT-5.6-terra (high) | **61.00** | **38.67** | – |
| [SuperNav-Geo (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | Demand-Bench (Ordered Navigation) | 免训练 | GPT-5.6 Terra (high) | 59.50 | 18.01 | – |
| [SuperNav-Learned (四视角)](/Agentic-Navigation-Papers/#supernav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | Demand-Bench (Ordered Navigation) | 训练 | GPT-5.6 Terra (high) | 45.00 | 16.03 | – |
| [EvoLife (四视角)](/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集、特权向导</span> | 2026 | VL-LN | 免训练 | GPT-6 Astra (ultra) | 99 | 76.2 | – |
| [EvoLife (四视角)](/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">100 条子集、特权向导</span> | 2026 | CoIN | 免训练 | GPT-6 Astra (ultra) | 100 | 73.5 | – |
| [EvoLife (四视角)](/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">50 条序列、特权向导</span> | 2026 | LHPR-VLN | 免训练 | GPT-6 Astra (ultra) | 98 | – | – |
| [AgenticJevNav (单目)](/Agentic-Navigation-Papers/#agenticjevnav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | AgenticJevNav（六任务模拟） | 免训练 | GPT-6 Astra (low) | 73.33 | 59.1 | – |
| [Etak](/Agentic-Navigation-Papers/#etak) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | MMI-Nav (Image) | 免训练 | Gemini 4 Carbon/LightNav-0 | 93.4 | 63.8 | – |
| [Etak](/Agentic-Navigation-Papers/#etak) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | MMI-Nav (Text) | 免训练 | Gemini 4 Carbon/LightNav-0 | 87.5 | 57.8 | – |
| [Etak](/Agentic-Navigation-Papers/#etak) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | MMI-Nav (Human) | 免训练 | Gemini 4 Carbon/LightNav-0 | 87.6 | 60.2 | – |

注：IsaacLab 40-Scenes 为 X-NavDP 的点目标评测；ABotN-PointBench、Short-Horizon OVON 与 ABotN-POIBench 为 ABot-N1 的自建设定，PointBench 室内用零碰撞成功率（SR<1col），室外用三次碰撞内成功率（SR<3col），两者判定不同；POIBench 以到达入口 2 m 内为成功。HM3D (Point-Goal, 先验探索帧) 为 VNT-PA 的设定：规划器只读取一段先验探索轨迹的深度帧与位姿，不看当前视图，以停在目标 0.2 m 内为成功。仅有一行的基准不加粗；自建基准的结果不宜与其他表的数字比较。

SuperNav 的 InteriorGS (Single-Object) 与 InteriorGS (Ordered Multi-Object) 是 Habitat-GS 中各 150 项的自建实例导航任务；多目标包含 2–5 个目标，要求按序到达批准视点的可导航距离 1 m 内并显式 STOP。Demand-Bench (Ordered Navigation) 使用 200 项需求驱动任务的改编协议，要求按序进入相关物体水平包围盒的 2 m 范围、不重复使用物体并显式 STOP，没有额外可见性检查；其数字不能直接与 DemandAgent 原协议比较，也不代表完成搬运或整理活动。同组两行比较 SuperNav 的几何与学习式后端，底层几何资源不同。

AgenticJevNav 的 SR 统计六类模拟任务的 60 次试验，SPL 仅统计 T1–T4 四类静态任务的 40 次试验。

<!-- /leaderboard:multimodal-goal -->

## 2.3 长程多阶段指令导航
{: id="long-horizon"}

一条指令包含 2–4 个需要按顺序完成的子任务，目前所有方法的完整任务成功率都很低，子任务指标（ISR / CSR / CGT）更能区分方法。

### ⑨ LHPR-VLN · 长程多阶段导航
{: id="lhpr-vln"}

<!-- leaderboard:lhpr-vln generated from _data/leaderboards/lhpr-vln.json by scripts/leaderboards.py; do not edit -->

连续环境 · Habitat 3 / HM3D · 多目 RGB（前方及左右 ±60°）· 2–4 个顺序子任务

**LH-VLN** 是任务名称，**LHPR-VLN**（Long-Horizon Planning and Reasoning in VLN）是对应的 benchmark，由 NavGen 平台生成，包含 216 个场景中的 3,260 个任务，平均 150.95 个动作步。来源：[论文（CVPR 2025）](https://arxiv.org/abs/2412.09082) · [项目与代码](https://github.com/HCPLab-SYSU/LH-VLN)。

按评测设置分组：先列 [B] 汇总结果，再列 [A] 的 3–4 与 2–3 子任务组，最后是 114 条子集 [D]；组内按 SR 降序，同分按 CGT 降序、再按 NE 升序，灰色行放在组末。灰色行为筛选子集或额外输入条件下的参考成绩；加粗仅表示相同评测设置内的非零最优成功率指标（或最低 NE），不含灰色行。年份指结果来源发表年份；– 表示未报告或未核实。

| 模型 | 年份 | 范式 | 基模 | 评测设置 | SR ↑ | ISR ↑ | CSR ↑ | CGT ↑ | NE ↓ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [FantasyVLN](https://github.com/Fantasy-AMAP/fantasy-vln) [B] | 2026 | 训练 | – | 汇总 | **2.44** | **11.01** | **9.64** | **8.99** | – | [是](https://github.com/Fantasy-AMAP/fantasy-vln) |
| Aux-Think [B] | 2026 | 训练 | – | 汇总 | 0.65 | 3.16 | 2.04 | 1.47 | – | – |
| MGDM [B] | 2026 | 训练 | Vicuna-7B v0 | 汇总 | 0.00 | 2.34 | 1.65 | 2.91 | – | [是](https://github.com/HCPLab-SYSU/LH-VLN) |
| GPT-4 + NaviLLM <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> [B] | 2026 | 训练 | – | 汇总 | 0.00 | 2.19 | 1.45 | 2.61 | – | – |
| CoT-VLA [B] | 2026 | 训练 | – | 汇总 | 0.00 | 0.00 | 0.00 | 0.00 | – | – |
| WorldVLA [B] | 2026 | 训练 | – | 汇总 | 0.00 | 0.00 | 0.00 | 0.00 | – | – |
| [MGDM (多目)](https://github.com/HCPLab-SYSU/LH-VLN) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> (Finetuned) [A] | 2025 | 训练 | Vicuna-7B v0 | 3–4 子任务 | 0.0 | **4.69** | **3.30** | **5.83** | **1.23** | [是](https://github.com/HCPLab-SYSU/LH-VLN) |
| NaviLLM (多目) (Finetuned) [A] | 2025 | 训练 | – | 3–4 子任务 | 0.0 | 3.54 | 2.53 | 5.24 | 9.79 | – |
| GPT-4 + NaviLLM (多目) (Pretrain) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> [A] | 2025 | 训练 | – | 3–4 子任务 | 0.0 | 4.37 | 2.91 | 5.23 | 10.00 | – |
| NaviLLM (多目) (Pretrain) [A] | 2025 | 训练 | – | 3–4 子任务 | 0.0 | 0.0 | 0.0 | 0.0 | 10.04 | – |
| Random [A] | 2025 | – | – | 3–4 子任务 | 0.0 | 0.0 | 0.0 | 0.0 | 10.91 | – |
| GLM-4v prompt (多目) (Zero-shot) [A] | 2025 | 免训练 | GLM-4v | 3–4 子任务 | 0.0 | 0.0 | 0.0 | 0.0 | 10.97 | – |
| [InstructNav](https://arxiv.org/abs/2406.04882) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">额外深度 / 地图 / 寻路接口</span> [C] | 2025 | 免训练 | – | 3–4 子任务 | 0.00 | 0.00 | 0.00 | 0.00 | 8.38 | – |
| [MGDM (多目)](https://github.com/HCPLab-SYSU/LH-VLN) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> (Finetuned) [A] | 2025 | 训练 | Vicuna-7B v0 | 2–3 子任务 | 0.0 | 0.0 | 0.0 | 0.0 | **3.54** | [是](https://github.com/HCPLab-SYSU/LH-VLN) |
| NaviLLM (多目) (Pretrain) [A] | 2025 | 训练 | – | 2–3 子任务 | 0.0 | 0.0 | 0.0 | 0.0 | 12.11 | – |
| GPT-4 + NaviLLM (多目) (Pretrain) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> [A] | 2025 | 训练 | – | 2–3 子任务 | 0.0 | 0.0 | 0.0 | 0.0 | 12.23 | – |
| NaviLLM (多目) (Finetuned) [A] | 2025 | 训练 | – | 2–3 子任务 | 0.0 | 0.0 | 0.0 | 0.0 | 12.24 | – |
| Random [A] | 2025 | – | – | 2–3 子任务 | 0.0 | 0.0 | 0.0 | 0.0 | 14.09 | – |
| GLM-4v prompt (多目) (Zero-shot) [A] | 2025 | 免训练 | GLM-4v | 2–3 子任务 | 0.0 | 0.0 | 0.0 | 0.0 | 15.63 | – |
| [InstructNav](https://arxiv.org/abs/2406.04882) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">额外深度 / 地图 / 寻路接口</span> [C] | 2025 | 免训练 | – | 2–3 子任务 | 0.00 | 0.00 | 0.00 | 0.00 | 10.80 | – |
| GPT-6-Astra Max + ICL (多目) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">114 条子集 · 10× 预算</span> [D] | 2026 | 免训练 | GPT-6-Astra | 114 条子集 · 5,000 步 | 28.95 | 62.87 | 52.97 | 52.58 | – | – |
| GPT-6-Astra Max + ICL (多目) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">114 条子集 · 1× 预算</span> [D] | 2026 | 免训练 | GPT-6-Astra | 114 条子集 · 500 步 | 21.05 | 54.68 | 44.55 | 43.91 | – | – |
| Claude Code Opus-5 <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">报告中的 Agent 对照</span> [D] | 2026 | 免训练 | Opus-5 | 114 条子集 · – 步 | 5.26 | 26.87 | 17.82 | 17.84 | – | – |

**[A] LH-VLN 原论文**：收录[论文 v3 Table 2](https://arxiv.org/html/2412.09082v3#S5.T2) 的多阶段任务结果，保留原文的「2–3 / 3–4 Subtasks」分组。SR 要求按指令顺序完成全部子任务；ISR 衡量独立子任务成功率，CSR 考虑前后子任务的成功依赖，CGT 在 CSR 基础上引入真值路径长度权重。成功率类指标沿用原表百分数，NE 单位为米。原表所有模型的完整任务 SR 均为 0；MGDM 的 4.69 / 3.30 / 5.83 是 3–4 子任务组的 ISR / CSR / CGT，不能当作完整任务 SR。适配方式保留原文标签：Pretrain 为预训练模型，Finetuned 为在该数据集上微调，Zero-shot 为零样本提示。MGDM 使用 Vicuna-7B v0，导航中调用 GPT-4 生成思维链反馈，并配合多粒度动态记忆，因此标闭源 API。论文 Table 3 的 step-by-step 结果属于另一种指令粒度，不混入本表。

**[B] FantasyVLN 汇总结果**：来源 [FantasyVLN（CVPR 2026）Table 2、§4.1](https://arxiv.org/html/2601.13976#S4.SS1) · [代码与模型入口](https://github.com/Fantasy-AMAP/fantasy-vln)。在任务与场景均未见的测试集上评测，为汇总结果，不能与 [A] 按任务长度拆分的成绩直接比较。Aux-Think、CoT-VLA 由 FantasyVLN 作者依据论文实现，WorldVLA 基于官方代码适配 LH-VLN，这些都不是各方法原论文自行报告的成绩。MGDM 的汇总值按此文原表保留；FantasyVLN 采用的 LH-VLN 公开实现没有 GPT-4 CoT 模块，因此 [B] 行的 MGDM 不标闭源 API。

**[C] InstructNav**：来自 [LH-VLN 原论文附录 §9.3 / Table 8](https://arxiv.org/html/2412.09082v3#S9.SS3)。它额外使用深度图、俯视地图及部分 Habitat 贪婪寻路接口，输入条件不同，灰色保留作参考。

**[D] GPT-6-Astra 报告**：来源 [Has GPT-6-Astra Achieved Embodied Intelligence? §9.7 / Table 9](https://arxiv.org/html/2610.22471#S9.SS7)。从 205 条 unseen 测试任务中按参考轨迹上的目标可见性筛选出 114 条、25 个场景；使用三视角 RGB，并允许同一指定房间内的匹配物体作为成功目标，与 [A]、[B] 口径不同，灰色保留。ICL 使用训练场景准备的冻结知识包，不更新模型权重。10× 设置保留 1× 成功结果，仅扩展未成功任务，较早得分更高时保留该分数。Claude 对照的独立预算配置未在此节明确，记为 –，不假定与 GPT 完全相同。报告引用的 FantasyVLN / Aux-Think 成绩不视作它们在此 114 条子集上重新评测的证据。

注：开源列指该基准的适配实现，– 表示未核实其公开情况。[MMSP 2025 官方挑战赛](https://hcplab-sysu.github.io/LH-VLN/contest/) 提供评测与提交说明，但截至 2026-10-20 的检索，公开页面未列出可核验的参赛成绩；[EASI 数据适配](https://huggingface.co/datasets/oscarqjh/LHPR-VLN_easi) 只提供数据划分、没有模型成绩，两者都未作为新增条目。

<!-- /leaderboard:lhpr-vln -->

## 2.4 物理真实仿真中的指令导航
{: id="physical-simulation"}

同样的 R2R 指令，但机器人由物理引擎与运动控制器驱动，会摔倒、卡住，更接近真机部署。

### ⑩ 物理真实仿真 · VLN-PE（R2R · 人形机器人）
{: id="vln-pe"}

<!-- leaderboard:vln-pe generated from _data/leaderboards/vln-pe.json by scripts/leaderboards.py; do not edit -->

R2R 指令放进 GRUTopia / Isaac Sim 物理引擎，由 Unitree H1 人形机器人经 RL 运动控制器执行，机器人会摔倒、卡住；val-unseen 划分（剔除楼梯路线）。FR 为摔倒率，StR 为卡住率

| 模型 | 年份 | 训练来源 | 范式 | 基模 | SR ↑ | SPL ↑ | NE ↓ | OSR ↑ | FR ↓ | StR ↓ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [DualVLN (单目)](/VLN-Papers/#dualvln) | 2025 | VLN-CE 零样本迁移 | 训练 | Qwen2.5-VL-7B | **51.60** | **42.49** | **4.66** | **55.9** | 12.32 | 2.23 | [是](https://github.com/InternRobotics/InternNav) |
| [CMA+ (单目)](/VLN-Papers/#vln-pe) | 2025 | VLN-CE 预训练 + VLN-PE 微调 | 训练 | – | 23.31 | 19.66 | 7.11 | 31.55 | 18.63 | 4.83 | – |
| [NaVid (单目)](/VLN-Papers/#navid) | 2024 | VLN-CE 零样本迁移 | 训练 | – | 22.42 | 18.58 | 5.94 | 27.32 | **8.61** | **0.45** | [是](https://github.com/jzhzhang/NaVid-VLN-CE) |
| [RDP (单目)](/VLN-Papers/#vln-pe) | 2025 | VLN-PE 训练 | 训练 | – | 21.98 | 16.44 | 6.97 | 34.06 | 18.75 | 4.58 | – |
| [CMA (单目)](/VLN-Papers/#vln-pe) | 2025 | VLN-PE 训练 | 训练 | – | 18.78 | 14.56 | 7.43 | 31.33 | 18.63 | 3.12 | – |
| [Seq2Seq+ (单目)](/VLN-Papers/#vln-pe) | 2025 | VLN-CE 预训练 + VLN-PE 微调 | 训练 | – | 18.13 | 14.06 | 7.64 | 30.47 | 21.82 | 5.12 | – |
| [CMA-Full (单目)](/VLN-Papers/#vln-pe) | 2025 | VLN-CE 零样本迁移 | 训练 | – | 16.04 | 14.63 | 7.02 | 19.82 | 15.07 | 4.31 | – |
| [Seq2Seq (单目)](/VLN-Papers/#vln-pe) | 2025 | VLN-PE 训练 | 训练 | – | 15.89 | 12.58 | 7.91 | 27.62 | 19.67 | 3.71 | – |
| [Seq2Seq-Full (单目)](/VLN-Papers/#vln-pe) | 2025 | VLN-CE 零样本迁移 | 训练 | – | 15.00 | 11.99 | 6.99 | 21.83 | 13.88 | 3.79 | – |
| [CMA (单目)](/VLN-Papers/#vln-pe) | 2025 | VLN-CE 零样本迁移 | 训练 | – | 10.31 | 10.04 | 7.39 | 15.23 | 15.21 | 3.41 | – |
| [VLMaps](/VLN-Papers/#vln-pe) <span class="lb-flag">200 条子集</span> | 2025 | – | 免训练 | – | 20.00 | 12.70 | 6.98 | 20.00 | 23.00 | 0.00 | – |

注：除 DualVLN 外均取 VLN-PE 原文表 1。「训练来源」一列区分三种设定：在 VLN-CE（Habitat）上训练后直接零样本迁移、只在 VLN-PE 上训练、在 VLN-CE 上训练后再用 VLN-PE 微调；Seq2Seq-Full / CMA-Full 用了约 175K 条增强数据。DualVLN 取其论文表 2，零样本迁移；该表重跑的 CMA / RDP 与原文略有出入（如 RDP val-unseen SR 25.24），本表仍用原文数字。VLMaps 为免训练的地图式方法，只抽 200 条评测。VLN-PE 另有 GRU-VLN10、3DGS-Lab-VLN 场景与四足、轮式机器人的对比，口径不同，未并入。

<!-- /leaderboard:vln-pe -->

## 2.5 具身视觉追踪
{: id="visual-tracking"}

目标是一个会移动的人，智能体要按语言描述认出目标并持续跟随，同时避开干扰者和障碍。

### ⑪ 具身视觉追踪 · EVT-Bench
{: id="evt-bench"}

<!-- leaderboard:evt-bench generated from _data/leaderboards/evt-bench.json by scripts/leaderboards.py; do not edit -->

Habitat 3.0 中按语言描述持续跟随一名移动的行人；STT 只有目标一人，DT 有外观相近的干扰行人，AT 的指令本身存在歧义。TR 为追踪率（目标处于跟随范围内的步数占比），CR 为碰撞率

| 模型 | 年份 | 评测设置 | 范式 | 基模 | SR ↑ | TR ↑ | CR ↓ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [CoMaTrack (多目)](https://arxiv.org/abs/2603.22846) | 2026 | 单目标 STT | 训练 | – | **92.1** | 90.3 | **0.9** | – |
| [LightNav-0 (单目)](/VLN-Papers/#lightnav-0) | 2026 | 单目标 STT | 训练 | Qwen3-VL-4B | 91.7 | 87.7 | 1.87 | [是](https://github.com/lightorigins/LightNav-0) |
| [TrackVLA++ (四视角)](https://arxiv.org/abs/2510.07134) | 2025 | 单目标 STT | 训练 | – | 90.9 | 82.7 | 1.50 | – |
| [ABot-N1 (三视角)](/VLN-Papers/#abot-n1) | 2026 | 单目标 STT | 训练 | Qwen-3.5-4B + 2B | 90.1 | 89.8 | 4.27 | 否 |
| [ReferTrack (单目)](https://arxiv.org/abs/2607.20061) | 2026 | 单目标 STT | 训练 | – | 89.4 | **92.5** | 1.6 | [是](https://github.com/MedlarTea/referTrack) |
| [NavFoM (四视角)](/VLN-Papers/#navfom) | 2025 | 单目标 STT | 训练 | Qwen2-7B | 88.4 | 80.7 | – | 否 |
| [VLingNav (单目)](/VLN-Papers/#vlingnav) | 2026 | 单目标 STT | 训练 | LLaVA-Video-7B | 88.4 | 81.2 | 2.07 | 否 |
| [ABot-N0 (多目)](https://arxiv.org/abs/2602.11598) | 2026 | 单目标 STT | 训练 | – | 86.9 | 87.6 | 8.54 | – |
| [TrackVLA++ (单目)](https://arxiv.org/abs/2510.07134) | 2025 | 单目标 STT | 训练 | – | 86.0 | 81.0 | 2.10 | – |
| [TrackVLA (单目)](https://arxiv.org/abs/2505.23189) | 2025 | 单目标 STT | 训练 | – | 85.1 | 78.6 | 1.65 | – |
| [NavFoM (单目)](/VLN-Papers/#navfom) | 2025 | 单目标 STT | 训练 | Qwen2-7B | 85.0 | 80.5 | – | 否 |
| [Qwen-RobotNav-8B (单目)](/VLN-Papers/#qwen-robotnav) | 2026 | 单目标 STT | 训练 | Qwen3-VL-8B | 78.6 | 89.7 | 5.70 | 否 |
| [Qwen-RobotNav-4B (单目)](/VLN-Papers/#qwen-robotnav) | 2026 | 单目标 STT | 训练 | – | 77.4 | 90.0 | 6.40 | 否 |
| [IBVS + GroundingDINO (单目)](https://arxiv.org/abs/2505.23189) | – | 单目标 STT | 免训练 | – | 42.9 | 56.2 | 3.75 | – |
| [EVT + GPT-4o (单目)](https://arxiv.org/abs/2505.23189) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2024 | 单目标 STT | 训练 | – | 32.5 | 49.9 | 40.5 | – |
| [Uni-NaVid (单目)](https://arxiv.org/abs/2412.06224) | 2024 | 单目标 STT | 训练 | – | 25.7 | 39.5 | 41.9 | – |
| [EVT (单目)](https://arxiv.org/abs/2505.23189) | 2024 | 单目标 STT | 训练 | – | 24.4 | 39.1 | 42.5 | – |
| [PoliFormer + GroundingDINO (单目)](https://arxiv.org/abs/2505.23189) | 2024 | 单目标 STT | 训练 | – | 4.67 | 15.5 | 40.1 | – |
| [LightNav-0 (单目)](/VLN-Papers/#lightnav-0) | 2026 | 干扰 DT | 训练 | Qwen3-VL-4B | **82.6** | 80.1 | 4.62 | [是](https://github.com/lightorigins/LightNav-0) |
| [CoMaTrack (多目)](https://arxiv.org/abs/2603.22846) | 2026 | 干扰 DT | 训练 | – | 74.2 | 80.5 | **2.1** | – |
| [TrackVLA++ (四视角)](https://arxiv.org/abs/2510.07134) | 2025 | 干扰 DT | 训练 | – | 74.0 | 73.7 | 3.51 | – |
| [ReferTrack (单目)](https://arxiv.org/abs/2607.20061) | 2026 | 干扰 DT | 训练 | – | 73.3 | 81.8 | 7.6 | [是](https://github.com/MedlarTea/referTrack) |
| [VLingNav (单目)](/VLN-Papers/#vlingnav) | 2026 | 干扰 DT | 训练 | LLaVA-Video-7B | 67.6 | 73.5 | 5.51 | 否 |
| [ABot-N1 (三视角)](/VLN-Papers/#abot-n1) | 2026 | 干扰 DT | 训练 | Qwen-3.5-4B + 2B | 67.4 | **84.4** | 17.9 | 否 |
| [ABot-N0 (多目)](https://arxiv.org/abs/2602.11598) | 2026 | 干扰 DT | 训练 | – | 66.7 | 75.4 | 11.6 | – |
| [TrackVLA++ (单目)](https://arxiv.org/abs/2510.07134) | 2025 | 干扰 DT | 训练 | – | 66.5 | 68.8 | 4.71 | – |
| [NavFoM (四视角)](/VLN-Papers/#navfom) | 2025 | 干扰 DT | 训练 | Qwen2-7B | 62.0 | 67.9 | – | 否 |
| [NavFoM (单目)](/VLN-Papers/#navfom) | 2025 | 干扰 DT | 训练 | Qwen2-7B | 61.4 | 68.2 | – | 否 |
| [TrackVLA (单目)](https://arxiv.org/abs/2505.23189) | 2025 | 干扰 DT | 训练 | – | 57.6 | 63.2 | 5.80 | – |
| [EVT + GPT-4o (单目)](https://arxiv.org/abs/2505.23189) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2024 | 干扰 DT | 训练 | – | 15.7 | 35.7 | 53.3 | – |
| [Uni-NaVid (单目)](https://arxiv.org/abs/2412.06224) | 2024 | 干扰 DT | 训练 | – | 11.3 | 27.4 | 43.5 | – |
| [IBVS + GroundingDINO (单目)](https://arxiv.org/abs/2505.23189) | – | 干扰 DT | 免训练 | – | 10.6 | 28.4 | 6.14 | – |
| [EVT (单目)](https://arxiv.org/abs/2505.23189) | 2024 | 干扰 DT | 训练 | – | 3.23 | 11.2 | 47.9 | – |
| [PoliFormer + GroundingDINO (单目)](https://arxiv.org/abs/2505.23189) | 2024 | 干扰 DT | 训练 | – | 2.62 | 13.2 | 44.5 | – |
| [ReferTrack (单目)](https://arxiv.org/abs/2607.20061) | 2026 | 歧义 AT | 训练 | – | **74.1** | 85.7 | 7.7 | [是](https://github.com/MedlarTea/referTrack) |
| [ABot-N1 (三视角)](/VLN-Papers/#abot-n1) | 2026 | 歧义 AT | 训练 | Qwen-3.5-4B + 2B | 70.0 | **87.8** | 17.9 | 否 |
| [ABot-N0 (多目)](https://arxiv.org/abs/2602.11598) | 2026 | 歧义 AT | 训练 | – | 67.3 | 79.5 | 7.05 | – |
| [CoMaTrack (多目)](https://arxiv.org/abs/2603.22846) | 2026 | 歧义 AT | 训练 | – | 57.5 | 73.4 | 12.0 | – |
| [TrackVLA++ (四视角)](https://arxiv.org/abs/2510.07134) | 2025 | 歧义 AT | 训练 | – | 55.9 | 63.8 | 15.1 | – |
| [TrackVLA++ (单目)](https://arxiv.org/abs/2510.07134) | 2025 | 歧义 AT | 训练 | – | 51.2 | 63.4 | 15.9 | – |
| [TrackVLA (单目)](https://arxiv.org/abs/2505.23189) | 2025 | 歧义 AT | 训练 | – | 50.2 | 63.7 | 17.1 | – |
| [EVT + GPT-4o (单目)](https://arxiv.org/abs/2505.23189) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2024 | 歧义 AT | 训练 | – | 18.3 | 21.0 | 44.9 | – |
| [EVT (单目)](https://arxiv.org/abs/2505.23189) | 2024 | 歧义 AT | 训练 | – | 17.4 | 21.1 | 45.6 | – |
| [IBVS + GroundingDINO (单目)](https://arxiv.org/abs/2505.23189) | – | 歧义 AT | 免训练 | – | 15.2 | 39.5 | **4.90** | – |
| [Uni-NaVid (单目)](https://arxiv.org/abs/2412.06224) | 2024 | 歧义 AT | 训练 | – | 8.26 | 28.6 | 43.7 | – |
| [PoliFormer + GroundingDINO (单目)](https://arxiv.org/abs/2505.23189) | 2024 | 歧义 AT | 训练 | – | 3.04 | 15.4 | 41.5 | – |

注：各行取各自论文的报告值；IBVS、PoliFormer、EVT、Uni-NaVid 四条基线取 EVT-Bench 原文（TrackVLA）的数字，IBVS 与 PoliFormer 用 GroundingDINO 做目标检测，EVT + GPT-4o 用 SoM + GPT-4o 识别目标。VLingNav、ReferTrack、LightNav-0 的对照表把 Uni-NaVid 记为 STT 53.3 / 67.2 / 12.6、DT 31.9 / 50.1 / 21.3，注明为与通用导航数据联合训练的版本，本表保留原文数字。NavFoM 原文未报告 CR 与 AT，四视角一行为单视角训练后零样本换成四视角评测。ABot-N1 为三视角主结果（逐任务微调的 ABot-N1† 为 STT 87.0 / 86.9 / 6.83）。CoMaTrack 与 ABot-N0 的数字转引自 ReferTrack / ABot-N1 的对照表，CoMaTrack 的 AT 成绩只见于 ReferTrack。多目 / 四视角 / 三视角与单目不同输入，可用上方「输入」筛选只看单目。

<!-- /leaderboard:evt-bench -->

## 2.6 空中导航
{: id="aerial-navigation"}

无人机在三维城市与自然场景里按语言描述飞行，高度可变、航程长达数百米，与地面机器人的评测不可混比。

### ⑫ 空中导航 · OpenUAV（TravelUAV）
{: id="openuav"}

<!-- leaderboard:openuav generated from _data/leaderboards/openuav.json by scripts/leaderboards.py; do not edit -->

无人机在 UE4 / AirSim 城市与自然场景中按语言描述飞向目标物体，降落在目标 20 m 内算成功，NE 单位为米。除注明外均取 L1 辅助（高频按最近真值点给出巡航、转向、降落提示）下的 Full 子集；Test Unseen Object 换 13 类未见物体，Test Unseen Map 换 2 个未见场景

| 模型 | 年份 | 评测设置 | 范式 | 基模 | SR ↑ | SPL ↑ | NE ↓ | OSR ↑ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [FreqNav (前视 + 下视)](https://arxiv.org/abs/2608.00970) | 2026 | Test Seen | 训练 | Qwen2.5-VL-3B | **51.55** | 41.67 | 64.16 | 60.79 | – |
| [ProtoVis-Nav (前视 + 下视)](https://arxiv.org/abs/2611.17330) | 2026 | Test Seen | 训练 | Qwen3-VL-2B | 50.78 | **44.68** | **51.77** | **66.50** | [是](https://github.com/ygs0002/protovis-nav) |
| [AerialVLA (前视 + 下视)](https://arxiv.org/abs/2603.14363) <span class="lb-flag">无 L1 辅助</span> | 2026 | Test Seen | 训练 | OpenVLA-7B | 47.96 | 38.54 | 65.88 | 57.69 | [是](https://github.com/XuPeng23/AerialVLA) |
| [LongFly (五视角)](https://arxiv.org/abs/2512.22010) | 2025 | Test Seen | 训练 | Qwen2.5-3B | 36.39 | 31.07 | 60.02 | 65.87 | – |
| [NavFoM (四视角)](/VLN-Papers/#navfom) | 2025 | Test Seen | 训练 | Qwen2-7B | 29.17 | 25.03 | 93.05 | 49.24 | 否 |
| [TravelUAV-DA](https://arxiv.org/abs/2410.07087) | 2024 | Test Seen | 训练 | Vicuna-7B | 17.45 | 15.76 | 98.66 | 48.87 | – |
| [TravelUAV](https://arxiv.org/abs/2410.07087) | 2024 | Test Seen | 训练 | Vicuna-7B | 16.10 | 14.30 | 106.28 | 44.26 | – |
| [CMA](https://arxiv.org/abs/2410.07087) | 2024 | Test Seen | 训练 | – | 8.37 | 7.90 | 135.73 | 18.72 | – |
| [FreqNav (前视 + 下视)](https://arxiv.org/abs/2608.00970) | 2026 | Test Unseen Object | 训练 | Qwen2.5-VL-3B | **57.23** | **47.00** | **58.39** | **70.75** | – |
| [AerialVLA (前视 + 下视)](https://arxiv.org/abs/2603.14363) <span class="lb-flag">无 L1 辅助</span> | 2026 | Test Unseen Object | 训练 | OpenVLA-7B | 56.60 | 46.61 | 61.45 | 64.86 | [是](https://github.com/XuPeng23/AerialVLA) |
| [LongFly (五视角)](https://arxiv.org/abs/2512.22010) | 2025 | Test Unseen Object | 训练 | Qwen2.5-3B | 43.87 | 38.39 | 66.74 | 64.56 | – |
| [NavFoM (四视角)](/VLN-Papers/#navfom) | 2025 | Test Unseen Object | 训练 | Qwen2-7B | 29.83 | 27.20 | 108.04 | 47.99 | 否 |
| [TravelUAV](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen Object | 训练 | Vicuna-7B | 22.42 | 20.51 | 118.11 | 46.90 | – |
| [CMA](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen Object | 训练 | – | 9.06 | 8.68 | 155.79 | 16.06 | – |
| [FreqNav (前视 + 下视)](https://arxiv.org/abs/2608.00970) | 2026 | Test Unseen Map | 训练 | Qwen2.5-VL-3B | **39.04** | **30.50** | **72.91** | **55.11** | – |
| [AerialVLA (前视 + 下视)](https://arxiv.org/abs/2603.14363) <span class="lb-flag">无 L1 辅助</span> | 2026 | Test Unseen Map | 训练 | OpenVLA-7B | 37.58 | 28.22 | 67.42 | 52.92 | [是](https://github.com/XuPeng23/AerialVLA) |
| [LongFly (五视角)](https://arxiv.org/abs/2512.22010) | 2025 | Test Unseen Map | 训练 | Qwen2.5-3B | 11.27 | 9.32 | 108.32 | 30.27 | – |
| [NavFoM (四视角)](/VLN-Papers/#navfom) | 2025 | Test Unseen Map | 训练 | Qwen2-7B | 6.30 | 5.68 | 125.10 | 18.95 | 否 |
| [TravelUAV](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen Map | 训练 | Vicuna-7B | 4.18 | 3.84 | 138.80 | 20.77 | – |
| [CMA](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen Map | 训练 | – | 2.30 | 2.16 | 141.68 | 10.02 | – |
| [ProtoVis-Nav (前视 + 下视)](https://arxiv.org/abs/2611.17330) | 2026 | Test Unseen (UO + UM) | 训练 | Qwen3-VL-2B | **30.12** | **27.53** | **90.85** | 41.52 | [是](https://github.com/ygs0002/protovis-nav) |
| [LongFly (五视角)](https://arxiv.org/abs/2512.22010) | 2025 | Test Unseen (UO + UM) | 训练 | Qwen2.5-3B | 24.19 | 20.84 | 91.84 | **43.86** | – |
| [NavFoM (四视角)](/VLN-Papers/#navfom) | 2025 | Test Unseen (UO + UM) | 训练 | Qwen2-7B | 15.63 | 14.21 | 118.34 | 30.46 | 否 |
| [TravelUAV](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen (UO + UM) | 训练 | Vicuna-7B | 11.41 | 10.45 | 130.60 | 31.13 | – |
| [CMA](https://arxiv.org/abs/2410.07087) | 2024 | Test Unseen (UO + UM) | 训练 | – | 4.98 | 4.74 | 147.27 | 12.41 | – |

注：各行取各自论文的报告值，CMA 为 TravelUAV 原文改成输出轨迹的基线。人类在 Test Seen 的 Full 子集上 SR 94.51 / SPL 77.84 / NE 14.15，可作上限参考。TravelUAV 原文表 2 的 SPL 为 14.30，同文表 4 与附录记为 39.66，本表按表 2。Test Unseen (UO + UM) 把两个未见划分的 1,587 条轨迹合并统计，最早由 LongFly 给出，其中 TravelUAV、NavFoM、CMA 的数字由 LongFly 按原始结果合并，ProtoVis-Nav 沿用这一口径。[AerialVLA](https://arxiv.org/abs/2603.14363)（FreqNav 对照表中记作 AeroVLA）不用 L1 辅助的真值提示，只用机载 IMU 推算的粗略方向提示（如“正前方”“在你右边”），并把前视与下视拼成一张图输入；口径与其他行不同，因此灰显。它的条件更严格，灰显不代表成绩更弱。[No Training, Better Flights](https://arxiv.org/abs/2607.19288) 在 TravelUAV 上做测试时扩展（Test Seen SR 24.96），但对照的是作者自己复现的 TravelUAV（SR 22.94，高于原文 16.10），未并入本表。各方法的相机配置不同：TravelUAV 等基线使用含下视在内的多路相机，NavFoM 为四视角、不用下视，LongFly 为前后左右加下视五路。

<!-- /leaderboard:openuav -->

## 2.7 社交导航
{: id="social-navigation"}

到达点目标的同时要避让场景里走动的行人，既看能否到达，也看是否侵入行人的个人空间、有没有撞人。

### ⑬ 社交导航 · Social-HM3D / Social-MP3D
{: id="social-nav"}

<!-- leaderboard:social-nav generated from _data/leaderboards/social-nav.json by scripts/leaderboards.py; do not edit -->

Habitat 3.0 里最多 6 名行人在场景中走动，机器人只用深度图与点目标（GPS + 罗盘）到达终点，同时与行人保持距离。PSC 为个人空间遵守率，H-Coll 为与行人的碰撞率；Social-MP3D 为在 Social-HM3D 上训练后的零样本测试

| 模型 | 年份 | 评测设置 | 范式 | 基模 | SR ↑ | SPL ↑ | PSC ↑ | H-Coll ↓ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [NavThinker](https://arxiv.org/abs/2603.15359) | 2026 | Social-HM3D | 训练 | – | **59.46** | 55.00 | 89.91 | 39.09 | – |
| [Falcon](https://arxiv.org/abs/2409.13244) | 2024 | Social-HM3D | 训练 | – | 55.15 | **55.15** | 89.56 | 42.96 | – |
| [A*](https://arxiv.org/abs/2409.13244) | – | Social-HM3D | 免训练 | – | 46.14 | 46.14 | 90.56 | 53.50 | – |
| [ORCA](https://arxiv.org/abs/2409.13244) <span class="lb-flag">已知行人位置与速度</span> | – | Social-HM3D | 免训练 | – | 38.91 | 38.91 | 90.55 | 47.52 | – |
| [Proximity-Aware](https://arxiv.org/abs/2409.13244) | 2023 | Social-HM3D | 训练 | – | 20.11 | 18.57 | **92.91** | **33.99** | – |
| [Falcon](https://arxiv.org/abs/2409.13244) | 2024 | Social-MP3D (zero-shot) | 训练 | – | **55.05** | **55.04** | 90.01 | 42.19 | – |
| [NavThinker](https://arxiv.org/abs/2603.15359) | 2026 | Social-MP3D (zero-shot) | 训练 | – | 47.33 | 41.71 | **93.68** | 37.67 | – |
| [A*](https://arxiv.org/abs/2409.13244) | – | Social-MP3D (zero-shot) | 免训练 | – | 43.85 | 43.85 | 86.74 | 57.94 | – |
| [ORCA](https://arxiv.org/abs/2409.13244) <span class="lb-flag">已知行人位置与速度</span> | – | Social-MP3D (zero-shot) | 免训练 | – | 40.38 | 40.38 | 91.76 | 47.16 | – |
| [Proximity-Aware](https://arxiv.org/abs/2409.13244) | 2023 | Social-MP3D (zero-shot) | 训练 | – | 18.45 | 17.09 | 93.37 | **32.18** | – |
| [Proactive Risk Perception](https://arxiv.org/abs/2510.07871) | 2025 | RoboSense 2025 (private test) | 训练 | – | **65.60** | **59.58** | 86.08 | **33.00** | – |
| [Falcon](https://arxiv.org/abs/2409.13244) | 2024 | RoboSense 2025 (private test) | 训练 | – | 54.00 | 49.97 | **86.30** | 39.20 | – |

注：Social-HM3D 与 Social-MP3D 两组取 Falcon 与 NavThinker 各自论文的报告值，A*、ORCA、Proximity-Aware 取 Falcon 原文（PSC 阈值 1.0 m）。NavThinker 论文重跑的 Falcon 为 Social-HM3D SR 56.26 / Social-MP3D 51.67，与 Falcon 原文的 55.15 / 55.05 不同，跨论文比较只作参考；在 Social-MP3D 上 NavThinker 的 SR、SPL 低于 Falcon，PSC 与 H-Coll 更好。ORCA 在评测时能直接拿到行人的位置与速度，标为灰色。RoboSense 2025 一组来自 IROS 2025 RoboSense 挑战赛社交导航赛道的私有测试集（约 500 回合，成功为到达终点 1.0 m 内，PSC 阈值 0.5 m），口径与前两组不同；Proactive Risk Perception 为该赛道第 2 名的技术报告，第 1 名队伍（Are Ivan，SR 66.00 / SPL 59.77 / PSC 86.29 / H-Coll 32.40）没有公开论文，未单列。NavThinker 另报告了多机器人设置（SR 30.04），不并入本表。

<!-- /leaderboard:social-nav -->

## 2.8 离散长路线与多语言导航
{: id="discrete-routes"}

### ⑭ R4R · Val Unseen
{: id="r4r"}

<!-- leaderboard:r4r generated from _data/leaderboards/r4r.json by scripts/leaderboards.py; do not edit -->

在未见环境的离散导航图上跟随长指令。SR 只看是否到达，CLS 考察路线覆盖和长度，nDTW 衡量轨迹顺序与参考路径的吻合度，SDTW 只给成功轨迹计分。

| 模型 | 范式 | SR ↑ | CLS ↑ | nDTW ↑ | SDTW ↑ | NE ↓ |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|
| [HAMT](https://arxiv.org/pdf/2110.13309) | 训练 | **44.6** | **57.7** | **50.3** | 31.8 | **6.09** |
| [RecBERT](https://arxiv.org/pdf/2110.13309) | 训练 | 43.6 | 51.4 | 45.1 | 29.9 | 6.67 |
| [RelGraph](https://arxiv.org/pdf/2110.13309) | 训练 | 36 | 41 | 47 | **34** | 7.43 |
| [EGP](https://arxiv.org/pdf/2110.13309) | 训练 | 30.2 | 44.4 | 37.4 | 17.5 | 8.0 |
| [RCM](https://arxiv.org/pdf/2110.13309) | 训练 | 29 | 35 | 30 | 13 | – |
| [PTA](https://arxiv.org/pdf/2110.13309) | 训练 | 24 | 37 | 32 | 10 | 8.25 |
| [SF](https://arxiv.org/pdf/2110.13309) | 训练 | 24 | 30 | – | – | 8.47 |

[来源：论文表 6](https://arxiv.org/pdf/2110.13309)。NE 以米计，其余指标按百分制列出。RecBERT 为 HAMT 作者复现。RelGraph 的 SR 低于 RecBERT，但 SDTW 更高。

<!-- /leaderboard:r4r -->

### ⑮ RxR · Test
{: id="rxr"}

<!-- leaderboard:rxr generated from _data/leaderboards/rxr.json by scripts/leaderboards.py; do not edit -->

RxR 测试集覆盖英语、印地语和泰卢固语。这里评测离散图上的路线选择，连续动作结果见 [② RxR-CE](/VLN-Leaderboard/#rxr-ce)。

| 模型 | 范式 | SR ↑ | SPL ↑ | nDTW ↑ | SDTW ↑ |
|:-----|:----:|:----:|:----:|:----:|:----:|
| [Multilingual HAMT](https://arxiv.org/pdf/2110.13309) | 训练 | **53.12** | **46.62** | **59.94** | **45.19** |
| [CLEAR-CLIP](https://arxiv.org/pdf/2110.13309) | 训练 | 40.29 | 36.57 | 53.69 | 34.86 |
| [CLIP-ViL](https://arxiv.org/pdf/2110.13309) | 训练 | 38.34 | 35.17 | 51.10 | 32.42 |
| [Monolingual Baseline](https://arxiv.org/pdf/2110.13309) | 训练 | 25.40 | 22.59 | 41.05 | 20.59 |
| [Multilingual Baseline](https://arxiv.org/pdf/2110.13309) | 训练 | 20.98 | 18.55 | 41.05 | 20.59 |

[来源：论文表 12](https://arxiv.org/pdf/2110.13309)。采用测试集汇总成绩，均为百分制。可对照 SR 与 nDTW，区分到达终点与沿指定路线行走。

<!-- /leaderboard:rxr -->

## 2.9 对话与需求导向导航
{: id="dialog-and-demand"}

### ⑯ CVDN · Test Unseen
{: id="cvdn"}

<!-- leaderboard:cvdn generated from _data/leaderboards/cvdn.json by scripts/leaderboards.py; do not edit -->

根据对话历史继续寻找目标。GP（Goal Progress，米）为起点到目标的距离减去停止时到目标的距离，越大越好。

| 模型 | 范式 | GP ↑ |
|:-----|:----:|:----:|
| [HAMT](https://arxiv.org/pdf/2110.13309) | 训练 | **5.58** |
| [MT-RCM+EnvAg](https://arxiv.org/pdf/2110.13309) | 训练 | 3.91 |
| [VISITRON](https://arxiv.org/pdf/2110.13309) | 训练 | 3.11 |
| [PREVALENT](https://arxiv.org/pdf/2110.13309) | 训练 | 2.44 |

[来源：论文表 8](https://arxiv.org/pdf/2110.13309)。仅取未见测试集。GP 为平均距离变化，不能换算成成功率。

<!-- /leaderboard:cvdn -->

### ⑰ DDN · Unseen Scene / Unseen Ins.
{: id="ddn"}

<!-- leaderboard:ddn generated from _data/leaderboards/ddn.json by scripts/leaderboards.py; do not edit -->

智能体要从需求推断合适的物体，再走近并选中它。NSR 为导航成功率，NSPL 按路径长度加权，SSR 为选物成功率。

| 模型 | 范式 | NSR ↑ | NSPL ↑ | SSR ↑ |
|:-----|:----:|:----:|:----:|:----:|
| [Find What You Want](https://arxiv.org/pdf/2309.08138) | 训练 | **16.1** | **8.4** | **6.0** |
| [VTN-CLIP-demand](https://arxiv.org/pdf/2309.08138) | 训练 | 9.3 | 3.9 | 4.0 |
| [VTN-demand](https://arxiv.org/pdf/2309.08138) | 训练 | 6.6 | 4.0 | 3.3 |

[来源：论文表 1](https://arxiv.org/pdf/2309.08138)。取 ProcTHOR 未见场景、未见指令一列的均值（%）。Find What You Want 对应原表 Ours，标准差见原文。

<!-- /leaderboard:ddn -->

## 2.10 空中导航的未见场景评测
{: id="aerial-unseen"}

### ⑱ AerialVLN / AerialVLN-S · Test Unseen
{: id="aerialvln"}

<!-- leaderboard:aerialvln generated from _data/leaderboards/aerialvln.json by scripts/leaderboards.py; do not edit -->

无人机按指令飞行。标准版包含 25 个场景，小场景版 AerialVLN-S 包含 17 个场景，平均路径更短。两组分别排名。

| 模型 | 基准 | 范式 | SR ↑ | OSR ↑ | SDTW ↑ | NE ↓ |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|
| [CMA](https://arxiv.org/pdf/2308.06735) | AerialVLN | 训练 | **1.6** | 4.1 | **0.5** | **358.6** |
| [Seq2Seq](https://arxiv.org/pdf/2308.06735) | AerialVLN | 训练 | 1.0 | **4.9** | 0.3 | 558.8 |
| [LAG](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | 训练 | **4.5** | 11.6 | 1.3 | 128.3 |
| [CMA-DA](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | 训练 | 4.3 | **14.8** | 1.2 | **125.4** |
| [CMA](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | 训练 | 3.9 | 13.1 | **1.4** | 178.5 |
| [Seq2Seq-DA](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | 训练 | 3.5 | 9.5 | 0.6 | 140.2 |
| [Seq2Seq](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | 训练 | 2.2 | 9.4 | 0.7 | 214.6 |
| [LingUNet](https://arxiv.org/pdf/2308.06735) | AerialVLN-S | 训练 | 0.1 | 3.1 | 0.1 | 399.8 |

[来源：论文表 4](https://arxiv.org/pdf/2308.06735)。均取未见测试集。NE 以米计，SR、OSR 和 SDTW 以百分比计。原表只在小场景版报告 LAG。

<!-- /leaderboard:aerialvln -->

### ⑲ OpenFly · Test Unseen
{: id="openfly"}

<!-- leaderboard:openfly generated from _data/leaderboards/openfly.json by scripts/leaderboards.py; do not edit -->

比较不同方法在未见飞行场景中的泛化表现。OSR 衡量途中是否曾进入成功范围，SR 要求在范围内停止。

| 模型 | 范式 | SR ↑ | SPL ↑ | OSR ↑ | NE ↓ |
|:-----|:----:|:----:|:----:|:----:|:----:|
| [OpenFly-Agent](https://arxiv.org/pdf/2502.18041) | 训练 | **22.6** | **19.1** | **56.2** | **154** |
| [NaVILA](https://arxiv.org/pdf/2502.18041) | 训练 | 14.7 | 9.6 | 42.1 | 202 |
| [NaVid](https://arxiv.org/pdf/2502.18041) | 训练 | 10.8 | 5.0 | 27.2 | 210 |
| [See-Point-Fly](https://arxiv.org/pdf/2502.18041) | 训练 | 8.2 | 6.3 | 12.7 | 191 |
| [AerialVLN](https://arxiv.org/pdf/2502.18041) | 训练 | 7.3 | 4.4 | 28.1 | 214 |
| [CMA](https://arxiv.org/pdf/2502.18041) | 训练 | 4.6 | 2.1 | 24.4 | 217 |
| [Seq2Seq](https://arxiv.org/pdf/2502.18041) | 训练 | 2.1 | 1.1 | 20.6 | 229 |

[来源：论文表 2](https://arxiv.org/pdf/2502.18041)。取 OpenFly 论文在本数据集上重新训练的结果，NE 以米计，其余为百分比。AerialVLN 在这里是方法名。

<!-- /leaderboard:openfly -->

## 2.11 多模态终身导航
{: id="lifelong-navigation"}

### ⑳ GOAT-Bench
{: id="goat-bench"}

<!-- leaderboard:goat-bench generated from _data/leaderboards/goat-bench.json by scripts/leaderboards.py; do not edit -->

每个回合依次给出 5–10 个目标，提示可以是物体类别、文字描述或参考图像。子任务之间场景不重置，智能体可以复用之前探索过的路线。每个子任务最多 500 步，在目标 1 米内停下算成功。SR 是子任务成功率，SPL 再按路径长度加权，两列均为百分比。

| 模型 | 年份 | 评测设置 | 范式 | 基模 | SR ↑ | SPL ↑ | 开源 |
|:-----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| [GSMem (单目)](/Agentic-Navigation-Papers/#gsmem) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2026 | Val Unseen | 免训练 | GPT-4o | **67.2** | **46.9** | 否 |
| [3D-Mem](https://arxiv.org/html/2411.17735v5) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> | 2025 | Val Unseen | 免训练 | GPT-4o | 62.9 | 44.7 | [是](https://github.com/UMass-Embodied-AGI/3D-Mem) |
| [EvoMemNav (单目)](/Agentic-Navigation-Papers/#evomemnav) | 2026 | Val Unseen | 免训练 | Qwen3-VL-8B | 59.6 | 38.9 | 否 |
| [GOAT-GTSem](https://arxiv.org/html/2404.06609v1) <span class="lb-flag">真实语义标注</span> | 2024 | Val Unseen | 免训练 | – | 54.3 | 41.0 | – |
| [MTU3D](https://buzz-beater.github.io/assets/publications/2025_mtu3d_iccv/paper.pdf#page=7) | 2025 | Val Unseen | 训练 | – | 47.2 | 27.7 | [是](https://github.com/MTU3D/MTU3D) |
| [SenseAct-NN Skill Chain](https://arxiv.org/html/2404.06609v1) | 2024 | Val Unseen | 训练 | – | 29.5 | 11.3 | [是](https://github.com/Ram81/goat-bench) |
| [Modular GOAT](https://arxiv.org/html/2404.06609v1) | 2024 | Val Unseen | 免训练 | – | 24.9 | 17.2 | – |
| [Modular CLIP on Wheels](https://arxiv.org/html/2404.06609v1) | 2024 | Val Unseen | 免训练 | – | 16.1 | 10.4 | – |
| [SenseAct-NN Monolithic](https://arxiv.org/html/2404.06609v1) | 2024 | Val Unseen | 训练 | – | 12.3 | 6.8 | [是](https://github.com/Ram81/goat-bench) |
| [GOAT-GTSem](https://arxiv.org/html/2404.06609v1) <span class="lb-flag">真实语义标注</span> | 2024 | Val Seen | 免训练 | – | 56.7 | 40.3 | – |
| [MTU3D](https://buzz-beater.github.io/assets/publications/2025_mtu3d_iccv/paper.pdf#page=7) | 2025 | Val Seen | 训练 | – | **52.2** | **30.5** | [是](https://github.com/MTU3D/MTU3D) |
| [SenseAct-NN Skill Chain](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen | 训练 | – | 29.2 | 12.8 | [是](https://github.com/Ram81/goat-bench) |
| [Modular GOAT](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen | 免训练 | – | 26.3 | 17.5 | – |
| [SenseAct-NN Monolithic](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen | 训练 | – | 16.8 | 9.4 | [是](https://github.com/Ram81/goat-bench) |
| [Modular CLIP on Wheels](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen | 免训练 | – | 14.8 | 8.71 | – |
| [GOAT-GTSem](https://arxiv.org/html/2404.06609v1) <span class="lb-flag">真实语义标注</span> | 2024 | Val Seen Synonyms | 免训练 | – | 58.4 | 43.5 | – |
| [MTU3D](https://buzz-beater.github.io/assets/publications/2025_mtu3d_iccv/paper.pdf#page=7) | 2025 | Val Seen Synonyms | 训练 | – | **48.4** | **30.3** | [是](https://github.com/MTU3D/MTU3D) |
| [SenseAct-NN Skill Chain](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen Synonyms | 训练 | – | 38.2 | 15.2 | [是](https://github.com/Ram81/goat-bench) |
| [Modular GOAT](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen Synonyms | 免训练 | – | 33.8 | 24.4 | – |
| [Modular CLIP on Wheels](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen Synonyms | 免训练 | – | 18.5 | 11.5 | – |
| [SenseAct-NN Monolithic](https://arxiv.org/html/2404.06609v1) | 2024 | Val Seen Synonyms | 训练 | – | 18.5 | 10.1 | [是](https://github.com/Ram81/goat-bench) |
| [ATHENA](/Agentic-Navigation-Papers/#athena) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">抽样</span> | 2026 | Val Unseen · 278 个子任务 | 免训练 | GPT-6-Astra | 73.0 | 54.4 | – |
| [HSGNav (单目)](/Agentic-Navigation-Papers/#hsgnav) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">抽样</span> | 2026 | Val Unseen · 278 个子任务 | 免训练 | GPT-4o | 71.2 | 50.3 | 否 |
| [3D-Mem](https://arxiv.org/html/2411.17735v5) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">抽样</span> | 2025 | Val Unseen · 278 个子任务 | 免训练 | GPT-4o | 69.1 | 48.9 | [是](https://github.com/UMass-Embodied-AGI/3D-Mem) |
| [CGFM-Nav](/Agentic-Navigation-Papers/#cgfm-nav) <span class="lb-flag">抽样</span> | 2026 | Val Unseen · 278 个子任务 | 免训练 | Qwen3-VL-8B | 63.0 | 39.6 | – |
| [EvoLife (四视角)](/Agentic-Navigation-Papers/#evolife) <span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span> <span class="lb-flag">50 条序列、特权向导</span> | 2026 | 其他协议 | 免训练 | GPT-6 Astra (ultra) | 99.3 | 81.9 | – |
| [LoopNav](/VLN-Papers-Extended/#loopnav) <span class="lb-flag">论文评测划分</span> | 2026 | 其他协议 | 免训练 | Qwen3-8B | 83.0 | 45.7 | – |

速览只取 **Val Unseen 全量**（36 个场景，每个场景 10 个回合）。三个验证划分按目标类别区分，Val Seen 使用已见类别，Val Seen Synonyms 使用已见类别的同义词，Val Unseen 使用未见类别。灰色行只供参考，含使用真实语义标注的 GOAT-GTSem、每个场景只测 1 个回合的 278 子任务子集，以及其他单独协议。

[3D-Mem 附录](https://arxiv.org/html/2411.17735v5) 同时报出全量与子集成绩，子集 SR 比全量高 6.2 个百分点。[HSGNav §4.1.1](https://arxiv.org/pdf/2611.10547) 也只测了 278 个子任务。各论文抽到的回合未必一致。ATHENA 的 73.0% 是子任务成功率，完整回合成功率为 25.0%。

三个验证划分的基线见 [GOAT-Bench 表 2](https://arxiv.org/html/2404.06609v1) 和 [MTU3D 表 5](https://buzz-beater.github.io/assets/publications/2025_mtu3d_iccv/paper.pdf#page=7)。全量结果另见 [GSMem 表 2](https://arxiv.org/pdf/2603.19137) 与 [EvoMemNav 表 1](https://arxiv.org/pdf/2606.03509)。

<!-- /leaderboard:goat-bench -->

# 3. 跨基准对照
{: id="cross-benchmark"}

同一方法在四个常用基准上的 SR。只取非灰色行，模型名（含输入配置）与基模都相同才算同一方法，至少出现在两个基准上的方法才列入；同一基准有多行时取最高值。按覆盖基准数、再按最高 SR 排序。各列基准难度不同，只适合看同一方法在不同任务上的强弱分布，不适合把不同列的数字放在一起比较。

<!-- leaderboard:cross generated from _data/leaderboards/*.json by scripts/leaderboards.py; do not edit -->

| 方法 | 基模 | R2R-CE SR | RxR-CE SR | ObjectNav HM3D-v2 SR | HM3D-OVON SR |
|:-----|:----:|:----:|:----:|:----:|:----:|
| [LightNav-0 (单目)](/VLN-Papers/#lightnav-0) | Qwen3-VL-4B | 68.5 | 73.6 | 77.2 | 47.0 |
| [Qwen-RobotNav (单目)](/VLN-Papers/#qwen-robotnav) | Qwen3-VL-8B | 65.7 | 73.4 | 71.2 | 51.2 |
| [Qwen-RobotNav (单目)](/VLN-Papers/#qwen-robotnav) | Qwen3-VL-4B | 66.9 | – | 75.6 | 53.1 |
| [OmniNav (多目)](/VLN-Papers/#omninav) | Qwen2.5-VL-3B | 69.5 | 73.6 | – | 59.2 |
| [AstraNav-World (多目)](/VLN-Papers/#astranav-world) | Qwen2.5-VL-3B | 67.9 | 72.9 | – | 45.7 |
| [NavFoM (多目)](/VLN-Papers/#navfom) | Qwen2-7B | 61.7 | 64.4 | – | 45.2 |
| [JanusVLN (单目)](/VLN-Papers/#janusvln) | Janus-Pro-7B | 60.5 | 56.2 | – | 44.9 |
| [NavGPT-3 (四视角 · Astra)](/Agentic-Navigation-Papers/#navgpt-3) | GPT-6-Astra/Qwen3-VL-8B | 81.51 | 90.43 | – | – |
| [NavBrain-VLN (全景)](/VLN-Papers/#navbrain-vln) | Qwen3.5-9B | 82.5 | 87.7 | – | – |
| [Navigent (多目)](/Agentic-Navigation-Papers/#navigent) | GPT-6 | 84.0 | 86.0 | – | – |
| [Hydra-Nav (单目)](/VLN-Papers-Extended/#hydra-nav) | Qwen2.5-VL-7B | – | – | 84.8 | 66.3 |
| [AECNav (单目)](/VLN-Papers-Extended/#aecnav) | DeepSeek-V4-Flash | – | – | 84.7 | 57.3 |
| [VLingNav (单目)](/VLN-Papers/#vlingnav) | LLaVA-Video-7B | – | – | 83.0 | 50.1 |
| [NavBrain-VLN (单目)](/VLN-Papers/#navbrain-vln) | Qwen3.5-9B | 79.5 | 82.2 | – | – |
| [SysNav (单目)](/Agentic-Navigation-Papers/#sysnav) | Gemini-2.5-Flash | – | – | 80.8 | 54.9 |
| [SimpleVLN (单目)](/VLN-Papers/#simplevln) | Qwen3.5-9B | 76.7 | 80.1 | – | – |
| [NavGPT VLA 8B (四视角)](/Agentic-Navigation-Papers/#navgpt-3) | Qwen3-VL-8B | 74.51 | 78.19 | – | – |
| [Robostral Navigate (单目)](/VLN-Papers/#robostral-navigate) | Mistral-8B | 77.4 | 75.1 | – | – |
| [Qwen-RobotNav (全景)](/VLN-Papers/#qwen-robotnav) | Qwen3-VL-8B | 72.1 | 76.5 | – | – |
| [HarnessVLN (单目)](/Agentic-Navigation-Papers/#harnessvln) | GPT-5.6-luna | – | – | 76.0 | 59.3 |
| [Efficient-VLN (单目)](/VLN-Papers/#efficient-vln) | Qwen3-VL-8B | 73.2 | 75.6 | – | – |
| [GroundingVLN (三相机)](/VLN-Papers/#groundingvln) | Qwen3.5-4B | 69.9 | 75.1 | – | – |
| [ABot-N1 (三相机)](/VLN-Papers/#abot-n1) | Qwen-3.5-4B + 2B | 70.9 | 73.9 | – | – |
| [RSI-Nav (单目)](/VLN-Papers/#rsi-nav) | Qwen3.5-9B | 68.6 | 72.4 | – | – |
| [Image2Nav (180° FOV)](/VLN-Papers/#image2sim) | Qwen3-VL-4B | 70.3 | 70.7 | – | – |
| [AgentVLN (单目)](/Agentic-Navigation-Papers/#agentvln) | Qwen2.5-VL-3B | 67.2 | 69.5 | – | – |
| [CorrectNav (单目)](/VLN-Papers/#correctnav) | – | 65.1 | 69.3 | – | – |
| [AwareVLN (单目)](/VLN-Papers/#awarevln) | Vicuna-7B | 65.4 | 67.6 | – | – |
| [SeekVLN (单目，按需三视角)](/VLN-Papers/#seekvln) | Aux-Think / NVILA-lite-8B | 67.5 | 59.7 | – | – |
| [SEDualVLN (单目)](/VLN-Papers/#sedualvln) | LLaVA-Video-7B | 67.3 | 63.9 | – | – |
| [TAMP-Nav (多目)](/VLN-Papers/#tamp-nav) | Qwen2.5-VL-7B | 66.2 | 65.7 | – | – |
| [ReflectVLN (单目)](/Agentic-Navigation-Papers/#reflectvln) | Qwen2.5-VL-3B | 62.8 | 66.0 | – | – |
| [Dual-Anchoring (单目)](/VLN-Papers/#dual-anchoring) | LLaVA-Video-7B | 65.6 | 61.7 | – | – |
| [DualVLN (单目)](/VLN-Papers/#dualvln) | Qwen2.5-VL-7B | 64.3 | 61.4 | – | – |
| [NaviWAM (单目)](/VLN-Papers/#naviwam) | Qwen3-VL-4B | 59.8 | 63.6 | – | – |
| [GA-VLN (单目)](/VLN-Papers/#ga-vln) | LLaVA-Video-7B | 61.0 | 55.4 | – | – |
| [HarnessVLN (单目)](/Agentic-Navigation-Papers/#harnessvln) | GPT-5.5 | 60.8 | 53.9 | – | – |
| [Canvas-VLN (双视角)](/VLN-Papers/#canvas-vln) | Qwen3-VL-8B | 53.83 | 60.56 | – | – |
| [RynnBrain-Nav (单目)](/VLN-Papers/#rynnbrain) | – | 58.6 | 56.1 | – | – |
| [DGNav (全景)](/VLN-Papers/#dgnav) | – | 58.56 | 53.78 | – | – |
| [StreamVLN (单目)](/VLN-Papers/#streamvln) | LLaVA-Video-7B | 56.4 | 54.4 | – | – |
| [DecoVLN (单目)](/VLN-Papers/#decovln) | LLaVA-Video-7B | 56.3 | 54.2 | – | – |
| [Goal2Pixel (单目)](/VLN-Papers/#goal2pixel) | LLaVA-1.5-7B | 54.1 | 43.8 | – | – |
| [HSGM (单目)](/VLN-Papers/#hsgm) | GPT-5 | 47.9 | 41.8 | – | – |
| [SparseNav (单目)](/Agentic-Navigation-Papers/#sparsenav) | GPT-5 | 42.8 | 40.7 | – | – |
| [MapNav (单目)](/VLN-Papers/#mapnav) | LLaVA-Onevision-7B | 39.7 | 32.6 | – | – |
| [NaVid (单目)](/VLN-Papers/#navid) | – | 37.4 | 23.8 | – | – |
| [VLN-R1 (单目)](/VLN-Papers/#vln-r1) | Qwen2-VL-7B | 30.2 | 22.7 | – | – |
| [VLN-R1 (单目)](/VLN-Papers/#vln-r1) | Qwen2-VL-2B | 25.6 | 20.7 | – | – |

<!-- /leaderboard:cross -->

# 4. 读表说明
{: id="how-to-read"}

- **不同基准不可直接混比。** ①② 是连续环境，机器人以第一视角逐步控制；③ 是离散导航图上的全景决策；④–⑧ 只给目标（物体类别、目标图像或坐标），不给路线描述；⑨ 是连续环境中的长程多阶段指令；⑩ 把 R2R 指令放进带运动控制器的物理仿真，与 ① 不可混比；⑪ 是跟随移动行人的视觉追踪，SR 的含义也不同；⑫ 是无人机在三维空间里的飞行导航，NE 以米计、尺度远大于地面任务；⑬ 在点目标导航之外还要避让行人，另看个人空间与碰撞。各表的任务定义、传感器设定与成功判定都不同，SR 不能跨表比较。带「基准」或「评测设置」列的表再按该列分组，组间以粗线分隔，只在组内比较。
- **范式。** **训练**指在导航数据上训练或微调过模型，含跨任务零样本迁移的导航基础模型；**免训练**指不训练任何导航模型，由现成的大模型、检测分割模型与规则 / 规划模块组合而成。调用现成的点目标低层控制器不影响归类。
- **闭源 API 角标**标出推理时调用 GPT / Gemini / Claude 等闭源大模型 API 的方法，与范式是两回事：训练过的模型也可能在推理时调用（如 NavGPT-3 的 Planner、SuperNav-Learned），只在构造训练数据或离线预处理时用到大模型的不算（如 AECNav 用 DeepSeek 离线生成干扰类别）。图视图中条的颜色按是否调用闭源 API 区分。
- **灰色行**是非标准口径，例如只评测了验证集子集、带特权信息的向导或与原协议不同的成功判定，原因写在模型名后的灰色标签里。灰色行不参与加粗和名次，与全量行的高低只作参考。EvoLife 的灰色行使用抽样任务和具有目标、路线特权信息的向导，属于辅助导航。
- **加粗**为同一基准（或评测设置）内非灰色行的最优值，并列都加粗；只有一行的分组不加粗，越大越好的指标全为 0 时也不加粗。
- **筛选与图视图。** 表格上方的筛选栏可按范式、推理方式、输入配置、是否开源筛选，也可以隐藏灰色行；行数较多的表默认显示条形图，可切换回表格。

# 5. 未收录的评测
{: id="not-included"}

- **真实世界、自建或非标准基准**：如 Open-Nav、SparseVideoNav、CausalNav、VL-Nav，结果写在各自的精读章节里。只有一篇论文报告的自建基准例外，统一放在表 ⑧。
- **非导航指标的任务**：运动控制、操作与生成类工作（Skill-Nav、RoboClaw、ABot-Claw 等），以及不报告导航指标的基础性工作。
- **户外导航**：街景、人行道与野外步道的评测协议差别很大，不合并成排行榜，按各自协议记录在[户外导航篇](/VLN-Papers-Outdoor/)。
- **以 Agent 系统为重点的论文**：精读在 [Agentic 导航篇](/Agentic-Navigation-Papers/)，只要在标准基准上报告了成绩，就照常列入上面的表格。

<script src="/assets/js/leaderboard.js?v={{ site.time | date: '%Y%m%d%H%M%S' }}"></script>
