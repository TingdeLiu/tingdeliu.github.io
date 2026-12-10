# Robot-Use Agent（RUA）综述资料清单

> 收集日期：2026-12-09。所有 arXiv 条目已通过 export.arxiv.org API 核对编号、标题与摘要；数字均出自论文摘要的自报结果，写正文前需回原文复核实验口径。

## 0. 术语

- 正确全称是 **Robot-Use Agent**（不是 Robot User Agent），类比 Computer-Use Agent（CUA）：通用多模态大模型不做机器人专项训练，通过 harness 读相机图像与状态、调用感知/运动工具或写代码，像操作电脑一样操作机器人。
- 概念源头：Phillip Isola 的随笔 [Robot-Use Agents](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html)（2026-09-07），把机器人当作 LLM 可调用的工具。
- 引爆点：GPT-6 Astra 发布后，多家 harness 在 RoboDojo 等基准上快速追平甚至超过 VLA/WAM（见 Envisioning Agentic Robotics 的叙述）。
- 相邻叫法：Agentic Robotics / Agentic Robots、Frontier-Model-as-Policy、Embodied System 2、Robot Coding Agent。

## 1. 与本博客已有内容的重叠

| 已有 | 位置 | 处理建议 |
|---|---|---|
| uni-robot-agent（2611.01560） | `/Embodied-Agent-Papers/` 第 20 节 | 综述里引用并链过去，不重写 |
| GPT-6-Astra-JRT（2610.22471） | 同上第 16 节 | 同上 |
| Agentic Robots 综述（2610.20442） | 同上第 14 节 | 同上；它是最接近的已有综述，RUA 综述要讲清差异 |
| RoboDojo 介绍 | `/VLA-Survey/` 基准一节 | 引用 |
| Code as Policies 等前史 | `/AI-Agent-Survey/` | 作为 RUA 的前身引用 |

## 2. 论文按主题分组（25 篇，均已核实）

### A. 立场 / 综述 / 范式定义

| arXiv | 标题 | 要点 |
|---|---|---|
| 2611.18359 | Envisioning Agentic Robotics: A New Era of Robotic Systems（Grid Robotics） | 提出 Embodied System 2 = 基础模型 + embodied harness；给出模型能力 + 闭环系统两层评测框架与路线图 |
| 2610.20442 | Towards Agentic Robots: Model, Data, Environment, and Harness | 17 类、四域（Model/Data/Environment/Harness）的综述（博客已收） |
| 2611.39809 | Self-Improving Embodied Agents: Making the Leap from Virtual to Real Worlds | EVA 框架：虚拟→真实的递归自我改进路线综述 |
| 2611.37509 | How Much Has Embodied AI Progressed? Meta-Analysis … VLA, WAM, and LLM Agents | 44 个策略统一到 Elo 尺度；能力约 8.5 个月翻倍，2026-06 后最强策略提速约 10 倍；预测 2027-09 前后 RoboDojo 饱和 |

### B. Harness 设计：从厚到薄

| arXiv | 标题 | 要点 |
|---|---|---|
| 2607.11119 | VIA: Visual Interface Agent for Robot Control（Stanford，Bohg/Sadigh） | 把机器人控制改写成"操作可视化界面"的 CUA 任务；零样本，含真实移动操作 |
| 2610.02459 | OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies | 零抽象：Claude Code 只拿 ROS 2 终端；CaP-Bench 99.0%、LIBERO-PRO 87.0%；涌现出自写感知与闭环控制程序 |
| 2610.14018 | RoboHarness: Minimal Coding Harness, General Robot Agents | 极简 coding harness，跨本体轨迹可汇聚训练 |
| 2610.23479 | HexaShell: A Universal Harness for Robot Coding Agents | 14 个通用工具 + SAM 3；无任务输入 RoboDojo 69.9%，加 skill 85.0%；真机 76/90 |
| 2611.01112 | Auriga Technical Report | 指出 RoboDojo 上"规划—执行鸿沟"（去掉执行后 22.5%→76.2%），弥合 68.3%；轨迹预览 + 执行期容差检查 |
| 2609.29389 | Robo-Harness K1: Perception Augmentation | 感知即工具；LIBERO-PRO 上 Gemini 3.7 Flash 16.7%→71.7%、GPT-6 Astra 63.3%→93.3% |
| 2610.01939 | Fewer Tokens, Better Action（PyRUA-Lean） | 代码单元本地重试，token 减 65%；RoboDojo 51.6%；附 4B GRPO 模型 |

### C. Harness 消融 / 设计规律

| arXiv | 标题 | 要点 |
|---|---|---|
| 2611.16009 | JustRUA: A Controlled Study of GPT-6 Robot-Use Agents | 拆解 harness、动作接口、经验复用、场景几何；精简 harness RoboDojo 29.7→50.3；几何信息收益最大 |
| 2611.31201 | Embo-Harness | 四组件六条发现；RoboLab-120 83.3%；模型更依赖空间目标估计而非低层轨迹生成 |
| 2611.34778 | Toward Agentic Robotics: Large-Scale Study of Harness Design | 47 万次 rollout、8 基准、6 VLM、15 个 VLA/WAM；VLM+VLA 混合 X-Harness 最高 +42.8 |
| 2611.31115 | RUIBench: What Makes a Good Robot-Use Interface? | 只换接口，前沿模型 45%→81%、4B 模型 13%→47%；发现"验证鸿沟"（宣称成功但实际失败） |

### D. 开源模型与后训练（让 RUA 摆脱闭源模型）

| arXiv | 标题 | 要点 |
|---|---|---|
| 2611.01560 | Democratizing RUA（uni-robot-agent） | 开源模型统一 harness，Qwen3.8-Flash-Next RoboDojo 31.39（博客已收） |
| 2611.18562 | Training Reasoning Models in Simulation to Natively Use Real Robots（PEAR / RURL） | 27B 开源推理模型纯仿真 RL、无 harness、无示范；真机双臂 60%；LIBERO 1.6%→74.4%；通用能力不降 |
| 2612.06021 | Fast-RUA: Post-Training a Real-Time Robot-Use Agent | 3D 感知工具 + 简洁推理 SFT + RL，单次工具调用 <1 秒；LIBERO 88.76% |
| 2610.40799 | CaPtain: Post-Training Open RUAs with a Physics Critic | 物理 critic 做逐请求信用分配；Qwen3.5-4B → LIBERO 73.8%、LIBERO-PRO 78.5% |
| 2611.26196 | EmbodyAgent: Distillation, SFT, and RL | 黑盒蒸馏 + SFT + GRPO；9B 0/100→84/100；指出可执行代码 RL 的运行时错误自强化问题 |
| 2610.28589 | AgenticRoboRL | 跨 harness 的规划器后训练；9B 18.1%→71.0%（LIBERO-PRO） |

### E. 基准与评测

| arXiv | 标题 | 要点 |
|---|---|---|
| 2607.04434 | RoboDojo | 42 仿真 + 18 真机任务，五维能力；当前 RUA 的主战场 |
| 2610.10409 | RobotWorld | 84 任务，覆盖操作、移动操作、腿足、驾驶、飞行；分析能力"能做但拼不起来" |
| 2610.27039 | Embodied Playground | 410 个长程任务环境，EP-100 等子集 |
| 2610.00854 | Embodied Agent Arena | 10 个 VLM、五领域 1000 例 + GeoProbe；闭源全面领先 |

## 3. 开源代码 / 社区

- [hud-evals/rua](https://github.com/hud-evals/rua) 与 [HUD 发布博客](https://rua.hud.ai/blog/launch)：仿真机器人上的 RUA 框架与运行记录
- [Hebbian-Robotics/rua](https://github.com/Hebbian-Robotics/rua)：SO-101 机械臂 RUA SDK；与 Google DeepMind 在新加坡办过 RUA 黑客松（来自 LinkedIn 帖，未独立核实）
- [AtharvaBhorpe/rua](https://github.com/AtharvaBhorpe/rua)：Claude Code 写 ROS 2 代码、MoveIt 2 先校验
- [terminalworld/OpenRUA](https://github.com/terminalworld/OpenRUA)、[Open-RUA/uni-robot-agent](https://github.com/Open-RUA/uni-robot-agent)、[Auriga](https://github.com/lose4578/Auriga)
- [kairunwen/Awesome-Robot-Use-Agent](https://github.com/kairunwen/Awesome-Robot-Use-Agent)：论文/博客/工具汇总，可作为查漏来源
- 未核实线索：Neso（4B/27B 开源 RUA，12 月列表提及）、"Embodied Agentic Harnesses for Physical Intelligence: A Survey"（仅见引用）、jetRUA

## 4. 评测口径注意事项

- RoboDojo 排行榜在 2026-11-14 起把部分 agent 条目标为不计排名：提示词里塞了任务专用攻略、checker 容差、固定目标坐标等。引用榜单数字要注明快照日期和是否合规。
- 同一模型换 harness 差几十分（JustRUA、RUIBench、X-Harness 都在证明这一点），比较"模型"时必须固定 harness。
- RoboDojo 的 Score 与 SR 是两个口径；高成功率常伴随极高 token 与时间成本（GPT-6-Astra-JRT 已有数据）。

## 5. 综述可能的骨架（供讨论）

1. 从 CUA 到 RUA：定义、与 VLA/WAM 的区别、Isola 的类比与前史（Code as Policies 等）
2. 系统构成：观测接口 × 动作接口（像素/工具/代码/ROS 原生）× 验证与恢复
3. Harness 谱系：厚 harness（Auriga、K1）↔ 薄 harness（OpenRUA、HexaShell、VIA）↔ 混合 VLM+VLA（X-Harness）
4. 设计规律：JustRUA、Embo-Harness、RUIBench、X-Harness 的共识与分歧
5. 开源化与后训练：SFT→RL、物理 critic、仿真 RL 迁移真机、实时性
6. 基准与评测：RoboDojo、RobotWorld、Embodied Playground、Arena；刷榜问题与 meta-analysis
7. 开放问题：延迟与成本、验证鸿沟、安全与不可逆动作、长期自主
