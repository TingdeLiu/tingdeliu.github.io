---
layout: post
title: "技术随笔：16G 显卡本地部署 Qwen4-35B-A3B，从安装到 100 万上下文"
date:   2026-12-06
tags: [Local LLM, Qwen4, MoE, Quantization, Long-Context, Strata]
categories: blog
comments: true
author: Tingde Liu
toc: true
excerpt: "一张 RTX 5060 Ti 16G、32G 内存的台式机，能把 35B 的 MoE 模型跑到每秒 160 多个 token，还能读完 100 万 token 并答对。这篇从零写起：怎么装、怎么启动，再到四个版本的对比和超长上下文实测，以及一个教训：内存被别的程序占着时，测出来的数字不可信。"
---

这周想在自己的台式机上跑一个能写代码、能读长文档的本地模型。机器是惠普 OMEN 16L：**RTX 5060 Ti 16G 显存、32G 内存、i7-14650HX**。模型选了 Qwen4-35B-A3B，主要用开源引擎 [Strata](https://github.com/Niko1221/Strata) 部署。

下面先写怎么从零装起来，照着做就能复现；再写我想弄清的三件事：同一个模型的不同版本差多少，复杂任务上靠不靠谱，上下文能开到多长。所有数字都在这台机器上跑出来。

<!-- more -->

* 目录
{:toc}

# 1. 为什么 16G 显存能跑 35B

Qwen4-35B-A3B 是 MoE 模型：总共 35B 参数，每层 256 个专家，每个 token 只激活其中 8 个，实际参与计算的大约 3B。原生上下文 1,048,576 token。

这意味着两件事：

- **算得快**：每个 token 只算 3B 参数，速度接近一个小模型。
- **放不下也能跑**：没被选中的专家不需要每次都在显卡上。引擎把常用的专家放在显存，其余放在内存，用到时再搬过去。

我前后试了四个版本：

| 版本 | 来源 | 怎么放 |
|---|---|---|
| Compact | Strata 自己的 `.strata` 格式，11.5 GB | 专家和主干整个放进显存 |
| UD-IQ3_XXS | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 动态量化，约 3 bit | 显存放约 7000 个常用专家，其余放内存 |
| UD-IQ4_XS | 同上，约 4 bit | 同上，多占约 2 GB 内存 |
| Basalt NVFP4 | 另一个引擎 Basalt 的 FP4 格式 | 显存加内存，内存不够时从 SSD 读 |

除了专家和主干，这个模型还有一张 11.5 GB 的 PLE 表（逐层的 n-gram 嵌入），在 16G 显卡上放在内存里，Compact 也不例外。后三个版本再加上放在内存里的专家，整机内存基本在 27 到 30 GB 之间。

# 2. 从零部署：照着做就能复现

这一节是我实际走过的步骤，命令都在这台机器上跑过。路径按我的目录写，换成你自己的就行。

## 2.1 准备

| 项目 | 我的环境 | 说明 |
|---|---|---|
| 系统 | Windows 11 | |
| 显卡驱动 | NVIDIA 610.88 | RTX 50 系要 CUDA 13 版的引擎，安装脚本会自己选 |
| Python | 3.11 | 只用来跑安装和服务脚本 |
| Git | 任意版本 | 拉源码 |
| 硬盘 | 留 60 GB 以上 | 以 IQ4_XS 为例：下载 32 GB，安装时还会生成约 22 GB 的整理文件 |

Strata 仓库说明里列出的、一键安装器公开支持的模型还没有 Qwen4，所以这里走源码里的安装脚本 `setup.py`。

## 2.2 拉源码，检查硬件

```powershell
git clone https://github.com/Niko1221/Strata.git
cd Strata\terminal
python -m venv .venv
.venv\Scripts\python.exe setup.py --check
```

`--check` 只检查硬件。我这台机器会报三条提醒，都不影响使用：

- **PCIe 只有 x8**：RTX 5060 Ti 本身就只接 8 条通道，正常。
- **RTX 50 系还没用这个模型跑过**：实际能跑，后面所有数字都是在这张卡上测的。
- **建议 64 GB 内存**：32 GB 能跑，但要关掉浏览器这类吃内存的程序，第 5 节会讲为什么。

## 2.3 下载模型（可以先用多线程下好）

IQ4_XS 需要两个文件，都来自 Unsloth 的仓库：

| 文件 | 大小 | 作用 |
|---|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20.5 GB | 模型主体 |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11.5 GB | PLE 表。三个量化版的第 2 个文件完全相同，所以只下一份，放在 UD-Q4_K_XL 目录下 |

`setup.py` 自己也会下载。但我这里从 Hugging Face 下载很慢，单个连接只有约 0.6 MB/s，32 GB 要下十几个小时。我改用 [aria2](https://github.com/aria2/aria2/releases)（一个命令行下载工具）开 16 个连接，速度到了 8 到 9 MB/s。

先写一个下载清单 `qwen4.aria2.txt`。地址里那串字符是仓库的版本号，和 Strata 安装脚本固定的版本一致，保证下到的文件能通过它的校验：

```text
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
  out=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
  out=Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
```

再下载到模型目录下的 `qwen4-35b-a3b` 文件夹，目录名不能改：

```powershell
aria2c -i qwen4.aria2.txt -d D:\AI-Models\models\qwen4-35b-a3b -x16 -s16 -k4M -j1 -c --file-allocation=none
```

中断了重新运行同一条命令就能接着下。网络本来就快的话，这一步可以跳过，直接进下一步。

## 2.4 安装：准备引擎和模型

```powershell
.venv\Scripts\python.exe setup.py --family qwen4-35b-a3b --model UD-IQ4_XS --vision no --models-dir D:/AI-Models/models --yes --no-start --no-browser
```

参数的意思：

- `--model`：选哪个版本。16G 显卡可选 `Compact`、`UD-IQ3_XXS`、`UD-IQ4_XS`；`UD-Q4_K_XL` 更大，`Balanced`、`Ultra` 是给 24G、32G 显卡的。
- `--vision no`：不装看图的模块。需要看图就去掉这个参数，会多下一个 0.9 GB 的文件。
- `--models-dir`：模型目录，脚本会在里面找 `qwen4-35b-a3b` 文件夹。
- `--yes --no-start --no-browser`：不逐项询问，装完不自动启动，也不打开网页。

它会按顺序做这几件事：

1. 下载对应显卡的引擎（我这里是 CUDA 13 版），放在 `%LOCALAPPDATA%\Strata\components` 下。
2. 检查模型文件。已经手动下好的文件，它会核对 SHA-256，对得上就不再下载。
3. 把模型主体整理成引擎能直接读的格式。IQ4_XS 会生成约 20 GB 的新文件，要几分钟。
4. 从 Qwen 官方仓库按需取出 MTP 层，生成用来加速的草稿模型。按 Strata 的估计，这一步要临时下载约 5 GB，用完就删。
5. 在 `terminal` 目录下写好配置 `strata-qwen4-35b-a3b-ud-iq4_xs.json` 和启动脚本 `run-qwen4-35b-a3b-ud-iq4_xs.bat`。

## 2.5 启动和验证

以后每次用，双击启动脚本，或者运行：

```powershell
.venv\Scripts\python.exe serve\server.py --engine strata --config strata-qwen4-35b-a3b-ud-iq4_xs.json --port 8080
```

看到这一行就是启动好了，我这里要 16 到 43 秒：

```text
ready: http://127.0.0.1:8080/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, context 131072 tokens)
```

另开一个 PowerShell 窗口试一下。Windows 自带的 PowerShell 5.1 默认不按 UTF-8 解析回复，中文会变成乱码，所以下面手动按 UTF-8 解码：

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/models
$body = @{ model = "qwen4-35b-a3b"; messages = @(@{ role = "user"; content = "用一句话介绍你自己" }) } | ConvertTo-Json -Depth 5
$r = Invoke-WebRequest http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body)) -UseBasicParsing
([Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray()) | ConvertFrom-Json).choices[0].message.content
```

我这里第一条返回模型的状态 `loaded`，第二条回了一句自我介绍，用时不到 3 秒。

它同时兼容 OpenAI 和 Anthropic 两种接口。OpenCode 这类工具里，接口地址填 `http://127.0.0.1:8080/v1` 就能用。

## 2.6 我最后用的配置

安装脚本生成的配置里，和效果关系最大的是这几项：

| 参数 | 值 | 作用 |
|---|---|---|
| `--max-context` | `131072` | 上下文长度 128K。要测 25 万、100 万，就复制一份配置把它改成 `262144` 或 `1048576` |
| `--kv` | `int8` | K/V 缓存用 int8，比 fp16 省一半。Strata 文档里测过，和 fp16 的差别很小 |
| `--kv-resident` | `32768` | K/V 缓存放内存，显存只留最近 32K，把显存让给专家 |
| `--expert-cache` | `auto` | 按显存大小自动决定放多少个专家 |

这几项都没手动改过，是安装脚本按这台机器自动选的。

# 3. 复杂任务：四个版本比一比

## 3.1 怎么测

我写了 16 道带标准答案、能自动判分的题，每题跑 2 轮，满分 32 分：

- **写代码 4 道**：表达式求值、LRU 缓存、迷宫最短路、高频词统计。代码交到子进程里跑隐藏测试，全过才算对。
- **数学 6 道**：容斥、连续涨跌、爬楼梯计数、韩信点兵、几何、概率。要求最后一行写“最终答案”，按标准答案匹配。
- **逻辑 1 道**：四人四屋的推理题，我先穷举验证过只有一个解。
- **长文 1 道**：3.2 万 token 的仓库日志里两步检索，中间放了一组干扰项。
- **工具调用 2 道**：一道看能不能正确发起调用，一道看能不能读懂工具结果再回答。
- **指令遵循 2 道**：6 条格式约束同时满足；从杂乱的客服记录里抽出 JSON。

Strata 的版本设置一致：128K 上下文，int8 K/V 缓存，temperature 0.6。Basalt 用它自己的默认采样（temperature 1.0）。

## 3.2 第一天：Compact 对 IQ3_XXS

<div align="center">
  <img src="/images/local-llm/qwen4-quant.webp" width="85%" />
<figcaption>12 月 5 日：同一模型的两个版本，16 道题各跑 2 轮</figcaption>
</div>

| | Compact | UD-IQ3_XXS |
|---|---|---|
| 总分 | 26.5 / 32（83%） | **31 / 32（97%）** |
| 写代码 | 4.5 / 8 | **8 / 8** |
| 数学 | 10 / 12 | **12 / 12** |
| 生成速度（中位数） | 109 tok/s | **129 tok/s** |
| 读 3.2 万 token 长文，等第一个字 | 34 秒 | **13 秒** |
| 数学和推理题平均输出 | 1743 token | 916 token |

Compact 错在这几处：

- **表达式求值**：一次语法错误，一次 12 个测试全挂。
- **LRU 缓存**：新节点还没挂进链表就去摘除，直接崩溃。
- **爬楼梯计数**（12 级台阶，每次走 1 到 3 级）：两轮都答 877，正确是 927。第二轮想了 12,929 个 token 也没绕出来。

IQ3_XXS 唯一一次失分很特别：JSON 抽取第 2 轮，内容全对，但模型把“结束思考”的标记当成普通文字输出了，整段答案落进了思考区，正文是空的。用户看到的就是一条空白回复。

**放不下显存、要靠内存补的 IQ3_XXS，比整个塞进显存的 Compact 更准，也更快。** Compact 还爱绕圈子：同样的题，它平均输出的 token 是 IQ3_XXS 的近两倍，绕得越久越容易出错。

## 3.3 第二天：补测 IQ4_XS 和 Basalt，IQ3_XXS 重跑

第二天我在同样的机器状态下，接连跑了 IQ3_XXS、IQ4_XS 和 Basalt。

<div align="center">
  <img src="/images/local-llm/qwen4-quant-1206.webp" width="85%" />
<figcaption>12 月 6 日：同一套 16 道题各跑 2 轮的总分</figcaption>
</div>

| | UD-IQ3_XXS（重跑） | **UD-IQ4_XS** | Basalt NVFP4 |
|---|---|---|---|
| 总分 | 30.2 / 32（94%） | **31.8 / 32（99%）** | 31 / 32（97%） |
| 生成速度（中位数） | 166 tok/s | 164 tok/s | 161 tok/s |
| 读 3.2 万 token 长文 | 约 2,520 tok/s | 约 2,870 tok/s | **约 3,540 tok/s** |
| 32 道题总耗时 | 3.1 分钟 | **2.7 分钟** | 3.0 分钟 |
| 丢分 | 表达式求值两轮都挂 | 格式约束第 1 轮用了英文字母 | 表达式求值第 1 轮全挂 |

这一轮有两个发现，都和“只测一次”有关：

- **IQ3_XXS 第一天的代码满分不稳。** 重跑时，表达式求值两轮都没过（2/12 和 0/12 个测试）。第一天两轮全对，第二天两轮全错，同一道题、同样的设置。只看一天的结果，我会高估它的代码能力。
- **第一天的速度被低估了。** IQ3_XXS 第一天 129 tok/s，第二天 166 tok/s。第一天机器上开着别的程序，内存不够，专家放不全。第 5 节会细说这件事。

Basalt 读长文最快，但它在内存紧张时会直接拒绝请求，而不是变慢。按默认设置启动时它的进程占约 19 GB 内存，跑到第 12 题可用内存掉到 2 GB 以下，后面的请求全部返回空回答或 HTTP 500。加上 `--resident-budget-gib 6` 限制它的内存用量后，一部分专家改从 SSD 读，速度降到约 160 tok/s，32 道题才都正常跑完。

**最后我把默认版本换成了 UD-IQ4_XS：最准，速度和 IQ3_XXS 一样，代价是多占约 2 GB 内存。**

# 4. 100 万上下文：能读完，也能答对

Strata 给 Unsloth 版开放到 100 万 token，Compact 目前最多 512K。这部分测试是第一天做的，用的是 IQ3_XXS，IQ4_XS 还没测。

## 4.1 题目设计

自动生成一份仓库日志，按目标长度放大，把五条线索藏在不同深度：

<div align="center">
  <img src="/images/local-llm/qwen4-test-design.webp" width="85%" />
<figcaption>线索位置：第 1 问要串起 35% 和 85% 两处，还要绕开 15% 和 55% 的干扰项</figcaption>
</div>

- **第 1 问**：“K-7 号仓库管理员的生日是哪天？”要先在 35% 处找到管理员林晓，再到 85% 处找到她的生日 3 月 14 日，不能被周敏的那组信息带偏。
- **第 2 问**：同一篇日志，问 5% 处的消防演练口令。这一问用来看服务能不能复用已经读过的内容。

K/V 缓存用 int8，放在内存里，显存只留最近 32K（`--kv-resident 32768`）。不开思考。测之前我关掉了浏览器等程序，开测时整机内存只用了 10 GB 左右。

## 4.2 结果

| | 25 万档 | 100 万档 |
|---|---|---|
| 实际输入 | 244,561 token | **998,133 token** |
| 第 1 问 | **对** | **对** |
| 第 1 问等第一个字 | 112 秒 | **764 秒（12.7 分钟）** |
| 读入速度 | 约 2,185 tok/s | 约 1,307 tok/s |
| 回答速度 | 约 114 tok/s | 约 44 tok/s |
| 第 2 问 | **对，7 秒** | **对，15 秒** |
| 内存峰值（共 31.6 GB） | 29.6 GB | 30.5 GB |

<div align="center">
  <img src="/images/local-llm/qwen4-wait-time.webp" width="85%" />
<figcaption>第一次读要等，同一篇再问只要几秒（3.2 万档的 13 秒是第一天的数）</figcaption>
</div>

两个现象值得记下来：

- **再问几乎不用等。** 第 2 问时，服务直接复用了第 1 问读过的部分（25 万档复用 232,332 token，100 万档复用 985,931 token），只需要读新问题。所以 100 万上下文适合“读一次，问很多次”：整个代码库、一大摞文档，第一次等十几分钟，后面每次十几秒。前提是还是同一篇文档、服务也没重启。
- **100 万时回答明显变慢。** K/V 缓存在 100 万时约占 11 GB 内存，把原本放专家的内存挤掉了一部分。引擎日志显示，专家缓存命中率从平时的 96% 到 98% 掉到 85%，没命中的专家要临时从内存搬到显卡，回答速度就降到了 44 tok/s。

# 5. 教训：别的程序会把速度砍掉一半

第一次测 25 万档时，我没关浏览器、ChatGPT 这些程序，开测前整机已经用了 14.8 GB 内存。回答速度只有 61 tok/s。全部关掉重测，变成 114 tok/s。

<div align="center">
  <img src="/images/local-llm/qwen4-speed.webp" width="85%" />
<figcaption>回答速度：上下文越长越慢，其他程序占内存时也会明显变慢（3.2 万档是第二天复杂题的中位数）</figcaption>
</div>

读入速度只差了 6%（119 秒对 112 秒），回答速度却差了将近一倍。原因和 100 万档变慢一样：引擎按剩余内存决定往内存里放多少专家，内存被别的程序占了，没放下的专家只能从硬盘读。

回头看，这个问题前后坑了我三次：

1. 刚装完模型时的第一次简单测试，IQ3_XXS 只跑出几十 tok/s，我一度以为它就是慢。
2. 第一天的复杂任务测试，IQ3_XXS 是 129 tok/s；第二天机器干净时是 166 tok/s。
3. 25 万档没关程序时 61 tok/s，关掉后 114 tok/s。

**用这类显存加内存的方案时，测速前先看一眼内存占用，不然测出来的数字说明不了什么。**

# 6. 怎么选

| 场景 | 建议 |
|---|---|
| 日常对话、写代码、读几篇长文 | UD-IQ4_XS，上下文开 128K 到 256K。短上下文回答 160 tok/s 左右 |
| 内存再紧一点 | UD-IQ3_XXS，少占约 2 GB，但这次写代码的一道题两次表现差别很大 |
| 整个代码库、一大摞文档 | 开到 100 万。IQ3_XXS 实测首次读完 12.7 分钟，之后每次提问十几秒 |
| 要同时开很多程序 | Compact。专家全在显存，不靠内存补，但写代码和多步计算明显更容易出错，最长 512K |
| 读长文要最快 | Basalt NVFP4，但内存不够时它会拒绝请求，记得限制它的内存用量 |

如果是新配机器：**显卡一定选 16G 版本；内存 32G 是够用的底线，能上 64G 更舒服。** 在 32G 内存上，后三个版本都要吃到 27 到 30 GB，开着浏览器就会变慢。

# 7. 局限

- 每个设置只跑了 2 轮，IQ3_XXS 两天的结果已经说明，2 轮不足以判断一个版本的代码能力。
- 代码题都是单个函数级别的，没测在真实项目里改代码、当 Agent 用的表现。
- 长上下文题是合成日志，每档只跑 1 次，找对了不代表所有长文任务都能答对；也只测了 IQ3_XXS。
- 我没有和原版权重直接对比。Strata 维护者在代码里记了一组对照数据：拿原版 BF16 当标准，逐个 token 比较下一个词的预测，IQ4_XS 和原版首选词一致的比例是 97.1%，IQ3_XXS 是 96.4%。这是他们测的，不是我测的。
- 长文写作的文笔没有评测。

测试环境：Strata 0.2.27（引擎 0.1.74，CUDA 13），Basalt 0.7.0，Windows 11，2026 年 12 月 5 日到 6 日。
