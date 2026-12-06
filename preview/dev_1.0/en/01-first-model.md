---
title: "第 1 章｜跑通你的第一个本地大模型"
description: "ROCm 10 环境与三大标准引擎部署"
slug: "01-first-model"
sidebar:
  label: "导览：四大主体模型全景档案"
  order: 0
---

> **本章使命**：亲手在你的 AMD 电脑（或免费云算力）上配好干净稳固的运行环境，从 **`llama-server`（端口 `8080`）**、**`lemonade-server`（端口 `13305`）**、**`vLLM`（端口 `8000`）** 三大标准引擎中任选其一，点亮你的第一颗主体大模型，解锁 **`个人学习助手 v0.1`**！

许多初学者在首次部署本地大模型时容易走弯路：不同工具链互不兼容、模型权重重复下载，或在进入 Agent 应用开发后才发现所用推理端不支持标准的工具调用（Tool Calling）协议。

在本章中，我们遵循 **「接口标准化、组件复用」** 的工程原则：
- 全书统一采用 3 款开源且具备完善 AMD 生态支持的推理引擎：**`llama-server`**、**`lemonade-server`** 与 **`vLLM`**；
- 三者均对外暴露遵循 **OpenAI Chat Completions 规范的 `/v1` 接口**——完成任一引擎的部署后，第 2～8 章的 `WorkBuddy`、`Qoder`、Obsidian 知识库及 15 个实战应用均可直接复用该服务端点，无需更改上层接入方式。

---

## 🌟 本书四大精选主体模型全景档案

在正式动手前，让我们先认识一下贯穿全书实战的 **4 位明星主角**。它们全部支持**中文深度对话、超长上下文（32K～128K+）与原生工具调用（Tool Calling）**，且在魔搭社区（ModelScope）均可国内满速免翻墙下载：

| 档位标签 | 模型名称 | 参数结构与核心黑科技 | 魔搭 ModelScope 官方仓库名（原版 / GGUF） | 最擅长的实战主场 |
|:---|:---|:---|:---|:---|
| **🟢 入门与轻薄本首选** | **`Gemma 4 E4B`** | **有效 4.5B 参数**（含词表与多模态编码器总计 ~8B，Per-Layer Embeddings 架构）；原生 **128K 上下文**，同时支持**文本 + 图像 + 音频输入**与精准函数调用 | • 原版：`google/gemma-4-E4B-it`<br/>• GGUF：搜索 `gemma-4-E4B-it-GGUF` | 适配 8G 独显与锐龙 AI 核显/NPU 轻薄本的轻量主力，资源占用低且功能完整，适合首次链路验证（`Q4_K_M` 仅 **~2.9 GB**）。 |
| **🔵 16G 甜点中文王牌** | **`Qwen3.5-9B`** | **90 亿（9B）稠密参数**，融合 Gated DeltaNet 线性注意力混合架构，原生支持 **262K 超长上下文**、思考/非思考双模式切换与极强中文指令遵循 | • 原版：`Qwen/Qwen3.5-9B`<br/>• GGUF：`Qwen/Qwen3.5-9B-GGUF`（或社区 `bartowski/Qwen_Qwen3.5-9B-GGUF`） | **中文办公绝对主力**！第 2 章自动填 Excel、第 3 章长讲义 RAG、第 5 章中文通知 JSON 抽取表现极稳。 |
| **🔵 16G 甜点编程/推理王牌** | **`Gemma 4 12B`** | **120 亿（12B）稠密参数**，强化的代码生成、跨语言翻译与多步数学/逻辑推理底座，原生 **128K 上下文**与多模态识图 | • 原版：`google/gemma-4-12B-it`<br/>• GGUF：搜索 `gemma-4-12B-it-GGUF` | **代码与英文科研利器**！第 2.3 节接入 `Qoder` 跨文件重构代码、读英文顶会 PDF 论文体验极佳。 |
| **🟣 旗舰 AI PC 终极杀器** | **`Qwen4-35B-A3B`** | **总参数 350 亿（35B），每词仅激活约 30 亿（~3B）的稀疏混合专家（MoE）架构**，配备 20B Engram 查表嵌入（支持按需懒加载）、原生 **1M（104 万）上下文**、原生图文音多模态与可调深度思考（Apache 2.0 开源） | • 原版：`Qwen/Qwen4-35B-A3B`<br/>• GGUF：`unsloth/Qwen4-35B-A3B-GGUF`（或 `ggml-org/Qwen4-35B-A3B-GGUF`） | 专为 **Ryzen AI Max+ 395（64G～128G 统一内存）** 与云算力打造，复杂多步 Agent 规划与 `OpenClaw` 管家中枢天花板！ |

---

## 🗺️ 本章学习地图（5 节独立保姆级教程）

请按以下顺序阅读。其中 **1.1 与 1.2 为必读地基**；到了 **1.3 ～ 1.5 三大引擎实战**，你只需要先挑选**最适合你当前系统的一款引擎**跑通即可立刻进入第 2 章（学有余力再体验另外两款做测速对比）：

```mermaid
flowchart TD
    S11["📘 1.1 大模型直觉与显存三本账<br/>秒懂 BF16 / FP8 / Q4_K_M，算准你的显卡能开多大上下文"] --> S12["🛠️ 1.2 ROCm 10.0.0 与基础环境配置<br/>Win11 / Ubuntu 24.04 / 云算力一键配齐 + 矩阵乘体检"]
    S12 --> E1["🟢 1.3 标准引擎一：llama-server (:8080)<br/>【全平台最推荐】单文件零 Docker，Win/Linux 独显核显通吃"]
    S12 --> E2["🟡 1.4 标准引擎二：lemonade-server (:13305)<br/>【锐龙 AI PC 首选】原生调度 Radeon GPU + XDNA 2 NPU"]
    S12 --> E3["🔵 1.5 标准引擎三：vLLM (:8000)<br/>【Linux / 云算力高并发】工业级 PagedAttention 与多请求吞吐王"]
    E1 & E2 & E3 --> DONE["✅ 解锁「个人学习助手 v0.1」<br/>填好测速记录卡 · 直通第 2 章办公实战与 self-llm 深造"]
```

### 各节直达导航

1. **[1.1 核心概念解析：参数量、量化精度与显存占用模型](/hello-rocm/preview/dev_1.0/en/01-first-model/01-model-intuition)**  
   *系统理解参数规模、数据精度（`BF16` / `FP8` / `Q8_0` / `Q4_K_M`）及显存三大组成部分，学会准确估算本地模型运行所需显存。*
2. **[1.2 保姆级基础环境与 ROCm 10.0.0 配置指南（Win11 / Ubuntu / 云算力）](/hello-rocm/preview/dev_1.0/en/01-first-model/02-rocm-env-setup)**  
   *区分“极速免 Python 路线”与“完整 PyTorch ROCm 10 路线”，含非 C 盘缓存配置与 4 步冒烟体检脚本。*
3. **[1.3 标准引擎一：`llama-server`（`llama.cpp`）轻量全能部署实战（端口 `8080`）](/hello-rocm/preview/dev_1.0/en/01-first-model/03-llama-server)**  
   *桌面独显与跨平台最稳首选！从魔搭拉取 GGUF 到开启 `32768` 上下文与 `--jinja` 工具调用一步到位。*
4. **[1.4 标准引擎二：`lemonade-server` AMD AI PC 原生引擎部署实战（端口 `13305`）](/hello-rocm/preview/dev_1.0/en/01-first-model/04-lemonade-server)**  
   *锐龙 AI 笔记本与 Strix Halo 迷你主机绝配！一条命令拉起 `Gemma 4 E4B`（含 NPU 低功耗模式）与旗舰 `Qwen4-35B-A3B`。*
5. **[1.5 标准引擎三：`vLLM` 工业级高并发部署、三大引擎横评与 `self-llm` 导流（端口 `8000`）](/hello-rocm/preview/dev_1.0/en/01-first-model/05-vllm-server)**  
   *体验数据中心级高吞吐服务，完成《三大引擎选型对比表》与《本机测速记录卡》，并对接 Datawhale `self-llm` 专精课。*

---

:::tip{title="🧪 本章开箱即跑实验箱"}
[`src/labs/ch01_env_and_engines/`](https://github.com/datawhalechina/hello-rocm/tree/dev_1.0/src/labs/ch01_env_and_engines) 已内置 `vram_calculator.py`（显存三本账计算器）、`verify_rocm_env.py`（ROCm 4 步安全体检）与 `benchmark_openai_stream.py`（流式测速卡生成器），克隆仓库后一行命令即可运行！
:::

👉 准备好了吗？让我们先花 10 分钟建立本地部署的核心理论基础：**[1.1 核心概念解析：参数量、量化精度与显存占用模型](/hello-rocm/preview/dev_1.0/en/01-first-model/01-model-intuition)**！

