---
title: "第 6 章｜AMD 量化对比与自动加速"
description: "速度不够？AMD Quark 量化对比、零 C++ 算子加速与 Hyperloom 自动寻优"
slug: "06-optimize-speed"
sidebar:
  label: "6.1 两阶段瓶颈与 TraceLens 体检"
  order: 0
---

> **本章使命**：**全程不需要写一行 C++ 或底层显卡汇编代码！** 先学会像资深性能工程师一样看懂 `TTFT` 与 `tok/s` 瓶颈，再用官方神器 **[`AMD Quark`](https://github.com/amd/Quark)** 对**同一个模型跑通量化前 vs 量化后的文件大小、显存占用与吐字速度同台实测对比**，最后一键唤醒 **`AITER` 融合算子**、**Prefix Caching 前缀秒回** 与 **`AMD-AGI/Hyperloom` 多智能体自动优化流水线**，锻造终极满血版 **`个人学习助手 v3.0`**！

很多同学一看到目录里有“算子优化、量化加速”几个字，心里就开始打退堂鼓：*“我又不是学计算机体系结构的，是不是得去背几百页 GPU 寄存器手册、手写几百行 C++ HIP 代码？”*

**在本书里，完全不需要！**  
今天的 ROCm 10 软件栈已经把底层极致优化封装成了**一行 Python 函数或一个环境变量开关**——你只需要先建立正确的物理直觉，知道“慢在了哪一步、该拧开哪一个官方加速阀门”，就能白嫖到 **2 倍～5 倍** 的真机提速！而如果你在体验完翻倍快感后对手写底层 GPU 算子产生了浓厚兴趣，本章末尾将无缝把你送到 Datawhale 专精硬核课 **[`hello-gpu`](https://github.com/datawhalechina/hello-gpu)** 的大本营。

---

## 6.1 大模型推理两阶段性能模型与 `TraceLens` 性能剖析

在使用本地推理服务时，用户常会观察到两类截然不同的延迟表现：有时输入长文档后需等待数秒才输出首个字符，但后续流式生成非常流畅；有时首字响应极快，但逐词输出速率（`tok/s`）却明显偏低。

这一现象源于自回归大语言模型（Autoregressive LLM）在推理阶段截然不同的 **两阶段计算与访存特征**：

1. **阶段一：预填充（Prefill）—— 计算受限（Compute-Bound）**  
   引擎一次性并行处理输入 Prompt 中的全部 Token（包括系统提示词、工具 Schema 与参考文档），完成所有矩阵乘法并生成初始 KV Cache。该阶段计算密度极高，主要受限于 GPU 矩阵计算单元峰值算力（FLOPS），直接决定了 **首字延迟（TTFT, Time To First Token）**；
2. **阶段二：逐词解码（Decode）—— 显存带宽受限（Memory-Bound）**  
   模型以自回归方式每次仅预测并输出 1 个新 Token。由于当前计算批大小较小，每次前向传播仍需将全量模型权重从显存（VRAM）搬运至计算核心，导致算术强度较低，性能瓶颈完全落在 **显存带宽** 上，直接决定了 **生成吞吐率（TPS / `tok/s`）**。

:::tip{title="通俗类比：为什么有时“开头愣神、后面飞快”，有时“首字秒出、逐字卡顿”？"}
预填充（Prefill）就像考试前先把几万字阅读理解一口气读完并记好笔记——篇幅越长，动笔前愣神思考（TTFT）就越久；而逐词解码（Decode）就像每写一个字都要把整本十几 GB 的词典从书架（显存）搬上桌（计算核心）查一遍——字典越重、搬运水管（显存带宽）越窄，出字就越慢。这也解释了为什么 **6.2 节的 4-bit 量化** 能让生成速度直接翻倍！
:::

```mermaid
flowchart LR
    INPUT["📥 输入 1 万字文档 + 工具菜单"] --> P["⚡ 阶段一：预填充 (Prefill)<br/>并行计算全部输入并构建 KV Cache<br/>【瓶颈：GPU 计算算力 Compute-Bound】<br/>决定指标：首字延迟 (TTFT, 毫秒)"]
    P --> D["🌊 阶段二：逐词解码 (Decode)<br/>每步自回归生成 1 个 Token<br/>均需从显存完整读取权重参数<br/>【瓶颈：显存带宽 Memory-Bound】<br/>决定指标：生成速度 (TPS, tok/s)"]
```

### 性能瓶颈诊断与优化手段对照表

| 可观测卡顿现象 | 核心性能指标 | 底层硬件瓶颈 | 对应优化章节与核心手段 |
|:---|:---|:---|:---|
| **发送请求后等待数秒才出现第 1 个字**<br/>（多见于 WorkBuddy / `Qoder` 多轮长上下文交互） | **`TTFT`**<br/>*(Time To First Token，首字延迟)* | **算力与重复计算瓶颈**：每轮请求均对数万字不变的系统前缀重复执行 Prefill 计算 | 👉 **6.3 节 `AITER` 融合注意力** + **6.4 节 `Prefix Caching`（次轮首字延迟骤降）** |
| **首字响应后，连续生成吐字速率偏低**<br/>（例如 9B `BF16` 模型仅 20 `tok/s`） | **`TPS` / `tok/s`**<br/>*(Tokens Per Second，生成吞吐)* | **显存带宽受限（Memory-Bound）**：每生成 1 个 Token 需搬运 ~18 GB 权重 | 👉 **6.2 节 `AMD Quark` 4-bit 量化（权重缩减约 70%，带宽压力骤降）** |
| **缺乏算子级耗时归因依据** | **Kernel Time 占比** | 零碎算子（如 LayerNorm + SiLU）频繁读写显存导致调度与访存开销 | 👉 **下方 `TraceLens` 性能剖析** + **6.5 节 `Hyperloom` 自动融合调优** |

---

### 🔍 实战剖析：用纯 Python 工具 `AMD-AGI/TraceLens` 定位算子瓶颈

传统的 GPU 性能剖析（Profiling）需人工排查庞大的时间轴火焰图（Chrome Trace）。AMD 开源的 **[`AMD-AGI/TraceLens`](https://github.com/AMD-AGI/TraceLens)** 可直接解析 PyTorch 或 `vLLM` 导出的 Trace JSON，自动汇总生成算子级耗时统计报表。

在已装好 ROCm PyTorch 的 `.venv` 环境中花 2 分钟试一下：

```bash
# 1. 安装官方轻量级性能剖析器 TraceLens
uv pip install -i https://pypi.tuna.tsinghua.edu.cn/simple git+https://github.com/AMD-AGI/TraceLens.git pandas openpyxl

# 2. 用 15 行 Python 采集一次真实 GPU 推理 Trace 日志并揪出最耗时 Top 5 算子！
python -c "
import torch
from torch.profiler import profile, ProfilerActivity

x = torch.randn(2048, 4096, device='cuda', dtype=torch.bfloat16)
w = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(5):
        y = torch.nn.functional.silu(x @ w)
    torch.cuda.synchronize()

prof.export_chrome_trace('rocm_demo_trace.json')
print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=6))
print('✅ Trace 文件已导出至 rocm_demo_trace.json，可直接交由 TraceLens 生成详细算子剖析表！')
"
```

你看！屏幕上清清楚楚列出了矩阵乘（`aten::mm`）与激活函数（`aten::silu`）各自吃掉了多少微秒 GPU 时间——专业工程师调优从来不靠瞎猜，全靠这张表指路！

---

## 🗺️ 本章 4 节实战提速导航

1. 🌟 **[6.2 AMD 官方量化实战：用 `AMD Quark` 压缩单个模型并实测对比量化前后大小与速度](/hello-rocm/preview/dev_1.0/en/06-optimize-speed/02-quark-before-after)**  
   *不搞繁琐花架子！选定一颗模型，用 15 行 Python 跑完压缩，同台对比量化前 vs 量化后的文件体积、显存峰值、`TTFT` 与 `tok/s`，并掌握对称 KV Cache 避坑口诀！*
2. ⚡ **[6.3 零 C++ 代码算子加速：三招唤醒 `@torch.compile`、`hipBLASLt` 与 `AITER`](/hello-rocm/preview/dev_1.0/en/06-optimize-speed/03-zero-cpp-operators)**  
   *为什么把零碎算子“打包融合”能立竿见影提速？三个官方开关直接拉满你的 AMD GPU 利用率！*
3. 🚀 **[6.4 智能体秒回绝招：Prefix Caching 前缀缓存、投机采样与 `NPU + GPU` 异构双打](/hello-rocm/preview/dev_1.0/en/06-optimize-speed/04-agent-prefix-caching)**  
   *专治 WorkBuddy、`Qoder` 与 `OpenClaw` 多轮对话慢，让第 2 轮响应从 8 秒骤降到 0.4 秒！*
4. 🤖 **[6.5 压轴闭环：结合 `AMD-AGI/Hyperloom` 与 `AMD Skills` 让智能体全自动优化推理（导流 `hello-gpu`）](/hello-rocm/preview/dev_1.0/en/06-optimize-speed/05-hyperloom-auto-opt)**  
   *首尾呼应！在 `Qoder` / `Codex` 里一句话指挥多智能体自动压测、剖析并调优你的本地引擎！*

---

:::tip{title="🧪 本章开箱即跑实验箱"}
[`src/labs/ch06_quant_and_speed/`](https://github.com/datawhalechina/hello-rocm/tree/dev_1.0/src/labs/ch06_quant_and_speed) 已内置 `@torch.compile` 算子融合基准测试 `zero_cpp_compile_bench.py` 与前缀缓存次轮秒回对比脚本 `prefix_cache_ttft_bench.py`！
:::

👉 先拿下提速幅度最猛、也是简历最亮眼的第一战：**[6.2 AMD 官方量化实战：用 `AMD Quark` 压缩单个模型并实测对比量化前后大小与速度](/hello-rocm/preview/dev_1.0/en/06-optimize-speed/02-quark-before-after)**！

