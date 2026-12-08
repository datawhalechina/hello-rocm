---
title: 作品集：Datawhale × AMD 合作项目
description: 在 AMD Radeon Cloud 作品集预览与启动 Hello ROCm、Hello GPU、Every Embodied 与 How-Agentic 项目
---

# 作品集：Datawhale × AMD 合作项目

**[作品集（原模板库）](https://developer.amd.com.cn/radeon/gallery?source=91kadjjnI)** 把常用的公开课和实验做成了现成的容器模板。Datawhale 与 AMD 合作支持的开源项目（包括 **hello-rocm**、**hello-gpu**、**every-embodied**、**how-agentic** 等）都已经上架作品集，不用自己配镜像和 `git clone`，点一下就能进对应的 Notebook。

---

## 一、怎么在作品集里找项目

打开 **[作品集](https://developer.amd.com.cn/radeon/gallery?source=91kadjjnI)**，页面分 **全部模板 / 我的模板** 两个标签，可以按 **热门 / 最新** 排序。在搜索框里敲 **`Datawhale`**，就能筛出带 Datawhale 标签的合作项目模板；How-Agentic 用 **`How-Agentic`** 搜：

- **先看再开**：点卡片进预览页，不用开机、不扣积分，直接在网页上看完整份 `.ipynb` 的讲义和代码。右侧 **关键信息** 写明推荐配置、运行环境（镜像）和来源仓库，点来源可以跳回 GitHub。
- **一键拉起**：只要账号当前没有正在跑的实例，点 **一键启动** 就会按模板锁定的镜像、分支和单卡规格（`1 × GPU · 16 vCPU · 55 GiB`）拉起容器，开机点 **打开 JUPYTERLAB** 直接打开对应的起始章节。
- **上传自己的模板**：右上角 **+ 上传模板** 可以传一个 `.ipynb`（不超过 900 KiB）或贴 GitHub 链接。提交后会先做安全扫描，再由工程师审核并运行一遍，通常 2 个工作日内完成；审核通过前只有你自己能在 **我的模板** 里看到。

<div align="center">
  <img src="../../public/images/cloud/radeon/12-gallery-overview.png" alt="Radeon Cloud 作品集页面" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

<div align="center">
  <img src="../../public/images/cloud/radeon/13-gallery-datawhale.png" alt="搜索 Datawhale 筛选出合作项目模板" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

## 二、Datawhale × AMD 合作项目模板

各合作模板对应的仓库与内容边界如下：

| 作品集里的名字 | GitHub 仓库 | 运行环境 | 开机默认打开的 Notebook | 主要学什么 |
| :--- | :--- | :--- | :--- | :--- |
| **[HELLO ROCM](https://developer.amd.com.cn/radeon/templates/257/preview?source=91kadjjnI)** | [`datawhalechina/hello-rocm`](https://github.com/datawhalechina/hello-rocm) | `amd-oneclick-base` | `gemma4_emotion_lora_modelscope_single_gpu.ipynb` | 大模型部署、单卡 LoRA 微调与 ROCm 应用实践 |
| **[HELLO GPU](https://developer.amd.com.cn/radeon/templates/5845/preview?source=91kadjjnI)** | [`datawhalechina/hello-gpu`](https://github.com/datawhalechina/hello-gpu)（`dev` 分支） | `pytorch-latest` | `notebooks/part0-intro/chapter0/chapter0.ipynb` | AMD GPU 架构、ROCm 工具链、HIP/Triton 算子优化与单卡推理性能分析 |
| **[AMD ROCM EMBODIED AI POLICY REPLICATION](https://developer.amd.com.cn/radeon/templates/1194/preview?source=91kadjjnI)** | [`datawhalechina/every-embodied`](https://github.com/datawhalechina/every-embodied)（`amd-rocm` 分支） | `amd-oneclick-base` | `16-专题组队学习/04-AMD-ROCm策略复刻专题/notebooks/01_device_env_check.ipynb` | MuJoCo 机械臂抓取、LeRobot 数据集与 ACT / SmolVLA / Pi0 / Pi0.5 训练排障 |
| **[HOW-AGENTIC × AMD RADEON CLOUD 快速上手实验台](https://developer.amd.com.cn/radeon/templates/5843/preview?source=91kadjjnI)** | [`datawhalechina/how-agentic`](https://github.com/datawhalechina/how-agentic) | `pytorch-latest` | `deployment/amd/quickstart.ipynb` | 从零设计智能体：Agent Loop、工具与 MCP、RAG 与记忆、多智能体、自进化、Agentic RL 与具身策略 |

---

### 1. HELLO ROCM（大模型部署与微调）

也就是当前这个仓库的官方云模板，带有 `Radeon 官方` 标记，适合刚接触 AMD 显卡、想先把大模型推理和微调跑通的同学。

- **仓库与分支**：[`datawhalechina/hello-rocm`](https://github.com/datawhalechina/hello-rocm)（`master` 分支，镜像为 `amd-oneclick-base`）
- **默认实验**：打开即进 **Gemma 4 E4B-it 情绪分类单卡 LoRA 微调**（魔搭版）。为了避开国内访问 Hugging Face 的网络问题，这份 Notebook 把基座权重（`google/gemma-4-E4B-it`）和数据集（`AI-ModelScope/emotion`）全部改成了从 **ModelScope** 拉取，不用配 `HF_TOKEN`，单卡就能把「基线测试 → PEFT LoRA 训练 → 微调后 Accuracy / F1 对比」跑完。
- **顺带跑本仓其他章节**：因为整个 `hello-rocm` 仓库都已经克隆在容器里了，跑完微调可以直接切目录试本项目的 [vLLM / llama.cpp 部署教程](/zh/01-deploy/) 或 [AMD-YES 应用案例](/zh/05-amd-yes/)。注意装依赖时沿用 Notebook 里的写法，别去升级容器自带的 `torch`。

<div align="center">
  <img src="../../public/images/cloud/radeon/14-preview-hello-rocm.png" alt="HELLO ROCM 模板预览" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

### 2. HELLO GPU（GPU 体系结构与算子优化）

模型跑起来之后如果想搞清楚「到底慢在哪个 kernel、怎么改代码能变快」，就开这个模板。对应教程站：<https://datawhalechina.github.io/hello-gpu/>。

- **仓库与分支**：[`datawhalechina/hello-gpu`](https://github.com/datawhalechina/hello-gpu)（`dev` 分支，运行环境为 `pytorch-latest`）
- **Notebook 怎么组织的**：每章配一份可运行的 Notebook，默认从第 0 章 `chapter0.ipynb` 起步，预览页里可以直接跳到第 1–4 章。编译、绑定与记录由仓库自带的 `hello_gpu` 包承担；从第 1 章开始在 `%%hip` 单元格里写 C++ HIP kernel，直接拿 PyTorch Tensor 喂进去验证结果和测速，省掉了手写编译脚本的麻烦。
- **内容路线**：
  - **Part 0–1（硬件与 Profiling）**：搞懂 Wavefront、LDS 共享内存和访存合并，学会用 `rocprofv3` 抓 trace、画 Roofline 图找瓶颈。
  - **Part 2（六类经典算子）**：按 Vector Add、Reduction、Softmax、Matmul、Fused Attention、Fused RMSNorm 递进，同一道题对比 **HIP 和 Triton** 两条优化路线。
  - **Part 3–4（算子优化 Agent）**：把「改 kernel → 验正确性 → 跑分裁决 → 出报告」封成工具，搭一个自动调优算子的 Agent。想接真实大模型时，正好把隔壁 [Token Factory](./radeon-token-factory.md) 的免费 API 填进去。

<div align="center">
  <img src="../../public/images/cloud/radeon/15-preview-hello-gpu.png" alt="HELLO GPU 模板预览" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

### 3. AMD ROCM EMBODIED AI POLICY REPLICATION（Every Embodied 具身智能策略复刻）

对应 Datawhale 具身智能开源项目 **[Every Embodied](https://github.com/datawhalechina/every-embodied)** 里的 **AMD ROCm 策略复刻专题**（本站导读见 [Every Embodied：在 ROCm 上复刻具身智能策略](/zh/05-amd-yes/every-embodied)）。想在 AMD 显卡上跑机器人模仿学习和 VLA（视觉-语言-动作）模型的同学直接开这个。

- **仓库与分支**：[`datawhalechina/every-embodied`](https://github.com/datawhalechina/every-embodied)（`amd-rocm` 分支，镜像为 `amd-oneclick-base`）
- **为什么默认打开 `01_device_env_check.ipynb`**：具身实验很容易栽在环境细节上（比如 MuJoCo 离屏渲染没配对、大权重把小目录撑爆、或者评估器本身判据有问题）。所以第 01 节先带你核对 ROCm 设备、规划缓存目录，并先跑通「抬起、搬运、释放、最终落点」四步严格物理成功判定，再去碰训练。
- **涵盖的四个策略**：按专题 Notebook 编号往下走，可以在 MuJoCo 桌面抓杯任务里依次复现 **ACT**（小数据闭环误差与 DAgger 纠偏）、**SmolVLA**（红蓝杯采样失衡与加权采样）、**Pi0**（区分纯端到端策略与辅助脚本）和 **Pi0.5**（LeRobot v3 数据格式与 EEF-delta 动作对齐）。失败案例和诊断脚本都保留在仓库里，方便对照排障。

<div align="center">
  <img src="../../public/images/cloud/radeon/16-preview-every-embodied.png" alt="AMD ROCM EMBODIED AI POLICY REPLICATION 模板预览" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

### 4. HOW-AGENTIC × AMD RADEON CLOUD 快速上手实验台（从零开始设计智能体）

对应 Datawhale 教程 **[《How-Agentic：从零开始设计智能体》](https://github.com/datawhalechina/how-agentic)**（在线正文：<https://datawhalechina.github.io/how-agentic/zh/>），是这本书在 Radeon Cloud 上的一键入口。想边读书边在 AMD GPU 上把智能体实验跑起来的同学直接开这个。

- **仓库与镜像**：[`datawhalechina/how-agentic`](https://github.com/datawhalechina/how-agentic)，运行环境为 **PyTorch · Latest（ROCm 10.1）**，开机默认打开 `deployment/amd/quickstart.ipynb`。
- **原教材代码不用改**：`deployment/amd/radeon_setup.py` 和 `rocm_runtime_patch.py` 在运行时自动适配 ROCm GPU、[Token Factory](./radeon-token-factory.md) 免费 API 和第 9 章的 PyAV 视频解码。需要大模型的章节直接用 Token Factory 的接口地址和 `rc-` 密钥。
- **章节支持情况**（Notebook 开头有完整的支持表）：
  - **上篇第 1–4 章**（Agent Loop、工具与 MCP / Skills、上下文与 KV 缓存、RAG 与记忆）：在云容器内实测通过；只有实时外网搜索和地图接口会被集群出网代理拦截。
  - **下篇第 5–7 章**（智能体记忆与 Qwen3-4B LoRA 记忆整理微调、多智能体协作、自进化智能体）：支持。
  - **第 8 章**：退货环境检查与已训练 GRPO / GiGPO 策略的 ROCm 推理对比支持；全参在线训练超出单卡容器的显存、内存和存储配额，容器内不支持。
  - **第 9 章**：实验 9-2 SmolVLA 具身策略训练与导出支持；SAPIEN 双臂物理仿真需要桌面渲染，采用「云上训练、本地运行」。
  - **第 10 章** Agent 工作台依赖 Docker 沙盒，建议在本地运行，模型调用照样接 Token Factory。
- **网页项目怎么打开**：Feya 个人助手、短片工作台、灯火小镇这类网页项目，在 JupyterLab 里开两个 Terminal：一个启动服务，另一个用内置的 `rc-tunnel` 映射端口，拿到可以在浏览器里打开的访问链接：

```bash
# 终端 1：启动灯火小镇
python3 deployment/amd/radeon_setup.py run --api town -- python app.py --port 18770 --data /workspace/how-agentic-data/town

# 终端 2：映射 18770 端口，输出浏览器访问链接
python3 deployment/amd/radeon_setup.py tunnel 18770
```

<div align="center">
  <img src="../../public/images/cloud/radeon/23-preview-how-agentic.png" alt="HOW-AGENTIC × AMD RADEON CLOUD 快速上手实验台模板预览" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

## 三、用模板启动时的两个留意点

1. **启动不了说明有旧实例没关**：一个账号同时只能跑一台实例。预览页右侧如果提示「您已有一个正在运行的实例」，先回首页把它销毁，再回来点 **一键启动**。
2. **跑完及时导出结果**：从作品集直接点启动的实例默认用 **临时工作区**，计费同样是 **1 积分 / 小时**。改过的 Notebook、微调出来的 LoRA 权重或者实验日志，记得在销毁实例前右键 **Download** 下载、用 `scp` 拷走，或者推回你自己的 GitHub 分支。

---

上一页：[← 容器启动：实例配置、Notebook 与 SSH](./radeon-containers.md) ｜ 下一页：[Token Factory：在线模型与 API 用量 →](./radeon-token-factory.md)
