---
title: 模板库：Datawhale × AMD 合作项目
description: 在 AMD Radeon Cloud 模板库预览与启动 Hello ROCm、Hello GPU 与 Every Embodied 项目
---

# 模板库：Datawhale × AMD 合作项目

**[模板库（Gallery）](https://developer.amd.com.cn/radeon/gallery?source=91kadjjnI)** 把常用的公开课和实验做成了现成的容器模板。Datawhale 与 AMD 合作支持的开源项目（包括 **hello-rocm**、**hello-gpu**、**every-embodied** 等）都已经上架模板库，不用自己配镜像和 `git clone`，点一下就能进对应的 Notebook。

---

## 一、怎么在模板库里找项目

打开 **[模板库](https://developer.amd.com.cn/radeon/gallery?source=91kadjjnI)**，里面有按主题分好类的各类 Notebook 模板。在搜索框里敲 **`Datawhale`**，就能直接筛出当前已上架的合作项目模板：

- **先看再开**：点卡片右边的 **预览**（或点标题），不用开机、不扣积分，直接在网页上看完整份 `.ipynb` 的讲义和代码，也能点 `View on GitHub` 跳回原仓库。
- **一键拉起**：只要账号当前没有正在跑的实例，点 **启动** 就会按模板锁定的镜像、分支和单卡规格（`1 GPU · 16 核 · 55GB`）拉起容器，开机点 `Open notebook` 直接打开对应的起始章节。
- **上传自己的模板**：右上角 **+ 上传模板** 可以把你自己的 GitHub Notebook 仓库配成个人模板。

<div align="center">
  <img src="../../public/images/cloud/radeon/12-gallery-overview.png" alt="Radeon Cloud 模板库页面" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

<div align="center">
  <img src="../../public/images/cloud/radeon/13-gallery-datawhale.png" alt="搜索 Datawhale 筛选出合作项目模板" width="820" style="max-width: 820px; width: 100%; height: auto;" />
</div>

---

## 二、Datawhale × AMD 合作项目模板

各合作模板对应的仓库与内容边界如下：

| 模板库里的名字 | GitHub 仓库 | 所在分类 | 开机默认打开的 Notebook | 主要学什么 |
| :--- | :--- | :--- | :--- | :--- |
| **[HELLO ROCM](https://developer.amd.com.cn/radeon/templates/257/preview?source=91kadjjnI)** | [`datawhalechina/hello-rocm`](https://github.com/datawhalechina/hello-rocm) | `GETTING STARTED` | `gemma4_emotion_lora_modelscope_single_gpu.ipynb` | 大模型部署、单卡 LoRA 微调与 ROCm 应用实践 |
| **[HELLO GPU](https://developer.amd.com.cn/radeon/templates/2880/preview?source=91kadjjnI)** | [`datawhalechina/hello-gpu`](https://github.com/datawhalechina/hello-gpu) | `GETTING STARTED` | `notebooks/part0-intro/chapter0/chapter0.ipynb` | AMD GPU 架构、`rocprofv3` 性能剖析、HIP/Triton 算子优化与算子 Agent |
| **[AMD ROCM EMBODIED AI POLICY REPLICATION](https://developer.amd.com.cn/radeon/templates/1194/preview?source=91kadjjnI)** | [`datawhalechina/every-embodied`](https://github.com/datawhalechina/every-embodied)（`amd-rocm` 分支） | `GENERATIVE & EMBODIED` | `16-专题组队学习/04-AMD-ROCm策略复刻专题/notebooks/01_device_env_check.ipynb` | MuJoCo 机械臂抓取、LeRobot 数据集与 ACT / SmolVLA / Pi0 / Pi0.5 训练排障 |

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

- **仓库与分支**：[`datawhalechina/hello-gpu`](https://github.com/datawhalechina/hello-gpu)（`main` 分支，镜像为包含完整编译与剖析工具链的 `rocm/pytorch`）
- **Notebook 怎么组织的**：全书配套了第 0–8 章和第 14–17 章的可运行 Notebook，默认从 `chapter0.ipynb` 起步。教程封装了 `%%hip` 魔法命令——你直接在单元格里写 C++ HIP kernel，底下直接拿 PyTorch Tensor 喂进去验证结果和测速，省掉了手写编译脚本的麻烦。
- **内容路线**：
  - **Part 0–1（硬件与 Profiling）**：搞懂 Wavefront、LDS 共享内存和访存合并，学会用 `rocprofv3` 抓 trace、画 Roofline 图找瓶颈。
  - **Part 2（六类经典算子）**：按 Vector Add、Reduction、Softmax、Matmul、Fused Attention、Fused RMSNorm 递进，同一道题对比 **HIP 和 Triton** 两条优化路线。
  - **Part 3–4（算子优化 Agent）**：把「改 kernel → 验正确性 → 跑分裁决 → 出报告」封成工具，搭一个自动调优算子的 Agent。离线教学策略免 Key 就能跑；想接真实大模型时，正好把隔壁 [Token Factory](./radeon-token-factory.md) 的免费 API 填进去。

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

## 三、用模板启动时的两个留意点

1. **按钮点不动说明有旧实例没关**：如果卡片上的 **启动** 是灰的，看一眼右上角是不是已经有实例在跑，回首页把它销毁就能点了。
2. **跑完及时导出结果**：从模板库直接点启动的实例默认用**临时工作区**（`use_pvc: false`），计费同样是 **1 积分 / 小时**。改过的 Notebook、微调出来的 LoRA 权重或者实验日志，记得在销毁实例前右键 **Download** 下载、用 `scp` 拷走，或者推回你自己的 GitHub 分支。

---

上一页：[← 容器启动：实例配置、Notebook 与 SSH](./radeon-containers.md) ｜ 下一页：[Token Factory：在线模型与 API 用量 →](./radeon-token-factory.md)
