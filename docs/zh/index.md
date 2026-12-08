---
layout: home

hero:
  name: hello-rocm
  text: 面向 AMD GPU 的 ROCm 教程与实践案例
  tagline: 从环境安装、模型部署、模型微调到算子优化，系统整理 AMD ROCm 在大模型场景下的学习路径。
  image:
    src: /images/logo.png
    alt: hello-rocm
  actions:
    - theme: brand
      text: 从环境配置开始
      link: /zh/00-environment/
    - theme: alt
      text: 查看实践案例
      link: /zh/05-amd-yes/
    - theme: alt
      text: ROCm 图谱
      link: /atlas/rocm/index.html
      target: _blank
      rel: noreferrer
    - theme: alt
      text: 组队学习
      link: /zh/learning/
    - theme: alt
      text: AMD Radeon Cloud
      link: /zh/cloud/amd-radeon-cloud
    - theme: alt
      text: AUP Learning Cloud
      link: /zh/cloud/aup-learning-cloud
    - theme: alt
      text: English
      link: /

features:
  - title: 统一环境基线
    details: 先完成 ROCm 10.0.0、PyTorch 2.13 与 uv 环境配置，为后续部署、微调和算子实践建立统一前置条件。
    link: /zh/00-environment/
  - title: 大模型部署
    details: 覆盖 LM Studio、vLLM、Ollama、llama.cpp，以及 Ryzen AI 上的 FastFlowLM / Lemonade（NPU + GPU）。
    link: /zh/01-deploy/
  - title: 大模型微调
    details: 以 Qwen3、Gemma4 等模型为例，记录 ROCm 环境下的 LoRA 微调实践。
    link: /zh/02-fine-tune/
  - title: 算子优化
    details: 从 AMD AI 硬件与 ROCm 软件栈出发，逐步进入 HIP 算子、PyTorch 自定义算子和性能优化。
    link: /zh/03-infra/
  - title: 参考资料
    details: 收集 ROCm、AMD GPU、AI 开发相关的优质资料，方便进一步查阅。
    link: /zh/04-references/
  - title: AMD 实践案例
    details: 汇总社区项目案例，包括本地智能体、模型训练、视觉应用和工具实践。
    link: /zh/05-amd-yes/
---

## 推荐学习路径

1. 先阅读 [基础环境](/zh/00-environment/)，完成 ROCm、PyTorch 与 Python 工具链配置。Ryzen AI 要用 NPU 时，再完成 [FastFlowLM](/zh/00-environment/fastflowlm) / [Lemonade](/zh/00-environment/lemonade)。
2. 再进入 [大模型部署](/zh/01-deploy/)，从 LM Studio、vLLM 或 FastFlowLM 等推理部署流程开始验证环境。
3. 环境稳定后继续阅读 [大模型微调](/zh/02-fine-tune/)，了解 ROCm 上的 LoRA 微调流程。
4. 如果希望深入底层性能与扩展能力，可以继续学习 [算子优化](/zh/03-infra/)。
5. 需要完整项目样例时，查看 [AMD 实践案例](/zh/05-amd-yes/)。

## 内容目录

| 模块 | 内容 |
| --- | --- |
| [基础环境](/zh/00-environment/) | ROCm 基础环境安装、配置、校验与 GPU 架构对照；Ryzen AI 另含 FastFlowLM / Lemonade NPU |
| [大模型部署](/zh/01-deploy/) | Qwen3、Gemma4、Qwen3.6 等模型的多框架本地部署（含 NPU） |
| [大模型微调](/zh/02-fine-tune/) | ROCm 环境下的大模型微调记录 |
| [算子优化](/zh/03-infra/) | AMD AI 硬件、ROCm 软件栈、HIP 算子与 PyTorch 自定义算子 |
| [参考资料](/zh/04-references/) | ROCm 与 AMD AI 生态相关资料 |
| [AMD 实践案例](/zh/05-amd-yes/) | 面向 AMD 平台的应用案例与社区项目 |
| [AMD 开发者云](/zh/cloud/amd-radeon-cloud) | AMD Radeon Cloud（算力积分兑换、容器与 SSH、作品集里的 Datawhale 合作模板、Token Factory 在线模型）与 AUP Learning Cloud |

## 适合读者

- 手头有 AMD GPU，希望在本地运行或微调大模型的学习者。
- 想要系统了解 ROCm 工作流，但缺少完整路径的开发者。
- 希望从推理部署进一步深入到算子开发和性能分析的实践者。
