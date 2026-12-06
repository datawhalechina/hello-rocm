---
title: "0.4 课程全景地图、跨课程引用体系与 hello-rocm Skill 伴学安装"
slug: "00-guide/04-roadmap-and-skill"
sidebar:
  label: "0.4 课程全景地图、导流表与伴学 Skill"
  order: 2
---

> **本节目标**：一图看懂 `hello-rocm 2.0` 作为 **Datawhale AI 全栈总览先导课** 的章节蓝图与六大专精课程导流关系，并用 3 分钟把本仓库自带的 **`hello-rocm Skill` 伴学助教** 安装就位。

---

## 一、课程定位：AI 全栈知识体系的先导枢纽

在学习 AI 工程时，初学者常面临路径选择困境：不知应当先学习模型推理部署、RAG 检索增强、Agent 工具编排，还是先切入模型微调与 GPU 算子优化。

**`hello-rocm 2.0` 的定位是「AI 与 Agentic AI 全栈总览先导课（Overview Hub）」**：
1. **横向贯通工程闭环**：聚焦底层核心原理与端到端实践，引导学习者在 AMD 平台上完整跑通 **「环境配置与模型部署 → 办公与 IDE 接入 → 提示词工程与知识库 RAG → MCP 与 Skills 扩展 → 中文 LoRA 微调 → 量化与算子提速 → 作品集整理」** 全流程；
2. **纵向衔接专精课程**：在建立全局工程认知后，若希望在某一垂直方向继续深入（例如多模态部署、RAG 重排评估、智能体框架底层实现、Transformer 预训练或 HIP/Triton 算子开发），各章末尾均提供对应 **Datawhale 专精课程** 的直接衔接入口。

```mermaid
flowchart TB
    subgraph HUB["🌟 hello-rocm 2.0：AI 与 Agentic AI 入门实践第一站（全栈总览先导课）"]
        direction LR
        C0["第 0 章<br/>硬件体检与导读"] --> C1["第 1 章<br/>ROCm 10 环境与三大引擎部署"]
        C1 --> C2["第 2 章<br/>WorkBuddy 办公三件套 & Qoder"]
        C2 --> C3["第 3 章<br/>6 级提示词 & 私人笔记 RAG"]
        C3 --> C4["第 4 章<br/>可共享知识管理 MCP & SKILL"]
        C4 --> C5["第 5 章<br/>中文 LoRA 微调 & 数字分身"]
        C5 --> C6["第 6 章<br/>Quark 量化对比 & 算子提速"]
        C6 --> C789["第 7～9 章<br/>作品集简历 · 15 大案例 · AMD 生态"]
    end

    C1 ==>|"深入百种开源模型部署"| D1["🔗 datawhalechina/self-llm<br/>《开源大模型食用指南》"]
    C2 ==>|"深入职场全场景智能办公"| D2["🔗 Datawhale WorkBuddy 官方教程<br/>办公技能包与自动化深造"]
    C3 ==>|"深入高级检索/重排/评估"| D3["🔗 datawhalechina/all-in-rag<br/>《大模型 RAG 全栈技术实战》"]
    C4 ==>|"深入多智能体协同框架设计"| D4["🔗 datawhalechina/hello-agents<br/>《从零构建智能体系统》"]
    C5 ==>|"深入从零手搓大模型预训练与对齐"| D5["🔗 datawhalechina/happy-llm<br/>《大模型原理与实践教程》"]
    C6 ==>|"深入 GPU 底层架构与手写算子"| D6["🔗 datawhalechina/hello-gpu<br/>《GPU 架构与算子优化实战》"]
```

### 📚 本课程与 Datawhale 六大兄弟课程双向引用速查表

| 本书所在章节 | 你在本书亲手掌握的核心能力（0 → 1 实战闭环） | 学完本章后无缝衔接的专精课程（1 → 100 纵深进阶） |
|:---|:---|:---|
| **[第 1 章：环境配置与三大引擎部署](/hello-rocm/preview/dev_1.0/en/01-first-model)** | 算清显存三本账，配好 ROCm 10 + PyTorch，熟练拉起 `llama-server` / `lemonade-server` / `vLLM` 四大主体模型 | 🔗 **[`self-llm`（开源大模型食用指南）](https://github.com/datawhalechina/self-llm)**：探索上百款开源大模型的全套部署与微调配方 |
| **[第 2 章：WorkBuddy 办公三件套与 Qoder](/hello-rocm/preview/dev_1.0/en/02-connect-tools)** | 用 **`dashi-ppt-skill`（大师 PPT）** 生成原生可编辑 PPT、批量单据自动填 Excel、配置 RRULE 定时办公任务，接入 `Qoder` 与 `Codex` | 🔗 **[Datawhale WorkBuddy 官方教程](https://www.datawhale.cn/learn/content/382/8712?from=homepage)**：解锁更多桌面级职场智能体办公流 |
| **[第 3 章：6 级提示词与私人笔记库 RAG](/hello-rocm/preview/dev_1.0/en/03-prompt-and-rag)** | 掌握 6 级提示词阶梯、食谱切分直觉，零代码搭建 `WorkBuddy + Obsidian` 本地双链知识库 | 🔗 **[`all-in-rag`（大模型 RAG 全栈实战）](https://github.com/datawhalechina/all-in-rag)**：攻克混合检索、Rerank 重排、GraphRAG 与 RAGAS 评估 |
| **[第 4 章：可共享知识管理 MCP 与 SKILL](/hello-rocm/preview/dev_1.0/en/04-mcp-and-skills)** | 用 `FastMCP` 把个人知识库封装成**可分享给他人调用的 MCP 服务**，编写自定义办公 `SKILL.md` 与安全护栏 | 🔗 **[`hello-agents`（从零构建智能体）](https://github.com/datawhalechina/hello-agents)**：手写 ReAct / Plan-and-Solve 框架与多智能体编排 |
| **[第 5 章：中文 LoRA 微调与数字分身](/hello-rocm/preview/dev_1.0/en/05-fine-tune)** | 跑通弱智吧破冰实验、中文通知 JSON 精准提取微调、微调前后客观评测与 `WeClone` 微信分身/小红书种草体 | 🔗 **[`happy-llm`（大模型原理与实践）](https://github.com/datawhalechina/happy-llm)**：从零手写 Transformer，贯通预训练、SFT 与 DPO/GRPO 强化对齐 |
| **[第 6 章：Quark 量化对比与零 C++ 算子加速](/hello-rocm/preview/dev_1.0/en/06-optimize-speed)** | 用 `TraceLens` 找瓶颈、跑通单模型 **AMD Quark** 量化前后体积/速度对比、开启 `AITER` 与 `Hyperloom` 自动寻优 | 🔗 **[`hello-gpu`（GPU 架构与算子优化）](https://github.com/datawhalechina/hello-gpu)**：深入 CU / Wavefront / LDS 硬件底层，手写极致 HIP 与 Triton 算子 |

---

## 二、两种推荐通关节奏：按你的空闲时间自由选择

你可以把本手册当作周末突击营，也可以当作系统进阶课：

- **🏃 路线 A：周末 6 小时「实用爽感速通线」（强烈推荐零基础与非计算机专业同学）**
  - **周六上午（2 小时）**：学完 **第 0 章 + 第 1 章**（选好 `Gemma 4 E4B` 或 `Qwen3.5-9B`，用 `llama-server` 或 `lemonade-server` 点亮本地 `/v1` 接口）；
  - **周六下午（2 小时）**：直冲 **第 2 章**（在 WorkBuddy 里跑通 `dashi-ppt-skill` 生成第一份 PPT + 自动填 Excel + 定时任务）；
  - **周日下午（2 小时）**：完成 **第 3 章 + 第 4 章**（接入 Obsidian 笔记库并打包成可分享的「知识管理 MCP」），再去 **[第 8 章案例超市](/hello-rocm/preview/dev_1.0/en/08-fun-cases)** 挑 2 个最感兴趣的案例边玩边晒！
- **🧗 路线 B：完整 10 章「全栈硬核求职通关线」（适合准备秋招/春招、科研或参加 [20 天组队学习营](/hello-rocm/preview/dev_1.0/en/learning/20-day-learning-plan) 的同学）**
  - 按 **第 0 章 → 第 9 章** 顺序逐节实操，完整产出 5 件套作品集数据（含第 5 章中文微调客观胜率表与第 6 章 AMD Quark 量化测速表），最后在第 7 章直接打磨成高含金量 STAR 简历项目并投递实战！

---

## 三、起跑前必装神器：3 分钟配置 `hello-rocm Skill` 专属伴学助教

为了防止你在装驱动、拉模型或配客户端时因为漏看一个小参数而卡壳，我们把全书所有 **四大主体模型选型、三大引擎标准启动命令、WorkBuddy 五大高频报错急救方案以及章节速查索引** 浓缩成了一个标准的 Agent 技能包 —— **[`src/hello-rocm-skill`](https://github.com/datawhalechina/hello-rocm/tree/dev_1.0/src/hello-rocm-skill)**！

只要把它放进你的 AI 编程或桌面助手（WorkBuddy、`Qoder`、Codex CLI 或 Claude Code），它就会立刻变身最懂你显卡的 **24 小时贴身助教**。

### Step 1：把本仓库克隆到纯英文工作目录

:::warning{title="路径避坑铁律"}
在 Windows 或 Linux 上存放代码、模型和沙箱文件夹时，**请务必使用纯英文且不含空格的路径**（例如 `D:\ai_workspace\hello-rocm` 或 `~/ai_workspace/hello-rocm`），避免部分底层 C++/Python 工具链因中文字符或空格路径解析失败！
:::

```bash
# 创建清爽的纯英文工作区目录并克隆本仓库
mkdir -p ~/ai_workspace && cd ~/ai_workspace
git clone https://github.com/datawhalechina/hello-rocm.git
cd hello-rocm
```

*(Windows PowerShell 同学若希望放在非系统盘如 D 盘，可执行：`mkdir D:\ai_workspace; cd D:\ai_workspace; git clone https://github.com/datawhalechina/hello-rocm.git`)*

### Step 2：一行命令安装 `hello-rocm-skill`

你可以根据手头已有的客户端任选一种挂载方式（哪怕现在还没装客户端也没关系，第 2 章装好 WorkBuddy 和 `Qoder` 后随时回来执行这一行即可）：

```bash
# 方式 1：安装到项目级/全局标准 .agents/skills 目录（WorkBuddy、Qoder、Codex 通用识别）
mkdir -p ~/.agents/skills
cp -r ./src/hello-rocm-skill ~/.agents/skills/hello-rocm-skill

# 方式 2：如果你使用 Claude Code，也可同步复制到 ~/.claude/skills
mkdir -p ~/.claude/skills
cp -r ./src/hello-rocm-skill ~/.claude/skills/hello-rocm-skill
```

### Step 3：复制这 3 句口令试一试你的伴学助教！

安装完成后，打开支持 `SKILL.md` 的助手对话框，随时输入类似下面的大白话提问：
1. 💬 *“我的电脑是 AMD RX 7800 XT 16G 显存，按 hello-rocm 2.0 课程推荐我该选哪款主体模型、用哪个引擎启动命令？”*
2. 💬 *“我在 WorkBuddy 里连本地 llama-server 提示无响应或工具调用被截断，帮我按 hello-rocm 排错清单检查一下！”*
3. 💬 *“我想学怎么把自己的 Obsidian 笔记做成 MCP 给同学调用，应该看 hello-rocm 第几章哪个源码文件？”*

---

## 🎉 第 0 章收官：开启实战之旅

至此，你已完成硬件规格核对、主体模型选型、全栈学习路线梳理及伴学助教配置。接下来进入第 1 章，正式在本地或云端环境中部署并启动你的第一项大模型推理服务：

➡️ **[进入第 1 章｜跑通你的第一个本地大模型：环境配置与三大引擎极速部署](/hello-rocm/preview/dev_1.0/en/01-first-model)**

