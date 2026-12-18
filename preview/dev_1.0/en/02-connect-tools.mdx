---
title: "第 2 章｜零代码办公与编程先行"
description: "把本地大模型接进 WorkBuddy、Qoder 与 Codex"
slug: "02-connect-tools"
sidebar:
  label: "2.1 OpenAI 兼容接口与安全沙箱规范"
  order: 0
---

> **本章使命**：不需要写一行后端代码！把你在第 1 章点亮的本地大模型（`llama-server` / `lemonade-server` / `vLLM`）像插电源一样接进桌面办公神器 **WorkBuddy** 与全离线编程助手 **`Qoder` / `Codex`**，亲手跑通 **大师 PPT 生成、AI 自动填表、日常定时任务自动化** 三大生产力杀手锏，正式建成 **`个人学习助手 v1.0`**！

在很多传统技术教程里，跑通模型后的下一章往往是让你去啃一堆枯燥的框架源码。但我们认为：**最好的学习动力，是今天下午就让本地 AI 替你干完原本要熬夜两小时的活！**

因此在本章中，我们优先面向 **每一位同学（无论你是文商科、理工科还是职场办公族）** 推出零代码的 **WorkBuddy 桌面智能体办公三件套**，随后再为有写代码需求的同学无缝打通 **`Qoder` IDE** 与 **`Codex CLI` / `toy-cli`**。

---

## 2.1 接口标准化原理：OpenAI 兼容 `/v1` API 如何解耦算力与上层应用

在第 1 章中，无论是 `llama-server`（`8080`）、`lemonade-server`（`13305`）还是 `vLLM`（`8000`），其核心服务能力均通过统一的 **OpenAI 兼容 REST API（`/v1` 接口规范）** 对外暴露。

这一协议层（主要包含 `/v1/models` 模型发现接口与 `/v1/chat/completions` 对话及工具调用接口）在系统架构中承担着 **“算力引擎与上层应用解耦”** 的关键角色：
- **标准化请求与响应契约**：无论底层模型采用 `GGUF` 还是 `safetensors` 格式、运行在 Radeon GPU 还是 XDNA 2 NPU 上，所有对话历史（`messages`）、工具声明（`tools`）及结构化调用指令（`tool_calls`）均遵循相同的 JSON Schema 进行序列化传输；
- **一次部署、全生态复用**：当本地服务在 `http://127.0.0.1:<端口>/v1` 就绪后，桌面办公软件 **WorkBuddy**、编程环境 **`Qoder`**、终端智能体 **`Codex CLI`** 以及第 8 章的各类开源应用，只需变更基础 URL 与模型标识符即可直接接入，无需修改任何底层代码。

:::tip{title="通俗类比：家电世界的“新国标三孔电源插座”"}
在行业标准尚未统一时，A 家的模型只能配 A 家的专用前端，换一款软件就得重写适配代码；而 `/v1` 接口就像墙上的通用三孔插座——你的 AMD 显卡在后台安静发电，对外只提供一个标准的 `127.0.0.1:端口/v1` 插孔，无论是做 PPT 的 WorkBuddy 还是写代码的 `Qoder`，插上地址就能直接通电干活。
:::

```mermaid
flowchart LR
    subgraph GPU["🔥 第 1 章：你的本机 AMD 算力底座"]
        direction TB
        E1["llama-server<br/>http://127.0.0.1:8080/v1"]
        E2["lemonade-server<br/>http://127.0.0.1:13305/v1"]
        E3["vLLM (ROCm)<br/>http://127.0.0.1:8000/v1"]
    end

    SOCKET(("🔌 标准 OpenAI<br/>/v1 万能插座"))
    E1 & E2 & E3 --> SOCKET

    SOCKET ==> WB["💼 2.2 WorkBuddy 办公桌面<br/>• dashi-ppt-skill 大师 PPT<br/>• 单据自动提取填 Excel<br/>• RRULE 定时自动办公"]
    SOCKET ==> QD["💻 2.3 Qoder 编程 IDE<br/>• 全离线代码补全与解释<br/>• 跨文件重构与单测生成"]
    SOCKET ==> CX["🛠️ 2.4 Codex CLI & toy-cli<br/>• 终端自动修 Bug 循环<br/>• 百行源码看透 Agent 本质"]
```

---

## 🛡️ 工程安全前置：本地智能体沙箱与权限管控三条原则

从本章开始，接入的 **WorkBuddy（Craft 模式）**、**`Qoder`** 与 **`Codex`** 均属于具备本地文件读写及命令行执行权限的 **Agentic AI（行动派智能体）**，而不再是只生成文本的对话界面。为有效防范模型理解偏差导致的误删或越权写入风险，请严格遵循以下三条工程规范：

### 原则一：目录权限隔离 —— 仅在纯英文专用沙箱目录（Sandbox）中授权工作区
- ❌ **高风险操作**：切勿将 **「桌面（Desktop）」**、**「我的文档」**、**`C:\` 根目录** 或 **`~` 用户主目录** 直接设为 Agent 的授权工作区；
- ✅ **规范做法**：建立独立的纯英文沙箱目录（如 `D:\ai_workspace\sandbox` 或 `~/ai_workspace/sandbox`），仅将待处理的原始文档副本放入其中供智能体读写，确保原始资料物理隔离。

### 原则二：存储路径合规 —— 模型权重与产物统一置于非系统盘纯英文路径
- 延续 [1.2 节](/hello-rocm/preview/dev_1.0/en/01-first-model/02-rocm-env-setup) 的环境约定，工作区、PPT 渲染缓存及知识库目录均部署在空间充裕的非系统盘，且全路径**避免包含中文、空格及特殊字符**。

### 原则三：非破坏性写入 —— 批量重命名与写表坚持 `Dry-Run` 预览与副本输出
- 执行批量文件整理或 Excel 数据回填任务时，在指令中明确要求：  
  *“请先输出拟修改文件的预览对照表（或将汇总结果新建写入 `output/` 子目录），**禁止直接删除或覆盖 `inbox/` 下的原始文件**。”*

### ⚡ 现在花 10 秒初始化你的本章专属安全沙箱

打开终端复制运行下面这一行命令，为我们马上要做的 PPT 生成、自动填表和定时任务建好标准目录结构：

```bash
# Linux / macOS 在 ~/ai_workspace 下创建（Windows PowerShell 可改为 mkdir D:\ai_workspace\sandbox\inbox_docs, D:\ai_workspace\sandbox\output）
mkdir -p ~/ai_workspace/sandbox/inbox_docs ~/ai_workspace/sandbox/output
```

---

## 🗺️ 本章 5 节保姆级实操导航

本仓库已在 **[`src/configs/`](https://github.com/datawhalechina/hello-rocm/tree/dev_1.0/src/configs)** 目录下为你提前备好了经过自动化测试校验的 **WorkBuddy、`Qoder` 与 `Codex` 标准配置文件模板**，跟着下面 5 节一步步点亮即可：

1. 🌟 **[2.2.1 接入 WorkBuddy 桌面智能体：三大引擎配置与五大避坑指南](/hello-rocm/preview/dev_1.0/en/02-connect-tools/02-workbuddy-setup)**  
   *手把手打通本地模型与 WorkBuddy，彻底避开 `/v1` 路径写重、空 API Key 与 `4K` 上下文截断三大新手深坑。*
2. 🎨 **[2.2.2 办公王牌实战一：用 `dashi-ppt-skill`（大师 PPT）3 分钟生成原生可编辑 PPT](/hello-rocm/preview/dev_1.0/en/02-connect-tools/03-workbuddy-dashi-ppt)**  
   *全书只用大师 PPT Skill！内置 1,020 套专业版式与浏览器可视化微调台，一键导出 WPS / PowerPoint 原生可编辑 `.pptx`。*
3. 📊 **[2.2.3 办公王牌实战二与三：AI 自动填 Excel 报表 + 定时任务日常办公值守](/hello-rocm/preview/dev_1.0/en/02-connect-tools/04-workbuddy-excel-and-cron)**  
   *对齐 Datawhale WorkBuddy 官方教程：批量抽取杂乱报销单写入 Excel（缺失项自动标 `待确认`），并配好每天自动巡检的定时任务！*
4. 💻 **[2.3 接入 `Qoder` 全离线 AI 编程助手：代码解释、跨文件重构与单测生成](/hello-rocm/preview/dev_1.0/en/02-connect-tools/05-qoder-ide)**  
   *断网也能丝滑写代码！把 `Gemma 4 12B` / `Qwen3.5-9B` 接进 `Qoder` IDE 完成三大真实编程闯关。*
5. 🛠️ **[2.4 接入 `Codex CLI` 终端智能体 & 百行源码解剖 `toy-cli`](/hello-rocm/preview/dev_1.0/en/02-connect-tools/06-codex-and-toy-cli)**  
   *先体验命令行自动修 Bug，再用 20 分钟逐行拆解本仓库经典百行 Python 智能体 `toy-cli`，一眼看穿所有 Agent 的底层循环！*

---

:::tip{title="🧪 本章开箱即跑实验箱"}
[`src/labs/ch02_office_and_agents/`](https://github.com/datawhalechina/hello-rocm/tree/dev_1.0/src/labs/ch02_office_and_agents) 已内置 `init_office_sandbox.py`（一键生成汇报提纲与缺项报销单）、`auto_excel_extractor.py`（`Dry-Run` 预览与 `待确认` 填表核验）及 `mini_toy_cli.py`！
:::

👉 确认第 1 章的模型服务窗口正在后台运行后，马上开启第一波生产力暴击：**[2.2.1 接入 WorkBuddy 桌面智能体：三大引擎配置与五大避坑指南](/hello-rocm/preview/dev_1.0/en/02-connect-tools/02-workbuddy-setup)**！

