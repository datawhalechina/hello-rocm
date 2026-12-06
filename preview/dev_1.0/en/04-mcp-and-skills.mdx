---
title: "第 4 章｜让助手长出手脚：MCP 与 Skills"
description: "把个人知识库做成可共享 MCP 与自定义 Skills"
slug: "04-mcp-and-skills"
sidebar:
  label: "4.1 ReAct 范式与 MCP 协议架构"
  order: 0
---

> **本章使命**：吃透智能体 **`观察 → 思考 → 行动`（ReAct）** 核心原理，用官方 `FastMCP` **把你在第 3 章搭好的 Obsidian 个人知识库封装成标准的「知识管理 MCP 服务」（既能自己跨软件调，也能打包给同学/同事直接调用！）**，再配上省显存的自定义办公 `SKILL.md` 与安全护栏，正式交付全书核心里程碑 —— **`个人学习助手 v2.0`**！

在第 3 章结束时，我们已经拥有了一个在 WorkBuddy 里很好用的 Obsidian 双链笔记库。但很快你就会遇到两个极具价值的进阶诉求：
1. **跨软件无缝互通**：当你在 **`Qoder` IDE** 里写代码遇到一个老报错，或者在 **`Codex CLI`** 终端里配环境时，难道还得切回 Obsidian 手动翻笔记？能不能让所有软件共享同一个“私人记忆插座”？
2. **把你的知识沉淀变成别人也能调用的服务**：如果你是课题组大师兄、课程助教或团队技术骨干，整理好了一套《实验室设备避坑指南》或《部门业务规范库》，**怎么把它做成一个标准的即插即用模块，发给师弟师妹或队友，让他们的本地 AI 助手一秒继承你的毕生功力？**

本章的主角 **MCP（Model Context Protocol）** 与 **Agent Skills（`SKILL.md`）**，正是当今 Agentic AI 时代最优雅的标准答案！

---

## 4.1 智能体架构基石：ReAct 范式与 MCP 标准化协议

### 一、ReAct（Reasoning + Acting）推理与行动交替范式

参考 **[Datawhale `hello-agents`](https://github.com/datawhalechina/hello-agents)** 中阐述的核心智能体设计范式，现代 Agent 并非一次性生成静态文本，而是通过 **`Thought（推理规划） → Action（工具调用） → Observation（环境观察）`** 的迭代闭环完成复杂任务：模型首先分析任务缺失的信息或所需操作（Thought），随后发起结构化工具调用（Action），在获取外部运行时返回的真实执行结果（Observation）后动态修正下一步策略，直至具备充分依据生成最终答复。

:::tip{title="通俗类比：人类工程师排查故障的“思考→动手→看结果”闭环"}
真正的智能体不像算命先生那样闭着眼一口气猜完答案，而更像资深工程师修 Bug：先心里盘算“得先查一下笔记里是怎么写的”（Thought），再伸手去敲命令翻知识库（Action），看到屏幕上返回的真实段落和文件路径后（Observation），再决定是直接写周报还是继续查下一个标签。
:::

```mermaid
flowchart LR
    U["🙋 你的复合任务<br/>例：查我笔记里的显存公式<br/>并按周报规范生成本周复盘"] --> T["🧠 思考 (Thought)<br/>我需要先调 search_notes<br/>查主人的笔记库，不能瞎编"]
    T --> A["🔌 行动 (Action)<br/>通过 MCP 标准协议调用<br/>知识管理 MCP Server"]
    A --> O["👀 观察 (Observation)<br/>拿到真实笔记摘要与<br/>精确出处路径"]
    O -->|"信息完备"| R["✅ 套用办公 SKILL.md<br/>输出规范周报并回写卡片"]
    O -.->|"还需查另一个标签"| T
```

---

### 二、MCP（Model Context Protocol，模型上下文协议）的架构价值

在 MCP 协议提出之前，AI 应用生态面临典型的 **`M × N` 集成复杂度困境**：若存在 M 个宿主客户端（如 WorkBuddy、`Qoder`、Codex CLI、IDE 插件）与 N 个外部数据源或工具（如笔记库、地图 API、Git、数据库），开发者必须按各个客户端的私有插件规范重复编写 M × N 套适配代码。

**MCP（Model Context Protocol）** 采用标准化的 **Client–Server 架构**（支持本地 `stdio` 标准输入输出管道与局域网 `SSE / Streamable HTTP` 传输层），统一了工具发现（Tools Listing）、参数 Schema 声明与执行结果的协议格式，从而将生态适配复杂度从 **M × N 降维至 M + N**：任何遵循 MCP 规范实现的工具服务端，均可无需修改代码直接接入任意支持 MCP 的智能体客户端。

:::tip{title="通俗类比：AI 世界的“USB-C 万能扩展坞标准”"}
以前每家厂商各用各的充电口，换台设备就得重新买线；MCP 就像统一后的 USB-C 标准接口——WorkBuddy、`Qoder`、Codex CLI 这些客户端全部自带 USB-C 母口（MCP Client），而你用几十行 Python 写好的“知识管理服务”就是一个标准 USB-C 扩展坞（MCP Server），写完一次，插进哪个软件都能即插即用。
:::

```mermaid
flowchart TB
    subgraph CLIENTS["🖥️ 任意智能体桌面 / IDE 客户端 (MCP Clients)"]
        C1["💼 WorkBuddy"]
        C2["💻 Qoder IDE"]
        C3["🛠️ Codex CLI"]
    end

    PROTOCOL(("🔌 标准 MCP 协议<br/>(stdio 本地管道 / SSE 局域网)"))
    C1 & C2 & C3 <==> PROTOCOL

    subgraph SERVERS["🧰 可自由插拔与分享的工具服务 (MCP Servers)"]
        M1["🌟 本章自研实战：知识管理 MCP<br/>(检索笔记 / 写双链卡片 / 按标签盘点)"]
        M2["🗺️ 外部现成生态：高德地图 MCP<br/>(查天气 / 算路线，见第8章旅行规划)"]
        M3["🌐 外部现成生态：Browser / Git MCP<br/>(网页自动化 / 仓库提交查询)"]
    end

    PROTOCOL <==> M1 & M2 & M3
```

---

### 三、热身小体验：MCP 到底有多简单？（8 行 JSON 的魔法）

在任何支持 MCP 的客户端（如 WorkBuddy 或 `Qoder` 的 `MCP Servers` 设置页）里，挂载一个 MCP 服务根本不需要改软件源码，本质上就是填一段短短的“启动说明书”：
- 如果是别人发布在 npm 上的现成工具（比如第 8 章智能旅行规划案例用到的大热门高德地图 MCP），填入 `npx` 命令和存在 `.env` 里的 API Key 就能立刻查天气排路线；
- 而更酷、完全零外部网络依赖的，是**亲手用 Python `FastMCP` 把你自己的本地知识库写成这样一个标准服务**！

---

## 🗺️ 本章 3 节硬核实战导航

1. 🌟 **[4.2 核心实战：把个人知识库制作成可共享的「知识管理 MCP Server」](/hello-rocm/preview/dev_1.0/en/04-mcp-and-skills/02-knowledge-mcp-server)**  
   *逐行剖析本仓库 [`src/main-assistant/knowledge_mcp/server.py`](https://github.com/datawhalechina/hello-rocm/blob/dev_1.0/src/main-assistant/knowledge_mcp/server.py) 满分源码，在 WorkBuddy 与 `Qoder` 跨软件打通，并学会打包离线分享与局域网 SSE 共享两种给别人调用的方式！*
2. 📦 **[4.3 模块化技能包 Agent Skills（`SKILL.md`）：拯救本地小模型显存的秘籍](/hello-rocm/preview/dev_1.0/en/04-mcp-and-skills/03-custom-office-skill)**  
   *算清为什么 `SKILL.md` 渐进式披露能省下 90% 系统提示词显存，亲手编写你的第一个办公自动核对技能并与知识库 MCP 联动！*
3. 🛡️ **[4.4 本地 Agent 安全护栏、`个人学习助手 v2.0` 验收与进阶导流（`hello-agents`）](/hello-rocm/preview/dev_1.0/en/04-mcp-and-skills/04-safety-guardrails)**  
   *配齐防越权、防死循环四大工程护栏，完成 `助手 v2.0` 里程碑验收，并定位引出第 5、6 章的两大优化方向！*

---

:::tip{title="🧪 本章开箱即跑实验箱"}
运行 [`src/labs/ch04_mcp_and_skills/generate_mcp_config.py`](https://github.com/datawhalechina/hello-rocm/blob/dev_1.0/src/labs/ch04_mcp_and_skills/generate_mcp_config.py) 可自动解析你电脑的真实绝对路径，一键打印零转义错误的 `stdio` 本地或 `sse` 局域网共享挂载 JSON！
:::

👉 挽起袖子，马上开始全书最有工程成就感的自研实战之一：**[4.2 核心实战：把个人知识库制作成可共享的「知识管理 MCP Server」](/hello-rocm/preview/dev_1.0/en/04-mcp-and-skills/02-knowledge-mcp-server)**！

