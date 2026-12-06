---
title: "hello-rocm 文档"
description: "基于 AMD 平台的 AI 与 Agentic AI 入门实践手册（全栈总览先导课）—— 把你的 AMD 电脑，变成学习和工作的 AI 助手。"
mode: custom
---

<div class="hr-home">
<div class="hr-intro">
<div>

# hello-rocm

每个 AI 小白，从零开始，动手实践的第一站。 基于 AMD 平台的 AI 与 Agentic AI 入门实践手册（全栈总览先导课）—— 把你的 AMD 电脑，变成学习和工作的 AI 助手。

<div class="hr-start">

[从第 0 章导读出发](/hello-rocm/preview/dev_1.0/00-guide)
[首发实战：WorkBuddy 办公三件套](/hello-rocm/preview/dev_1.0/02-connect-tools/03-workbuddy-dashi-ppt)
[15 个趣味实战案例库](/hello-rocm/preview/dev_1.0/08-fun-cases)
[组队学习](/hello-rocm/preview/dev_1.0/learning)
[AMD Radeon Cloud](/hello-rocm/preview/dev_1.0/cloud/amd-radeon-cloud)
[ROCm 图谱](/hello-rocm/preview/dev_1.0/atlas/rocm/index.html)
[English](/hello-rocm/preview/dev_1.0/en)

</div>
</div>

![hello-rocm](/hello-rocm/preview/dev_1.0/images/logo.png)

</div>

## 文档分区

**[入门主线（第 0～6 章）](/hello-rocm/preview/dev_1.0/00-guide)**

从 3 分钟硬件体检、ROCm 10 与三大引擎部署，一路通关 WorkBuddy 办公、知识管理 MCP、中文 LoRA 微调与 Quark 量化加速。

**[15 大趣味实战案例（第 8 章）](/hello-rocm/preview/dev_1.0/08-fun-cases)**

覆盖大师 PPT、零幻觉填表、深度调研、公式精翻、离线会议纪要、Live2D 陪练与 OpenClaw 管家的五要素标准案例。

**[AMD 生态与免费云算力（第 9 章）](/hello-rocm/preview/dev_1.0/09-amd-ecosystem)**

一站速查全系 gfx 硬件架构、AMD 明星开源项目、Radeon Cloud / AUP 高校免费算力与 20 天纯云端组队打卡课表。

## 核心能力与实战直达

**[四大分档模型 × 三大引擎部署](/hello-rocm/preview/dev_1.0/01-first-model)**

主体采用 Gemma 4 E4B（入门）、Qwen3.5-9B & Gemma 4 12B（甜点）与 Qwen3.6-35B-A3B（旗舰），锁定三大标准引擎极速起跑。

**[零代码办公与编程先行](/hello-rocm/preview/dev_1.0/02-connect-tools)**

第一步直连 WorkBuddy（dashi-ppt-skill 一键导出可编辑 .pptx、AI 自动填表、定时处理办公事项）以及 Qoder 与 Codex。

**[个人知识库与可共享 MCP](/hello-rocm/preview/dev_1.0/04-mcp-and-skills)**

闯关 6 节本地提示词课，用 WorkBuddy + Obsidian 搭建双链笔记库，并用 FastMCP 封装成可分享给别人调用的「知识管理 MCP」。

**[第一次中文模型微调与评测](/hello-rocm/preview/dev_1.0/05-fine-tune)**

基于魔搭纯中文生态，完成弱智吧 5 分钟破冰、中文群通知抽取与 WeClone/小红书网感分身微调，跑通自建测试集前后对比。

**[AMD Quark 量化对比与自动加速](/hello-rocm/preview/dev_1.0/06-optimize-speed)**

全程零 C++ 代码！直观实测同一模型量化前后体积与速度差异，唤醒 hipBLASLt / AITER 融合算子并体验 Hyperloom 自动寻优。

**[简历作品集与 AMD 生态远航](/hello-rocm/preview/dev_1.0/07-portfolio-resume)**

沉淀五件套简历成果与 15 个趣味案例，汇聚 AMD 官方开源宝藏项目，并精准导流至 Datawhale 各垂直专精课程继续深造。

**引擎与办公直达**：[`llama-server`](/hello-rocm/preview/dev_1.0/01-first-model/03-llama-server) · [`lemonade-server`](/hello-rocm/preview/dev_1.0/01-first-model/04-lemonade-server) · [`vLLM`](/hello-rocm/preview/dev_1.0/01-first-model/05-vllm-server) · [WorkBuddy 接入](/hello-rocm/preview/dev_1.0/02-connect-tools/02-workbuddy-setup) · [大师 PPT 实战](/hello-rocm/preview/dev_1.0/02-connect-tools/03-workbuddy-dashi-ppt) · [自动填表与定时任务](/hello-rocm/preview/dev_1.0/02-connect-tools/04-workbuddy-excel-and-cron) · [Qoder IDE](/hello-rocm/preview/dev_1.0/02-connect-tools/05-qoder-ide) · [Codex CLI](/hello-rocm/preview/dev_1.0/02-connect-tools/06-codex-and-toy-cli)

**RAG、微调与加速**：[6 关提示词](/hello-rocm/preview/dev_1.0/03-prompt-and-rag/01-prompt-6-levels) · [Obsidian 双链知识库](/hello-rocm/preview/dev_1.0/03-prompt-and-rag/03-workbuddy-obsidian-rag) · [知识管理 MCP](/hello-rocm/preview/dev_1.0/04-mcp-and-skills/02-knowledge-mcp-server) · [LoRA 微调破冰](/hello-rocm/preview/dev_1.0/05-fine-tune/02-lora-and-ruozhiba) · [AMD Quark 量化对比](/hello-rocm/preview/dev_1.0/06-optimize-speed/02-quark-before-after) · [Hyperloom 自动寻优](/hello-rocm/preview/dev_1.0/06-optimize-speed/05-hyperloom-auto-opt)

**云算力与作品集**：[AMD Radeon Cloud](/hello-rocm/preview/dev_1.0/cloud/amd-radeon-cloud) · [AUP Learning Cloud](/hello-rocm/preview/dev_1.0/cloud/aup-learning-cloud) · [组队学习营](/hello-rocm/preview/dev_1.0/learning) · [20 天云端课表](/hello-rocm/preview/dev_1.0/learning/20-day-learning-plan) · [作品集五件套](/hello-rocm/preview/dev_1.0/07-portfolio-resume/02-portfolio-5-pieces) · [ROCm 软件栈图谱](/hello-rocm/preview/dev_1.0/atlas/rocm/index.html)

## 一键接入 AI 伴学 Skill

**hello-rocm Skill · 把本项目一键交给你的 AI 助手（复制粘贴给支持 Skills / Rules / Agent 配置的 AI 工具，自动加载 src/hello-rocm-skill）**

> 请使用当前仓库的 src/hello-rocm-skill 作为 hello-rocm Skill；如果你的工具支持 Skills、Rules 或 Agent 配置，请把它安装或加载到合适位置（例如 .claude/skills、.cursor/skills 或 .agents/skills），然后根据该 Skill 帮我学习、部署和排查 AMD ROCm。

## 🧭 6 站用户学习体验旅程（第 0 章 ～ 第 9 章）

| 站点与章节 | 你将亲手完成的核心实践 | 双向联动的 Datawhale 专精课程 |
|:---|:---|:---|
| **[第 0 章｜导读与硬件自检](/hello-rocm/preview/dev_1.0/00-guide)** | 3 分钟核对「绿/蓝/紫/云」四档配置，看懂“把 AMD 电脑变成 AI 助手”全景地图 | 全栈总览入口 |
| **[第 1 章｜直觉认知与三大引擎部署](/hello-rocm/preview/dev_1.0/01-first-model)** | 算清参数/显存/精度三本账，用 `llama-server` / `lemonade-server` / `vLLM` 拉起 `/v1` 服务 | 🔗 [`self-llm`](https://github.com/datawhalechina/self-llm) |
| **[第 2 章｜办公三件套与 IDE 接入](/hello-rocm/preview/dev_1.0/02-connect-tools)** | **首发重点**：WorkBuddy（`dashi-ppt-skill` 出 PPT + 自动填表 + 定时任务）+ `Qoder` + `Codex` | 🔗 [Datawhale WorkBuddy 教程](https://www.datawhale.cn/learn/content/382/8712?from=homepage) |
| **[第 3 章｜提示词闯关与个人知识库](/hello-rocm/preview/dev_1.0/03-prompt-and-rag)** | 6 关本地提示词训练 + 黑暗料理菜谱切分实验 + `WorkBuddy + Obsidian` 双链笔记库 | 🔗 [`all-in-rag`](https://github.com/datawhalechina/all-in-rag) |
| **[第 4 章｜知识管理 MCP 与 Skills](/hello-rocm/preview/dev_1.0/04-mcp-and-skills)** | 把个人知识库制作成可共享给别人调用的 **知识管理 MCP** + 自定义办公 `SKILL.md` | 🔗 [`hello-agents`](https://github.com/datawhalechina/hello-agents) |
| **[第 5 章｜第一次中文模型微调](/hello-rocm/preview/dev_1.0/05-fine-tune)** | 弱智吧破冰 + 中文通知抽取微调 + `WeClone` 微信分身/小红书种草体 + 自建测试集评测 | 🔗 [`happy-llm`](https://github.com/datawhalechina/happy-llm) |
| **[第 6 章｜AMD 量化与算子自动加速](/hello-rocm/preview/dev_1.0/06-optimize-speed)** | `AMD Quark` 单模型量化前后速度/大小实测对比 + 零 C++ 唤醒融合算子 + `Hyperloom` 自动优化 | 🔗 [`hello-gpu`](https://github.com/datawhalechina/hello-gpu) |
| **[第 7 章｜作品集与简历成果锻造](/hello-rocm/preview/dev_1.0/07-portfolio-resume)** | 打包个人 AI 作品集五件套、STAR 法则简历模板与高频面试追问指南 | 毕业深造驿站 |
| **[第 8 章｜15 个趣味实战案例库](/hello-rocm/preview/dev_1.0/08-fun-cases)** | 办公三件套置顶，100% 覆盖 8 大日常场景，统一「五要素模板 + 新手试学 FAQ」 | 全场景实战 |
| **[第 9 章｜AMD 优秀项目与资源百宝箱](/hello-rocm/preview/dev_1.0/09-amd-ecosystem)** | 汇聚 `amd/gaia`、`Hyperloom`、`Quark`、`AITER`、具身智能、推荐系统、HIP 算子与算力福利 | 生态进阶宝典 |


</div>
