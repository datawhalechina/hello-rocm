---
name: hello-rocm
description: "Read the hello-rocm docs instead of answering from memory. 每个 AI 小白，从零开始，动手实践的第一站 —— 基于 AMD 平台的 AI 与 Agentic AI 入门实践手册 Use when a task involves hello-rocm: how it works, how to set it up or configure it, or its API."
---

# hello-rocm

每个 AI 小白，从零开始，动手实践的第一站 —— 基于 AMD 平台的 AI 与 Agentic AI 入门实践手册

This skill points you at the hello-rocm docs, at https://datawhalechina.github.io/hello-rocm/preview/dev_1.0. When a task involves hello-rocm, read the relevant page before relying on what you remember: the docs are the source of truth, and they change.

## Reading the docs

- Any page as Markdown: add `.md` to its URL (the home page is https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/index.md). Every page link below already points at the Markdown.
- [llms.txt](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/llms.txt): every page with a one-line summary.
- [llms-full.txt](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/llms-full.txt): every page in one file, for when you need all of it.
- [JSON API](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/api/docs/pages.json): the page index, with each page as JSON and Markdown.

## Pages

- [hello-rocm 文档](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/index.md): 基于 AMD 平台的 AI 与 Agentic AI 入门实践手册（全栈总览先导课）—— 把你的 AMD 电脑，变成学习和工作的 AI 助手。

### 入门主线（第 0～6 章）

#### 第 0 章｜导读与体验旅程

- [第 0 章｜欢迎来到本地 AI 世界](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/00-guide.md): 课程导读与你的成长旅程
- [0.3 3 分钟硬件体检、四大主体模型选型与免费云算力指南](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/00-guide/03-hardware-and-cloud.md)
- [0.4 课程全景地图、跨课程引用体系与 hello-rocm Skill 伴学安装](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/00-guide/04-roadmap-and-skill.md)

#### 第 1 章｜环境与三大引擎

- [第 1 章｜跑通你的第一个本地大模型](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/01-first-model.md): ROCm 10 环境与三大标准引擎部署
- [1.1 核心概念解析：参数量、量化精度与显存占用模型](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/01-first-model/01-model-intuition.md)
- [1.2 保姆级基础环境与 ROCm 10.0.0 配置指南](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/01-first-model/02-rocm-env-setup.md): Windows 11 / Ubuntu 24.04 / 云算力
- [1.3 标准引擎一：llama-server（llama.cpp）轻量全能部署实战](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/01-first-model/03-llama-server.md): 端口 8080
- [1.4 标准引擎二：lemonade-server AMD AI PC 原生双擎部署实战](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/01-first-model/04-lemonade-server.md): 端口 13305
- [1.5 标准引擎三：vLLM 工业级高并发部署](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/01-first-model/05-vllm-server.md): 三大引擎横评与 self-llm 导流 · 端口 8000

#### 第 2 章｜办公先行与 IDE

- [第 2 章｜零代码办公与编程先行](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/02-connect-tools.md): 把本地大模型接进 WorkBuddy、Qoder 与 Codex
- [2.2.1 接入 WorkBuddy 桌面办公智能体](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/02-connect-tools/02-workbuddy-setup.md): 三大引擎配置与五大避坑指南
- [2.2.2 办公王牌实战一](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/02-connect-tools/03-workbuddy-dashi-ppt.md): 用 dashi-ppt-skill（大师 PPT）3 分钟生成原生可编辑 PPT
- [2.2.3 办公王牌实战二与三](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/02-connect-tools/04-workbuddy-excel-and-cron.md): AI 自动填表（Excel）与定时任务日常办公自动化
- [2.3 接入 Qoder 全离线 AI 编程助手](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/02-connect-tools/05-qoder-ide.md): 代码解释、重构与单测生成实战
- [2.4 接入 Codex CLI 终端智能体](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/02-connect-tools/06-codex-and-toy-cli.md): 百行源码解剖 toy-cli

#### 第 3 章｜提示词与知识库

- [第 3 章｜让助手读懂你：提示词与 RAG](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/03-prompt-and-rag.md): 6 级提示词工程与私人笔记库 RAG 实战
- [3.1 提示词闯关实训：6 关彻底驯服本地中小模型](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/03-prompt-and-rag/01-prompt-6-levels.md)
- [3.2 RAG 流水线与文档分块对比实验](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/03-prompt-and-rag/02-chunking-intuition.md)
- [3.3 & 3.4 私人第二大脑实战](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/03-prompt-and-rag/03-workbuddy-obsidian-rag.md): WorkBuddy + Obsidian 双链知识库与 10 题防幻觉自测

#### 第 4 章｜知识管理 MCP

- [第 4 章｜让助手长出手脚：MCP 与 Skills](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/04-mcp-and-skills.md): 把个人知识库做成可共享 MCP 与自定义 Skills
- [4.2 核心实战：把个人知识库制作成可共享的「知识管理 MCP Server」](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/04-mcp-and-skills/02-knowledge-mcp-server.md)
- [4.3 模块化技能包 Agent Skills（SKILL.md）](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/04-mcp-and-skills/03-custom-office-skill.md): 省显存原理与手写办公技能实战
- [4.4 本地 Agent 安全护栏](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/04-mcp-and-skills/04-safety-guardrails.md): 个人学习助手 v2.0 验收与进阶导流

#### 第 5 章｜第一次中文微调

- [第 5 章｜亲手做第一次中文模型微调](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/05-fine-tune.md): 能力不够？LoRA 实战与自建测试集客观评测
- [5.2 LoRA 低秩自适应原理](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/05-fine-tune/02-lora-and-ruozhiba.md): 显存模型与中文微调破冰实验
- [5.3 主线实战：中文办公群通知 JSON 精准提取微调](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/05-fine-tune/03-office-json-sft.md): 含隐私脱敏铁律
- [5.4 微调前后客观评测实战](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/05-fine-tune/04-eval-before-after.md): 基于自建中文测试集的量化对比
- [5.5 趣味进阶专场（网感与分身）](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/05-fine-tune/05-weclone-and-xhs.md): WeClone 微信聊天数字分身与小红书爆款种草体

#### 第 6 章｜量化与自动加速

- [第 6 章｜AMD 量化对比与自动加速](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/06-optimize-speed.md): 速度不够？AMD Quark 量化对比、零 C++ 算子加速与 Hyperloom 自动寻优
- [6.2 AMD 官方量化实战](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/06-optimize-speed/02-quark-before-after.md): 用 AMD Quark 压缩单个模型并对比前后速度与大小
- [6.3 零 C++ 代码算子加速](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/06-optimize-speed/03-zero-cpp-operators.md): 三招唤醒 @torch.compile、hipBLASLt 与 AITER
- [6.4 智能体秒回绝招](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/06-optimize-speed/04-agent-prefix-caching.md): Prefix Caching 前缀缓存、投机采样与 NPU + GPU 异构双打
- [6.5 压轴闭环：结合 AMD-AGI/Hyperloom 与 AMD Skills 全自动寻优](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/06-optimize-speed/05-hyperloom-auto-opt.md)

### 作品、案例与生态（第 7～9 章）

#### 第 7 章｜作品集与简历

- [第 7 章｜作品集打包与高分简历锻造](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/07-portfolio-resume.md): 收获时刻：写下你的成功故事、打包五件套作品集与锻造高分简历
- [7.2 个人 AI 作品集「五件套」标准仓库打包指南](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/07-portfolio-resume/02-portfolio-5-pieces.md)
- [7.3 STAR 法则高分简历项目模板](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/07-portfolio-resume/03-star-resume-interview.md): 6 道高频面试追问拆解与毕业深造驿站

#### 第 8 章｜15 篇趣味案例

- [第 8 章｜15 篇趣味实战案例超市](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases.md): 学以致用：15 篇独立五要素趣味实战案例（办公置顶 · 覆盖 8 大场景）
- [Case 01：一句话文档变可编辑汇报 PPT](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-01-dashi-ppt.md): WorkBuddy + dashi-ppt-skill 大师级制稿流
- [Case 02：AI 零幻觉自动填 Excel 与杂乱文件夹智能归档](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-02-auto-excel-archive.md): 告别手工抄单与桌面混乱
- [Case 03：用 WorkBuddy AI 定时任务自动处理日常办公事项](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-03-scheduled-office.md): 每天早 9 点的零成本数字秘书
- [Case 04：全本地万字深度调研报告专家](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-04-local-deep-research.md): 用 Local Deep Research 零账单跑满多轮深挖
- [Case 05：多篇英文文献横评对比表](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-05-paper-review-ppt.md): 组会汇报 PPT 一键串联生成
- [Case 06：公式图表纹丝不乱](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-06-pdf-math-translate.md): 双语学术论文精翻神器（PDFMathTranslate + 本地高并发）
- [Case 07：WorkBuddy + Obsidian 双链第二大脑](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-07-obsidian-knowledge-mcp.md): 可共享「知识管理 MCP」
- [Case 08：复习讲义秒变双人对话播客](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-08-podcast-and-weclone.md): WeClone 分身联动 · 全隐私本地版 NotebookLM
- [Case 09：全离线保密会议与网课实时纪要神器](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-09-offline-meeting-minutes.md): Meetily + 本地语音转写闭环
- [Case 10：桌面 Live2D 实时语音伴侣与英语口语陪练](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-10-live2d-voice-tutor.md): 随时插话打断的零尴尬口语私教
- [Case 11：Qoder 全离线 AI 编程搭档](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-11-qoder-offline-ide.md): 断网环境与内网代码重构单测生成实战
- [Case 12：终端自主修 Bug 智能体与百行源码手搓](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-12-codex-and-toy-cli.md): Codex CLI & toy-cli 双重修炼
- [Case 13：网页自动化操控与高德 MCP 智能旅行规划师](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-13-travel-planner-browser.md): 多智能体查天气算路线全自动出路书
- [Case 14：24 小时全隐私飞书/多端个人管家中枢](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-14-openclaw-hub.md): OpenClaw + 旗舰 Qwen3.6-35B-A3B 实战
- [Case 15：从扫雷推理挑战赛](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/case-15-minesweeper-and-game-ai.md): 《我的世界》AI 搭档到文字跑团剧场 · 边玩游戏边悟透 Agent 工程哲学
- [Case XX：\[案例标题\]](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/08-fun-cases/_CASE_TEMPLATE.md): [一句话点明实用获得感的副标题]

#### 第 9 章｜AMD 生态百宝箱

- [第 9 章｜AMD 开源生态与硬件百宝箱](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/09-amd-ecosystem.md): 拓展视野：AMD 官方明星开源项目、前沿行业案例与全系硬件百宝箱
- [9.2 前沿科研与工业高阶案例精讲](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/09-amd-ecosystem/02-research-and-industry-cases.md): 从具身智能、推荐系统到多卡预训练
- [9.3 自包含权威速查百宝箱](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/09-amd-ecosystem/03-hardware-dictionary-and-cloud.md): 全系 AMD gfx 硬件大字典、云算力与开源共建

### 云算力与组队学习

- [组队学习](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/learning.md): hello-rocm × Datawhale 组队学习营入口，提供免费 AMD GPU 算力与官方联合结营证书
- [20 天组队学习计划](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/learning/20-day-learning-plan.md): hello-rocm 20 天组队学习课表：纯 GPU + ROCm 云平台、无图形化操作，vLLM 与 llama.cpp 部署、LoRA 微调、HIP 算子优化与一个案例实战
- [AMD Radeon Cloud](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/cloud/amd-radeon-cloud.md): AMD Radeon Cloud 云算力平台使用教程与登录入口
- [AUP Learning Cloud](https://datawhalechina.github.io/hello-rocm/preview/dev_1.0/cloud/aup-learning-cloud.md): AUP Learning Cloud 远程 JupyterHub/Code Server 使用指南与登录入口
