---
title: "4.3 模块化技能包 Agent Skills（SKILL.md）"
description: "省显存原理与手写办公技能实战"
slug: "04-mcp-and-skills/03-custom-office-skill"
sidebar:
  label: "4.3 SKILL.md 省显存原理与办公技能"
  order: 2
---

> **本节目标**：彻底搞懂 **MCP 与 `SKILL.md` 的黄金分工**，从第 1 章“显存草稿本（KV Cache）”视角算清为什么 `SKILL.md` 的 **渐进式披露（Progressive Disclosure）** 是本地 8G/16G 显卡的救星，并亲手编写加载本仓库的 **`weekly-office-check` 办公技能包**，与你的「知识管理 MCP」双剑合璧！

---

## 一、职责解耦：MCP 与 Agent Skills（`SKILL.md`）的架构分工

在构建复杂智能体系统时，**MCP** 与 **Agent Skills（`SKILL.md`）** 分别承担了截然不同的职责层级：
- **🔌 MCP（Model Context Protocol）—— 能力与数据接入层**：负责向模型暴露原子化的外部工具接口与数据读写权限（例如文件检索 `search_notes`、数据库查询、地图路径规划 API）。MCP 界定了智能体 **“能够访问哪些外部资源与执行何种原子动作”**；
- **📘 Agent Skills（`SKILL.md`）—— 领域工作流与行为规范层**：负责封装特定业务场景下的操作规程、格式契约、异常兜底策略及工具组合顺序（例如周报必须遵循“交付/风险/下周计划”三段结构、缺失字段统一标注 `待确认`）。`SKILL.md` 界定了智能体 **“应当遵循何种专业标准与流程来组合调用工具”**。

:::tip{title="通俗类比：“硬件工具箱”与“岗位标准作业指导书（SOP）”"}
光给新员工配一把螺丝刀和一套数据库账号（MCP 工具箱），他虽然能拧螺丝、查数据，但依然不知道你们团队的周报要分几段、报销单缺项怎么标；而 `SKILL.md` 就是发给他的《岗位 SOP 手册》，让他既手里有工具，心里又有章法。
:::

---

## 二、渐进式披露（Progressive Disclosure）：端侧显存优化的上下文加载机制

一个常见的工程疑问是：*“为什么不把写周报、审代码、排错与文案创作的所有规范全部写入全局系统提示词（System Prompt）中？”*

从第 1.1 节建立的显存占用模型出发，在端侧 8G/16G 显卡上全量注入所有规范会导致严重的上下文膨胀与 KV Cache 浪费。`SKILL.md` 通过 **三层渐进式披露（Progressive Disclosure）** 机制实现了按需加载：

```mermaid
flowchart TB
    subgraph BAD["❌ 传统做法：10 套规矩硬塞进全局 System Prompt"]
        B1["你只问一句：今天星期几？"] --> B2["客户端被迫把 15,000 字无关规矩<br/>全部塞进当前上下文发给显卡！"]
        B2 --> B3["💥 后果：白占 ~1.2GB KV Cache 显存<br/>首字等待暴增 4 秒，还容易把小模型看串台！"]
    end

    subgraph GOOD["✅ 现代 SKILL.md：三层渐进式按需披露 (Progressive Disclosure)"]
        G1["平时待机：仅加载每个 SKILL.md 顶部的<br/>name + description 两行目录 (~40 Tokens/个！)"] --> G2["当你提到『帮我做本周周报核对』时<br/>智能体按目录精准翻开 weekly-office-check/SKILL.md"]
        G2 --> G3["🚀 效果：平时零显存负担，用时百发百中<br/>还可按需继续读取 references/ 子手册！"]
    end
```

三层加载生命周期如下：
1. **第 1 层（元数据索引层，常驻仅数十 Tokens）**：会话初始化时，客户端仅将各技能目录 `SKILL.md` 头部 YAML 中的 `name` 与 `description` 注入系统提示词；
2. **第 2 层（主体规程层，意图匹配时按需读取）**：仅当用户输入触发特定技能的 `description` 语义边界时，智能体才读取该 `SKILL.md` 完整正文；
3. **第 3 层（参考附件层，深度排障时按需下钻）**：如第 0.4 节 [`src/hello-rocm-skill/references/`](https://github.com/datawhalechina/hello-rocm/tree/dev_1.0/src/hello-rocm-skill/references) 中的长篇排错手册，仅在遇到对应细分问题时才被读取进入上下文。

:::tip{title="通俗类比：平时只把“书桌目录卡”放手边，需要哪本手册再翻开"}
如果把二十本厚厚的操作手册全摊在桌面上，小模型连放草稿纸（KV Cache）的地方都没了，还容易看串行；渐进式披露就像只把每本手册的“一句话目录标签”贴在桌角，平时几乎不占显存，真要核对周报时再顺着标签把对应的那本手册抽出来翻阅。
:::

借助这一机制，即便在 `Gemma 4 E4B` 或 `Qwen3.5-9B` 等端侧模型上同时挂载数十个专业 `SKILL.md`，也不会拖慢日常通用对话的响应速度。

---

## 三、动手解剖并加载你的第一个办公技能：`weekly-office-check`

打开本仓库为你准备的极简标准范例：**[`src/main-assistant/skills/weekly-office-check/SKILL.md`](https://github.com/datawhalechina/hello-rocm/blob/dev_1.0/src/main-assistant/skills/weekly-office-check/SKILL.md)**。整个文件只有精炼的 16 行，却五脏俱全：

```markdown
---
name: weekly-office-check
description: 日常办公表格核对与周报排版自检技能。当用户要求汇总本周工作、检查报销/统计表格缺失项或生成结构化周报时自动激活。
---

# 日常办公核对与周报生成技能规范（省显存精简版）

请严格按以下四步执行，禁止自由编造未出现在本地材料中的数据：

1. **安全预检（Dry-Run 优先）**：先列出拟读取的沙盒目录文件清单，若涉及覆盖修改原表，先输出预览摘要请用户确认。
2. **缺失项显式标注**：提取报销单、简历或原始记录时，遇到原文缺失的字段一律填入 `待确认`，绝不猜测补全。
3. **三段式周报结构**：
   - `✅ 本周核心交付`（每条必须包含具体量化结果或产出文件名）
   - `⚠️ 风险与卡点`（标明原因与需要的支持）
   - `📅 下周计划`（不超过 3 项可验收动作）
4. **双链归档兼容**：若输出至 Obsidian 笔记库，自动补充 YAML `tags: [周报, 办公归档]` 并保留关联项目 `[[双向链接]]`。
```

### ✍️ 编写高触发率 `SKILL.md` 的两个黄金心法
1. **`description` 一定要写清“什么时机触发（When to use）”**：大模型决定翻不翻开这本手册，**100% 只看 `description` 这一句话**！一定要包含用户常说的触发关键词（如*“当用户要求汇总本周工作、检查表格缺失项或生成周报时自动激活”*）；
2. **正文用带编号的强祈使句**：不写长篇背景故事，直接用 `1. 2. 3.` 给出可检查的硬标准，小模型执行起来稳如钟表！

---

## 四、高潮联调：让「知识管理 MCP + 自定义办公 Skill + 大师 PPT」三剑合璧！

先把 `weekly-office-check` 技能一键装入你的工作区与全局技能目录：

```bash
mkdir -p ~/ai_workspace/sandbox/.codebuddy/skills ~/.agents/skills
cp -r ~/ai_workspace/hello-rocm/src/main-assistant/skills/weekly-office-check ~/ai_workspace/sandbox/.codebuddy/skills/
cp -r ~/ai_workspace/hello-rocm/src/main-assistant/skills/weekly-office-check ~/.agents/skills/
```

现在打开已挂载好 `my-knowledge-vault` MCP 的 **WorkBuddy（Craft 模式）** 或 **`Qoder`**，发出一句只用日常说话就能触发全套自动化链路的指令：

```text
请帮我汇总本周的学习与办公进展并生成结构化周报：
1. 调用我的知识管理 MCP，检索我本周在 Obsidian 里记录的所有与 `rocm`、`workbuddy`、`复盘` 相关的笔记卡片，同时检查当前沙箱 output/ 下的报销汇总表是否有“待确认”跟进项；
2. 严格按照周报核对技能规范生成本周周报，并调用 create_note_card 归档回我的 Obsidian `00-收件箱/本周AI工作周报`！
```

*(🚀 进阶连招：生成完周报卡片后，你甚至可以顺手接上一句第 2.2.2 节学的口令：“再调用 `dashi-ppt-skill` 把这篇周报转成 5 页周五组会汇报 PPT！” —— **查私人笔记 MCP → 守自定义规矩写周报 Skill → 出原生可编辑 PPT Skill** 一气呵成！)*

---

## 👉 下一节：系好智能体的“安全带”，完成 `个人学习助手 v2.0` 正式验收！

当你的本地 AI 助手既能查笔记库、又能写文件、还能跑定时任务时，如何从工程上彻底杜绝它“死循环卡死”或“越权乱改文件”？同时，在日常重度使用中，本地小模型暴露出的哪两个短板值得我们在第 5、6 章继续升级？

马上进入本章收官节：**[4.4 本地 Agent 安全护栏、`个人学习助手 v2.0` 验收与进阶导流（`hello-agents`）](/hello-rocm/preview/dev_1.0/en/04-mcp-and-skills/04-safety-guardrails)**！

