# ALIGNMENT — `hello-rocm 2.0` 课程体系延伸构建需求对齐文档

> **当前阶段**：6A 工作流 — 阶段 1：Align（对齐阶段）  
> **任务名称**：`v2-course-expansion`  
> **工作分支**：`dev_1.0`

---

## 一、原始需求与当前项目基线盘点

### 1. 原始需求
> 用户指令：**“继续构建相关的课程”**

### 2. 已完成基线（`dev_1.0` 最新提交 `f0f6f17`）
- **中文核心主线教材（`docs/zh/`）**：已完成首页 + 第 0～9 章共 **57 篇独立教科书级 `.md` 教程**（含第 8 章 `case-01` ～ `case-15` 共 15 篇独立五要素应用案例），统一锁定四大主体模型（`Gemma 4 E4B`、`Qwen3.5-9B`、`Gemma 4 12B`、`Qwen3.6-35B-A3B`）与三大标准引擎（`llama-server`、`lemonade-server`、`vLLM`）。
- **核心部分源码与测试**：已完成 `src/configs/`（3 套客户端标准配置）、`src/main-assistant/`（`knowledge_mcp`、`eval`、`quant_bench`、`weekly-office-check`）及 `tests/test_course_v2.py`（9 项自动化门控）。

---

## 二、全仓深度扫描发现的四大「待构建 / 待对齐课程模块」

通过对仓库全量目录（`src/`、`docs/en/`、`docs/zh/learning/`、根目录协作文档与 `.github/`）的排查，当前还有以下 **4 个高度相关的课程构建方向** 尚未完成或仍停留在 1.0 旧形态：

| 模块编号 | 待构建课程模块 | 现状诊断 | 构建后交付价值 |
|:---:|:---|:---|:---|
| **模块 A** | **分章节配套实战实验箱（`src/labs/` 开箱即跑代码、模拟数据与 YAML 配方库）** | 目前第 1、2、3、5、6、8 章正文中的大量核心动手脚本（如 ROCm 体检与流式测速、自动填表模拟混乱单据生成器、`mini_toy_cli`、黑暗料理菜谱切分实验、Obsidian 种子库初始化、中文群通知脱敏与 `LLaMA-Factory` 训练/合并 YAML、讲义转播客与离线会议纪要脚本）仅嵌在 Markdown 代码块中，学习者需手工复制新建文件。 | 为第 1～8 章建立一一对应的 `src/labs/ch01 ~ ch08` 可直接运行脚本、样例数据集与一键实验入口，真正做到“克隆仓库即动手”！ |
| **模块 B** | **`hello-rocm 2.0` 配套共学营课表、每章闯关作业与自测题库（升级 `docs/zh/learning/`）** | 现有 `docs/zh/learning/20-day-learning-plan.md` 前半部分仍为 1.0 纯云端旧大纲（含 `Ollama`、`Qwen3-0.6B`，未覆盖 WorkBuddy 大师 PPT、Obsidian RAG、知识管理 MCP、`AMD Quark` 与 `Hyperloom`）。 | 构建完整对齐 2.0 十章体系的 **新版共学营打卡课表 + 每章通关闯关题/助教验收评分表**，可直接用于 Datawhale 新一期开营运营！ |
| **模块 C** | **英文版 `hello-rocm 2.0` 国际课程同步构建（`docs/en/00-guide ~ 09-amd-ecosystem` + `README_en.md`）** | 目前 `docs/en/` 仅有 1 页 `index.md` 概览跳转回中文，且根目录 `README_en.md`、`docs-readme/*` 仍指向已删除的 `00-environment ~ 05-amd-yes` 失效旧路径！ | 构建结构对应的英文 2.0 教程站点并彻底修复 `README_en.md` 等海外门户死链，面向全球 AMD 开发者开源传播。 |
| **模块 D** | **全仓周边规范收口、最新课程总大纲 PDF 刷新与 GitHub CI 自动化门控** | `CONTRIBUTING.md`、`CONTRIBUTING_en.md`、`novice-trial-feedback.yml` 仍残留旧版 `00-environment ~ 05-amd-yes` 或旧模型描述；`.github/workflows/` 尚未接入 `test_course_v2.py` 自动检查；`hello-rocm-2.0-课程总大纲.pdf` 尚未同步最终 57 篇定稿目录。 | 全仓贡献指南、Issue 模板、多语言入口 100% 净空对齐 2.0，PR 自动跑死链与单测门控，并刷新最新宣发版课程总大纲 PDF。 |

---

## 三、待用户确认的关键决策点（Stage 1 中断询问）

1. **Q1（核心构建范围选择，支持多选）**：接下来“继续构建相关的课程”，希望优先推进上述 **模块 A / B / C / D** 中的哪几个？
2. **Q2（若包含英文课程或外部联动课程的颗粒度偏好）**：对英文版及共学营课表的期望深度（如：全量对译 vs 核心主线精编；新版共学营周期采用 14 天紧凑全栈营还是升级版 20 天训练营）。
