# CONSENSUS — `hello-rocm 2.0` 分章节配套实战实验箱（`src/labs/`）最终共识文档

> **当前阶段**：6A 工作流 — 阶段 1：Align（最终共识锁定）  
> **任务名称**：`v2-course-expansion`  
> **推进策略**：一次性连续构建全部子任务，通过自动化单测与全站门控后统一交付整体验收报告。

---

## 一、明确的需求描述与任务边界

### 1. 核心目标
在已完成第 0～9 章共 57 篇中文教材的基础上，构建与章节一一对应的 **开箱即跑实战实验箱 `src/labs/`（覆盖第 1～8 章核心动手实验）**，将散落在教程正文中的关键脚本、模拟办公单据、中文通知测试集、`LLaMA-Factory` 微调 YAML 配方与作品集脚手架全部工程化落地，使学习者克隆仓库后无需繁琐复制粘贴即可一键运行验证。

### 2. 任务范围与边界（In-Scope / Out-of-Scope）
- **纳入本次构建（模块 A）**：
  1. `src/labs/ch01_env_and_engines/`：四大主体模型显存三本账计算器、ROCm 4 步安全体检器、OpenAI `/v1` 流式 `TTFT` & `tok/s` 测速器；
  2. `src/labs/ch02_office_and_agents/`：办公沙箱与模拟杂乱单据一键生成器、`Dry-Run` 归档预览与零幻觉自动填表器（缺项强制填 `待确认`）、70 行透明版 `mini_toy_cli` 终端智能体；
  3. `src/labs/ch03_prompt_and_rag/`：`all-in-rag` 黑暗料理菜谱切分对比实验脚本、Obsidian 双链种子库与「6+2+2」10 道防幻觉自测题库一键初始化器；
  4. `src/labs/ch04_mcp_and_skills/`：跨平台（Win/Linux/macOS）知识管理 MCP 挂载配置自动生成器（支持 `stdio` 与局域网 `SSE` 双模式）；
  5. `src/labs/ch05_chinese_finetune/`：中文敏感信息正则脱敏清洗器、`WeClone` 连发短消息时间窗聚合器、20 条严格物理隔离的中文群通知评测集 `office_json_test.jsonl`，以及 `Gemma 4 E4B` / `Qwen3.5-9B` 标准 LoRA 训练与合并 YAML 配方；
  6. `src/labs/ch06_quant_and_speed/`：零 C++ `@torch.compile` 算子融合测速脚本、Prefix Caching 首轮 vs 次轮 `TTFT` 实测对比脚本；
  7. `src/labs/ch07_portfolio_scaffold/`：个人 AI 作品集「五件套」标准 Git 仓库一键脚手架生成器；
  8. `src/labs/ch08_fun_cases_kit/`：Case 08 讲义转双人播客对话解析合成器、Case 09 离线会议录音转结构化纪要构建器；
  9. `tests/test_labs_v2.py`：遵循 **测试优先（Test-First）** 编写全覆盖单元测试（正常、边界、异常安全拦截），并在 `README.md` 与对应章节导览页补齐实验箱入口。
- **暂不纳入本次范围**：模块 B（共学营课表重构）、模块 C（英文全套教程翻译），留待后续按需迭代。

---

## 二、技术约束与验收标准

1. **零重型强依赖设计**：所有实验箱核心纯逻辑函数仅依赖 Python 3.12 标准库，确保在无 GPU / 无外网的 CI 与本地机器上均可 100% 跑通离线单测与 `--demo` 模式；连接本地服务时统一支持 `:8080`（`llama-server`）、`:13305`（`lemonade-server`）、`:8000`（`vLLM`）。
2. **安全规范对齐**：所有文件操作严格限制在目标沙箱目录内（`Path.resolve().is_relative_to()`）；API Key 仅从环境变量读取，绝不硬编码真实密钥；严禁直接覆盖原始输入单据。
3. **VitePress 链接规范**：`docs/zh/` 内部引用 `src/labs/` 文件时统一使用 GitHub `dev_1.0` 链接或站内说明，严禁使用越出 `docs/` 根目录的相对路径，确保 `tests/test_course_v2.py` 与 `tests/test_labs_v2.py` 双重门控 100% `OK`。
