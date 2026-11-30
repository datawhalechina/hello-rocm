# DESIGN — `hello-rocm 2.0` 分章节配套实战实验箱（`src/labs/`）系统架构设计

> **当前阶段**：6A 工作流 — 阶段 2：Architect（系统架构与接口契约设计）  
> **任务名称**：`v2-course-expansion`

---

## 一、整体分层架构图

```mermaid
flowchart TB
    subgraph DOCS["📖 教材呈现层 (docs/zh/01~08 & README.md)"]
        D1["第 1～8 章独立教程"] -->|"一键运行对应实验脚本"| LAB_IDX["src/labs/README.md 总导航"]
    end

    subgraph LABS["🧪 分章节配套实战实验箱层 (src/labs/)"]
        L1["ch01_env_and_engines<br/>• vram_calculator.py<br/>• verify_rocm_env.py<br/>• benchmark_openai_stream.py"]
        L2["ch02_office_and_agents<br/>• init_office_sandbox.py<br/>• auto_excel_extractor.py<br/>• mini_toy_cli.py"]
        L3["ch03_prompt_and_rag<br/>• recipe_chunking_lab.py<br/>• init_obsidian_vault.py"]
        L4["ch04_mcp_and_skills<br/>• generate_mcp_config.py"]
        L5["ch05_chinese_finetune<br/>• prepare_office_sft.py<br/>• data/office_json_test.jsonl<br/>• configs/*.yaml"]
        L6["ch06_quant_and_speed<br/>• zero_cpp_compile_bench.py<br/>• prefix_cache_ttft_bench.py"]
        L7["ch07_portfolio_scaffold<br/>• scaffold_portfolio.py"]
        L8["ch08_fun_cases_kit<br/>• case08_notes_to_podcast.py<br/>• case09_offline_minutes.py"]
    end

    subgraph CORE["⚙️ 已验证主线核心底座层 (复用现有资产，零重复造轮子)"]
        C1["src/configs/*<br/>WorkBuddy / Qoder / Codex 配置"]
        C2["src/main-assistant/knowledge_mcp<br/>FastMCP 服务端"]
        C3["src/main-assistant/eval<br/>eval_before_after_zh.py"]
        C4["src/main-assistant/quant_bench<br/>quark_before_after_bench.py"]
    end

    LAB_IDX --> L1 & L2 & L3 & L4 & L5 & L6 & L7 & L8
    L4 -.->|"生成绝对路径挂载配置"| C2
    L5 -.->|"输出测试集直接喂入"| C3
    L6 -.->|"配合量化前后报告"| C4
```

---

## 二、模块接口契约定义（Interface Contracts）

### 1. `src.labs.ch01_env_and_engines`
- `estimate_vram_budget(model_key: str, quant: str = "Q4_K_M", ctx_tokens: int = 32768, os_overhead_gb: float = 1.4) -> dict[str, Any]`
  - **输入**：`model_key`（支持 `gemma-4-e4b`、`qwen3.5-9b`、`gemma-4-12b`、`qwen3.6-35b-a3b`），`quant`（`BF16`、`FP8`、`Q8_0`、`Q4_K_M`），`ctx_tokens > 0`。
  - **输出**：`{"model": ..., "quant": ..., "weights_gb": float, "kv_cache_gb": float, "overhead_gb": float, "total_vram_gb": float, "recommended_tier": str}`。
  - **异常**：未知模型/精度或非正数 `ctx_tokens` 抛出 `ValueError`。
- `check_environment(run_matmul: bool = False) -> dict[str, Any]`：安全检测当前 Python 与 `torch` / ROCm 状态，无 `torch` 时优雅返回诊断字典而不崩溃。
- `compute_stream_metrics(ttft_sec: float, total_sec: float, output_tokens: int) -> dict[str, float]`：计算 `ttft_ms` 与 `tps` 并格式化测速卡。

### 2. `src.labs.ch02_office_and_agents`
- `init_office_sandbox(sandbox_root: str | Path) -> dict[str, list[str]]`：在目标沙箱下初始化 `ppt_brief.md`、4 份杂乱财务与学习文件（含故意缺失发票号/日期样本）及 `buggy_grade.py`。
- `normalize_receipt_record(raw: dict[str, Any], source_file: str) -> dict[str, Any]`：将模型或规则抽取的原始字典标准化为 7 列契约，任何空值/`None`/`"未知"` 强制归一为 **`"待确认"`**。
- `plan_messy_archive(inbox_dir: str | Path) -> list[dict[str, str]]`：纯只读 `Dry-Run` 扫描杂乱目录，返回拟分类子目录与规范文件名预览表，绝不修改原文件。
- `execute_sandbox_tool(sandbox_root: Path, name: str, args: dict[str, Any]) -> str`：`mini_toy_cli` 安全工具执行器，对越出 `sandbox_root` 的路径抛出 `ValueError`。

### 3. `src.labs.ch03_prompt_and_rag`
- `fixed_length_chunk(text: str, chunk_size: int = 115) -> list[str]` vs `markdown_heading_chunk(text: str) -> list[str]`：对比硬切串味与按 `## ` 标题纯净切分。
- `init_obsidian_vault(vault_dir: str | Path) -> dict[str, Any]`：生成带 YAML 头与 `[[双向链接]]` 的 4 篇种子笔记及 10 道防幻觉开卷自测题 `rag_10_quiz.jsonl`（6 道单篇 + 2 道跨篇 + 2 道超纲陷阱）。

### 4. `src.labs.ch04_mcp_and_skills`
- `build_client_mcp_json(vault_dir: str | Path, python_bin: str | Path | None = None, mode: str = "stdio", host: str = "127.0.0.1", port: int = 8765) -> dict[str, Any]`：生成正斜杠规范化的绝对路径 `mcpServers` 配置字典（支持 `stdio` 本地挂载与 `sse` 局域网共享）。

### 5. `src.labs.ch05_chinese_finetune`
- `desensitize_cn_text(text: str) -> str`：正则脱敏中国大陆 11 位手机号、18 位身份证号、16～19 位银行卡号与邮箱。
- `merge_chat_bursts(messages: list[dict[str, Any]], window_sec: int = 60) -> list[dict[str, Any]]`：复现 `WeClone` 核心预处理——合并同一发送者在指定时间窗内连续发出的多条碎片消息。
- 内置 `data/office_json_test.jsonl`（20 条真实口语群通知样本）与 3 份 `LLaMA-Factory` 标准 YAML 配方。

### 6. `src.labs.ch06_quant_and_speed`、`ch07_portfolio_scaffold`、`ch08_fun_cases_kit`
- `summarize_prefix_cache_gain(cold_ttft_ms: float, warm_ttft_ms: float) -> dict[str, float]`：计算 Prefix Caching 加速倍数与缩减百分比。
- `create_portfolio_scaffold(target_dir: str | Path, author_gpu: str = "AMD Radeon RX 7800 XT 16G") -> list[str]`：一键生成第 7.2 节标准五件套仓库目录与模板文件（含 `.gitignore` 安全规则）。
- `parse_podcast_dialogue(raw_text: str) -> list[dict[str, str]]` & `format_whisper_segments(segments: list[dict[str, Any]]) -> str`：稳健解析第 8 章双人播客 JSON 台词与离线会议时间戳转写稿。

---

## 三、数据流向与异常处理策略

```mermaid
sequenceDiagram
    participant User as 学习者 / 单测套件
    participant Lab as src/labs/chXX 脚本
    participant Box as 本地安全沙箱目录
    participant Engine as 本地三大标准引擎 (:8080/:13305/:8000)

    User->>Lab: 1. 运行 --demo 或传入沙箱路径
    Lab->>Box: 2. _safe_resolve 校验路径边界，初始化样例数据
    alt 离线自检模式 (默认零外部依赖)
        Lab-->>User: 3a. 执行本地纯逻辑核验并打印对比表
    else 在线联调模式 (--live / RUN_LIVE_LLM=1)
        Lab->>Engine: 3b. 调用标准 OpenAI /v1 接口
        Engine-->>Lab: 返回流式/JSON 响应
        Lab->>Box: 4. 仅写入 output/ 新文件，保护原件
        Lab-->>User: 5. 输出作品集可直接复用的 Markdown 报告
    end
```

- **异常处理策略**：
  1. 非法输入参数（负数、空字符串、未知枚举）统一抛出带清晰中文提示的 `ValueError`；
  2. 越界文件路径访问统一抛出 `ValueError("安全拦截：禁止访问沙箱目录之外的路径")`；
  3. 当本地模型服务未启动时，命令行工具捕获 `URLError` 并给出第 1 章三大引擎标准启动命令提示，绝不打印晦涩崩溃栈。
