# 🧪 `hello-rocm 2.0` 分章节配套实战实验箱（`src/labs/`）

本目录提供与中文教材 **第 1 章 ～ 第 8 章** 一一对应的 **开箱即跑实验脚本、模拟办公沙箱生成器、独立中文评测集与 `LLaMA-Factory` 标准微调配方**。

- **离线零门槛自检**：每个模块均支持在尚未启动显卡引擎时运行 `--demo` 或自动化单测，快速理解数据流与防幻觉边界；
- **在线真机实测**：启动第 1 章三大标准引擎之一（`llama-server :8080` / `lemonade-server :13305` / `vLLM :8000`）后，直接传入 `--base-url` 即可产出作品集实测报告！

---

## 一、全书实验箱速查总表（克隆仓库即动手！）

> 第 2、3、7 章的 `init_office_sandbox.py`、`init_obsidian_vault.py` 和 `scaffold_portfolio.py` 可以在原目录重复运行。它们只补齐缺失的模板，保留已有文件（包括空文件）。想从头练习或对比新版模板，请指定一个空目录。作品集里已有的 `.gitignore` 也会保留，提交前请检查它是否涵盖本地密钥和模型文件。

| 章节 | 实验箱子目录与核心资产 | 一键运行体验命令（在仓库根目录执行） |
|:---:|:---|:---|
| **第 1 章** | [`ch01_env_and_engines/`](./ch01_env_and_engines/)<br/>• `vram_calculator.py`（显存三本账计算器）<br/>• `verify_rocm_env.py`（ROCm 4 步安全体检）<br/>• `benchmark_openai_stream.py`（流式测速卡） | `python3 src/labs/ch01_env_and_engines/vram_calculator.py --all-table`<br/>`python3 src/labs/ch01_env_and_engines/verify_rocm_env.py`<br/>`python3 src/labs/ch01_env_and_engines/benchmark_openai_stream.py --demo` |
| **第 2 章** | [`ch02_office_and_agents/`](./ch02_office_and_agents/)<br/>• `init_office_sandbox.py`（初始化汇报提纲与缺项报销单）<br/>• `auto_excel_extractor.py`（`Dry-Run` 预览 + `待确认` 填表）<br/>• `mini_toy_cli.py`（百行透明终端智能体） | `python3 src/labs/ch02_office_and_agents/init_office_sandbox.py --dir ./sandbox_ch02`<br/>`python3 src/labs/ch02_office_and_agents/auto_excel_extractor.py --demo`<br/>`python3 src/labs/ch02_office_and_agents/mini_toy_cli.py --dry-check` |
| **第 3 章** | [`ch03_prompt_and_rag/`](./ch03_prompt_and_rag/)<br/>• `recipe_chunking_lab.py`（黑暗料理硬切 vs 标题语义切分）<br/>• `init_obsidian_vault.py`（双链种子库 + 10 题防幻觉卷） | `python3 src/labs/ch03_prompt_and_rag/recipe_chunking_lab.py`<br/>`python3 src/labs/ch03_prompt_and_rag/init_obsidian_vault.py --vault ./my-obsidian-vault` |
| **第 4 章** | [`ch04_mcp_and_skills/`](./ch04_mcp_and_skills/)<br/>• `generate_mcp_config.py`（自动解析绝对路径生成 `stdio`/`sse` 配置）<br/>• 配合 [`../main-assistant/knowledge_mcp/`](../main-assistant/knowledge_mcp/) | `python3 src/labs/ch04_mcp_and_skills/generate_mcp_config.py --vault ./my-obsidian-vault` |
| **第 5 章** | [`ch05_chinese_finetune/`](./ch05_chinese_finetune/)<br/>• `prepare_office_sft.py`（中文隐私脱敏 + `WeClone` 连发消息聚合）<br/>• `data/office_json_test.jsonl`（20 题独立评测集）<br/>• `configs/*.yaml`（`Gemma 4 E4B` / `Qwen3.5-9B` 标准配方） | `python3 src/labs/ch05_chinese_finetune/prepare_office_sft.py --out-dir ./fine_tune_data`<br/>`python3 src/main-assistant/eval/eval_before_after_zh.py --testset src/labs/ch05_chinese_finetune/data/office_json_test.jsonl` |
| **第 6 章** | [`ch06_quant_and_speed/`](./ch06_quant_and_speed/)<br/>• `zero_cpp_compile_bench.py`（`@torch.compile` 融合测速）<br/>• `prefix_cache_ttft_bench.py`（前缀缓存次轮秒回测速）<br/>• 配合 [`../main-assistant/quant_bench/`](../main-assistant/quant_bench/) | `python3 src/labs/ch06_quant_and_speed/zero_cpp_compile_bench.py`<br/>`python3 src/labs/ch06_quant_and_speed/prefix_cache_ttft_bench.py --demo`<br/>`python3 src/main-assistant/quant_bench/quark_before_after_bench.py --demo-report` |
| **第 7 章** | [`ch07_portfolio_scaffold/`](./ch07_portfolio_scaffold/)<br/>• `scaffold_portfolio.py`（一键生成个人五件套作品集仓库） | `python3 src/labs/ch07_portfolio_scaffold/scaffold_portfolio.py --target ./amd-local-ai-assistant` |
| **第 8 章** | [`ch08_fun_cases_kit/`](./ch08_fun_cases_kit/)<br/>• `case08_notes_to_podcast.py`（讲义转双人播客解析）<br/>• `case09_offline_minutes.py`（离线会议转写纪要构建）<br/>• 配合 [`../cases/`](../cases/)（扫雷 Agent 与高德旅行规划） | `python3 src/labs/ch08_fun_cases_kit/case08_notes_to_podcast.py --demo`<br/>`python3 src/labs/ch08_fun_cases_kit/case09_offline_minutes.py --demo` |

---

## 二、一键运行全套自动化单元测试

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -p "test_*.py" -v
```
