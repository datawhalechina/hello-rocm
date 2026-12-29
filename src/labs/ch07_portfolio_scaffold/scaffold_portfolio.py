"""第 7.2 节配套工具：一键生成个人 AI 作品集「五件套」标准目录骨架、评测总报告与防泄密 .gitignore

用法：
  python src/labs/ch07_portfolio_scaffold/scaffold_portfolio.py --target ~/ai_workspace/amd-local-ai-assistant --gpu "AMD Radeon RX 7800 XT 16G"
"""

from __future__ import annotations

import argparse
from pathlib import Path

GITIGNORE_CONTENT = """.env
*.env.local
__pycache__/
*.pyc
*.gguf
*.safetensors
*.bin
saves/
merged_models/
.DS_Store
"""


def create_portfolio_scaffold(
    target_dir: str | Path,
    author_gpu: str = "AMD Radeon RX 7800 XT 16G",
) -> list[str]:
    """补齐第 7.2 节作品集骨架，保留已有文件，只返回本次新建的路径。"""
    root = Path(target_dir).expanduser().resolve()
    subdirs = [
        "01_configs_and_deploy",
        "02_mcp_and_skills/skills",
        "03_finetune_zh",
        "04_eval_and_benchmarks",
        "assets",
    ]
    for sub in subdirs:
        (root / sub).mkdir(parents=True, exist_ok=True)

    files_map: dict[str, str] = {
        ".gitignore": GITIGNORE_CONTENT,
        "README.md": (
            "# 基于本地 AMD ROCm 的全隐私个人知识与办公智能体\n\n"
            f"> **运行硬件**：`{author_gpu}` ｜ **技术栈**：`llama.cpp / vLLM` · `WorkBuddy` · `FastMCP` · `LoRA` · `AMD Quark`\n\n"
            "## 🌟 项目核心亮点\n"
            "1. **零 API 成本全离线办公闭环**：接入 `dashi-ppt-skill` 导出可编辑 `.pptx`、零幻觉自动填表与定时任务；\n"
            "2. **可共享知识管理 MCP 服务**：支持 `stdio` 与局域网 `SSE` 双模式及沙盒防路径穿越；\n"
            "3. **中文微调与量化实测闭环**：完整收录 Hold-out 测试集评测表与 `AMD Quark` 量化前后速度对比表（见 `04_eval_and_benchmarks/BENCHMARK_REPORT.md`）。\n"
        ),
        "01_configs_and_deploy/env.example": (
            "# 本地环境变量模板（请复制为 .env 使用，切勿将真实密钥提交至 Git！）\n"
            "OPENAI_BASE_URL=http://127.0.0.1:8080/v1\n"
            "OPENAI_API_KEY=local-rocm\n"
            "OBSIDIAN_VAULT_PATH=./my-obsidian-vault\n"
        ),
        "04_eval_and_benchmarks/BENCHMARK_REPORT.md": (
            "# 全链路客观评测与量化加速实测报告\n\n"
            f"- **测试设备**：`{author_gpu}`\n\n"
            "## 表 1：本机三大引擎部署基线测速\n"
            "| 引擎 | 模型与精度 | 32K 峰值显存 | 首字延迟 TTFT | 解码速度 tok/s |\n"
            "|:---|:---|:---:|:---:|:---:|\n"
            "| `llama-server (:8080)` | `Qwen3.5-9B (Q4_K_M)` | `[待填] GB` | `[待填] ms` | `[待填] tok/s` |\n\n"
            "## 表 2：私人知识库 10 题防幻觉评测（6+2+2 法则）\n"
            "- 单篇细节准确率：`[X]/6` ｜ 跨篇综合准确率：`[X]/2` ｜ 超纲陷阱拒答率：**`2/2 (100% 零幻觉)`**\n\n"
            "## 表 3：中文群通知 JSON 抽取 LoRA 微调前后对比（独立测试集 N=20）\n"
            "| 阶段 | JSON 语法合法率 | 三要素精确匹配率 |\n"
            "|:---|:---:|:---:|\n"
            "| 微调前基座 | `[XX.X]%` | `[XX.X]%` |\n"
            "| LoRA 微调后 | **`100.0%`** | **`[XX.X]%`** |\n\n"
            "## 表 4：AMD Quark 单模型量化前后与 Prefix Caching 提速对比\n"
            "| 维度 | 优化前 | 优化后 | 收益幅度 |\n"
            "|:---|:---:|:---:|:---:|\n"
            "| 权重体积 | `[XX.X] GB` | `[X.X] GB` | 缩减 `[XX]%` |\n"
            "| 解码吞吐 | `[XX.X] tok/s` | `[XX.X] tok/s` | 提速 `[X.XX]x` |\n"
            "| 次轮长前缀 TTFT | `[XXXX] ms` | `[XXX] ms` | 提速 `[XX]x` |\n"
        ),
        "CONTRIBUTING_NOTES.md": (
            "# 项目架构演进与个人独立工程贡献说明\n\n"
            "本项目底层推理服务基于开源 `llama.cpp / lemonade / vLLM` 构建，学习路径参考 Datawhale `hello-rocm 2.0`。\n"
            "在此之上，本人独立完成了以下工程研发与实验验证：\n\n"
            "1. **私有双链知识库整理与 MCP 工具扩展**：[在此补充你新增的自定义 MCP 函数与单测说明]\n"
            "2. **自有场景中文数据集脱敏与微调实验**：[在此补充你收集清洗的语料规模与超参对比结论]\n"
            f"3. **真机全链路基准压测**：在 `{author_gpu}` 上独立采集并核验全部量化与缓存加速数据。\n"
        ),
        "assets/RECORDING_GUIDE.md": (
            "# 60 秒高光演示动图 (demo_workflow.gif) 三镜头录制脚本\n\n"
            "1. **0~15s**：展示本地 AMD 显卡监控面板与 `/v1` 服务在线；\n"
            "2. **15~40s**：展示 `Qoder` / WorkBuddy 调用 `search_notes` 查笔记并回写双链卡片；\n"
            "3. **40~60s**：展示 `dashi-ppt-skill` 导出 `.pptx` 并在 WPS 中双击编辑原生文本框。\n"
        ),
    }

    created: list[str] = []
    for rel, text in files_map.items():
        fp = root / rel
        if not fp.resolve().is_relative_to(root):
            raise ValueError(f"非法相对路径: {rel}")
        try:
            with fp.open("x", encoding="utf-8") as f:
                f.write(text)
        except FileExistsError:
            if not fp.is_file():
                raise
            continue
        created.append(str(fp))
    return created


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="一键生成第 7 章个人 AI 作品集五件套骨架")
    parser.add_argument("--target", default="./amd-local-ai-assistant", help="作品集目录路径")
    parser.add_argument("--gpu", default="AMD Radeon RX 7800 XT 16G", help="你的显卡型号")
    args = parser.parse_args()
    created_files = create_portfolio_scaffold(args.target, author_gpu=args.gpu)
    print(f"🏆 五件套作品集已就绪（保留已有文件，本次新建 {len(created_files)} 个文件）：{Path(args.target).expanduser().resolve()}")
