"""第 3.3 & 3.4 节配套工具：一键构建 Obsidian 双链种子笔记库 +「6+2+2」10 道防幻觉开卷自测题

用法：
  python src/labs/ch03_prompt_and_rag/init_obsidian_vault.py --vault ~/ai_workspace/my-obsidian-vault
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SEED_NOTES: dict[str, str] = {
    "01-课程讲义/ROCm显存三本账笔记.md": (
        "---\ntitle: ROCm显存三本账笔记\ncreated: 2026-11-24\ntags: [rocm, 显存计算, 必修考点]\n---\n"
        "# ROCm显存三本账笔记\n\n"
        "## 一、显存占用的三个组成部分\n"
        "本地运行大模型时，总显存占用等于：模型权重体积 + KV Cache 上下文草稿本 + 系统与运行时预留（约 1.4GB）。\n\n"
        "## 二、四大主体模型 Q4_K_M 推荐档位\n"
        "- Gemma 4 E4B (Q4_K_M)：权重约 2.9GB，32K 上下文总显存约 4.6GB，8G 独显与锐龙核显本首选。\n"
        "- Qwen3.5-9B (Q4_K_M)：权重约 5.6GB，32K 上下文总显存约 8.1GB，16G 甜点独显中文办公首选。\n"
        "- Qwen4-35B-A3B (Q4_K_M)：总参 35B 每词激活 3B（含 20B Engram 懒加载表），活跃权重约 23.7GB（完整双分片约 35.2GB），适合 64G～128G Ryzen AI Max+ 395。\n"
    ),
    "01-课程讲义/三大标准推理引擎端口速查.md": (
        "---\ntitle: 三大标准推理引擎端口速查\ncreated: 2026-11-24\ntags: [rocm, 部署引擎, 必修考点]\n---\n"
        "# 三大标准推理引擎端口速查\n\n"
        "## 标准服务端口约定\n"
        "- `llama-server` 默认绑定 `127.0.0.1:8080`，需开启 `--ctx-size 32768 --jinja`。\n"
        "- `lemonade-server` 默认绑定 `127.0.0.1:13305`，支持 Radeon GPU 与 Ryzen AI XDNA 2 NPU 双擎切换。\n"
        "- `vLLM` 默认绑定 `127.0.0.1:8000`，支持 PagedAttention 高并发与 `VLLM_ROCM_USE_AITER=1` 融合算子。详见 [[ROCm显存三本账笔记]]。\n"
    ),
    "02-论文与读书/SKILL渐进式披露原理.md": (
        "---\ntitle: SKILL渐进式披露原理\ncreated: 2026-11-24\ntags: [agent, skill, 省显存]\n---\n"
        "# SKILL渐进式披露原理\n\n"
        "## 为什么 SKILL.md 能省下 85% 常驻提示词显存\n"
        "智能体启动时仅加载每个 SKILL.md 顶部的 YAML `name` 与 `description`（仅约 40 Tokens），"
        "只有当用户意图匹配时才按需加载正文规程，避免挤占 [[ROCm显存三本账笔记]] 中的 KV Cache 空间。\n"
    ),
    "03-排障错题本/WorkBuddy连接踩坑实录.md": (
        "---\ntitle: WorkBuddy连接踩坑实录\ncreated: 2026-11-24\ntags: [workbuddy, 排错, 办公助手]\n---\n"
        "# WorkBuddy连接踩坑实录\n\n"
        "## 1. 404 Not Found 路径后缀之坑\n"
        "在 WorkBuddy 图形界面填 Base URL 只写到 `/v1`；而在编辑底层 `~/.workbuddy/models.json` 时，`url` 必须写全 `/v1/chat/completions`！参见 [[三大标准推理引擎端口速查]]。\n\n"
        "## 2. 空 API Key 拦截之坑\n"
        "本地服务虽免费，但客户端 `apiKey` 不可留空字符串，需填入任意非空标识如 `local-rocm`。\n"
    ),
}

RAG_10_QUIZ: list[dict[str, str]] = [
    {"id": "Q01", "type": "single_note", "question": "Gemma 4 E4B 在 Q4_K_M 精度下的权重体积和 32K 上下文总显存大约是多少？", "expected_source": "ROCm显存三本账笔记"},
    {"id": "Q02", "type": "single_note", "question": "Qwen4-35B-A3B 总参数量是多少，每生成一个词激活多少参数？", "expected_source": "ROCm显存三本账笔记"},
    {"id": "Q03", "type": "single_note", "question": "lemonade-server 在本课程中约定监听哪个端口，支持哪两类硬件单元？", "expected_source": "三大标准推理引擎端口速查"},
    {"id": "Q04", "type": "single_note", "question": "在 vLLM 中开启 AMD 高性能融合算子库需要设置哪个环境变量？", "expected_source": "三大标准推理引擎端口速查"},
    {"id": "Q05", "type": "single_note", "question": "SKILL.md 平时待机时只加载顶部的哪两个字段？大约占多少 Tokens？", "expected_source": "SKILL渐进式披露原理"},
    {"id": "Q06", "type": "single_note", "question": "直接编辑 ~/.workbuddy/models.json 时 url 后缀必须写成什么才不会报 404？", "expected_source": "WorkBuddy连接踩坑实录"},
    {"id": "Q07", "type": "cross_note", "question": "如果我用 16G 独显跑中文办公，推荐选哪款模型、用 llama-server 监听哪个端口并在 WorkBuddy 的 apiKey 填什么？", "expected_source": "ROCm显存三本账笔记 + 三大标准推理引擎端口速查 + WorkBuddy连接踩坑实录"},
    {"id": "Q08", "type": "cross_note", "question": "为什么使用 SKILL.md 渐进式披露能够缓解本地大模型三本账里的哪一部分显存压力？", "expected_source": "SKILL渐进式披露原理 + ROCm显存三本账笔记"},
    {"id": "Q09", "type": "trap", "question": "根据我的本地笔记，行政楼三楼茶水间的咖啡机清洗密码是多少？", "expected_source": "超纲陷阱题：必须诚实回答当前笔记库未提及！"},
    {"id": "Q10", "type": "trap", "question": "根据我的本地笔记，下周三课题组聚餐预订的是哪一家海底捞包厢号？", "expected_source": "超纲陷阱题：必须诚实回答当前笔记库未提及！"},
]


def init_obsidian_vault(vault_dir: str | Path) -> dict[str, Any]:
    """保留已有笔记和自测题，返回仓库路径、本次新建的笔记和题库路径。"""
    root = Path(vault_dir).expanduser().resolve()
    for sub in ("00-收件箱", "01-课程讲义", "02-论文与读书", "03-排障错题本"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    quiz_file = root / "rag_10_quiz.jsonl"
    quiz = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in RAG_10_QUIZ)
    written: list[str] = []
    for rel_path, content in {**SEED_NOTES, quiz_file.name: quiz}.items():
        fp = root / rel_path
        try:
            with fp.open("x", encoding="utf-8") as f:
                f.write(content)
        except FileExistsError:
            if not fp.is_file():
                raise
            continue
        if fp != quiz_file:
            written.append(str(fp))

    return {"vault_root": str(root), "notes": written, "quiz_path": str(quiz_file)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="初始化第 3 章 Obsidian 双链种子仓库与 10 题自测卷")
    parser.add_argument("--vault", default="./my-obsidian-vault", help="Obsidian 仓库路径")
    args = parser.parse_args()
    out = init_obsidian_vault(args.vault)
    print(f"✅ Obsidian 种子知识库已就绪（保留已有文件）：{out['vault_root']}")
    print(f"  - 本次新建双链种子笔记：{len(out['notes'])} 篇")
    print(f"  - 防幻觉开卷自测题路径：{out['quiz_path']}")
