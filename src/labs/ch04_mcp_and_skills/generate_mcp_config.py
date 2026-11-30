"""第 4.2 节配套工具：自动解析本机绝对路径，一键生成 WorkBuddy / Qoder 标准知识库 MCP 挂载 JSON

彻底解决新手在 Windows 反斜杠转义或 Linux `~` 未展开导致 MCP 启动红灯的问题！
用法：
  python src/labs/ch04_mcp_and_skills/generate_mcp_config.py --vault ~/ai_workspace/my-obsidian-vault
  python src/labs/ch04_mcp_and_skills/generate_mcp_config.py --vault ~/ai_workspace/team-vault --mode sse --host 192.168.1.88
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVER_SCRIPT = REPO_ROOT / "src/main-assistant/knowledge_mcp/server.py"


def _posix_abs(p: str | Path) -> str:
    return Path(p).expanduser().resolve().as_posix()


def build_client_mcp_json(
    vault_dir: str | Path,
    python_bin: str | Path | None = None,
    mode: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
) -> dict[str, Any]:
    """生成可直接粘贴进 WorkBuddy / Qoder MCP 设置面板的配置字典"""
    norm_mode = mode.strip().lower()
    if norm_mode not in {"stdio", "sse"}:
        raise ValueError(f"不支持的 MCP 传输模式: {mode}，仅支持 'stdio'（本机）或 'sse'（局域网共享）")

    if norm_mode == "sse":
        return {
            "mcpServers": {
                "team-shared-knowledge": {
                    "url": f"http://{host}:{port}/sse",
                }
            }
        }

    py_exec = _posix_abs(python_bin or sys.executable)
    vault_abs = _posix_abs(vault_dir)
    server_abs = _posix_abs(SERVER_SCRIPT)

    return {
        "mcpServers": {
            "my-knowledge-vault": {
                "command": py_exec,
                "args": [server_abs],
                "env": {
                    "OBSIDIAN_VAULT_PATH": vault_abs,
                },
            }
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成个人知识库 MCP 客户端标准挂载 JSON")
    parser.add_argument("--vault", default="./my-obsidian-vault", help="你的 Obsidian 笔记库目录路径")
    parser.add_argument("--mode", default="stdio", choices=["stdio", "sse"], help="stdio 本机管道 或 sse 局域网共享")
    parser.add_argument("--host", default="127.0.0.1", help="SSE 局域网监听/访问 IP")
    parser.add_argument("--port", type=int, default=8765, help="SSE 端口号")
    args = parser.parse_args()

    cfg = build_client_mcp_json(args.vault, mode=args.mode, host=args.host, port=args.port)
    print("📋 请将以下 JSON 复制粘贴至 WorkBuddy 或 Qoder 的 MCP Servers 配置中：\n")
    print(json.dumps(cfg, ensure_ascii=False, indent=2))
