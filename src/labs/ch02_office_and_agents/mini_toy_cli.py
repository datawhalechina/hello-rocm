"""第 2.4 节 & Case 12 配套源码：透明版百行终端智能体 mini_toy_cli（致敬 KMnO4-zx/toy-cli）

内置三重工程护栏：
1. Path.resolve().is_relative_to() 强制沙箱隔离，拒绝 ../../ 路径穿越
2. temperature=0.1, top_p=0.7 压低小模型工具调用幻觉
3. max_steps=6 防死循环熔断

用法：
  python src/labs/ch02_office_and_agents/mini_toy_cli.py --dry-check
  python src/labs/ch02_office_and_agents/mini_toy_cli.py --base-url http://127.0.0.1:8080/v1 --model gemma-4-e4b
"""

from __future__ import annotations

import argparse
import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_sandbox_files",
            "description": "列出当前安全沙箱目录下的所有文件与子文件夹名称",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_sandbox_file",
            "description": "读取当前沙箱内指定文本文件的前 1200 个字符内容",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string", "description": "沙箱内的相对文件路径"}},
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_amd_gpu_status",
            "description": "只读查询当前本机 AMD 显卡温度、功耗与显存占用状态",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def execute_sandbox_tool(sandbox_root: str | Path, name: str, args: dict[str, Any]) -> str:
    """在严格限制的 sandbox_root 边界内执行只读智能体工具"""
    root = Path(sandbox_root).expanduser().resolve()
    if name == "list_sandbox_files":
        return json.dumps(sorted(p.name for p in root.iterdir()), ensure_ascii=False)

    if name == "read_sandbox_file":
        rel = str(args.get("filename", "")).strip()
        if not rel:
            raise ValueError("filename 不能为空")
        target = (root / rel).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"安全拦截：禁止访问沙箱目录之外的路径 -> {rel}")
        if not target.is_file():
            return f"文件不存在: {rel}"
        return target.read_text(encoding="utf-8", errors="ignore")[:1200]

    if name == "check_amd_gpu_status":
        try:
            res = subprocess.run(["amd-smi", "metric", "-g", "0"], capture_output=True, text=True, timeout=5)
            return res.stdout[:1200] if res.returncode == 0 else "当前机器未返回 amd-smi GPU 指标"
        except FileNotFoundError:
            return "当前环境未安装 amd-smi 命令行工具（非 Linux ROCm 宿主机属正常现象）"

    raise ValueError(f"未知工具名称: {name}")


def run_agent_loop(
    user_query: str,
    sandbox_root: str | Path,
    base_url: str = "http://127.0.0.1:8080/v1",
    model: str = "gemma-4-e4b",
    max_steps: int = 6,
) -> str:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "你是一个严谨的本地文件与显卡管家助手。回答前请先调用工具核实，切勿猜测。"},
        {"role": "user", "content": user_query},
    ]
    url = f"{base_url.rstrip('/')}/chat/completions"

    for step in range(1, max_steps + 1):
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "tools": TOOLS_SCHEMA,
                "temperature": 0.1,
                "top_p": 0.7,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": "Bearer local-rocm"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        messages.append(msg)

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            final_text = str(msg.get("content", ""))
            print(f"\n🎉 [第 {step} 步·最终回答]\n{final_text}")
            return final_text

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            fn_args = json.loads(tc["function"].get("arguments") or "{}")
            print(f"🔧 [第 {step} 步·模型调用工具] {fn_name}({fn_args})")
            try:
                obs = execute_sandbox_tool(sandbox_root, fn_name, fn_args)
            except ValueError as exc:
                obs = str(exc)
            print(f"👀 [工具返回观察] {obs[:140]}")
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": obs})

    return "已达到最大工具循环步数护栏上限。"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="mini_toy_cli 极简本地终端智能体")
    parser.add_argument("--sandbox", default=".", help="绑定的安全沙箱目录")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="gemma-4-e4b")
    parser.add_argument("--query", default="请列出当前沙箱有哪些文件，并帮我查看一下本机 AMD 显卡状态。")
    parser.add_argument("--dry-check", action="store_true", help="离线自检沙箱工具执行器")
    args = parser.parse_args()

    if args.dry_check:
        print("✅ 沙箱文件列表自检:", execute_sandbox_tool(args.sandbox, "list_sandbox_files", {}))
    else:
        try:
            run_agent_loop(args.query, args.sandbox, base_url=args.base_url, model=args.model)
        except urllib.error.URLError as exc:
            print(f"⚠️ 本地引擎尚未启动 ({args.base_url}): {exc}\n可先加 --dry-check 验证沙箱工具安全闭环。")
