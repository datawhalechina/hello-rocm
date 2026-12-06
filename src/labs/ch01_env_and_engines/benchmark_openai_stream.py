"""第 1.3～1.5 节配套工具：本地三大标准推理引擎流式 TTFT & tok/s 测速卡生成器

用法：
  # 离线打印标准作品集测速卡示例：
  python src/labs/ch01_env_and_engines/benchmark_openai_stream.py --demo
  # 连接本机 8080 / 13305 / 8000 服务实测流式速度：
  python src/labs/ch01_env_and_engines/benchmark_openai_stream.py --base-url http://127.0.0.1:8080/v1 --model gemma-4-e4b
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from typing import Any


def compute_stream_metrics(ttft_sec: float, total_sec: float, output_tokens: int) -> dict[str, float]:
    """根据首字耗时、总耗时与输出 token 估算数计算 TTFT(ms) 与生成速度(tok/s)"""
    if ttft_sec < 0 or total_sec <= 0 or output_tokens < 0:
        raise ValueError(
            f"测速输入不合法: ttft_sec={ttft_sec}, total_sec={total_sec}, output_tokens={output_tokens}"
        )
    decode_window = max(total_sec - ttft_sec, 1e-3)
    tps = output_tokens / decode_window if output_tokens > 1 else output_tokens / total_sec
    return {
        "ttft_ms": round(ttft_sec * 1000.0, 1),
        "total_sec": round(total_sec, 2),
        "output_tokens": float(output_tokens),
        "tps": round(tps, 2),
    }


def format_speed_card(model: str, engine_label: str, metrics: dict[str, float]) -> str:
    """生成可直接粘贴进第 1 章与第 7 章作品集的 Markdown 测速记录卡"""
    return (
        "### 📋 我的 AMD 本地大模型首航测速卡\n"
        f"- **推理服务引擎**：`{engine_label}`\n"
        f"- **测试主体模型**：`{model}`（上下文窗口：`32768`）\n"
        f"- **首字响应延迟 (TTFT)**：**{metrics['ttft_ms']:.1f} ms**\n"
        f"- **流式生成速度 (TPS)**：**{metrics['tps']:.2f} tok/s**（总耗时 {metrics['total_sec']:.2f} s）\n"
    )


def extract_stream_delta_text(delta: dict[str, Any]) -> tuple[str, bool]:
    """从流式 delta 对象中提取文本；兼容 Qwen4/Qwen3.5 等思考模型的 reasoning_content 字段"""
    content = delta.get("content") or ""
    if content:
        return str(content), False
    reasoning = delta.get("reasoning_content") or ""
    if reasoning:
        return str(reasoning), True
    return "", False


def run_live_stream_benchmark(base_url: str, model: str, prompt: str, api_key: str = "local-rocm") -> dict[str, float]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 512,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.perf_counter()
    first_tok: float | None = None
    chunks_cnt = 0
    in_reasoning = False
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            data = json.loads(line.removeprefix("data:").strip())
            delta_obj = data.get("choices", [{}])[0].get("delta", {})
            piece, is_reasoning = extract_stream_delta_text(delta_obj)
            if piece:
                if first_tok is None:
                    first_tok = time.perf_counter()
                if is_reasoning:
                    if not in_reasoning:
                        print("[思考中...]", end=" ", flush=True)
                        in_reasoning = True
                else:
                    if in_reasoning:
                        print("\n", end="", flush=True)
                        in_reasoning = False
                    print(piece, end="", flush=True)
                chunks_cnt += 1
    print()
    total_sec = time.perf_counter() - t0
    ttft_sec = (first_tok - t0) if first_tok is not None else total_sec
    return compute_stream_metrics(ttft_sec=ttft_sec, total_sec=total_sec, output_tokens=max(1, chunks_cnt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本地 OpenAI /v1 流式测速仪")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="gemma-4-e4b")
    parser.add_argument("--prompt", default="请用三点简述在本地 AMD 显卡部署大模型的优势。")
    parser.add_argument("--demo", action="store_true", help="离线打印演示测速卡")
    args = parser.parse_args()

    if args.demo:
        demo_m = compute_stream_metrics(ttft_sec=0.22, total_sec=2.10, output_tokens=128)
        print(format_speed_card(args.model, "llama-server (:8080)", demo_m))
    else:
        try:
            m = run_live_stream_benchmark(args.base_url, args.model, args.prompt)
            print("\n" + format_speed_card(args.model, args.base_url, m))
        except urllib.error.URLError as exc:
            print(f"⚠️ 无法连接本地服务 {args.base_url}: {exc}\n请先按第 1 章教程启动 llama-server / lemonade-server / vLLM，或加 --demo 预览报告格式。")
