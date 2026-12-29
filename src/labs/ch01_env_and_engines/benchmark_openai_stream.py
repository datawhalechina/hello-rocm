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
from collections.abc import Iterable, Iterator
from typing import Any, TypedDict


class StreamMetrics(TypedDict):
    ttft_ms: float
    total_sec: float
    output_tokens: int | None
    tps: float | None


def compute_stream_metrics(ttft_sec: float, total_sec: float, output_tokens: int | None) -> StreamMetrics:
    """按整次请求耗时计算端到端输出吞吐量，包含首字等待时间。"""
    if total_sec <= 0 or not 0 <= ttft_sec <= total_sec or (output_tokens is not None and output_tokens < 0):
        raise ValueError(
            f"测速输入不合法: ttft_sec={ttft_sec}, total_sec={total_sec}, output_tokens={output_tokens}"
        )
    return {
        "ttft_ms": round(ttft_sec * 1000.0, 1),
        "total_sec": round(total_sec, 2),
        "output_tokens": output_tokens,
        "tps": round(output_tokens / total_sec, 2) if output_tokens is not None else None,
    }


def format_speed_card(model: str, engine_label: str, metrics: StreamMetrics) -> str:
    """生成可直接粘贴进第 1 章与第 7 章作品集的 Markdown 测速记录卡"""
    rate = "暂无 token 统计"
    if metrics["tps"] is not None:
        rate = f"{metrics['tps']:.2f} tok/s（输出 {metrics['output_tokens']} 个 token）"
    return (
        "### 📋 我的 AMD 本地大模型首航测速卡\n"
        f"- **推理服务引擎**：`{engine_label}`\n"
        f"- **测试主体模型**：`{model}`\n"
        f"- **首字响应延迟 (TTFT)**：**{metrics['ttft_ms']:.1f} ms**\n"
        f"- **请求总耗时**：{metrics['total_sec']:.2f} s（含首字等待）\n"
        f"- **端到端输出吞吐量**：{rate}\n"
    )


def extract_stream_delta_text(delta: dict[str, Any]) -> tuple[str, bool]:
    """从流式 delta 对象中提取正文或思考内容。"""
    content = delta.get("content") or ""
    if content:
        return str(content), False
    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
    if reasoning:
        return str(reasoning), True
    return "", False


def _stream_updates(lines: Iterable[bytes]) -> Iterator[tuple[str, bool, int | None]]:
    """读取文本增量和服务端累计用量。正常结束前仍可能收到单独的用量帧。"""
    finished = False
    for raw_line in lines:
        line = raw_line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        event = line.removeprefix("data:").strip()
        if event == "[DONE]":
            return
        if not event:
            continue
        data = json.loads(event)
        if not isinstance(data, dict):
            raise ValueError("无效的流式响应")
        choices = data.get("choices") or []
        if not isinstance(choices, list) or (choices and not isinstance(choices[0], dict)):
            raise ValueError("无效的流式 choices")
        choice = choices[0] if choices else {}
        reason = choice.get("finish_reason")
        if data.get("error") is not None or reason == "error":
            raise ValueError("推理服务在流式响应中返回错误")
        if reason:
            finished = True

        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            raise ValueError("无效的流式 delta")
        piece, is_reasoning = extract_stream_delta_text(delta)
        usage = data.get("usage")
        # 新文本会使上一次的累计值过期。单独的统计尾帧则可以没有 choices。
        if piece or usage is not None:
            count = usage.get("completion_tokens") if isinstance(usage, dict) else None
            yield piece, is_reasoning, count if type(count) is int and count > 0 else None

    if not finished:
        raise ValueError("流式响应中断，未收到结束标记")


def run_live_stream_benchmark(
    base_url: str, model: str, prompt: str, api_key: str = "local-rocm", *, request_usage: bool = True
) -> StreamMetrics:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 512,
        "stream": True,
    }
    if request_usage:
        payload["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.perf_counter()
    first_tok: float | None = None
    output_tokens = None
    in_reasoning = False
    with urllib.request.urlopen(req, timeout=60) as resp:
        for piece, is_reasoning, count in _stream_updates(resp):
            output_tokens = count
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
        total_sec = time.perf_counter() - t0
    print()
    if first_tok is None:
        raise ValueError("没有收到输出文本，无法测量首字延迟")
    return compute_stream_metrics(first_tok - t0, total_sec, output_tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本地 OpenAI /v1 流式测速仪")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="gemma-4-e4b")
    parser.add_argument("--prompt", default="请用三点简述在本地 AMD 显卡部署大模型的优势。")
    parser.add_argument("--demo", action="store_true", help="离线打印演示测速卡")
    parser.add_argument(
        "--no-stream-options", dest="request_usage", action="store_false",
        help="兼容拒绝 stream_options 参数的旧服务，不主动请求 token 用量",
    )
    args = parser.parse_args()

    if args.demo:
        demo_m = compute_stream_metrics(ttft_sec=0.22, total_sec=2.10, output_tokens=128)
        print(format_speed_card(args.model, "llama-server (:8080)", demo_m))
    else:
        try:
            m = run_live_stream_benchmark(args.base_url, args.model, args.prompt, request_usage=args.request_usage)
            print("\n" + format_speed_card(args.model, args.base_url, m))
        except ValueError as exc:
            parser.exit(1, f"\n测速失败，{exc}\n")
        except urllib.error.HTTPError as exc:
            hint = ""
            if args.request_usage and exc.code in (400, 422):
                hint = "\n若服务拒绝 stream_options 参数，可加 --no-stream-options。"
            parser.exit(1, f"测速请求失败，{exc}{hint}\n")
        except urllib.error.URLError as exc:
            parser.exit(1, f"无法连接本地服务 {args.base_url}，{exc}\n请先按第 1 章教程启动服务，或加 --demo 预览报告格式。\n")
