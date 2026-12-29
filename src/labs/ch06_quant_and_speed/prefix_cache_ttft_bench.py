"""第 6.4 节 & Case 14 配套源码：Prefix Caching 前缀缓存首轮冷启动 vs 次轮秒回 TTFT 对比测试器

用法：
  python src/labs/ch06_quant_and_speed/prefix_cache_ttft_bench.py --demo
  python src/labs/ch06_quant_and_speed/prefix_cache_ttft_bench.py --base-url http://127.0.0.1:8080/v1 --model qwen3.5-9b
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


def summarize_prefix_cache_gain(cold_ttft_ms: float, warm_ttft_ms: float) -> dict[str, float]:
    """计算开启 Prefix Caching 后次轮相较于首轮的首字响应加速比与等待缩减比例"""
    if cold_ttft_ms <= 0 or warm_ttft_ms <= 0:
        raise ValueError(f"TTFT 必须为正数毫秒值，收到 cold={cold_ttft_ms}, warm={warm_ttft_ms}")
    return {
        "cold_ttft_ms": round(cold_ttft_ms, 1),
        "warm_ttft_ms": round(warm_ttft_ms, 1),
        "speedup_x": round(cold_ttft_ms / warm_ttft_ms, 2),
        "reduction_pct": round((1.0 - warm_ttft_ms / cold_ttft_ms) * 100.0, 1),
    }


def format_prefix_cache_table(stats: dict[str, Any]) -> str:
    return (
        "| 轮次状态 | 首字响应延迟 (TTFT) | 物理行为说明 |\n"
        "|:---|:---:|:---|\n"
        f"| **第 1 轮（冷启动 Prefill）** | `{stats['cold_ttft_ms']:.1f} ms` | 首次完整计算长工具说明与文档前缀 KV Cache |\n"
        f"| **第 2 轮（命中 Prefix Cache）** | **`{stats['warm_ttft_ms']:.1f} ms`** | 100% 复用固定前缀显存缓存，仅增量计算新提问 |\n"
        f"| **⚡ 加速收益** | **提速 `{stats['speedup_x']}x`** | 首字干等时间直接缩减 **`{stats['reduction_pct']}%`** |\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prefix Caching 次轮秒回对比测速工具")
    parser.add_argument("--demo", action="store_true", help="打印标准实测报告示例")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen3.5-9b")
    args = parser.parse_args()

    if args.demo:
        print(format_prefix_cache_table(summarize_prefix_cache_gain(6420.0, 355.0)))
    else:
        if not __package__:  # 兼容按文件路径直接运行
            sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from src.labs.ch01_env_and_engines.benchmark_openai_stream import run_live_stream_benchmark

        long_prefix = "【系统长前缀基准文档】\n" + ("AMD ROCm 本地推理支持 PagedAttention、FlashAttention 与前缀缓存复用。" * 220)
        # 只比较首字延迟，无需服务端支持 stream_options。
        m1 = run_live_stream_benchmark(
            args.base_url, args.model, f"{long_prefix}\n问题1：请用一句话概括上文主题。", request_usage=False
        )
        m2 = run_live_stream_benchmark(
            args.base_url, args.model, f"{long_prefix}\n问题2：上文提到了哪三项核心特性？", request_usage=False
        )
        print("\n" + format_prefix_cache_table(summarize_prefix_cache_gain(m1["ttft_ms"], m2["ttft_ms"])))
