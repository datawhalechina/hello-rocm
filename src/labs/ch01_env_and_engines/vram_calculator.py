"""第 1.1 节配套工具：四大主体模型「显存三本账」心算与选型计算器

用法示例：
  python src/labs/ch01_env_and_engines/vram_calculator.py --all-table
  python src/labs/ch01_env_and_engines/vram_calculator.py --model qwen3.5-9b --quant Q4_K_M --ctx 32768
"""

from __future__ import annotations

import argparse
from typing import Any

# 四大主体模型基础权重体积表 (GB) 与每 32K 上下文 KV Cache 基准开销 (GB)
MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "gemma-4-e4b": {
        "display_name": "Gemma 4 E4B",
        "weights_gb": {"BF16": 9.0, "FP8": 4.8, "Q8_0": 4.9, "Q4_K_M": 2.9},
        "kv_per_32k_gb": 0.75,
    },
    "qwen3.5-9b": {
        "display_name": "Qwen3.5-9B",
        "weights_gb": {"BF16": 18.2, "FP8": 9.5, "Q8_0": 9.7, "Q4_K_M": 5.6},
        "kv_per_32k_gb": 1.05,
    },
    "gemma-4-12b": {
        "display_name": "Gemma 4 12B",
        "weights_gb": {"BF16": 24.4, "FP8": 12.6, "Q8_0": 12.8, "Q4_K_M": 7.3},
        "kv_per_32k_gb": 1.60,
    },
    "qwen4-35b-a3b": {
        "display_name": "Qwen4-35B-A3B (MoE)",
        # 注：Qwen4-35B-A3B 含 20B Engram 查表嵌入，UD-Q4_K_M 磁盘双分片总计约 35.2 GB；
        # 启用 llama.cpp --lazy-mode auto 懒加载后，常规 GPU/内存活跃权重约 23.7 GB。
        "weights_gb": {"BF16": 72.0, "FP8": 36.8, "Q8_0": 38.2, "Q4_K_M": 23.7},
        "kv_per_32k_gb": 1.50,
    },
}


def _recommend_tier(total_vram_gb: float) -> str:
    if total_vram_gb <= 6.8:
        return "🟢 入门档 (8G–12G 独显 / 16G+ 锐龙核显本)"
    if total_vram_gb <= 21.0:
        return "🔵 甜点档 (16G–24G 独显)"
    if total_vram_gb <= 92.0:
        return "🟣 旗舰档 (64G–128G 统一内存 AI PC 如 Max+ 395) / ☁️ 云算力"
    return "☁️ 云端大显存算力档 (AMD Radeon Cloud MI300X)"


def estimate_vram_budget(
    model_key: str,
    quant: str = "Q4_K_M",
    ctx_tokens: int = 32768,
    os_overhead_gb: float = 1.4,
    kv_q8: bool = False,
) -> dict[str, Any]:
    """计算指定模型与上下文窗口下的『权重 + KV Cache + 系统预留』三本显存账"""
    norm_model = model_key.strip().lower()
    if norm_model not in MODEL_PROFILES:
        raise ValueError(f"不支持的模型标识: {model_key}，可选: {list(MODEL_PROFILES)}")

    norm_quant = quant.strip().upper()
    profile = MODEL_PROFILES[norm_model]
    if norm_quant not in profile["weights_gb"]:
        raise ValueError(f"不支持的精度规格: {quant}，可选: {list(profile['weights_gb'])}")
    if ctx_tokens <= 0:
        raise ValueError(f"上下文长度 ctx_tokens 必须为正整数，收到: {ctx_tokens}")
    if os_overhead_gb < 0:
        raise ValueError(f"系统开销预留 os_overhead_gb 不能为负数，收到: {os_overhead_gb}")

    weights_gb = float(profile["weights_gb"][norm_quant])
    kv_scale = 0.55 if kv_q8 else 1.0
    kv_cache_gb = round(float(profile["kv_per_32k_gb"]) * (ctx_tokens / 32768.0) * kv_scale, 2)
    total_gb = round(weights_gb + kv_cache_gb + os_overhead_gb, 2)

    return {
        "model_key": norm_model,
        "display_name": profile["display_name"],
        "quant": norm_quant,
        "ctx_tokens": ctx_tokens,
        "weights_gb": weights_gb,
        "kv_cache_gb": kv_cache_gb,
        "overhead_gb": round(os_overhead_gb, 2),
        "total_vram_gb": total_gb,
        "recommended_tier": _recommend_tier(total_gb),
    }


def format_all_models_markdown(ctx_tokens: int = 32768, kv_q8: bool = False) -> str:
    lines = [
        f"| 主体模型 | 精度 | ① 权重体积 | ② {ctx_tokens // 1024}K KV Cache | ③ 预计总显存 | 推荐硬件档位 |",
        "|:---|:---:|:---:|:---:|:---:|:---|",
    ]
    for mk in MODEL_PROFILES:
        for qt in ("Q4_K_M", "Q8_0", "BF16"):
            r = estimate_vram_budget(mk, qt, ctx_tokens=ctx_tokens, kv_q8=kv_q8)
            lines.append(
                f"| **{r['display_name']}** | `{r['quant']}` | {r['weights_gb']:.1f} GB | "
                f"{r['kv_cache_gb']:.2f} GB | **{r['total_vram_gb']:.2f} GB** | {r['recommended_tier']} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="大模型显存三本账计算器")
    parser.add_argument("--model", default="qwen3.5-9b", help="模型标识 (gemma-4-e4b / qwen3.5-9b / gemma-4-12b / qwen4-35b-a3b)")
    parser.add_argument("--quant", default="Q4_K_M", help="精度规格 (Q4_K_M / Q8_0 / FP8 / BF16)")
    parser.add_argument("--ctx", type=int, default=32768, help="上下文窗口大小")
    parser.add_argument("--kv-q8", action="store_true", help="是否开启对称 8-bit KV Cache 省显存")
    parser.add_argument("--all-table", action="store_true", help="输出四大主体模型全景对照表")
    args = parser.parse_args()

    if args.all_table:
        print(format_all_models_markdown(args.ctx, kv_q8=args.kv_q8))
    else:
        res = estimate_vram_budget(args.model, args.quant, ctx_tokens=args.ctx, kv_q8=args.kv_q8)
        print(f"📊 模型: {res['display_name']} ({res['quant']}, ctx={res['ctx_tokens']})")
        print(f"  ① 权重体积: {res['weights_gb']} GB")
        print(f"  ② KV Cache: {res['kv_cache_gb']} GB")
        print(f"  ③ 系统预留: {res['overhead_gb']} GB")
        print(f"  👉 建议可用总显存: >= {res['total_vram_gb']} GB | 匹配档位: {res['recommended_tier']}")
