"""第 6.3 节配套源码：零 C++ 代码唤醒 @torch.compile 自动融合 SwiGLU 算子同台测速实验

用法：
  python src/labs/ch06_quant_and_speed/zero_cpp_compile_bench.py
"""

from __future__ import annotations

import time


def run_swiglu_compile_bench(dim: int = 2048, steps: int = 15) -> dict[str, float]:
    """在当前可用设备 (ROCm GPU 优先，无 GPU 则优雅降级 CPU) 对比原生与 @torch.compile 耗时"""
    import torch  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    def swiglu_block(x, gate, up):
        return torch.nn.functional.silu(x @ gate) * (x @ up)

    compiled_fn = torch.compile(swiglu_block)
    x = torch.randn(dim, dim, device=device, dtype=dtype)
    g = torch.randn(dim, dim, device=device, dtype=dtype)
    u = torch.randn(dim, dim, device=device, dtype=dtype)

    for _ in range(2):
        _ = swiglu_block(x, g, u)
        _ = compiled_fn(x, g, u)
    if device == "cuda":
        torch.cuda.synchronize()

    results: dict[str, float] = {}
    for label, fn in (("eager_ms", swiglu_block), ("compiled_ms", compiled_fn)):
        t0 = time.perf_counter()
        for _ in range(steps):
            _ = fn(x, g, u)
        if device == "cuda":
            torch.cuda.synchronize()
        results[label] = round((time.perf_counter() - t0) / steps * 1000.0, 2)

    results["speedup_x"] = round(results["eager_ms"] / max(results["compiled_ms"], 1e-4), 2)
    return results


if __name__ == "__main__":
    try:
        res = run_swiglu_compile_bench()
        print(f"🐢 原生逐算子耗时: {res['eager_ms']} ms | 🚀 @torch.compile 融合后: {res['compiled_ms']} ms | 提速: {res['speedup_x']}x")
    except ImportError:
        print("💡 当前 Python 环境尚未安装 PyTorch，请在激活第 1.2 节 .venv 后运行本实验。")
