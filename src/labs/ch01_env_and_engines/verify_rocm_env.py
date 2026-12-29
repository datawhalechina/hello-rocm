"""第 1.2 节配套工具：ROCm 10 + PyTorch 2.13 四步安全体检脚本

支持在无 GPU / 未安装 PyTorch 的机器上优雅输出排错提示，不抛裸异常。
用法：
  python src/labs/ch01_env_and_engines/verify_rocm_env.py
"""

from __future__ import annotations

import platform
import sys
import time
from typing import Any


def check_environment(run_matmul: bool = True) -> dict[str, Any]:
    """检测当前 Python 与 PyTorch ROCm GPU 可用性"""
    report: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_installed": False,
        "torch_version": None,
        "hip_version": None,
        "gpu_available": False,
        "device_name": None,
        "total_vram_gb": None,
        "matmul_ms": None,
        "advice": "",
    }
    try:
        import torch  # type: ignore
    except ImportError:
        report["advice"] = "尚未安装 PyTorch。请参照第 1.2 节使用 uv 安装对应 device-gfxXXXX 的 ROCm 10 PyTorch。"
        return report

    report["torch_installed"] = True
    report["torch_version"] = getattr(torch, "__version__", "unknown")
    version = getattr(torch, "version", None)
    report["hip_version"] = getattr(version, "hip", None)
    report["gpu_available"] = bool(torch.cuda.is_available())

    # HIP 和 CUDA 共用 torch.cuda 接口，设备可见性与 PyTorch 构建类型需分别判断。
    if report["gpu_available"]:
        report["device_name"] = torch.cuda.get_device_name(0)
        vram_bytes = torch.cuda.get_device_properties(0).total_memory
        report["total_vram_gb"] = round(vram_bytes / (1024**3), 2)

    if not report["hip_version"]:
        if getattr(version, "cuda", None):
            report["advice"] = "当前使用 CUDA 版 PyTorch，尚未验证 ROCm。请检查是否激活了目标虚拟环境。"
        else:
            report["advice"] = "未检测到 HIP 或 CUDA 版本信息。请核对虚拟环境和 PyTorch 安装包。"
        return report

    if not report["gpu_available"]:
        report["advice"] = (
            "未检测到可用 GPU：Linux 请检查当前用户是否已加入 render,video 组；"
            "Windows 请检查 Adrenalin 驱动 >= 26.8.1 且安装了匹配的 torch[device-gfxXXXX]；"
            "若仅运行 llama-server/lemonade-server Vulkan 模式可直接跳过 PyTorch 检查！"
        )
        return report

    if run_matmul:
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = a @ b
        torch.cuda.synchronize()
        report["matmul_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        report["advice"] = "✅ ROCm PyTorch GPU 的 BF16 矩阵乘验证通过！"
    else:
        report["advice"] = "已检测到 ROCm PyTorch 可用的 GPU，已跳过矩阵乘验证。"
    return report


if __name__ == "__main__":
    info = check_environment(run_matmul="--skip-matmul" not in sys.argv)
    print(f"1. Python 环境: {info['python_version']} ({info['platform']})")
    print(f"2. PyTorch 版本: {info['torch_version']} | HIP 构建版本: {info['hip_version']}")
    print(f"3. GPU 可见状态: {info['gpu_available']} | 设备名: {info['device_name']} | 显存: {info['total_vram_gb']} GB")
    if info["matmul_ms"] is not None:
        print(f"4. BF16 4096x4096 矩阵乘冒烟耗时: {info['matmul_ms']} ms")
    print(f"💡 诊断结论: {info['advice']}")
