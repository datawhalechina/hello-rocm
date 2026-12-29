"""第 1.2 节环境检查的离线测试，无需安装 PyTorch 或使用真实 GPU。"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.labs.ch01_env_and_engines.verify_rocm_env import check_environment


class TestVerifyRocmEnv(unittest.TestCase):
    def setUp(self) -> None:
        self.torch = MagicMock()
        self.torch.version = SimpleNamespace(hip="7.0", cuda=None)
        self.torch.cuda.is_available.return_value = True
        self.torch.cuda.get_device_name.return_value = "Mock GPU"
        self.torch.cuda.get_device_properties.return_value.total_memory = 8 * 1024**3
        self.enterContext(patch.dict(sys.modules, {"torch": self.torch}))

    def test_cuda_gpu_is_not_rocm(self) -> None:
        self.torch.version = SimpleNamespace(hip=None, cuda="12.8")
        for run_matmul in (False, True):
            with self.subTest(run_matmul=run_matmul):
                report = check_environment(run_matmul=run_matmul)
                self.assertTrue(report["gpu_available"])
                self.assertEqual(report["device_name"], "Mock GPU")
                self.assertEqual(report["total_vram_gb"], 8)
                self.assertIn("CUDA", report["advice"])
                self.assertNotIn("就绪", report["advice"])
                self.assertIsNone(report["matmul_ms"])
                self.torch.randn.assert_not_called()

    def test_non_hip_without_gpu_checks_build_before_drivers(self) -> None:
        self.torch.cuda.is_available.return_value = False
        for cuda, hint in (("12.8", "CUDA"), (None, "安装包")):
            with self.subTest(cuda=cuda):
                self.torch.version = SimpleNamespace(hip=None, cuda=cuda)
                report = check_environment()
                self.assertIn(hint, report["advice"])
                self.assertNotIn("Adrenalin", report["advice"])
        self.torch.cuda.get_device_name.assert_not_called()
        self.torch.randn.assert_not_called()

    def test_unknown_build_with_visible_gpu(self) -> None:
        self.torch.version = SimpleNamespace()
        report = check_environment()
        self.assertTrue(report["gpu_available"])
        self.assertIn("安装包", report["advice"])
        self.torch.randn.assert_not_called()

    def test_hip_without_gpu_keeps_device_advice(self) -> None:
        self.torch.cuda.is_available.return_value = False
        report = check_environment()
        self.assertFalse(report["gpu_available"])
        self.assertIn("未检测到可用 GPU", report["advice"])
        self.torch.cuda.get_device_name.assert_not_called()
        self.torch.randn.assert_not_called()

    def test_hip_skip_matmul_only_confirms_device(self) -> None:
        report = check_environment(run_matmul=False)
        self.assertIn("跳过", report["advice"])
        self.assertIsNone(report["matmul_ms"])
        self.torch.randn.assert_not_called()

    def test_hip_runs_matmul(self) -> None:
        report = check_environment()
        self.torch.randn.return_value.__matmul__.assert_called_once()
        self.assertIsNotNone(report["matmul_ms"])
        self.assertIn("矩阵乘验证通过", report["advice"])

    def test_missing_torch(self) -> None:
        with patch.dict(sys.modules, {"torch": None}):
            report = check_environment()
        self.assertFalse(report["torch_installed"])
        self.assertIn("尚未安装 PyTorch", report["advice"])
