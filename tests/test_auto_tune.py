"""Hardware selection with synthetic CUDA devices and instance quotas."""
import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sash import auto_tune
from sash.host_resources import HostResources


class AutoTuneTests(unittest.TestCase):
    def test_cloud_matrix_and_cuda_selected_device(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.current_device.return_value = 1
        torch = SimpleNamespace(version=SimpleNamespace(hip=None), cuda=cuda)
        for size, cap, expected_sm in ((24, (8, 9), 89), (32, (12, 0), 120),
                                       (48, (8, 9), 89), (84, (9, 0), 90)):
            for cpus, ram, threads, jobs in ((14, 48, 7, 2), (14, 64, 7, 3),
                                            (16, 94, 8, 4), (16, 96, 8, 4),
                                            (20, 64, 8, 3), (20, 90, 8, 4)):
                with self.subTest(vram=size, cpus=cpus, ram=ram):
                    cuda.get_device_capability.return_value = cap
                    cuda.mem_get_info.return_value = ((size - 2) << 30, size << 30)
                    cuda.get_device_name.return_value = "selected GPU"
                    resources = HostResources(cpus, ram * 1024, (ram - 4) * 1024)
                    with (patch.dict(sys.modules, {"torch": torch}),
                          patch.object(auto_tune, "detect_host", return_value=resources),
                          patch.object(sys, "argv", ["auto_tune"]),
                          contextlib.redirect_stdout(io.StringIO()) as plan,
                          contextlib.redirect_stderr(io.StringIO()) as diag):
                        auto_tune.main()
                    self.assertEqual(plan.getvalue().strip(), f"{expected_sm} 131072 {threads} {jobs}")
                    self.assertIn(f"total={size * 1024} MiB", diag.getvalue())
                    cuda.mem_get_info.assert_called_with(1)
                    cuda.get_device_capability.assert_called_with(1)

    def test_free_vram_boundaries(self):
        for mib, tokens in ((18432, 131072), (18431, 65536), (16384, 65536),
                            (16383, 32768), (14336, 32768), (14335, 0)):
            self.assertEqual(auto_tune.context_limit(mib), tokens)

    def test_constrained_cpu_ram(self):
        for host, expected in ((HostResources(1, None, None), (1, 1)),
                               (HostResources(20, 92160, 4000), (2, 1)),
                               (HostResources(4, 49152, 45000), (2, 1))):
            self.assertEqual((auto_tune.cpu_threads(host), auto_tune.build_jobs(host)), expected)

    def test_missing_or_unsupported_gpu_rejected(self):
        cuda = Mock()
        cuda.get_device_capability.return_value = (8, 0)
        cuda.mem_get_info.return_value = (79 << 30, 80 << 30)
        torch = SimpleNamespace(version=SimpleNamespace(hip=None), cuda=cuda)
        with patch.dict(sys.modules, {"torch": torch}), contextlib.redirect_stderr(io.StringIO()):
            cuda.is_available.return_value = False
            with self.assertRaisesRegex(SystemExit, "visible NVIDIA"):
                auto_tune.probe_gpu()
            cuda.is_available.return_value = True
            with self.assertRaisesRegex(SystemExit, "SM80"):
                auto_tune.probe_gpu()
