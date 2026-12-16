"""CPU-only checks for MTP cursor reads and paged prefill metadata writes."""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from sash import kernels


class PrefillOverheadTests(unittest.TestCase):
    def test_mtp_reads_device_only_without_cpu_cursor(self):
        # As in test_mtp, isolate this function because importing engine requires CUDA.
        path = Path(__file__).resolve().parents[1] / "sash" / "engine.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if getattr(n, "name", "") == "_populate_mtp_prefill_chunk")
        ns = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
        for mirrored in (True, False):
            with self.subTest(mirrored=mirrored):
                ex = SimpleNamespace(mtp_seq=Mock(), mtp_kc=object(), mtp_max_len=16)
                ex.mtp_seq.item.return_value = 16
                if mirrored:
                    ex._mtp_seq_cpu = 16
                # Stop at the full-cache check, before launching any kernels.
                tail = SimpleNamespace(shape=(1, 2))
                self.assertEqual(ns[fn.name](ex, None, tail, None, None, 1), 0)
                self.assertEqual(ex.mtp_seq.item.call_count, 0 if mirrored else 1)

    def test_only_sm120_prefill_updates_cutlass_lengths(self):
        paged = Mock(PAGE_SIZE=128)
        sm120 = Mock()
        sm120.is_available.return_value = True
        torch = MagicMock()
        torch.tensor.return_value.shape = (1, 2)
        modules = {"torch": torch, "sash.kernels.attention_backend": Mock()}
        with (patch.dict(sys.modules, modules), patch.dict(vars(kernels)),
              patch.object(kernels, "paged_kv", paged, create=True),
              patch.object(kernels, "sm120_fmha", sm120, create=True)):
            from sash.kernels.arch_profile import resolve_arch_profile
            from sash.kernels import kv_backend

            for cap in ((8, 9), (12, 0)):
                with self.subTest(capability=cap), patch.object(kv_backend, "torch", torch):
                    arch = resolve_arch_profile(cap, env={})
                    self.assertEqual(arch.arch_name, "sm89" if cap == (8, 9) else "sm120")
                    backend = kv_backend.PagedFP8Backend(arch, 16, 4, 256, None)
                    ex = MagicMock(kv_first_attn=0, kv={0: ("k", "v")}, _pf_o_scratch=None)
                    ex._pkv_split_bounds.return_value = None
                    q = MagicMock(shape=(1, 8, 16, 256))
                    backend.prefill_attn(ex, 0, q, q, q, 128)
                    if cap == (8, 9):
                        ex._pf_cu_q.__setitem__.assert_not_called()
                        ex.kv_seqlens.fill_.assert_not_called()
                        paged.fused_prefill_attn_fp8_paged.assert_called_once_with(
                            q, "k", "v", 136, backend.sm_scale, use_fp8_dot=True)
                    else:
                        ex._pf_cu_q.__setitem__.assert_called_once_with(1, 8)
                        ex.kv_seqlens.fill_.assert_called_once_with(136)
                        ex._sm120_paged_prefill.assert_called_once()
