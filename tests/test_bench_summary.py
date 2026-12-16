"""Benchmark accounting without weights or a GPU."""
import unittest

from tests.bench_context import summarize


class BenchmarkSummaryTests(unittest.TestCase):
    def test_excludes_first_turn_only_from_latency(self):
        rows = [dict(turn_ms=ms, peak_MiB=ms + 100, kv_after=i * 900)
                for i, ms in enumerate([500, *range(20, 0, -1)], 1)]
        result = summarize(rows)
        self.assertEqual(result["first_turn_ms"], 500)
        self.assertEqual(result["turn_p50_ms"], 10.5)
        self.assertEqual(result["turn_p95_ms"], 19)
        self.assertEqual(result["turn_peak_mib"], 600)
        self.assertEqual(result["kv_after"], 18900)

    def test_single_turn_has_no_steady_samples(self):
        result = summarize([dict(turn_ms=43, peak_MiB=12000, kv_after=880)])
        self.assertIsNone(result["turn_p50_ms"])
        self.assertIsNone(result["turn_p95_ms"])
