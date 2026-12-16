"""Synthetic Linux host/container layouts, runnable without a GPU or torch."""
import unittest
from unittest.mock import patch

from sash import host_resources as host


def detect(files, affinity=64):
    with (patch.object(host, "_read", side_effect=lambda path: files.get(str(path), "")),
          patch.object(host.os, "sched_getaffinity", create=True, return_value=range(affinity))):
        return host.detect_host()


class HostResourcesTests(unittest.TestCase):
    def test_v2_cloud_sizes(self):
        for cpus, gib in ((14, 48), (14, 64), (16, 94), (16, 96), (20, 64), (20, 90)):
            with self.subTest(cpus=cpus, gib=gib):
                result = detect({
                    "/proc/meminfo": "MemTotal: 268435456 kB\nMemAvailable: 200000000 kB",
                    "/proc/self/cgroup": "0::/",
                    "/proc/self/mountinfo": "32 21 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup rw",
                    "/sys/fs/cgroup/cpu.max": f"{cpus * 100000} 100000",
                    "/sys/fs/cgroup/memory.max": str(gib << 30),
                    "/sys/fs/cgroup/memory.current": str(3 << 30),
                })
                self.assertEqual(result, host.HostResources(cpus, gib * 1024, (gib - 3) * 1024))

    def test_v2_ancestor_tighter_than_child_and_mount_is_subtree(self):
        result = detect({
            "/proc/self/cgroup": "0::/slice/tenant/child",
            "/proc/self/mountinfo": "32 21 0:26 /slice /mnt/limits rw - cgroup2 cgroup rw",
            "/mnt/limits/tenant/child/cpu.max": "max 100000",
            "/mnt/limits/tenant/child/memory.max": str(48 << 30),
            "/mnt/limits/tenant/child/memory.current": str(4 << 30),
            "/mnt/limits/tenant/cpu.max": "350000 100000",
            "/mnt/limits/tenant/memory.max": str(64 << 30),
            "/mnt/limits/tenant/memory.current": str(60 << 30),
        })
        self.assertEqual(result, host.HostResources(3, 48 * 1024, 4 * 1024))

    def test_v1_split_controllers_and_affinity(self):
        files = {
            "/proc/self/cgroup": "5:cpu,cpuacct:/worker\n7:memory:/job",
            "/proc/self/mountinfo": (
                "70 61 0:30 / /groups/cpu rw - cgroup cgroup rw,cpu,cpuacct\n"
                "71 61 0:31 / /groups/ram rw - cgroup cgroup rw,memory"
            ),
            "/groups/cpu/worker/cpu.cfs_quota_us": "2000000",
            "/groups/cpu/worker/cpu.cfs_period_us": "100000",
            "/groups/ram/job/memory.limit_in_bytes": str(90 << 30),
            "/groups/ram/job/memory.usage_in_bytes": str(50 << 30),
        }
        self.assertEqual(detect(files), host.HostResources(20, 90 * 1024, 40 * 1024))
        self.assertEqual(detect(files, affinity=14).cpus, 14)

    def test_host_memory_caps_and_unlimited_v1(self):
        files = {
            "/proc/meminfo": "MemTotal: 50331648 kB\nMemAvailable: 10485760 kB",
            "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "-1",
            "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712",
        }
        self.assertEqual(detect(files, affinity=14), host.HostResources(14, 48 * 1024, 10 * 1024))
        files["/sys/fs/cgroup/memory/memory.limit_in_bytes"] = str(32 << 30)
        self.assertEqual(detect(files, affinity=14), host.HostResources(14, 32 * 1024, 10 * 1024))

    def test_over_budget_and_fractional_cpu(self):
        files = {
            "/sys/fs/cgroup/cpu.max": "50000 100000",
            "/sys/fs/cgroup/memory.max": str(32 << 30),
            "/sys/fs/cgroup/memory.current": str(33 << 30),
        }
        self.assertEqual(detect(files), host.HostResources(1, 32 * 1024, 0))

    def test_missing_or_malformed_os_data(self):
        files = {
            "/proc/self/cgroup": "bad",
            "/proc/self/mountinfo": "bad",
            "/proc/meminfo": "MemTotal: ??? kB\nMemAvailable:",
            "/sys/fs/cgroup/cpu.max": "1 0",
            "/sys/fs/cgroup/memory.max": "max",
        }
        self.assertEqual(detect(files), host.HostResources(64, None, None))
        with (patch.object(host.os, "sched_getaffinity", create=True, side_effect=OSError),
              patch.object(host.os, "cpu_count", return_value=None),
              patch.object(host.Path, "read_text", side_effect=PermissionError)):
            self.assertEqual(host.detect_host(), host.HostResources(1, None, None))
