"""CPU and RAM usable by a Linux process, including container limits.

Only the standard library is needed, even before the server has been installed.
"""
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class HostResources:
    cpus: int
    total_mib: int | None
    available_mib: int | None


def _read(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _number(text):
    try:
        return int(text)
    except ValueError:  # Includes an unlimited v2 "max" and missing files.
        return None


def _cgroups():
    # A mount may expose only a subtree. Match the process membership to the
    # mount root, then walk up to catch stricter quotas inherited from parents.
    groups = {}
    for line in _read("/proc/self/cgroup").splitlines():
        fields = line.split(":", 2)
        if len(fields) == 3:
            for controller in fields[1].split(","):
                groups[controller] = PurePosixPath("/", fields[2].lstrip("/"))

    mounts = []
    for line in _read("/proc/self/mountinfo").splitlines():
        left, _, right = line.partition(" - ")
        fields, fs = left.split(), right.split()
        if len(fields) < 5 or len(fs) < 3 or fs[0] not in ("cgroup", "cgroup2"):
            continue
        root, mount = (PurePosixPath(p.replace(r"\040", " ")) for p in fields[3:5])
        controllers = [""] if fs[0] == "cgroup2" else fs[2].split(",")
        for controller in controllers:
            if controller in ("", "cpu", "memory"):
                mounts.append((controller, root, mount))

    if not mounts:
        for controller, folder in (("", ""), ("cpu", "cpu"), ("cpu", "cpu,cpuacct"),
                                   ("cpu", "cpuacct,cpu"), ("memory", "memory")):
            mounts.append((controller, PurePosixPath("/"), PurePosixPath("/sys/fs/cgroup", folder)))

    for controller, root, mount in mounts:
        group = groups.get(controller, PurePosixPath("/"))
        # A cgroup namespace can expose membership relative to its own root.
        relative = group.relative_to(root) if group.is_relative_to(root) else group.relative_to("/")
        path = mount if ".." in relative.parts else mount / relative
        while True:
            yield controller, path
            if path == mount:
                break
            path = path.parent


def detect_host() -> HostResources:
    """Use whole CPU slots and conservative headroom below each hard RAM limit."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1

    totals, headroom = [], []
    for line in _read("/proc/meminfo").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] in ("MemTotal:", "MemAvailable:"):
            kib = _number(fields[1])
            if kib is not None and kib >= 0:
                target = totals if fields[0] == "MemTotal:" else headroom
                target.append(kib * 1024)

    for controller, path in _cgroups():
        if controller != "memory":
            if controller == "cpu":
                quota = _number(_read(path / "cpu.cfs_quota_us"))
                period = _number(_read(path / "cpu.cfs_period_us"))
            else:
                parts = _read(path / "cpu.max").split()
                quota, period = map(_number, parts) if len(parts) == 2 else (None, None)
            if quota and quota > 0 and period and period > 0:
                cpus = min(cpus, quota // period)
        if controller != "cpu":
            limit_name, usage_name = (("memory.limit_in_bytes", "memory.usage_in_bytes")
                                      if controller else ("memory.max", "memory.current"))
            limit = _number(_read(path / limit_name))
            # v1 reports a page-aligned value close to LONG_MAX when unlimited.
            if limit is not None and 0 <= limit < 1 << 60:
                totals.append(limit)
                usage = _number(_read(path / usage_name))
                if usage is not None and usage >= 0:
                    headroom.append(max(0, limit - usage))

    total = min(totals) // 2**20 if totals else None
    available = min(totals + headroom) // 2**20 if headroom else None
    return HostResources(max(1, cpus), total, available)
