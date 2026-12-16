"""One-shot sizing for single-GPU cloud launch and extension builds.

Keep model length within the training range. SASH still owns kernel selection.
Only a small numeric record goes to the launcher. Diagnostics go to stderr.
"""
import argparse
import sys

from sash.host_resources import HostResources, detect_host


def build_jobs(host: HostResources) -> int:
    """Conservative starting budget for CUDA builds, never a memory guarantee."""
    if host.available_mib is None:
        return 1
    memory_slots = (host.available_mib - 6 * 1024) // (16 * 1024)
    return max(1, min(4, host.cpus // 4, memory_slots))


def cpu_threads(host: HostResources) -> int:
    # Leave capacity for image decoding, HTTP and GPU submission.
    threads = max(1, min(8, host.cpus // 2))
    if host.available_mib is not None and host.available_mib < 8 * 1024:
        threads = min(threads, 2)
    return threads


def context_limit(free_mib: int) -> int:
    # Use current headroom, not marketed card size. Leave room for startup.
    for gib, tokens in ((18, 131072), (16, 65536), (14, 32768)):
        if free_mib >= gib * 1024:
            return tokens
    return 0


def probe_gpu():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(f"Cannot load PyTorch. Check PYTHON_BIN or run install.sh first. {exc}") from exc
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise SystemExit("Auto mode requires a visible NVIDIA CUDA GPU. Check the driver and CUDA_VISIBLE_DEVICES.")
    device = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(device)
    sm = major * 10 + minor
    free, total = torch.cuda.mem_get_info(device)
    name = torch.cuda.get_device_name(device)
    print(f"[auto] cuda:{device} {name} SM{sm} VRAM total={total // 2**20} MiB "
          f"free={free // 2**20} MiB", file=sys.stderr)
    if sm not in (89, 90, 120):
        raise SystemExit(f"SM{sm} is outside the supported Linux installer targets (SM89, SM90, SM120). "
                         "Check the GPU model, not only the VRAM size.")
    return sm, free // 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-jobs", action="store_true", help="Only size compilation. No GPU needed.")
    args = parser.parse_args()
    host = detect_host()
    print(f"[auto] CPU slots={host.cpus} RAM total={host.total_mib} MiB "
          f"available={host.available_mib} MiB", file=sys.stderr)
    if args.build_jobs:
        print(build_jobs(host))
        return
    sm, free_mib = probe_gpu()
    print(sm, context_limit(free_mib), cpu_threads(host), build_jobs(host))


if __name__ == "__main__":
    main()
