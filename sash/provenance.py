"""Identify the server code at startup, including unpacked deployments."""

import hashlib
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]

# Keep Git's pathspec and the archive digest restricted to the same files.
# In particular, never scan a checkpoint, the launch environment or a log tree.
_RUNTIME = (
    "sash/*.py", "sash/protocol/*.py", "sash/diagnostics/*.py",
    "sash/kernels/*.py", "sash/kernels/*.cu", "sash/kernels/*.cpp",
    "sash/assets/default_prompt.txt", "sash/assets/draft_vocab.json",
    "sash/assets/reason_draft_vocab.json",
    "run.sh", "start.sh", "start-cloud.sh", "start-auto.sh", "start-4090.sh",
    "start-32g.sh", "tools/cloud-paths.sh", "start.ps1", "windows-runtime.ps1",
)


def _git(*args):
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(ROOT), *args], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=2,
    ).stdout.strip()


def server_revision() -> str:
    """Match the client's HEAD, HEAD+dirty:<digest> and source:<digest> forms."""
    revision = ""
    if (ROOT / ".git").exists():
        try:
            revision = _git("rev-parse", "--verify", "HEAD").decode("ascii")
            if revision and not _git("status", "--porcelain", "--untracked-files=normal", "--",
                                     *(":(glob)" + pattern for pattern in _RUNTIME)):
                return revision
        except (OSError, subprocess.SubprocessError, UnicodeError):
            pass

    digest = hashlib.sha256()
    try:
        for pattern in _RUNTIME:
            parent = (ROOT / pattern).parent
            if parent.resolve() != parent:  # A linked directory could lead outside the checkout.
                continue
            for path in sorted(parent.glob(Path(pattern).name)):
                if path.is_symlink() or not path.is_file():
                    continue
                source = path.read_bytes().replace(b"\r\n", b"\n")
                digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
                digest.update(hashlib.sha256(source).digest())
    except OSError:
        return "unknown"
    return (revision + "+dirty:" if revision else "source:") + digest.hexdigest()
