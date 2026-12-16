"""Use real local Git history to verify that only the operator updates Server."""
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest


DEPLOY = Path(__file__).resolve().parents[1] / "deploy.sh"


@unittest.skipUnless(platform.system() == "Linux" and platform.machine() == "x86_64",
                     "Server deployment requires Linux x86_64 (including WSL)")
class ManualUpdateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.remote = self.root / "upstream"
        self.target = self.root / "server's 目录"
        self.data = Path(f"{self.target}-data")
        self.model = self.root / "模型 with spaces"
        self.marker = self.root / "environment-ran"
        self.forbidden = self.root / "unexpected-command"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        # Never inherit host Git config, credentials or worktree variables.
        self.env = dict(
            HOME=str(self.root), PATH="/usr/bin:/bin", LC_ALL="C.UTF-8",
            MARKER=str(self.marker), FORBIDDEN=str(self.forbidden),
            GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null", GIT_ALLOW_PROTOCOL="file",
            GIT_AUTHOR_NAME="Local test", GIT_COMMITTER_NAME="Local test",
            GIT_AUTHOR_EMAIL="test@example.invalid", GIT_COMMITTER_EMAIL="test@example.invalid",
        )
        commands = {
            "nvidia-smi": '''case "$1" in
                --query-gpu=compute_cap) echo 8.9 ;;
                --query-gpu=driver_version) echo 590.00 ;;
                *) echo "RTX 4090, 590.00, 24576 MiB, 24000 MiB" ;;
            esac''',
            "nvcc": "echo 'Cuda compilation tools, release 13.0'",
            "sudo": 'exec "$@"', "apt-get": "exit 0",
            "git": '''for arg in "$@"; do
                case "$arg" in
                    fetch|pull|clone|merge|checkout|reset|clean|switch|push)
                        echo "git $*" >> "$FORBIDDEN"; exit 99 ;;
                esac
            done
            exec /usr/bin/git "$@"''',
            "curl": 'echo curl >> "$FORBIDDEN"; exit 99',
            "wget": 'echo wget >> "$FORBIDDEN"; exit 99',
        }
        for name, script in commands.items():
            program = self.bin / name
            program.write_text(f"#!/bin/sh\n{script}\n")
            program.chmod(0o755)
        self.remote.mkdir()
        self.git(self.remote, "init", "-q", "-b", "main")
        shutil.copyfile(DEPLOY, self.remote / "deploy.sh")
        for name in ("sash/assets/default_prompt.txt", "run.sh", "start-auto.sh", "sash/server.py",
                     "start.sh", "start-cloud.sh", "tools/prepare_model.py", "install.sh",
                     "pyproject.toml", "README.md", "LICENSE", "docs/Server环境工具与安装命令.txt"):
            path = self.remote / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("exit 99\n")
        shutil.copyfile(DEPLOY.parent / "tools/cloud-paths.sh", self.remote / "tools/cloud-paths.sh")
        (self.remote / ".gitignore").write_text(".install-cache/\n.venv/\n")
        self.initial = self.publish("v1")
        self.git(self.root, "clone", "-q", self.remote.as_uri(), str(self.target))

    def git(self, repo, *args):
        return subprocess.check_output(["git", *args], cwd=repo, env=self.env,
                                       text=True, timeout=10).strip()

    def publish(self, version):
        (self.remote / "tools/deploy-env.sh").write_text(
            f'printf "%s\\n" {version} "$PWD" "$LUMINE_DATA_DIR" "$@" > "$MARKER"\n')
        self.git(self.remote, "add", "-A")
        self.git(self.remote, "commit", "-qm", version)
        return self.git(self.remote, "rev-parse", "HEAD")

    def deploy(self, version, *args):
        self.marker.unlink(missing_ok=True)
        before = self.snapshot()
        # Block every transport during deployment, including local files. The
        # wrapper also records forbidden commands even if their errors are ignored.
        env = dict(self.env, PATH=f"{self.bin}:/usr/bin:/bin", GIT_ALLOW_PROTOCOL="")
        result = subprocess.run(
            ["bash", "deploy.sh", "--model-dir", str(self.model), "--source", "local", *args],
            cwd=self.target, env=env, timeout=30, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if self.forbidden.exists():
            self.fail(self.forbidden.read_text())
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.snapshot(), before, "Deployment changed the Server checkout")
        if "--check" in args:
            self.assertFalse(self.marker.exists(), result.stdout)
        else:
            self.assertEqual(self.marker.read_text().splitlines(),
                             [version, str(self.target), str(self.data), str(self.model), "local",
                              "1" if "--repair" in args else "0"], result.stdout)

    def snapshot(self):
        result = {}
        for path in self.target.rglob("*"):
            rel = path.relative_to(self.target)
            # A status read may refresh Git's index. Count internal files too,
            # but compare contents and modes only for worktree paths.
            if rel.parts[0] == ".git":
                result[rel] = None
            else:
                result[rel] = (path.stat().st_mode, path.read_bytes() if path.is_file() else None)
        return result

    def test_only_manual_pull_activates_the_new_release(self):
        latest = self.publish("v2")
        self.deploy("v1", "--check")
        self.assertFalse(self.data.exists())
        self.deploy("v1")
        self.assertEqual(self.git(self.target, "rev-parse", "HEAD"), self.initial)
        self.assertEqual(self.git(self.target, "rev-parse", "origin/main"), self.initial)
        self.git(self.target, "pull", "--ff-only", "-q")
        self.deploy("v2")
        self.assertEqual(self.git(self.target, "rev-parse", "HEAD"), latest)
        self.assertEqual(self.git(self.target, "status", "--porcelain"), "")

    def test_check_deploy_and_repair_preserve_edits_and_caches(self):
        files = ["sash/server.py", "personal-notes", ".install-cache/weights", ".venv/marker"]
        for name in files:
            path = self.target / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(f"keep {name}")
        external = self.data / ".install-cache" / "weights"
        external.parent.mkdir(parents=True)
        external.write_text("keep shared cache")
        latest = self.publish("v2")
        for options in [("--check",), (), ("--repair",)]:
            with self.subTest(options=options):
                self.deploy("v1", *options)
                self.assertEqual(self.git(self.target, "rev-parse", "HEAD"), self.initial)
                self.assertEqual(self.git(self.target, "rev-parse", "origin/main"), self.initial)
                for name in files:
                    self.assertEqual((self.target / name).read_text(), f"keep {name}")
        self.git(self.target, "pull", "--ff-only", "-q")
        self.deploy("v2", "--repair")
        self.assertEqual(self.git(self.target, "rev-parse", "HEAD"), latest)
        self.assertEqual(external.read_text(), "keep shared cache")
        for name in files:
            self.assertEqual((self.target / name).read_text(), f"keep {name}")
