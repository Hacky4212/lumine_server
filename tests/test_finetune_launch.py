"""Linux cloud entrypoint smoke tests with no user paths, weights or GPU."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("flock"), "needs Linux flock")
class LaunchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.repo = folder / "server tools"
        (self.repo / "tools").mkdir(parents=True)
        for f in ("finetune.sh", "tools/cloud-paths.sh"):
            shutil.copyfile(ROOT / f, self.repo / f)
        self.data = folder / "用户 数据"
        self.settings = self.data / ".install-cache" / "launch.env"
        self.py = self.data / ".venv" / "bin" / "python"
        self.model = folder / "old weights $(false) '"
        self.env = dict(LUMINE_DATA_DIR=str(self.data), PATH="/usr/bin:/bin",
                        LC_ALL="C.UTF-8", PYTHONPATH="/fake", MODEL_PATH="unrelated")

    def launch(self, *args):
        return subprocess.run(["bash", "finetune.sh", *args], cwd=self.repo, env=self.env,
                              timeout=10, capture_output=True, text=True)

    def test_help_needs_no_installation(self):
        self.assertIn("--dataset", self.launch("--help").stdout)
        self.assertIn("deploy.sh", self.launch("--check").stderr)
        self.assertFalse(self.data.exists())

    def test_shared_lock_and_saved_environment(self):
        import fcntl
        self.settings.parent.mkdir(parents=True)
        self.settings.write_text(f"LUMINE_MODEL_PATH={shlex.quote(str(self.model))}\n"
                                 "LUMINE_CUDA_HOME='/cuda path'\n", encoding="utf-8")
        before = self.settings.read_bytes()
        self.py.parent.mkdir(parents=True)
        self.py.write_text(f"#!{sys.executable}\n" + """
import json, os, sys
os.fstat(9)
assert os.environ['CUDA_HOME'] == '/cuda path'
assert os.environ['HF_HUB_OFFLINE'] == '1'
assert 'PYTHONPATH' not in os.environ
print(json.dumps(sys.argv[1:]))
""", encoding="utf-8")
        self.py.chmod(0o700)
        args = ["--dataset", "test inputs", "--output", "new model"]
        fd = os.open(self.repo, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            blocked = self.launch(*args)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("Stop deployment", blocked.stderr)
        finally:
            os.close(fd)
        run = self.launch(*args)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), ["-B", str(self.repo / "tools/finetune.py"),
                                                  "--base", str(self.model), *args])
        self.assertEqual(before, self.settings.read_bytes())


if __name__ == "__main__":
    unittest.main()
