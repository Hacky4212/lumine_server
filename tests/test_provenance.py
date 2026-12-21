"""Runtime source IDs with an isolated source tree and no installed Git required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sash import provenance


class ServerRevisionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        root = patch.object(provenance, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        self.source = self.write("sash/server.py", b"serve()\n")

    def write(self, name, contents):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        return path

    def test_archive_does_not_inherit_parent_git_and_normalizes_newlines(self):
        with patch.object(provenance, "_git", side_effect=AssertionError("unexpected Git call")):
            original = provenance.server_revision()
            self.assertRegex(original, r"^source:[0-9a-f]{64}$")
            self.source.write_bytes(b"serve()\r\n")
            self.assertEqual(provenance.server_revision(), original)
            self.source.write_bytes(b"changed()\n")
            self.assertNotEqual(provenance.server_revision(), original)

    def test_clean_and_dirty_revisions_include_exact_head(self):
        archived = provenance.server_revision().removeprefix("source:")
        (self.root / ".git").mkdir()
        head = b"b" * 40
        with patch.object(provenance, "_git", side_effect=[head, b""]) as git:
            self.assertEqual(provenance.server_revision(), head.decode())
            self.assertIn("--untracked-files=normal", git.call_args.args)
        with patch.object(provenance, "_git", side_effect=[head, b"?? sash/server.py"]):
            self.assertEqual(provenance.server_revision(), head.decode() + "+dirty:" + archived)

    def test_missing_git_executable_still_reports_source(self):
        archived = provenance.server_revision()
        (self.root / ".git").touch()
        with patch.object(provenance, "_git", side_effect=FileNotFoundError):
            self.assertEqual(provenance.server_revision(), archived)

    def test_only_runtime_files_are_read(self):
        original = provenance.server_revision()
        for name in ("config.json", ".env", ".install-cache/launch.env", "logs/server.jsonl",
                     "models/weights.safetensors", "sash/assets/local.json", "sash/logs/generated.py",
                     "sash/__pycache__/server.pyc", "tests/test_server.py"):
            self.write(name, b"excluded")
        read = Path.read_bytes

        def check_read(path):
            self.assertEqual(path, self.source)
            return read(path)

        with patch.object(Path, "read_bytes", check_read):
            self.assertEqual(provenance.server_revision(), original)
        for name in ("run.sh", "sash/kernels/kernel.cu", "sash/assets/draft_vocab.json"):
            self.write(name, b"runtime")
            new = provenance.server_revision()
            self.assertNotEqual(new, original)
            original = new

    def test_read_error_keeps_server_available(self):
        with patch.object(Path, "read_bytes", side_effect=PermissionError):
            self.assertEqual(provenance.server_revision(), "unknown")
