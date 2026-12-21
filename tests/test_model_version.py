"""Small synthetic checkpoint files. No tokenizer, model, Git or GPU required."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from sash import config
from sash.model_version import checkpoint_version


class CheckpointVersionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "original"
        self.root.mkdir()
        (self.root / "config.json").write_bytes(b"{}")
        (self.root / "tokenizer.json").write_bytes(b'{"a":1}')
        (self.root / "part-2.safetensors").write_bytes(b"weights")
        self.shard = self.root / "part-1.safetensors"
        self.shard.write_bytes(bytes(1024 * 1024))

    def test_stable_across_copies_and_independent_of_unrelated_files(self):
        copy = shutil.copytree(self.root, self.root.parent / "copy")
        (copy / "notes.txt").write_bytes(b"notes")
        for mode in ("sampled", "full"):
            result = checkpoint_version(self.root, mode)
            self.assertEqual(checkpoint_version(copy, mode), result)
            self.assertEqual(result["model_version_scope"], mode)
            self.assertRegex(result["model_version"], rf"^{mode}-sha256-v1:[0-9a-f]{{64}}$")

    def test_full_id_matches_independent_manifest(self):
        records = sorted([p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()]
                         for p in self.root.iterdir())
        digest = hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(checkpoint_version(self.root, "full")["model_version"], f"full-sha256-v1:{digest}")

    def test_sample_covers_metadata_and_parts_of_each_shard(self):
        initial = checkpoint_version(self.root, "sampled")
        for name in ("tokenizer.json", "part-2.safetensors", self.shard.name):
            path = self.root / name
            with path.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"X")
            changed = checkpoint_version(self.root, "sampled")
            self.assertNotEqual(changed, initial)
            initial = changed

    def test_only_full_mode_detects_change_outside_sample(self):
        sampled = checkpoint_version(self.root, "sampled")
        full = checkpoint_version(self.root, "full")
        with self.shard.open("r+b") as f:
            f.seek(256 * 1024)
            f.write(b"X")
        self.assertEqual(sampled, checkpoint_version(self.root, "sampled"))
        self.assertNotEqual(full, checkpoint_version(self.root, "full"))

    def test_disabled_missing_and_unreadable_never_claim_a_version(self):
        unknown = {"model_version": None, "model_version_scope": None}
        with patch.object(Path, "glob", side_effect=AssertionError("unexpected filesystem access")):
            self.assertEqual(checkpoint_version(self.root, "off"), unknown)
        self.assertEqual(checkpoint_version(self.root / "missing", "full"), unknown)
        with patch.object(Path, "open", side_effect=OSError), self.assertLogs("sash.model_version"):
            self.assertEqual(checkpoint_version(self.root, "full"), unknown)

    def test_setting_is_validated_at_startup(self):
        self.assertEqual(config.get_str("MODEL_VERSION_MODE", {}), "sampled")
        with self.assertRaises(ValueError):
            config.validate({"MODEL_VERSION_MODE": "invalid"})
