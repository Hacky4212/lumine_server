"""Local miniature checkpoints, no provider packages or GPU needed."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import prepare_model as model


def fixture():
    """Two tiny safetensors shards with real headers and synthetic two-byte tensors."""
    keys = ["model.language_model.embed_tokens.weight", "model.visual.patch_embed.proj.weight", "mtp.fc.weight"]
    data = {
        "config.json": {"model_type": "qwen3_5", "text_config": {"a": 1}, "vision_config": {"a": 1}},
        "processor_config.json": {"processor_class": "test"},
        "preprocessor_config.json": {"size": 10},
        "tokenizer.json": {"model": {"type": "BPE"}},
        "tokenizer_config.json": {"extra_special_tokens": ["<|action_start|>", "<|thought_start|>"]},
        "model.safetensors.index.json": {"weight_map": {}, "metadata": {"total_size": 6}},
    }
    result = {"chat_template.jinja": b"test"}
    for i, subset in enumerate([keys[:2], keys[2:]]):
        name = f"part-{i}.safetensors"
        header = {}
        for pos, key in enumerate(subset):
            header[key] = {"shape": [1], "dtype": "BF16", "data_offsets": [2 * pos, 2 * pos + 2]}
            data["model.safetensors.index.json"]["weight_map"][key] = name
        raw = json.dumps(header).encode()
        result[name] = len(raw).to_bytes(8, "little") + raw + b"\0\0" * len(subset)
    result.update({name: json.dumps(contents).encode() for name, contents in data.items()})
    return result


class PrepareModelTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "model with spaces 模型"
        self.files = fixture()
        self.digests = {name: hashlib.sha256(b).hexdigest() for name, b in self.files.items()}

    def run_cli(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return model.main(["--model-dir", str(self.root), *args])

    def populate(self):
        self.root.mkdir()
        for name, data in self.files.items():
            (self.root / name).write_bytes(data)

    def test_offline_check_and_complete_reuse(self):
        with patch.object(model, "fetch") as download:
            self.assertEqual(self.run_cli("--check"), 1)
            self.assertEqual(self.run_cli("--source", "local"), 1)
            self.assertFalse(self.root.exists())
            self.populate()
            self.assertEqual(self.run_cli("--check"), 0)
            self.assertEqual(self.run_cli(), 0)
            download.assert_not_called()

    def test_missing_extra_invalid_or_truncated(self):
        self.populate()
        for filename, bad in [
            ("part-0.safetensors", None),
            ("part-1.safetensors", self.files["part-1.safetensors"][:-1]),
            ("part-1.safetensors", b"version https://git-lfs.github.com/spec/v1"),
            ("config.json", b'{"model_type":"other"}'),
            ("processor_config.json", b"{"),
            ("preprocessor_config.json", None),
            ("tokenizer.json", b"{}"),
            ("tokenizer_config.json", b'{"extra_special_tokens":[]}'),
            ("chat_template.jinja", b""),
        ]:
            with self.subTest(file=filename):
                path = self.root / filename
                if bad is None:
                    path.unlink()
                else:
                    path.write_bytes(bad)
                self.assertEqual(self.run_cli("--check"), 1)
                path.write_bytes(self.files[filename])
        (self.root / "unrelated.safetensors").touch()
        self.assertEqual(self.run_cli("--check"), 1)

    def test_index_and_tensor_checks(self):
        self.populate()
        index = self.root / "model.safetensors.index.json"
        for new in ("../part-1.safetensors", "part-0.safetensors"):
            data = json.loads(self.files[index.name])
            data["weight_map"]["mtp.fc.weight"] = new
            index.write_text(json.dumps(data))
            self.assertEqual(self.run_cli("--check"), 1)
        index.write_bytes(self.files[index.name].replace(b'"total_size": 6', b'"total_size": 9'))
        self.assertEqual(self.run_cli("--check"), 1)
        index.write_bytes(self.files[index.name])
        shard = self.root / "part-0.safetensors"
        for bad in (b'"shape": [2]', b'"shape": [0]'):
            shard.write_bytes(self.files[shard.name].replace(b'"shape": [1]', bad))
            self.assertEqual(self.run_cli("--check"), 1)

    def test_unknown_checkpoint_is_not_overwritten(self):
        self.root.mkdir()
        original = self.root / "config.json"
        original.write_bytes(b'{"model_type":"other"}')
        with patch.object(model, "fetch") as download:
            self.assertEqual(self.run_cli(), 1)
            download.assert_not_called()
            self.assertEqual(original.read_bytes(), b'{"model_type":"other"}')

    def test_interrupted_download_reuses_only_verified_files(self):
        def download(provider, stage, filename):
            if provider == "hf" and filename == "part-1.safetensors":
                raise OSError("connection dropped")
            (stage / filename).write_bytes(self.files[filename])

        with patch.object(model, "HASHES", self.digests), patch.object(model, "fetch", side_effect=download) as fetch:
            self.assertEqual(self.run_cli("--source", "hf"), 1)
            self.assertTrue((self.root / "part-0.safetensors").exists())
            self.assertFalse((self.root / "part-1.safetensors").exists())
            fetch.reset_mock()
            self.assertEqual(self.run_cli(), 0)
            self.assertNotIn("part-0.safetensors", [c.args[2] for c in fetch.call_args_list])
            self.assertEqual([c.args[0] for c in fetch.call_args_list[:2]], ["hf", "modelscope"])
            self.assertNotEqual(fetch.call_args_list[0].args[1], fetch.call_args_list[1].args[1])

    def test_hash_mismatch_not_published(self):
        def corrupt(provider, stage, filename):
            (stage / filename).write_bytes(b"wrong revision")
        with patch.object(model, "HASHES", self.digests), patch.object(model, "fetch", side_effect=corrupt):
            self.assertEqual(self.run_cli(), 1)
            self.assertFalse(any((self.root / k).exists() for k in self.files))

    def test_provider_arguments(self):
        hf, ms = Mock(), Mock()
        with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(hf_hub_download=hf),
                                      "modelscope.hub.file_download": SimpleNamespace(model_file_download=ms)}):
            model.fetch("hf", self.root, "config.json")
            model.fetch("modelscope", self.root, "config.json")
        hf.assert_called_once_with(model.REPO, "config.json", revision=model.REVISION, local_dir=str(self.root))
        ms.assert_called_once_with(model.REPO, "config.json", revision="master", local_dir=str(self.root))
