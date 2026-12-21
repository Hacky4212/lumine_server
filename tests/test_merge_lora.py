"""Synthetic sharded CPU model. No GPU, network, torch or pretrained weights."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sash.model_version import checkpoint_version
from tests.test_prepare_model import fixture
from tools import merge_lora, prepare_model


Q = "model.language_model.layers.3.self_attn.q_proj"
V = "model.language_model.layers.7.self_attn.v_proj"
MTP = "mtp.layers.0.self_attn.q_proj.weight"
INDEX = "model.safetensors.index.json"


def _write(path, tensors):
    data = bytearray()
    header = {"__metadata__": {"format": "pt"}}
    for name, value in tensors.items():
        start = len(data)
        data.extend(value.tobytes())
        dtype = {"uint16": "BF16", "float16": "F16", "float32": "F32", "int32": "I32"}[value.dtype.name]
        header[name] = dict(dtype=dtype, shape=list(value.shape), data_offsets=[start, len(data)])
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + data)
    return len(data)


def _files(directory):
    return {p.name: p.read_bytes() for p in directory.iterdir()}


class MergeTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.base, self.adapter, self.output = [self.root / s for s in ("base", "adapter", "新 模型")]
        self.base.mkdir()
        self.adapter.mkdir()
        for name, contents in fixture().items():
            if not name.endswith(".safetensors"):
                (self.base / name).write_bytes(contents)
        (self.base / "added_tokens.json").write_bytes(b"{}")
        (self.base / "private.txt").write_bytes(b"excluded")
        self.shards = [
            {"model.language_model.embed_tokens.weight": np.ones(3, "<f4"),
             Q + ".weight": np.full((3, 3), 0x3F80, "<u2"),  # BF16 1.0
             MTP: np.array([0x3F80, 0xBF00], "<u2")},
            {"mtp.fc.weight": np.array([0xBAAD, 0xF00D], "<u2"),
             V + ".weight": np.zeros((2, 3), "<f2")},
            {"model.visual.patch_embed.proj.weight": np.zeros((1,), "<f4")},
        ]
        self._base()
        self.weights = {
            Q + ".lora_A": np.array([[1, 0, 2], [0, 1, -1]], "<f4"),
            Q + ".lora_B": np.array([[1, -1], [2, 1], [0, -1]], "<f4"),
            V + ".lora_A": np.array([[2, 3, 4], [1, 1, 1]], "<f4"),
            V + ".lora_B": np.array([[1, 1], [-1, 2]], "<f4"),
        }
        self._adapter()

    def _base(self):
        mapping, size = {}, 0
        for i, shard in enumerate(self.shards):
            name = f"part-{i}.safetensors"
            size += _write(self.base / name, shard)
            mapping.update(dict.fromkeys(shard, name))
        (self.base / INDEX).write_text(json.dumps(dict(weight_map=mapping, metadata=dict(total_size=size))))
        self.version = checkpoint_version(self.base, "full")["model_version"]

    def _adapter(self, **extra):
        path = self.adapter / "adapter.safetensors"
        _write(path, self.weights)
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()
        info = dict(schema="lumine2.lora.v1", rank=2, alpha=3, modules=[Q, V], base_version=self.version,
                    sha256={path.name: self.sha}, additional_field="ok")
        info.update(extra)
        (self.adapter / "adapter.json").write_text(json.dumps(info))

    def _merge(self):
        return merge_lora.merge(self.base, self.adapter, self.output)

    def _reject(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            self._merge()
        self.assertFalse(self.output.exists())
        self.assertEqual({p.name for p in self.root.iterdir()}, {"base", "adapter"})

    def test_multishard_merge_preserves_unchanged_bytes_and_all_mtp(self):
        base, adapter = _files(self.base), _files(self.adapter)
        with patch.object(merge_lora, "BLOCK_ELEMENTS", 3):
            self.assertEqual(self._merge(), self.output)
        self.assertEqual(_files(self.base), base)
        self.assertEqual(_files(self.adapter), adapter)
        prepare_model.validate(self.output)
        expected = dict(base)
        del expected["private.txt"]
        # Independently calculated W + (3/2) BA, with BF16 and FP16 packing.
        q = np.array([[2.5, -0.5, 5.5], [4, 2.5, 5.5], [1, -0.5, 2.5]], "<f4")
        v = np.array([[4.5, 6, 7.5], [0, -1.5, -3]], "<f2")
        self.shards[0][Q + ".weight"] = (q.view("<u4") >> 16).astype("<u2")
        self.shards[1][V + ".weight"] = v
        for i in range(2):
            name = f"part-{i}.safetensors"
            _write(self.root / name, self.shards[i])
            expected[name] = (self.root / name).read_bytes()
        actual = _files(self.output)
        report = json.loads(actual.pop("merge.json"))
        self.assertEqual(actual, expected)
        self.assertEqual(report["base_version"], self.version)
        self.assertEqual(report["adapter_sha256"], self.sha)
        self.assertEqual(report["model_version"], checkpoint_version(self.output, "full")["model_version"])
        self.assertNotEqual(report["base_version"], report["model_version"])
        self.assertEqual(report["mtp_sha256"], {k: hashlib.sha256(t.tobytes()).hexdigest()
                                               for s in self.shards for k, t in s.items() if k.startswith("mtp.")})

    def test_bf16_ties_round_to_even_and_f32_is_preserved(self):
        self.shards[1][V + ".weight"] = np.zeros((2, 3), "<f4")
        self._base()
        self.weights[Q + ".lora_A"][:] = [[1 / 256, 3 / 256, -1 / 512], [0, 0, 0]]
        self.weights[Q + ".lora_B"][:] = [1, 0]
        self._adapter(alpha=2)
        self._merge()
        self.shards[0][Q + ".weight"][:] = [0x3F80, 0x3F82, 0x3F80]
        self.shards[1][V + ".weight"][:] = [[3, 4, 5], [0, -1, -2]]
        for i in range(2):
            _write(self.root / "expected", self.shards[i])
            self.assertEqual((self.output / f"part-{i}.safetensors").read_bytes(),
                             (self.root / "expected").read_bytes())

    def test_rejects_wrong_base_and_tampering(self):
        self._adapter(base_version=checkpoint_version(self.base, "sampled")["model_version"])
        self._reject("base_version")
        self._adapter(base_version="full-sha256-v1:" + "0" * 64)
        self._reject("base_version")
        self._adapter()
        (self.base / "chat_template.jinja").write_bytes(b"changed")
        self._reject("base_version")
        with (self.adapter / "adapter.safetensors").open("ab") as stream:
            stream.write(b"X")
        self._reject("SHA-256")

    def test_rejects_zero_and_bf16_rounded_away_updates(self):
        self.weights[V + ".lora_B"].fill(0)
        for delta in (0, 1e-5):
            with self.subTest(delta=delta):
                self.weights[Q + ".lora_B"].fill(delta)
                self._adapter()
                self._reject("指纹未变化")

    def test_rejects_untrusted_targets_and_manifest_fields(self):
        for fields in (dict(rank=True), dict(alpha=0), dict(rank=-2), dict(schema="other"),
                       dict(modules=[]), dict(modules=[Q, Q]), dict(modules=["mtp.layers.0.self_attn.q_proj"]),
                       dict(modules=[Q.replace("q_proj", "k_proj")]), dict(sha256=None)):
            with self.subTest(fields=fields):
                self._adapter(**fields)
                self._reject("rank|alpha|schema|modules|SHA-256")

    def test_rejects_bad_adapter_tensors_and_overflow(self):
        original = dict(self.weights)
        for change, reason in [
            ({"extra": np.zeros(1, "<f4")}, "Tensor names"),
            ({Q + ".lora_A": np.zeros((3, 2), "<f4")}, "F32"),
            ({V + ".lora_B": np.zeros((2, 2), "<f2")}, "F32"),
            ({V + ".lora_B": np.full((2, 2), np.nan, "<f4")}, "非有限"),
            ({V + ".lora_B": np.full((2, 2), 65536, "<f4")}, "F16"),
            ({Q + ".lora_A": np.full((2, 3), np.finfo("f4").max, "<f4")}, "非有限"),
        ]:
            with self.subTest(reason=reason):
                self.weights = {**original, **change}
                self._adapter()
                self._reject(reason)
        self.weights.pop(Q + ".lora_A")
        self._adapter()
        self._reject("Tensor names")

    def test_rejects_missing_or_invalid_base_tensors(self):
        self.shards[0][Q + ".weight"] = np.zeros((3, 3), "<i4")
        self._base()
        self._adapter()
        self._reject("BF16")
        del self.shards[0][Q + ".weight"]
        self._base()
        self._adapter()
        self._reject("缺少目标权重")
        del self.shards[1]["mtp.fc.weight"]
        self._base()
        self._adapter()
        self._reject("MTP")

    def test_output_is_new_and_external(self):
        for directory in (self.base, self.adapter):
            with self.assertRaises(FileExistsError):
                merge_lora.merge(self.base, self.adapter, directory)
            with self.assertRaisesRegex(ValueError, "目录之外"):
                merge_lora.merge(self.base, self.adapter, directory / "new" / "out")
            self.assertFalse((directory / "new").exists())
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self._merge()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_no_published_model_on_interruption_or_mtp_change(self):
        original = _files(self.base)
        with patch.object(merge_lora, "_patch", side_effect=OSError("out of space")):
            with self.assertRaisesRegex(OSError, "space"):
                self._merge()
        self.assertFalse(self.output.exists())
        with patch.object(merge_lora, "_mtp", side_effect=[{MTP: "a"}, {MTP: "b"}]):
            self._reject("MTP")
        self.assertEqual(original, _files(self.base))

    def test_cli_requires_adapter_completion_marker(self):
        args = ["--base", str(self.base), "--adapter", str(self.adapter), "--output", str(self.output)]
        (self.adapter / "adapter.json").unlink()
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(merge_lora.main(args), 1)
        self.assertFalse(self.output.exists())
        self._adapter()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(merge_lora.main(args), 0)
        self.assertTrue((self.output / "merge.json").is_file())


if __name__ == "__main__":
    unittest.main()
