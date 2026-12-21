"""Merge a Lumine2 LoRA adapter into a new offline serving checkpoint on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash.model_version import _METADATA, checkpoint_version
from tools import prepare_model


WEIGHTS = "adapter.safetensors"
MODULE = re.compile(r"model\.language_model\.layers\.[0-9]+\.self_attn\.(q_proj|v_proj)")
DTYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}
BLOCK_ELEMENTS = 1 << 20


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 字段或权重键重复")
    return obj


def _header(stream):
    # prepare_model validates the header length, offsets, shapes and file size first.
    length = int.from_bytes(stream.read(8), "little")
    header = json.loads(stream.read(length), object_pairs_hook=_unique)
    return header, 8 + length


def _adapter(root, snapshot):
    raw = (root / "adapter.json").read_bytes()
    info = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(info, dict) or info.get("schema") != "lumine2.lora.v1":
        raise ValueError("无效的 adapter.json 或 schema")
    version = info.get("base_version")
    if not isinstance(version, str) or not re.fullmatch("full-sha256-v1:[0-9a-f]{64}", version):
        raise ValueError("适配器必须指定完整的 base_version")
    if any(type(info.get(k)) is not int or info[k] <= 0 for k in ("rank", "alpha")):
        raise ValueError("rank 和 alpha 必须是正整数")
    modules = info.get("modules")
    if (not isinstance(modules, list) or not modules
            or not all(isinstance(m, str) and MODULE.fullmatch(m) for m in modules)
            or len(set(modules)) != len(modules)):
        raise ValueError("modules 必须是非空、无重复的语言层 q_proj 或 v_proj 列表")
    hashes = info.get("sha256")
    shutil.copyfile(root / WEIGHTS, snapshot)
    digest = prepare_model.digest(snapshot)
    if not isinstance(hashes, dict) or hashes.get(WEIGHTS) != digest:
        raise ValueError("adapter.safetensors SHA-256 不匹配")
    expected = {m + suffix for m in modules for suffix in (".lora_A", ".lora_B")}
    prepare_model.shard_size(snapshot, expected)
    return dict(schema="lumine2.merge.v1", base_version=version, rank=info["rank"], alpha=info["alpha"],
                modules=modules, adapter_sha256=digest, adapter_manifest_sha256=hashlib.sha256(raw).hexdigest())


def _matrix(stream, header, offset, key, shape):
    spec = header[key]
    if spec["dtype"] != "F32" or spec["shape"] != list(shape):
        raise ValueError(f"适配器权重必须是形状为 {shape} 的 F32 矩阵：{key}")
    start, end = spec["data_offsets"]
    stream.seek(offset + start)
    matrix = np.frombuffer(stream.read(end - start), dtype="<f4").reshape(shape)
    if not np.isfinite(matrix).all():
        raise ValueError(f"适配器权重含非有限值：{key}")
    return matrix


def _encode(values, dtype):
    if not np.isfinite(values).all():
        raise ValueError("合并权重含非有限值")
    if dtype == "BF16":
        # Round FP32 to nearest BF16, resolving halfway cases to an even low bit.
        bits = values.view("<u4")
        packed = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
        overflow = np.any((packed & 0x7F80) == 0x7F80)
    else:
        packed = values.astype(DTYPES[dtype], copy=False)
        overflow = not np.isfinite(packed).all()
    if overflow:
        raise ValueError(f"合并权重超出 {dtype} 范围")
    return packed.tobytes()


def _patch(shard, offset, spec, adapter, header, data_start, module, info):
    dtype, shape = spec["dtype"], spec["shape"]
    if dtype not in DTYPES or len(shape) != 2 or min(shape) <= 0:
        raise ValueError(f"仅支持 BF16/F16/F32 二维基础权重：{module}")
    rows, cols = shape
    rank = info["rank"]
    a = _matrix(adapter, header, data_start, module + ".lora_A", (rank, cols))
    b = _matrix(adapter, header, data_start, module + ".lora_B", (rows, rank))
    step = max(1, BLOCK_ELEMENTS // cols)
    width = np.dtype(DTYPES[dtype]).itemsize
    start, end = spec["data_offsets"]
    shard.seek(offset + start)
    with np.errstate(over="ignore", invalid="ignore"):
        scale = np.float32(info["alpha"] / rank)
        for i in range(0, rows, step):
            size = min(step, rows - i) * cols * width
            raw = shard.read(size)
            if len(raw) != size:
                raise ValueError(f"权重块被截断：{module}")
            src = np.frombuffer(raw, dtype=DTYPES[dtype]).reshape(-1, cols)
            if dtype == "BF16":
                src = (src.astype("<u4") << 16).view("<f4")
            merged = src + (b[i:i + step] @ a) * scale
            data = _encode(merged, dtype)
            if len(data) != size or shard.tell() > offset + end:
                raise ValueError(f"权重块长度错误：{module}")
            shard.seek(-size, 1)
            shard.write(data)


def _mtp(shard, header, offset):
    """Fingerprint every MTP tensor, including ones absent from the HF training model."""
    result = {}
    for name, spec in header.items():
        if not name.startswith("mtp."):
            continue
        start, end = spec["data_offsets"]
        shard.seek(offset + start)
        digest = hashlib.sha256()
        while start < end:
            block = shard.read(min(4 << 20, end - start))
            if not block:
                raise ValueError("MTP 权重被截断")
            digest.update(block)
            start += len(block)
        result[name] = digest.hexdigest()
    return result


def _apply(candidate, snapshot, info):
    index = (candidate / "model.safetensors.index.json").read_bytes()
    mapping = json.loads(index, object_pairs_hook=_unique)["weight_map"]
    targets = {}
    for module in info["modules"]:
        key = module + ".weight"
        if key not in mapping:
            raise ValueError(f"基础模型缺少目标权重：{key}")
        targets.setdefault(mapping[key], []).append(module)
    mtp = {}
    with snapshot.open("rb") as adapter:
        header, data_start = _header(adapter)
        for name in sorted(set(mapping.values())):
            with (candidate / name).open("r+b") as shard:
                weights, offset = _header(shard)
                before = _mtp(shard, weights, offset)
                for module in targets.get(name, []):
                    _patch(shard, offset, weights[module + ".weight"], adapter, header, data_start, module, info)
                if before != _mtp(shard, weights, offset):
                    raise ValueError("MTP 权重发生变化，已取消导出")
                mtp.update(before)
    return mtp


def merge(base, adapter, output) -> Path:
    """Publish a verified checkpoint in a new directory. Never modify either input."""
    base, adapter = Path(base).resolve(strict=True), Path(adapter).resolve(strict=True)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"输出目录已存在：{output}")
    output = output.resolve()
    if output.is_relative_to(base) or output.is_relative_to(adapter):
        raise ValueError("输出目录必须位于基础模型和适配器目录之外")
    prepare_model.validate(base)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lumine2-merge-", dir=output.parent) as work:
        snapshot = Path(work) / WEIGHTS
        info = _adapter(adapter, snapshot)
        candidate = Path(work) / "checkpoint"
        candidate.mkdir()
        # Copy bytes, never link files. Verify the exact snapshot that will be edited.
        for name in _METADATA:
            if (base / name).is_file():
                shutil.copyfile(base / name, candidate / name)
        for path in base.glob("*.safetensors"):
            shutil.copyfile(path, candidate / path.name)
        if checkpoint_version(candidate, "full")["model_version"] != info["base_version"]:
            raise ValueError("基础模型完整指纹与适配器 base_version 不一致")
        prepare_model.validate(candidate)
        info["mtp_sha256"] = _apply(candidate, snapshot, info)
        prepare_model.validate(candidate)
        info["model_version"] = checkpoint_version(candidate, "full")["model_version"]
        if not info["model_version"]:
            raise ValueError("无法验证候选模型完整指纹")
        if info["model_version"] == info["base_version"]:
            raise ValueError("合并后完整指纹未变化，请检查零增量、学习率及原精度舍入")
        (candidate / "merge.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"输出目录已存在：{output}")
        candidate.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("--base", "--adapter", "--output"):
        parser.add_argument(arg, required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = merge(args.base, args.adapter, args.output)
    except (ValueError, OSError, OverflowError) as exc:
        print(f"合并失败：{exc}", file=sys.stderr)
        return 1
    print(f"已导出候选模型：{result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
