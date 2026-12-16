"""Validate a local Lumine2 checkpoint or download verified files for a new one.

Python 3.10+ and stdlib suffice for --check and reuse. Only missing files need
the selected download client. The directory may contain a complete compatible
local variant; incomplete directories must match the pinned public release.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


REPO = "LumineResearch/Lumine2"
REVISION = "64536d015fde3c5b519b05b314ada4c64beb646f"
# Runtime files at https://huggingface.co/LumineResearch/Lumine2/tree/64536d015fde3c5b519b05b314ada4c64beb646f
# ModelScope master was checked against these same digests; never mix releases.
HASHES = {
    "config.json": "da9de13c95ae0801622c5770360de5f1bd2c0f8f2bc26520b387929383b67297",
    "chat_template.jinja": "94fea52db560f12bce75812ffbf73e6bcf2d98fa8292a80e5d02e96009505319",
    "processor_config.json": "d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "tokenizer_config.json": "df0d1e26054a02449c6d340836f1893e9f4a06ae192d9afc722ec67e8fc77876",
    "tokenizer.json": "bd6aa6dce11e0844755bdf84cc448b2e8eeb54c605e6b22eaceb565aacf96524",
    "model.safetensors.index.json": "d5c7fee99574e9a05f901282aee04fc4fc3dccf094a659df48c6b8e9f39109c3",
    "model-00001-of-00004.safetensors": "b31664ea80b74bef833009a542d0a29508d7126d60023ed552eb2edb4c568432",
    "model-00002-of-00004.safetensors": "4ee9f9620faca49f55dca2c1d8ddba381564a1551e3cecebfa9136aa1777f7f9",
    "model-00003-of-00004.safetensors": "f4d09e8feb6b9f48ea31aeb772d75243fba04efea0806b6e2b3b42b676ee2a84",
    "model-00004-of-00004.safetensors": "96aade7bae4b664e662381a864336acf11cac2d7af452966e51ffdde3ff4c328",
}


def read_config(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"Missing JSON object in {path.name}")
    return obj


def shard_size(path, expected):
    """Inspect the tensor directory, not the multi-GiB payload, on each restart."""
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length <= 100_000_000:
            raise ValueError(f"Invalid safetensors header in {path.name}")
        header = json.loads(f.read(length))
    if not isinstance(header, dict) or set(header) - {"__metadata__"} != expected:
        raise ValueError(f"Tensor names do not match the index in {path.name}")
    widths = {"BOOL": 1, "U8": 1, "I8": 1, "F16": 2, "BF16": 2, "I16": 2,
              "F32": 4, "I32": 4, "F64": 8, "I64": 8}
    ranges = []
    for name in expected:
        item = header[name]
        if isinstance(item, dict):
            shape, offsets = item.get("shape"), item.get("data_offsets")
            width = widths.get(str(item.get("dtype")))
            if (width and isinstance(shape, list) and all(type(n) is int and n >= 0 for n in shape)
                    and isinstance(offsets, list) and len(offsets) == 2
                    and all(type(n) is int for n in offsets)
                    and offsets[1] - offsets[0] == math.prod(shape) * width):
                ranges.append(offsets)
                continue
        raise ValueError(f"Invalid tensor {name!r} in {path.name}")
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError(f"Overlapping or missing data in {path.name}")
        cursor = end
    if not cursor or path.stat().st_size != 8 + length + cursor:
        raise ValueError(f"Unexpected size or truncated shard {path.name}")
    return cursor


def validate(root):
    config = read_config(root / "config.json")
    if config.get("model_type") != "qwen3_5" or not config.get("text_config") or not config.get("vision_config"):
        raise ValueError("Expected Lumine2 Qwen3.5 language and vision configuration")
    tokenizer = read_config(root / "tokenizer_config.json")
    specials = tokenizer.get("extra_special_tokens", [])
    if not isinstance(specials, list) or not all(
            token in specials for token in ("<|action_start|>", "<|thought_start|>")):
        raise ValueError("Missing Lumine2 action and thought tokens")
    if not tokenizer.get("chat_template") and not (root / "chat_template.jinja").stat().st_size:
        raise ValueError("Missing chat template")
    if not read_config(root / "tokenizer.json").get("model"):
        raise ValueError("Invalid tokenizer.json")
    read_config(root / "processor_config.json")
    read_config(root / "preprocessor_config.json")
    index = read_config(root / "model.safetensors.index.json")
    mapping = index.get("weight_map")
    keys = {"model.language_model.embed_tokens.weight", "model.visual.patch_embed.proj.weight", "mtp.fc.weight"}
    if not isinstance(mapping, dict) or not keys.issubset(mapping):
        raise ValueError("Expected language, vision and MTP weights in shard index")
    shards = {}
    for key, filename in mapping.items():
        if (not isinstance(filename, str) or "/" in filename or "\\" in filename
                or not filename.endswith(".safetensors") or ":" in filename):
            raise ValueError(f"Invalid shard filename {filename!r}")
        shards.setdefault(filename, set()).add(key)
    if set(shards) != {p.name for p in root.glob("*.safetensors")}:
        raise ValueError("Missing or unexpected .safetensors files relative to the index")
    total = sum(shard_size(root / name, keys) for name, keys in shards.items())
    metadata = index.get("metadata", {})
    if not isinstance(metadata, dict) or metadata.get("total_size", total) != total:
        raise ValueError("Index total_size differs from the tensor data size")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fetch(provider, stage, filename):
    if provider == "hf":
        from huggingface_hub import hf_hub_download
        hf_hub_download(REPO, filename, revision=REVISION, local_dir=str(stage))
    else:
        from modelscope.hub.file_download import model_file_download
        model_file_download(REPO, filename, revision="master", local_dir=str(stage))


def prepare(root, source):
    try:
        validate(root)
        return
    except (ValueError, OSError):
        if source == "local":
            raise
    root.mkdir(parents=True, exist_ok=True)
    # Never replace an unrecognized checkpoint or an existing damaged file.
    if any(path.name not in HASHES for path in root.glob("*.safetensors")):
        raise ValueError(f"Unexpected shards in {root}. Use a fresh model directory.")
    for name, expected in HASHES.items():
        path = root / name
        if (path.exists() or path.is_symlink()) and (not path.is_file() or digest(path) != expected):
            raise ValueError(f"Refusing to overwrite {path}. Use a fresh model directory.")

    providers = ("hf", "modelscope") if source == "auto" else (source,)
    for provider in providers:
        stage = root / ".lumine-download" / REVISION / provider
        stage.mkdir(parents=True, exist_ok=True)
        try:
            for name, expected in HASHES.items():
                dest = root / name
                if dest.exists():
                    continue
                print(f"[model] {provider} {name}", flush=True)
                part = stage / name
                if not part.exists():
                    fetch(provider, stage, name)
                if part.is_symlink():
                    raise ValueError("Unexpected download symlink")
                if digest(part) != expected:
                    # A failed completed download must not poison all future retries.
                    part.unlink()
                    raise ValueError(f"SHA-256 mismatch for {name}")
                if dest.exists() or dest.is_symlink():
                    raise FileExistsError(dest)
                part.rename(dest)
        except Exception as exc:
            # HTTP exceptions may embed credentials or signed download URLs.
            print(f"[model] {provider} failed on {name} ({type(exc).__name__})", file=sys.stderr)
            continue
        validate(root)
        return
    raise ValueError("Download failed. Check provider access, downloader packages and free space, then retry.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--source", choices=("auto", "hf", "modelscope", "local"), default="auto")
    parser.add_argument("--check", action="store_true", help="Validate offline without writing or downloading")
    args = parser.parse_args(argv)
    try:
        prepare(args.model_dir, "local" if args.check else args.source)
    except (ValueError, OSError) as exc:
        print(f"[model] {exc}", file=sys.stderr)
        return 1
    print(f"[model] Ready: {args.model_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
