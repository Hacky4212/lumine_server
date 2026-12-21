"""Path-independent checkpoint fingerprints. No model or GPU imports."""

import hashlib
import json
import logging
from pathlib import Path


_BLOCK = 64 * 1024
_METADATA = (
    "config.json", "model.safetensors.index.json", "processor_config.json",
    "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
    "chat_template.jinja", "special_tokens_map.json", "added_tokens.json",
    "vocab.json", "merges.txt",
)


def _file_record(path: Path, sample: bool):
    before = path.stat()
    size = before.st_size
    with path.open("rb") as src:
        if sample and size > 3 * _BLOCK:
            digest = hashlib.sha256()
            for offset in (0, (size - _BLOCK) // 2, size - _BLOCK):
                src.seek(offset)
                block = src.read(_BLOCK)
                if len(block) != _BLOCK:
                    raise OSError("Short read while fingerprinting checkpoint")
                digest.update(block)
        else:
            digest = hashlib.file_digest(src, "sha256")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise OSError("Checkpoint changed while being fingerprinted")
    return path.name, size, digest.hexdigest()


def checkpoint_version(model_path: str | Path, mode: str) -> dict:
    """Return a versioned digest of the sorted file manifest, or null fields.

    Sampled IDs deliberately have a separate namespace even for tiny models.
    They can miss changed weights and are unsuitable for verifying an export.
    """
    unknown = {"model_version": None, "model_version_scope": None}
    if mode == "off":
        return unknown
    if mode not in ("sampled", "full"):
        raise ValueError(f"Unknown model version mode: {mode}")
    root = Path(model_path)
    try:
        shards = sorted(root.glob("*.safetensors"), key=lambda p: p.name)
        if not shards or not (root / "config.json").is_file():
            return unknown
        files = [root / name for name in _METADATA if (root / name).is_file()]
        records = [_file_record(path, False) for path in files]
        records.extend(_file_record(path, mode == "sampled") for path in shards)
    except OSError as exc:
        logging.getLogger(__name__).warning("Model version unavailable (%s)", type(exc).__name__)
        return unknown
    manifest = json.dumps(sorted(records), separators=(",", ":")).encode("utf-8")
    version = f"{mode}-sha256-v1:{hashlib.sha256(manifest).hexdigest()}"
    return {"model_version": version, "model_version_scope": mode}
