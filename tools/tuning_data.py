"""Input contract for offline action-only supervised fine-tuning."""
import hashlib
import json
from pathlib import Path

from tools import validate_dataset as verifier


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_inputs(directory):
    """Verify both splits and their prompt binding before touching GPU memory."""
    root = Path(directory).resolve(strict=True)
    manifest_bytes = verifier.checked(root / "manifest.json").read_bytes()
    verified = verifier.validate_dataset(root)
    if verifier.checked(root / "manifest.json").read_bytes() != manifest_bytes:
        raise ValueError("验收期间 manifest.json 有变化")
    manifest = verifier.read_object(manifest_bytes)
    raw = verifier.checked(root / "prompts.json").read_bytes()
    if manifest["sha256"].get("prompts.json") != hashlib.sha256(raw).hexdigest():
        raise ValueError("prompts.json 校验失败，请使用第三阶段客户端重新导出。")
    config = verifier.read_object(raw)
    if (config.get("schema") != "lumine2.prompts.v1" or config.get("mode") not in ("instant", "reasoning")
            or type(config.get("history_rounds")) is not int or config["history_rounds"] < 0
            or not isinstance(config.get("client_revision"), str) or not config["client_revision"].strip()
            or not isinstance(config.get("prompts"), list)):
        raise ValueError("无效的 prompts.json")
    prompts = {}
    for entry in config["prompts"]:
        if not isinstance(entry, dict) or not all(isinstance(entry.get(k), str) and entry[k].strip()
                                                 for k in ("game", "instruction", "system_prompt")):
            raise ValueError("提示词条目不完整")
        key = entry["game"], entry["instruction"]
        text = entry["system_prompt"]
        if key in prompts or key[1] not in text or entry.get("sha256") != hashlib.sha256(text.encode()).hexdigest():
            raise ValueError("重复或错误的指令与系统提示词绑定")
        if any(marker in text for marker in ("<|image_pad|>", "<|im_start|>", "<|im_end|>",
                                             "<|vision_start|>", "<|vision_end|>", "<|video_pad|>")):
            raise ValueError("系统提示词中含有额外的对话或画面边界")
        prompts[key] = text
    rows, used = {}, set()
    for split in ("train", "validation"):
        name = split + ".jsonl"
        rows[split] = []
        digest = hashlib.sha256()
        with verifier.checked(root / name).open("rb") as stream:
            for line in stream:
                digest.update(line)
                row = verifier.read_object(line)
                key = row["game"], row["instruction"]
                if key not in prompts:
                    raise ValueError(f"{name} 缺少对应的游戏提示词")
                used.add(key)
                # Project out future frames, labels, notes and outcome metadata.
                rows[split].append(dict(image=root / row["image"], sha=row["image_sha256"],
                                        prompt=prompts[key], action=row["action"], task=row["task"],
                                        clip_id=row["clip_id"], tick=row["tick"]))
        if (len(rows[split]) != verified["counts"][split]
                or digest.hexdigest() != manifest["sha256"][name]):
            raise ValueError(f"读取期间数据有变化 {name}")
    if set(prompts) != used:
        raise ValueError("存在未绑定到训练或验证样本的提示词")
    info = {k: config[k] for k in ("mode", "history_rounds", "client_revision")}
    hashes = {k: manifest["sha256"][k] for k in ("prompts.json", "train.jsonl", "validation.jsonl")}
    info.update(counts=verified["counts"], sha256=hashes, dataset_id=hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()).hexdigest())
    return rows, info


def image_bytes(row):
    # Self-training projects only the current observation out of its private DB.
    image = row["image"]
    data = image if isinstance(image, bytes) else verifier.checked(image).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha"]:
        raise ValueError("训练输入画面在验收后被修改")
    return data
