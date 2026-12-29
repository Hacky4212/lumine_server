"""Offline acceptance checks for a Lumine2 v1 human demonstration dataset."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import stat
import sys
import warnings

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash.protocol.action_validation import NUM_CHUNK, parse_output
from sash.special_tokens import ACTION_END, ACTION_SEP, ACTION_START


SPLITS = ("train", "validation")
HEX = re.compile(r"[0-9a-f]{64}")
BUTTONS = ("LMB", "RMB", "MMB")
BASE_KEYS = ("w", "a", "s", "d", "g")
GAME_KEYS = BASE_KEYS + ("u",)
KEYS = frozenset(("LB", "RB", "MB", *(key.upper() for key in GAME_KEYS)))
WAIT_REASONS = ("navigation", "combat", "response")
WAIT_LIMIT = 3


class DatasetError(ValueError):
    """Safe for CLI output. Do not echo instructions, actions or image data."""


def require(condition, message):
    if not condition:
        raise DatasetError(message)


def checked(path, *, directory=False):
    """Check each component before opening files. No paths from the package are trusted."""
    try:
        info = path.lstat()
    except OSError as exc:
        raise DatasetError(f"缺失或无法访问 {path.name}") from exc
    linked = stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )
    require(not linked, f"禁止符号链接和重解析点 {path.name}")
    if directory:
        require(stat.S_ISDIR(info.st_mode), f"需要目录 {path.name}")
    else:
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, f"禁止特殊文件和硬链接 {path.name}")
    return path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "JSON 字段重复")
        result[key] = value
    return result


def _invalid_number(_):
    raise DatasetError("JSON 含非有限数字")


def read_object(data):
    try:
        obj = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_number)
    except DatasetError:
        raise
    except (ValueError, RecursionError) as exc:
        raise DatasetError("需要合法的 UTF-8 JSON") from exc
    require(isinstance(obj, dict), "需要 JSON 对象")
    return obj


def is_digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def check_action(row):
    """The runtime parser accepts legacy aliases and short batches. Labels must be canonical."""
    text = row.get("action")
    require(isinstance(text, str) and text.startswith(ACTION_START) and text.endswith(ACTION_END)
            and text.count(ACTION_SEP) == NUM_CHUNK and text.isascii() and text.isprintable(),
            "action 必须是无思考、无额外文本的标准六片动作")
    try:
        _, frames = parse_output(text)
    except ValueError as exc:
        raise DatasetError("action 的键名、鼠标范围或格式不合法") from exc
    slots = text.removesuffix(ACTION_END).split(ACTION_SEP)[1:]
    require(all(key in KEYS for slot in slots for key in slot.split()), "action 使用了许可范围外的按键")
    keys = [held for _, held in frames]
    require(row.get("key_slices") == keys, "key_slices 与 action 不一致")
    dx, dy, wheel = map(sum, zip(*(mouse for mouse, _ in frames)))
    controls = row.get("controls")
    if "controls" in row:
        require(isinstance(controls, list)
                and tuple(controls) in (BUTTONS, BUTTONS + BASE_KEYS, BUTTONS + GAME_KEYS)
                and all(set(slot).issubset(controls) for slot in keys), "按键超出声明的采集范围")
    elif any("u" in slot for slot in keys):
        raise DatasetError("按键 U 需要支持该键的采集记录")
    if any(keys) or dx or dy or wheel:
        require("wait_reason" not in row, "等待样本存在实际操作")
    else:
        require(row.get("wait_reason") in WAIT_REASONS, "禁止空操作样本，除非有明确的人工等待标签")
        start, end = row.get("start_ms"), row.get("end_ms")
        require(row.get("decision") == "manual" and row.get("held_before") == row.get("held_after") == []
                and row.get("image_sha256") != row.get("result_sha256")
                and controls and "g" in controls and (row.get("game") != "mirm_cn" or "u" in controls)
                and all(type(t) in (int, float) and 0 <= t < 1e12 for t in (start, end))
                and round(end * 1000) - round(start * 1000) == 200000,
                "等待样本缺少人工确认、连续输入或状态变化证据")
    delta = row.get("raw_delta")
    require(isinstance(delta, list) and all(type(v) is int for v in delta)
            and delta == [dx, dy, wheel * 120], "raw_delta 与 action 的位移或滚轮不一致")
    return tuple(delta), tuple(tuple(sorted(held)) for held in keys)


def check_image(path, digest):
    # The feedback-only verifier shares the JSON/file checks, but has no images.
    from PIL import Image

    data = checked(path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, "图片 SHA-256 不匹配")
    require(data.endswith(b"\xff\xd9"), "JPEG 不完整")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
                image.load()  # Force pixel decoding, not only a header check.
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise DatasetError("无法完整解码 JPEG 图片") from exc


class Inventory:
    """Track split membership for all observations, outcomes and source clips."""

    def __init__(self, root):
        self.images = checked(root / "images", directory=True)
        self.image_splits = {}
        self.group_splits = {}
        self.clip_groups = {}
        self.ticks = set()
        self.samples = {}
        self.first_action = {}
        self.wait_counts = {}

    def add(self, row, split):
        require(row.get("schema") == "lumine2.sample.v1", "样本 schema 不支持")
        require(row.get("source") == "human" and row.get("kind") in ("demo", "correction"),
                "source 和 kind 必须标记为人类示范或纠错")
        require(row.get("task") in ("NAV", "TURN", "KILL", "CUSTOM"), "无效的 task")
        require(row.get("task_outcome") == "success" and row.get("decision") in ("manual", "visual")
                and row.get("reviewed") is True, "只接受已复核、标记成功且有决策来源的样本")
        for key in ("game", "instruction"):
            require(isinstance(row.get(key), str) and row[key].strip(), f"{key} 必须是非空字符串")
        for key in ("group_id", "clip_id", "image_sha256", "result_sha256"):
            require(is_digest(row.get(key)), f"{key} 必须是 64 位小写十六进制")
        tick = row.get("tick")
        require(type(tick) is int and tick >= 0, "tick 必须是非负整数")
        action = check_action(row)
        group, clip = row["group_id"], row["clip_id"]
        if "wait_reason" in row:
            self.wait_counts[clip] = self.wait_counts.get(clip, 0) + 1
            require(self.first_action.get(clip, tick) < tick and self.wait_counts[clip] <= WAIT_LIMIT,
                    "等待窗口必须在同一片段的真人操作之后，且不能超过数量上限")
        elif any(row["key_slices"]):
            self.first_action[clip] = min(tick, self.first_action.get(clip, tick))
        require(self.clip_groups.setdefault(clip, group) == group, "同一 clip_id 对应不同 group_id")
        require(self.group_splits.setdefault(group, split) == split, "group_id 或 clip_id 跨集合泄漏")
        for field, sha_key in (("image", "image_sha256"), ("result_image", "result_sha256")):
            digest = row[sha_key]
            name = digest + ".jpg"
            require(row.get(field) == "images/" + name, f"{field} 路径必须为 images/<对应 SHA-256>.jpg")
            if digest not in self.image_splits:
                check_image(self.images / name, digest)
                self.image_splits[digest] = split
            require(self.image_splits[digest] == split, f"{field} 图片跨集合泄漏")
        key = (row["game"], row["instruction"], row["image_sha256"])
        if key in self.samples:
            raise DatasetError("重复样本" if self.samples[key] == action else "同一输入的动作标签冲突")
        self.samples[key] = action
        require((clip, tick) not in self.ticks, "重复的 clip_id 和 tick")
        self.ticks.add((clip, tick))


def validate_dataset(dataset):
    """Validate the two declared splits and all referenced images without writing files."""
    root = checked(Path(dataset), directory=True)
    manifest = read_object(checked(root / "manifest.json").read_bytes())
    require(manifest.get("schema") == "lumine2.dataset.v1", "manifest.json 的 schema 不支持")
    counts, hashes = manifest.get("counts"), manifest.get("sha256")
    require(isinstance(counts, dict) and isinstance(hashes, dict), "manifest.json 缺少 counts 或 sha256 清单")
    for split in SPLITS:
        require(type(counts.get(split)) is int and counts[split] >= 0, f"counts.{split} 必须是非负整数")
        require(is_digest(hashes.get(split + ".jsonl")), f"sha256 清单缺少或错误 {split}.jsonl")
    require(counts["train"] > 0, "train 训练集不能为空")
    require(manifest.get("ready", True) is True, "数据包未标记为可用")
    inventory = Inventory(root)
    actual = {}
    for split in SPLITS:
        name = split + ".jsonl"
        digest = hashlib.sha256()
        count = 0
        with checked(root / name).open("rb") as src:
            for count, line in enumerate(src, 1):
                digest.update(line)
                try:
                    inventory.add(read_object(line), split)
                except DatasetError as exc:
                    raise DatasetError(f"{name} 第 {count} 行：{exc}") from exc
        require(digest.hexdigest() == hashes[name], f"{name} SHA-256 与清单不符")
        require(count == counts[split], f"{name} 行数与 counts 不符")
        actual[split] = count
    return {"status": "ok", "counts": actual, "images": len(inventory.image_splits)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Directory containing manifest.json")
    args = parser.parse_args(argv)
    try:
        result = validate_dataset(args.dataset)
    except DatasetError as exc:
        print(f"验收失败：{exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"验收失败：无法读取数据文件 ({type(exc).__name__})", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
