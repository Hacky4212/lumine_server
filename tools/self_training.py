"""Store observed model actions separately from reviewed human data, then fit offline."""

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import sys

from sash.protocol.action_validation import NUM_CHUNK, parse_output
from sash.special_tokens import ACTION_END, ACTION_SEP, ACTION_START
from tools.validate_dataset import checked, read_object, require

ROOT = Path(__file__).resolve().parents[1]
MAX_BATCH_BYTES = 4 * 1024 * 1024
MAX_JPEG_BYTES = 768 * 1024
MAX_RUN_SAMPLES = 32
MAX_RECORDS = 4096
MAX_TRAIN, MAX_VALIDATION = 48, 12
MIN_RUNS, MIN_SAMPLES = 3, 30
MIN_TRAIN, MIN_VALIDATION, MIN_NEW = 16, 3, 8
_VERSION = re.compile(r"(?:sampled|full)-sha256-v1:[0-9a-f]{64}")
_REVISION = re.compile(r"(?:[0-9a-f]{40}(?:\+dirty:[0-9a-f]{64})?|source:[0-9a-f]{64})")
_BATCH = frozenset(("schema", "run_id", "client_revision", "model_version", "samples"))
_FIELDS = frozenset((
    "game", "instruction", "system_prompt", "prompt_sha256", "observation_index", "frame_text",
    "action", "executed_slices", "before_jpeg", "after_jpeg", "before_sha256", "after_sha256",
    "signal", "before", "after", "case_step", "frame_id", "after_frame_id",
    "captured_at", "executed_at", "observed_at",
))
_KEYS = frozenset("LB W A S D G V One Two Three 1 2 3".split())
_STATUSES = {"quest_started": "执行中", "quest_handed_in": "交付奖励"}


def _json(obj):
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("自主样本 JSON 无效") from exc


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _text(value, limit):
    return (isinstance(value, str) and 0 < len(value) <= limit and value.strip()
            and not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", value))


def _progress(row):
    signal, before, after = row["signal"], row["before"], row["after"]
    if signal in ("level_up", "power_up", "count_up"):
        require(type(before) is int and type(after) is int and 0 <= before < after < 2**31,
                "缺少数值增长证据")
    else:
        require(isinstance(signal, str) and (signal == "task_changed" or signal in _STATUSES)
                and all(_text(t, 64) and t.isprintable() and len(t.strip()) >= 2
                        and "<|" not in t and "|>" not in t for t in (before, after))
                and before.strip() != after.strip() and _STATUSES.get(signal, after) == after,
                "主线进展信号无效")


def _action(row):
    action = row["action"]
    require(_text(action, 512) and action.isascii() and action.isprintable()
            and action.startswith(ACTION_START) and action.endswith(ACTION_END)
            and action.count(ACTION_SEP) == NUM_CHUNK, "动作需要标准六片格式")
    slots = action[:-len(ACTION_END)].split(ACTION_SEP)[1:]
    require(all(key in _KEYS for s in slots for key in s.split()), "含不允许的动作")
    try:
        _, frames = parse_output(action)
    except ValueError:
        raise ValueError("动作无法解析") from None
    require(_json(row["executed_slices"]) == _json(frames), "动作与实际执行不一致")
    require(all(not move[2] and len(keys) == len(set(keys)) for move, keys in frames),
            "滚轮或重复按键不能入库")
    keys = {key for _, pressed in frames for key in pressed}
    require(keys and not frames[-1][1] and ("LMB" not in keys or keys == {"LMB"}),
            "禁止空操作、未释放按键或点击混合按键")
    if "LMB" in keys:
        downs = [bool(keys) for _, keys in frames]
        require(sum(now and not prev for now, prev in zip(downs, [False, *downs])) == 1,
                "单个样本只能有一次按下")


def _image(blob, expected):
    from PIL import Image
    require(0 < len(blob) <= MAX_JPEG_BYTES and _sha(blob) == expected
            and blob.startswith(b"\xff\xd8") and blob.endswith(b"\xff\xd9"), "JPEG 大小、格式或摘要无效")
    try:
        with Image.open(io.BytesIO(blob), formats=["JPEG"]) as img:
            w, h = img.size
            require(32 <= min(w, h) and max(w, h) <= 2560 and w*h <= 2073600, "画面尺寸超限")
            # Ignore JPEG metadata when checking for the same image in two splits.
            return img.size, _sha(_json(img.size) + img.convert("RGB").tobytes())
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("JPEG 无法完整解码") from exc


def _validate(row, first, last):
    require(row["game"] == "mirm_cn", "仅接受 MIR M 自主样本")
    prompt, goal, text = row["system_prompt"], row["instruction"], row["frame_text"]
    require(_text(goal, 2048) and _text(prompt, 16384) and goal in prompt
            and _sha(prompt.encode()) == row["prompt_sha256"]
            and not re.search(r"<\|(?:im_start|im_end|vision_start|vision_end|image_pad|video_pad|endoftext)\|>", prompt)
            and (text == "" or _text(text, 1500)) and "<|" not in text and "<|" not in goal,
            "提示词、指令或当帧输入不一致")
    require(all(type(row[k]) is int and 0 <= row[k] < 2**63
                for k in ("observation_index", "case_step", "frame_id", "after_frame_id"))
            and row["case_step"] > 0 and row["frame_id"] < row["after_frame_id"], "观测编号或画面顺序无效")
    start, action, end = row["captured_at"], row["executed_at"], row["observed_at"]
    require(all(type(t) in (float, int) and 0 < t < 1e12 and math.isfinite(t) for t in (start, action, end))
            and start < action < end and action - start <= 5 and end - start <= 10, "观测和执行时间无效")
    _progress(row)
    _action(row)
    size1, a = _image(first, row["before_sha256"])
    size2, b = _image(last, row["after_sha256"])
    require(size1 == size2 and a != b, "操作前后画面相同或尺寸不同")
    return a, b


def _unpack(sample):
    require(isinstance(sample, dict) and set(sample) == _FIELDS, "自主样本字段不匹配")
    row = sample.copy()
    images = []
    for key in ("before_jpeg", "after_jpeg"):
        data = row.pop(key)
        require(isinstance(data, str) and len(data) <= MAX_JPEG_BYTES*4//3, "JPEG 数据超限")
        try:
            images.append(base64.b64decode(data, validate=True))
        except ValueError:
            raise ValueError("JPEG 编码无效") from None
    a, b = _validate(row, *images)
    return row["observation_index"], a, b, _json(row), *images


@contextmanager
def _store(root, *, create=False, writing=False):
    folder = Path(root).absolute() / "corpus"
    require(not folder.resolve().is_relative_to(ROOT), "自主数据必须在仓库外")
    for parent in reversed((folder, *folder.parents)):
        if parent.exists() or parent.is_symlink():
            checked(parent, directory=True)
    if create:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = folder / "autonomous.sqlite"
    for suffix in ("", "-wal", "-shm", "-journal"):
        file = db.with_name(db.name + suffix)
        if file.exists() or file.is_symlink():
            checked(file)
    if not db.exists() and not create:
        yield None
        return
    try:
        conn = sqlite3.connect(db, timeout=5)
        try:
            conn.row_factory = sqlite3.Row
            with conn:
                conn.execute("PRAGMA trusted_schema = OFF")
                conn.execute("BEGIN IMMEDIATE" if writing else "BEGIN")
                if create:
                    conn.execute("""CREATE TABLE IF NOT EXISTS records (
                        id INTEGER PRIMARY KEY, version TEXT, run TEXT, revision TEXT, tick INTEGER,
                        part TEXT CHECK(part IN ('train','validation')), first TEXT, last TEXT,
                        digest TEXT, meta BLOB, before BLOB, after BLOB, UNIQUE(run,tick))""")
                    conn.execute("""CREATE TABLE IF NOT EXISTS fits (
                        version TEXT PRIMARY KEY, last_id INTEGER, dataset TEXT)""")
                yield conn
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise ValueError("自主样本库忙或读写失败") from exc


def _progress_state(conn, version):
    require(isinstance(version, str) and _VERSION.fullmatch(version), "需要明确的推理版本")
    rows, history = [], None
    if conn is not None:
        rows = conn.execute("""SELECT id,run,revision,tick,part,first,last,digest FROM records
                               WHERE version=? ORDER BY id""", (version,)).fetchall()
        history = conn.execute("SELECT last_id FROM fits WHERE version=?", (version,)).fetchone()
    train = [x for x in rows if x["part"] == "train"]
    validation = [x for x in rows if x["part"] == "validation"]
    runs = len({x["run"] for x in rows})
    last = history[0] if history else 0
    fresh = sum(x["id"] > last for x in train)
    signature = _sha(_json([version, [list(x)[1:] for x in rows]]))
    if runs < MIN_RUNS or len(rows) < MIN_SAMPLES:
        reason = f"累计至少 {MIN_RUNS} 轮、{MIN_SAMPLES} 个去重样本后再训练"
    elif len(train) < MIN_TRAIN or len(validation) < MIN_VALIDATION:
        reason = f"需要至少 {MIN_TRAIN} 个训练样本和 {MIN_VALIDATION} 个独立验证样本"
    elif history and fresh < MIN_NEW:
        reason = f"上次训练后需新增至少 {MIN_NEW} 个训练样本"
    else:
        reason = ""
    info = dict(ready=not reason, runs=runs, samples=len(rows), train=len(train),
                validation=len(validation), new_train=fresh, reason=reason, dataset_id=signature)
    return info, train, validation, last


def status(root, model_version):
    """A read-only, JSON-safe summary with no raw frames, text, run IDs or paths."""
    with _store(root) as conn:
        return _progress_state(conn, model_version)[0]


def accept_batch(batch, root, model_version):
    """Call after verifying provenance against the server's own inference records."""
    require(isinstance(batch, dict) and set(batch) == _BATCH and batch["schema"] == "lumine2.self_batch.v1",
            "自主批次格式或版本无效")
    require(isinstance(model_version, str) and _VERSION.fullmatch(model_version)
            and model_version == batch["model_version"], "推理版本不匹配")
    run, revision, samples = batch["run_id"], batch["client_revision"], batch["samples"]
    require(isinstance(run, str) and re.fullmatch("[0-9a-f]{32}", run)
            and isinstance(revision, str) and _REVISION.fullmatch(revision), "运行或客户端版本无效")
    require(isinstance(samples, list) and 1 <= len(samples) <= 8
            and len(_json(batch)) <= MAX_BATCH_BYTES, "批次过大或为空")
    parsed = [_unpack(s) for s in samples]
    with _store(root, create=True, writing=True) as conn:
        known = conn.execute("SELECT version,revision,part FROM records WHERE run=? LIMIT 1", (run,)).fetchone()
        if known:
            require(tuple(known)[:2] == (model_version, revision), "同一运行的来源不能变化")
            part = known["part"]
        else:
            # The third run, then every fifth run, is held out permanently.
            runs = conn.execute("SELECT count(DISTINCT run) FROM records WHERE version=?", (model_version,)).fetchone()[0]
            part = "validation" if runs % 5 == 2 else "train"
        accepted = 0
        for tick, a, b, meta, first, last in parsed:
            existing = conn.execute("SELECT digest FROM records WHERE run=? AND tick=?", (run, tick)).fetchone()
            digest = _sha(meta)
            if existing:
                require(existing["digest"] == digest, "同一观测的内容冲突")
                continue
            # Do not count an input twice or leak either role of a frame across splits.
            if conn.execute("""SELECT 1 FROM records WHERE (version=? AND first=?) OR
                               (part<>? AND (first IN (?,?) OR last IN (?,?))) LIMIT 1""",
                            (model_version, a, part, a, b, a, b)).fetchone():
                continue
            conn.execute("""INSERT INTO records(version,run,revision,tick,part,first,last,digest,meta,before,after)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                         (model_version, run, revision, tick, part, a, b, digest, meta, first, last))
            accepted += 1
        if accepted:
            require(conn.execute("SELECT count(*) FROM records WHERE run=?", (run,)).fetchone()[0] <= MAX_RUN_SAMPLES,
                    "每轮最多接收 32 个去重样本")
            require(conn.execute("SELECT count(*) FROM records").fetchone()[0] <= MAX_RECORDS
                    and shutil.disk_usage(root).free > 128 * 1024**2, "样本库或磁盘空间不足")
        info = _progress_state(conn, model_version)[0]
        return dict(info, accepted=accepted, duplicates=len(parsed)-accepted)


def _select(train, validation, last):
    # Reserve room for previous successful runs, interleaving sessions so one
    # long session cannot crowd out the other training examples.
    def spread(rows):
        counts = Counter()
        ranked = []
        for row in rows:
            ranked.append((counts[row["run"]], row))
            counts[row["run"]] += 1
        return [row for _, row in sorted(ranked, key=lambda pair: pair[0])]

    fresh = spread([r for r in reversed(train) if r["id"] > last])
    older = spread([r for r in train if r["id"] <= last])
    slots = min(len(fresh), MAX_TRAIN - min(len(older), MAX_TRAIN // 3))
    return {"train": fresh[:slots] + older[:MAX_TRAIN-slots],
            "validation": spread(validation)[:MAX_VALIDATION]}


def _inputs(conn, version, info, selected, last):
    rows, ids, signals = {}, {}, {}
    runs, pixels = set(), set()
    for part, records in selected.items():
        rows[part], ids[part], signals[part] = [], [], Counter()
        for rec in records:
            data = conn.execute("SELECT meta,before,after FROM records WHERE id=?", (rec["id"],)).fetchone()
            require(_sha(data["meta"]) == rec["digest"], "样本摘要发生变化")
            meta = read_object(data["meta"])
            require(set(meta) == _FIELDS - {"before_jpeg", "after_jpeg"}
                    and meta["observation_index"] == rec["tick"], "观测身份不匹配")
            a, b = _validate(meta, data["before"], data["after"])
            require((a, b) == (rec["first"], rec["last"]), "画面摘要不匹配")
            if part == "train":
                runs.add(rec["run"])
                pixels.update((a, b))
            else:
                require(rec["run"] not in runs and not pixels.intersection((a, b)), "验证数据泄漏")
            # Only the state and text actually seen *before* the action are training inputs.
            signal = meta["signal"]
            rows[part].append(dict(image=data["before"], sha=meta["before_sha256"], prompt=meta["system_prompt"],
                                   frame_text=meta["frame_text"], action=meta["action"], task=signal,
                                   clip_id=rec["run"], tick=rec["tick"]))
            signals[part][signal] += 1
            ids[part].append(rec["digest"])
    dataset = dict(source="autonomous", inference_version=version, dataset_id=info["dataset_id"],
                   counts={k: len(v) for k, v in rows.items()}, signals=signals, sample_ids=ids,
                   client_revisions=sorted({x["revision"] for part in selected.values() for x in part}),
                   replay=sum(r["id"] <= last for r in selected["train"]), corpus=info)
    return rows, dataset


def train(root, base, model_version, output, *, dataset_id=None, device="cuda"):
    """Called after serving has stopped and while the caller owns the deployment lock."""
    from tools import finetune

    with _store(root, writing=True) as conn:
        info, train_rows, validation, last = _progress_state(conn, model_version)
        if dataset_id is not None:
            require(info["dataset_id"] == dataset_id, "等待训练期间数据发生变化，请重新核实")
        if not info["ready"]:
            return info
        selected = _select(train_rows, validation, last)
        opts = finetune.parse_args(["--base", str(base), "--dataset", str(Path(root) / "corpus"),
                                    "--output", str(output), "--device", device, "--lr", "0.00005"])
        result = finetune._fit(opts, lambda _: _inputs(conn, model_version, info, selected, last))
        require(result.get("compared") is True and result.get("auto_deployed") is False
                and result["dataset_id"] == info["dataset_id"], "训练或对比未完成")
        high = max(train_rows[-1]["id"], validation[-1]["id"])
        conn.execute("INSERT OR REPLACE INTO fits(version,last_id,dataset) VALUES(?,?,?)",
                     (model_version, high, info["dataset_id"]))
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--dataset-id")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    try:
        result = train(args.root, args.base, args.model_version, args.output,
                       dataset_id=args.dataset_id, device=args.device)
    except (OSError, ValueError, RuntimeError, ImportError, FloatingPointError, KeyError) as exc:
        print(f"自主训练未完成。{exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
