"""Exercise the offline validator with tiny synthetic packages and no game or GPU."""

from contextlib import redirect_stderr, redirect_stdout
import copy
import hashlib
import io
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from tools import validate_dataset as validator


def sha(data):
    return hashlib.sha256(data).hexdigest()


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "示例 数据"
        (self.root / "images").mkdir(parents=True)
        self.train = self.sample(1)
        self.val = self.sample(2)
        self.val.update(kind="correction", decision="visual")

    def image(self, value):
        buf = io.BytesIO()
        Image.new("RGB", (16, 9), (value * 31, 0, 0)).save(buf, "JPEG")
        return self.store(buf.getvalue())

    def store(self, data):
        digest = sha(data)
        path = f"images/{digest}.jpg"
        (self.root / path).write_bytes(data)
        return path, digest

    def sample(self, i):
        before, before_sha = self.image(i * 2)
        after, after_sha = self.image(i * 2 + 1)
        return dict(
            schema="lumine2.sample.v1", source="human", kind="demo", task="NAV", task_outcome="success",
            decision="manual", reviewed=True, game="example", instruction="前往指定位置",
            group_id=sha(f"group{i}".encode()), clip_id=sha(f"clip{i}".encode()), tick=i,
            image=before, image_sha256=before_sha, result_image=after, result_sha256=after_sha,
            action="<|action_start|>-7 1 -2<|action_sep|>W LB<|action_sep|>A<|action_sep|>"
                   "<|action_sep|>S D<|action_sep|>RB MB<|action_sep|>G<|action_end|>",
            key_slices=[["w", "LMB"], ["a"], [], ["s", "d"], ["RMB", "MMB"], ["g"]],
            raw_delta=[-7, 1, -240],
        )

    def write(self, train, validation=()):
        manifest = {"schema": "lumine2.dataset.v1", "counts": {}, "sha256": {}, "audit": "retained"}
        for split, rows in (("train", train), ("validation", validation)):
            data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
            (self.root / f"{split}.jsonl").write_bytes(data)
            manifest["counts"][split] = len(rows)
            manifest["sha256"][f"{split}.jsonl"] = sha(data)
        self.save_manifest(manifest)
        return manifest

    def save_manifest(self, manifest):
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def reject(self, message):
        with self.assertRaisesRegex(validator.DatasetError, message):
            validator.validate_dataset(self.root)

    def test_cli_and_empty_validation(self):
        self.write([self.train], [self.val])
        (self.root / "audit.json").write_bytes(b"not part of the two splits")
        script = Path(validator.__file__).resolve()
        proc = subprocess.run([sys.executable, "-B", str(script), "--dataset", str(self.root)],
                              cwd=self.root.parent, capture_output=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), {"status": "ok", "counts": {"train": 1, "validation": 1},
                                                   "images": 4})
        self.write([self.train])
        self.assertEqual(validator.validate_dataset(self.root)["counts"]["validation"], 0)

    def test_nonempty_train_and_required_files(self):
        self.write([], [self.val])
        self.reject("训练集不能为空")
        for name in ("manifest.json", "train.jsonl", "validation.jsonl"):
            self.write([self.train])
            (self.root / name).unlink()
            self.reject(name)

    def test_idle_or_unready_packages(self):
        manifest = self.write([self.train])
        self.save_manifest(dict(manifest, ready=False))
        self.reject("未标记为可用")
        idle = dict(self.train, action="<|action_start|>0 0 0" + "<|action_sep|>"*6 + "<|action_end|>",
                    key_slices=[[]]*6, raw_delta=[0, 0, 0])
        self.write([idle])
        self.reject("禁止空操作")

    def test_u_and_wait_require_declared_capture_and_human_evidence(self):
        controls = list(validator.BUTTONS + validator.GAME_KEYS)
        self.train.update(game="mirm_cn", controls=controls,
                          action=self.train["action"].replace(">G<", ">U<"))
        self.train["key_slices"][-1] = ["u"]
        wait = dict(self.train, tick=2, start_ms=400, end_ms=600,
                    action="<|action_start|>0 0 0" + "<|action_sep|>"*6 + "<|action_end|>",
                    key_slices=[[]]*6, raw_delta=[0, 0, 0], wait_reason="combat",
                    held_before=[], held_after=[])
        wait["image"], wait["image_sha256"] = self.image(7)
        self.write([self.train, wait])
        self.assertEqual(validator.validate_dataset(self.root)["counts"]["train"], 2)
        self.write([dict(self.train, controls=controls[:-1])])
        self.reject("采集范围")
        self.write([wait])
        self.reject("同一片段")
        for invalid in (dict(decision="visual"), dict(end_ms=700), dict(held_before=["g"]),
                        dict(wait_reason="unknown"), dict(controls=controls[:-1]),
                        dict(result_sha256=wait["image_sha256"]), dict(action=self.train["action"],
                            key_slices=self.train["key_slices"], raw_delta=self.train["raw_delta"])):
            with self.subTest(invalid=invalid):
                self.write([self.train, dict(wait, **invalid)])
                self.reject("等待")
        windows = []
        for n in range(2,6):
            name, sha = self.image(5+n)
            windows.append(dict(wait, tick=n, image=name, image_sha256=sha,
                                start_ms=n*200, end_ms=n*200+200))
        self.write([self.train, *windows])
        self.reject("数量上限")

    def test_manifest_counts_hashes_and_types(self):
        for field, key, value, error in (
            ("counts", "train", True, "非负整数"), ("counts", "validation", 1, "行数"),
            ("sha256", "validation.jsonl", None, "清单"), ("sha256", "train.jsonl", "0" * 64, "SHA-256"),
        ):
            with self.subTest(field=field, key=key):
                manifest = self.write([self.train])
                manifest[field][key] = value
                self.save_manifest(manifest)
                self.reject(error)
        manifest = self.write([self.train])
        manifest["schema"] = "future"
        self.save_manifest(manifest)
        self.reject("schema")

    def test_json_errors_do_not_print_input(self):
        self.write([self.train])
        for data in (b"\n", b"\xff", b'{"x": "private", "x": 2}', b'{"x": NaN}', b"[]"):
            (self.root / "train.jsonl").write_bytes(data)
            err, out = io.StringIO(), io.StringIO()
            with redirect_stderr(err), redirect_stdout(out):
                self.assertEqual(validator.main(["--dataset", str(self.root)]), 1)
            self.assertEqual(out.getvalue(), "")
            self.assertIn("train.jsonl 第 1 行", err.getvalue())
            self.assertNotIn("private", err.getvalue())

    def test_human_success_and_source_metadata(self):
        for key, value in dict(schema=None, source="model", kind="proposal", task="OTHER", task_outcome="fail",
                               reviewed=1, decision="auto", game="  ", instruction="", group_id="G" * 64,
                               clip_id="abcd", tick=False, image_sha256="123", result_sha256="F" * 64).items():
            with self.subTest(field=key):
                self.write([{**self.train, key: value}])
                self.reject("train.jsonl 第 1 行")

    def test_canonical_six_slice_action_and_raw_label_agreement(self):
        action = self.train["action"]
        for invalid in ("<|thought_start|>move<|thought_end|>" + action,
                        action.replace("<|action_sep|>G", ""), action.replace("W LB", "Shift"),
                        action.replace("W LB", "w LMB"), action.replace("-7", "-10001"),
                        action.replace(" G", " Q") + "extra", action.replace("W LB", "Typo")):
            self.write([dict(self.train, action=invalid)])
            self.reject("action")
        for field, value in (("key_slices", [[], [], [], [], [], []]), ("raw_delta", [-7, True, -240]),
                             ("raw_delta", [-7, 1, -2]), ("raw_delta", [-7, 0, -240])):
            self.write([{**self.train, field: value}])
            self.reject(field)

    def test_group_clip_and_all_image_roles_cannot_cross_splits(self):
        for key in ("group_id", "clip_id"):
            self.write([self.train], [{**self.val, key: self.train[key]}])
            self.reject(key)
        for src, src_hash in (("image", "image_sha256"), ("result_image", "result_sha256")):
            for dst, dst_hash in (("image", "image_sha256"), ("result_image", "result_sha256")):
                self.write([self.train], [{**self.val, dst: self.train[src], dst_hash: self.train[src_hash]}])
                self.reject("图片跨集合")

    def test_repeated_input_conflicting_labels_and_duplicate_tick(self):
        other = copy.deepcopy(self.train)
        other["tick"] += 1
        self.write([self.train, other])
        self.reject("重复样本")
        other["action"] = other["action"].replace("-7", "-6")
        other["raw_delta"][0] = -6
        self.write([self.train, other])
        self.reject("标签冲突")
        self.write([self.train, dict(self.val, group_id=self.train["group_id"],
                                     clip_id=self.train["clip_id"], tick=self.train["tick"])])
        self.reject("tick")

    def test_paths_must_use_their_own_digest(self):
        for bad in ("../outside.jpg", "/outside.jpg", "C:/outside.jpg", r"images\..\file", self.val["image"]):
            for key in ("image", "result_image"):
                self.write([{**self.train, key: bad}])
                self.reject("路径")

    def test_linked_directories_and_files_are_blocked_before_reading(self):
        self.write([self.train])
        original = Path.lstat
        # Junctions and symlinks may require privileges on the test host.
        for name, kind in (("images", "junction"), ("train.jsonl", "symlink"),
                           (self.train["result_image"], "hardlink")):
            def lstat(path):
                if path != self.root / name:
                    return original(path)
                return SimpleNamespace(st_mode=stat.S_IFLNK if kind == "symlink" else stat.S_IFREG,
                                       st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT if kind == "junction" else 0,
                                       st_nlink=2 if kind == "hardlink" else 1)

            with self.subTest(name=name), patch.object(Path, "lstat", lstat):
                self.reject("禁止")

    def test_both_jpegs_must_exist_match_and_decode(self):
        self.write([self.train])
        image = self.root / self.train["result_image"]
        raw = image.read_bytes()
        image.unlink()
        self.reject("缺失")
        image.write_bytes(b"other")
        self.reject("图片 SHA")
        for broken in (raw[:-2], b"not a JPEG\xff\xd9"):
            path, digest = self.store(broken)
            self.write([dict(self.train, result_image=path, result_sha256=digest)])
            self.reject("JPEG")
