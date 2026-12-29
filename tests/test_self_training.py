"""Synthetic gameplay evidence only, including a real CPU fit on a disposable model."""

import base64
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
import io
import json
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from sash.model_version import checkpoint_version
from sash.special_tokens import ACTION_END, ACTION_SEP, ACTION_START
from tools import finetune, model_release, self_training as learner, validate_dataset

VERSION = "sampled-sha256-v1:" + "a" * 64


def jpeg(seed, size=(64, 64)):
    img = Image.frombytes("RGB", size, random.Random(seed).randbytes(3 * size[0] * size[1]))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    raw = buf.getvalue()
    return base64.b64encode(raw).decode(), sha256(raw).hexdigest()


def sample(i=1):
    prompt = "Stay on the quest."
    first, original = jpeg(2*i)
    last, outcome = jpeg(2*i+1)
    return dict(game="mirm_cn", instruction="quest", system_prompt=prompt,
                prompt_sha256=sha256(prompt.encode()).hexdigest(), frame_text="Goal visible.",
                before_jpeg=first, after_jpeg=last, before_sha256=original, after_sha256=outcome,
                signal="count_up", before=3, after=4, observation_index=i,
                case_step=1, frame_id=i*2, after_frame_id=i*2+1,
                captured_at=1., executed_at=1.2, observed_at=1.6,
                action=ACTION_START+"0 0 0"+ACTION_SEP+"LB"+ACTION_SEP*5+ACTION_END,
                executed_slices=[[[0, 0, 0], ["LMB"]]] + [[[0, 0, 0], []] for _ in range(5)])


def batch(run, samples, version=VERSION):
    return dict(schema="lumine2.self_batch.v1", client_revision="e"*40,
                model_version=version, run_id=f"{run:032x}", samples=samples)


class AutonomousTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.root = self.work / "自主 学习"
        self.output = self.root / "runs" / "candidate-1"

    def add(self, run, start, count, version=VERSION):
        for i in range(start, start+count, 8):
            records = [sample(j) for j in range(i, min(i+8, start+count))]
            info = learner.accept_batch(batch(run, records, version), self.root, version)
            self.assertEqual(info["accepted"], len(records))
        return info

    def populate(self, version=VERSION):
        self.add(1, 0, 14, version)
        self.add(2, 14, 13, version)
        return self.add(3, 27, 3, version)

    @unittest.skipUnless(all(find_spec(m) for m in ("torch", "transformers", "torchvision", "safetensors")),
                         "requires the server PyTorch/Transformers environment")
    def test_real_model_fit_and_replayed_submission(self):
        from tests.tiny_vlm import make_base
        import torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        base = make_base(self.work / "base")
        before = finetune._version(base)
        version = checkpoint_version(base, "sampled")["model_version"]
        info = self.populate(version)
        self.assertTrue(info["ready"])
        args = ["--root", str(self.root), "--base", str(base), "--output", str(self.output),
                "--device", "cpu", "--model-version", version, "--dataset-id", info["dataset_id"]]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(learner.main(args), 0)
        done = json.loads((self.output / "complete.json").read_bytes())
        self.assertEqual(done["base_version"], before)
        self.assertEqual(done["source"], "autonomous")
        self.assertEqual(done["dataset_id"], info["dataset_id"])
        self.assertEqual(done["training"]["samples"], 27)
        self.assertGreater(done["training"]["steps"], 0)
        self.assertFalse(done["auto_deployed"])
        self.assertNotEqual(done["model_version"], before)
        self.assertEqual(finetune._version(base), before)
        self.assertEqual(model_release.verify_run(self.output, base)[:2], (before, done["model_version"]))
        report = json.loads((self.output / "comparison.json").read_bytes())
        self.assertEqual(len(report["pairs"]), 3)
        self.assertEqual(report["source"], "autonomous")
        plan = json.loads((self.output / "plan.json").read_bytes())
        self.assertEqual(plan["dataset"]["replay"], 0)
        self.assertEqual(plan["dataset"]["inference_version"], version)
        self.assertFalse(learner.status(self.root, version)["ready"])
        self.assertFalse(learner.train(self.root, base, version, self.output)["ready"])
        self.assertFalse(self.add(4, 30, 7, version)["ready"])
        self.assertTrue(self.add(4, 37, 1, version)["ready"])
        with self.assertRaisesRegex(ValueError, "全新输出"):
            learner.train(self.root, base, version, self.output)
        self.assertEqual(json.loads((self.output / "complete.json").read_bytes()), done)

    def test_rejects_invalid_fields_and_crossed_steps_without_retaining_anything(self):
        row = sample()
        bad = [dict(signal="risk"), dict(confirmed=True), dict(before=True), dict(after=3),
               dict(game="other"), dict(observation_index=True), dict(captured_at=1.2),
               dict(case_step=0), dict(frame_id=3), dict(executed_at=1.6), dict(observed_at=12),
               dict(executed_at=7, observed_at=8), dict(observed_at=float("inf")), dict(game=None),
               dict(system_prompt="other"), dict(prompt_sha256="x"), dict(instruction="story"),
               dict(frame_text="<|im_start|>"), dict(frame_text=None), dict(after_jpeg="junk"),
               dict(signal="quest_started", before="前往比奇", after="交付奖励"),
               dict(signal="task_changed", before="任务完成", after="任务完成"),
               dict(signal="task_changed", before="这里", after="下\n个"),
               dict(after_sha256=row["before_sha256"], after_jpeg=row["before_jpeg"]),
               dict(action="explanation"+row["action"]), dict(executed_slices=[])]
        for fields in bad:
            with self.subTest(fields=list(fields)), self.assertRaises(ValueError):
                learner.accept_batch(batch(1, [sample(2), dict(row, **fields)]), self.root, VERSION)
        for fields in (dict(model_version="off"), dict(client_revision="unknown"), dict(schema="old"),
                       dict(run_id="../"), dict(samples=[]), dict(samples=[row]*9), dict(secret=True)):
            with self.subTest(fields=list(fields)), self.assertRaises(ValueError):
                learner.accept_batch(dict(batch(1, [row]), **fields), self.root, VERSION)
        with self.assertRaises(ValueError):
            learner.accept_batch(batch(1, [dict(row, after_jpeg="x" * learner.MAX_BATCH_BYTES)]), self.root, VERSION)
        self.assertEqual(learner.status(self.root, VERSION)["samples"], 0)
        self.assertFalse(self.root.exists())

    def test_action_labels_use_only_actual_unmodified_released_batches(self):
        row = sample()
        for key, executed in (("LB W", ["LMB", "w"]), ("RB", ["RMB"]), ("Alt", ["alt"]), ("", []),
                              ("W W", ["w", "w"]), ("W", ["d"]), ("W", [True])):
            bad = dict(row, action=row["action"].replace("LB", key),
                       executed_slices=[[[0, 0, 0], executed]]+row["executed_slices"][1:])
            with self.subTest(key=key), self.assertRaises(ValueError):
                learner.accept_batch(batch(1, [bad]), self.root, VERSION)
        for slot in (2, 5):
            frames = row["executed_slices"].copy()
            frames[slot] = frames[0]
            action = ACTION_START + "0 0 0" + "".join(ACTION_SEP + (" LB" if k else "") for _, k in frames) + ACTION_END
            with self.assertRaises(ValueError):
                learner.accept_batch(batch(1, [dict(row, action=action, executed_slices=frames)]), self.root, VERSION)
        allowed = dict(row, action=row["action"].replace("LB", " One"),
                       executed_slices=[[[0, 0, 0], ["1"]]]+row["executed_slices"][1:])
        self.assertEqual(learner.accept_batch(batch(1, [allowed]), self.root, VERSION)["accepted"], 1)

    def test_images_require_complete_jpegs_size_and_distinct_pixels(self):
        row = sample()
        for data, digest in (jpeg(1, (16, 16)), jpeg(1, (64, 65)), jpeg(1, (2561, 32))):
            with self.assertRaises(ValueError):
                learner.accept_batch(batch(1, [dict(row, after_jpeg=data, after_sha256=digest)]), self.root, VERSION)
        # Add a JPEG comment without changing pixels. Changing the file hash
        # alone cannot create a new observation or an apparent result.
        pixels = base64.b64decode(row["before_jpeg"])
        annotated = pixels[:2]+b"\xff\xfe\x00\x04ok"+pixels[2:]
        for raw in (b"\xff\xd8junk\xff\xd9", pixels[:-2], annotated):
            with self.assertRaises(ValueError):
                learner.accept_batch(batch(1, [dict(row, after_jpeg=base64.b64encode(raw).decode(),
                                                    after_sha256=sha256(raw).hexdigest())]), self.root, VERSION)
        self.assertFalse(self.root.exists())

    def test_each_supported_signal_and_original_frame_text_but_not_outcomes(self):
        signals = (("count_up", 4, 5), ("level_up", 1, 2), ("power_up", 1000, 1024),
                   ("task_changed", "前往比奇", "返回村庄"), ("quest_started", "前往比奇", "执行中"),
                   ("quest_handed_in", "前往比奇", "交付奖励"))
        rows = [dict(sample(i), signal=s, before=a, after=b) for i, (s, a, b) in enumerate(signals)]
        info = learner.accept_batch(batch(1, rows), self.root, VERSION)
        self.assertEqual(info["accepted"], len(rows))
        self.assertFalse(info["ready"])
        with learner._store(self.root) as conn:
            info, train, val, last = learner._progress_state(conn, VERSION)
            data, summary = learner._inputs(conn, VERSION, info, learner._select(train, val, last), last)
        self.assertEqual(summary["source"], "autonomous")
        for item in data["train"]:
            row = rows[item["tick"]]
            self.assertEqual(item["frame_text"], row["frame_text"])
            self.assertEqual(item["prompt"], row["system_prompt"])
            self.assertEqual(item["image"], base64.b64decode(row["before_jpeg"]))
            for name in ("after", "after_jpeg", "result_image", "signal", "before", "reviewed"):
                self.assertNotIn(name, item)
        with self.assertRaises(ValueError):
            validate_dataset.validate_dataset(self.root / "corpus")

    def test_retry_and_atomic_rollback_for_conflicts_limit_and_low_space(self):
        initial = self.add(1, 0, 8)
        retry = learner.accept_batch(batch(1, [sample(1)]), self.root, VERSION)
        self.assertEqual((retry["accepted"], retry["duplicates"]), (0, 1))
        self.assertEqual(retry["dataset_id"], initial["dataset_id"])
        conflict = dict(sample(1), before=1)
        with self.assertRaisesRegex(ValueError, "内容冲突"):
            learner.accept_batch(batch(1, [sample(10), conflict]), self.root, VERSION)
        with patch.object(learner.shutil, "disk_usage") as disk:
            disk.return_value.free = 0
            with self.assertRaisesRegex(ValueError, "空间"):
                self.add(1, 10, 1)
        self.assertEqual(learner.status(self.root, VERSION)["samples"], 8)
        self.add(1, 8, 24)
        with self.assertRaisesRegex(ValueError, "32"):
            self.add(1, 32, 1)
        state = learner.status(self.root, VERSION)
        self.assertEqual(state["samples"], 32)
        self.assertFalse(state["ready"])
        self.assertNotIn("quest", json.dumps(state))

    def test_validation_is_run_isolated_including_cross_role_pixels(self):
        original = sample(1)
        self.add(1, 0, 14)
        self.add(2, 14, 13)
        other = sample(32)
        crossed = [dict(other, before_jpeg=original["after_jpeg"], before_sha256=original["after_sha256"]),
                   dict(other, after_jpeg=original["before_jpeg"], after_sha256=original["before_sha256"])]
        state = learner.accept_batch(batch(3, crossed), self.root, VERSION)
        self.assertEqual((state["accepted"], state["runs"]), (0, 2))
        self.assertFalse(self.add(3, 28, 2)["ready"])
        self.assertTrue(self.add(3, 31, 1)["ready"])
        self.add(4, 32, 15)
        self.assertEqual(self.add(3, 58, 1)["validation"], 4)
        another = "full-sha256-v1:" + "b"*64
        self.assertEqual(learner.status(self.root, another)["samples"], 0)
        with self.assertRaises(ValueError):
            self.add(1, 65, 1, another)

    def test_replay_is_bounded_and_retains_old_sessions(self):
        self.populate()
        self.add(4, 30, 32)
        self.add(5, 62, 32)
        with learner._store(self.root) as conn:
            info, train, val, _ = learner._progress_state(conn, VERSION)
            selected = learner._select(train, val, last=30)
            data, summary = learner._inputs(conn, VERSION, info, selected, last=30)
        self.assertEqual(len(data["train"]), 48)
        self.assertEqual(summary["replay"], 16)
        self.assertEqual({int(x["clip_id"], 16) for x in data["train"]}, {1, 2, 4, 5})
        self.assertEqual({int(x["clip_id"], 16) for x in data["validation"]}, {3})
        self.assertEqual(summary["counts"]["validation"], 3)

    def test_stale_versions_changed_input_and_interrupted_training_never_mark_success(self):
        self.populate()
        info = learner.status(self.root, VERSION)
        base = self.work / "original"
        base.mkdir()
        with self.assertRaisesRegex(ValueError, "数据发生变化"):
            learner.train(self.root, base, VERSION, self.output, dataset_id="0"*64)
        with patch.object(finetune, "_version", return_value="full-sha256-v1:" + "b"*64), \
                patch.object(finetune, "checkpoint_version", return_value={"model_version": "other"}):
            with self.assertRaisesRegex(ValueError, "版本不匹配"):
                learner.train(self.root, base, VERSION, self.output)
        with patch.object(finetune, "_fit", side_effect=RuntimeError("OOM")):
            with self.assertRaises(RuntimeError):
                learner.train(self.root, base, VERSION, self.output)
        self.assertEqual(learner.status(self.root, VERSION), info)
        with sqlite3.connect(self.root / "corpus" / "autonomous.sqlite") as conn:
            conn.execute("UPDATE records SET before = ? WHERE tick=0", (b"tampered",))
        conn.close()
        with self.assertRaisesRegex(ValueError, "JPEG"):
            learner.train(self.root, base, VERSION, self.output)
        self.assertFalse(self.output.exists())
        self.assertTrue(learner.status(self.root, VERSION)["ready"])


if __name__ == "__main__":
    unittest.main()
