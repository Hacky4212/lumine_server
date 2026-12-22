"""Exercise the v3 training path with offline data and a real, tiny Qwen3.5."""
from contextlib import redirect_stdout
import copy
from importlib.util import find_spec
import io
import json
import unittest
from unittest.mock import patch

from tests import test_validate_dataset as fixtures
from tools import action_metrics, finetune, model_release, tuning_data


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class FineTuneTests(unittest.TestCase):
    def setUp(self):
        data = self.data = fixtures.DatasetTests()
        data.setUp()
        self.addCleanup(data.doCleanups)
        self.root = data.root.parent
        self.out = self.root / "new-run"
        self.base = self.root / "base"
        self.base.mkdir()
        self.manifest = data.write([data.train], [data.val])
        prompt = "任务：" + data.train["instruction"]
        entry = dict(game=data.train["game"], instruction=data.train["instruction"],
                     system_prompt=prompt, sha256=fixtures.sha(prompt.encode()))
        self.config = dict(schema="lumine2.prompts.v1", mode="instant", history_rounds=15,
                           client_revision="fixture", prompts=[entry])
        self.bind()

    def bind(self):
        raw = json.dumps(self.config, ensure_ascii=False).encode()
        self.manifest["sha256"]["prompts.json"] = fixtures.sha(raw)
        (self.data.root / "prompts.json").write_bytes(raw)
        self.data.save_manifest(self.manifest)

    def args(self, *extra):
        return finetune.parse_args(["--dataset", str(self.data.root), "--output", str(self.out),
                                    "--base", str(self.base), "--device", "cpu", *extra])

    def test_only_observation_and_prompt_as_input(self):
        rows, info = tuning_data.read_inputs(self.data.root)
        self.assertEqual(info["counts"], {"train": 1, "validation": 1})
        row = rows["train"][0]
        self.assertEqual(set(row), {"image", "sha", "prompt", "task", "action", "clip_id", "tick"})
        self.assertEqual(row["prompt"], self.config["prompts"][0]["system_prompt"])
        self.assertEqual(row["sha"], self.data.train["image_sha256"])
        self.assertNotEqual(row["sha"], self.data.train["result_sha256"])
        self.assertTrue(tuning_data.image_bytes(row))
        row["image"].write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "修改"):
            tuning_data.image_bytes(row)

    def test_prompt_binding_integrity(self):
        (self.data.root / "prompts.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            tuning_data.read_inputs(self.data.root)
        entry = self.config["prompts"][0]
        text = entry["system_prompt"] + "<|im_start|>"
        for prompts in ([], [entry, entry], [dict(entry, sha256="wrong")],
                        [dict(entry, system_prompt=text, sha256=fixtures.sha(text.encode()))],
                        [entry, dict(entry, game="unrelated")]):
            with self.subTest(prompts=prompts), self.assertRaises(ValueError):
                self.config["prompts"] = prompts
                self.bind()
                tuning_data.read_inputs(self.data.root)

    def test_validation_required_and_outputs_isolated(self):
        self.manifest = self.data.write([self.data.train])
        self.bind()
        with self.assertRaisesRegex(ValueError, "验证集为空"):
            finetune.run(self.args())
        with self.assertRaisesRegex(ValueError, "验证集为空"):
            finetune.run(self.args("--compare-only", str(self.base)))
        for target in (self.root, self.data.root / "trial", self.base / "trial", finetune.ROOT / "trial"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "全新输出"):
                finetune.run(self.args("--output", str(target)))
        for option, value in (("--epochs", "0"), ("--lr", "nan"), ("--rank", "-1"),
                              ("--max-steps", "-1"), ("--accumulate", "0"), ("--seed", "-1")):
            with self.assertRaises(ValueError):
                finetune.run(self.args(option, value))
        self.assertFalse(self.out.exists())

    def test_preflight_has_no_output_or_gpu_dependency(self):
        with patch.object(finetune, "_version", return_value="version"), \
                patch.object(finetune, "_targets", return_value=["test"]), redirect_stdout(io.StringIO()):
            plan = finetune.run(self.args("--check"))
            self.assertEqual(plan["dataset"]["mode"], "instant")
            with self.assertRaisesRegex(ValueError, "指纹相同"):
                finetune.run(self.args("--compare-only", str(self.base)))
        self.assertFalse(self.out.exists())

    def test_history_never_crosses_gaps_prompts_tasks_or_clips(self):
        for steps in ("-1", "5"):
            with self.assertRaisesRegex(ValueError, "context-steps"):
                finetune.run(self.args("--context-steps", steps))
        def item(tick, clip="a", prompt="target", task="NAV"):
            return dict(clip_id=clip, tick=tick, image=f"image{tick}", sha=str(tick),
                        action=f"press{tick}", task=task, prompt=prompt)
        rows = [item(2), item(0), item(1), item(4), item(3, clip="b"),
                item(5, prompt="other"), item(6, prompt="other", task="TURN")]
        self.assertIs(finetune._with_context(rows, 0), rows)
        enriched = finetune._with_context(rows, 2)
        self.assertEqual([[r["action"] for r in x["history"]] for x in enriched],
                         [["press0", "press1"], [], ["press0"], [], [], [], []])
        self.assertEqual(finetune._with_context(rows, 1)[0]["history"][0]["sha"], "1")
        self.assertTrue(all("history" not in r for r in rows))

    def test_no_room_for_candidate(self):
        (self.base / "weights.safetensors").write_bytes(b"checkpoint")
        with patch.object(finetune.shutil, "disk_usage") as disk:
            disk.return_value.free = 1
            with self.assertRaisesRegex(ValueError, "可用空间"):
                finetune._check_space(self.base, self.out)
        self.assertFalse(self.out.exists())

    def test_paired_action_semantics(self):
        row = self.data.val
        expected = row["action"]
        scores = dict(tokens=3, correct_tokens=1, nll=1.5)
        good = action_metrics.grade(expected, expected, scores)
        bad = action_metrics.grade(expected, "bad", scores)
        moved = action_metrics.grade(expected, expected.replace("-7 1 -2", "7 1 2"), scores)
        self.assertEqual(moved["motion_l1"], 14)
        self.assertEqual(moved["wheel_error"], 4)
        self.assertEqual(moved["key_hits"], 6)
        self.assertFalse(moved["exact"])
        self.assertTrue(good["exact"])
        self.assertFalse(bad["valid"])
        self.assertTrue(good["direct"])
        with_reason = action_metrics.grade(expected, "<|thought_start|>test<|thought_end|>" + expected, scores)
        self.assertTrue(with_reason["exact"])
        self.assertFalse(with_reason["direct"])
        for junk in ("noise", "<|thought_start|>", "<|thought_start|><|thought_end|>"):
            self.assertFalse(action_metrics.grade(expected, junk + expected, scores)["valid"])
        self.assertIsNone(action_metrics.summarize([bad])["motion_l1_valid"])
        items = [dict(clip_id="clip", tick=t, sha="abc", task="walk") for t in range(2)]
        old = [dict(good, key=("clip", 0, "abc")), dict(bad, key=("clip", 1, "abc"))]
        new = [dict(bad, key=old[0]["key"]), dict(good, key=old[1]["key"])]
        report = action_metrics.paired(items, old, new)
        self.assertEqual(report["overall"], report["by_task"]["walk"])
        self.assertEqual(report["overall"]["gained"], 1)
        self.assertEqual(report["overall"]["regressed"], 1)
        self.assertEqual(report["overall"]["format_regressions"], 1)
        self.assertEqual(report["overall"]["baseline"]["key_slice_accuracy"], .5)
        with self.assertRaises(ValueError):
            action_metrics.paired(items, old, new[::-1])
        with self.assertRaises(ValueError):
            action_metrics.paired(items, old, [])
        with self.assertRaises(ValueError):
            action_metrics.summarize([dict(good, nll=float("nan"))])

    @unittest.skipUnless(all(find_spec(m) for m in ("torch", "transformers", "torchvision", "safetensors")),
                         "requires the server PyTorch/Transformers environment")
    def test_tiny_model_updates_merges_reloads_and_compares(self):
        from tests.tiny_vlm import make_base
        from safetensors.torch import load_file
        import torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        make_base(self.base)
        before = finetune._version(self.base)
        # A truncated action must abort, never leave publishable success metadata.
        failed = self.root / "aborted"
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "序列长度"):
            finetune.run(self.args("--output", str(failed), "--max-length", "2"))
        self.assertTrue((failed / "plan.json").is_file())
        self.assertFalse((failed / "candidate").exists())
        self.assertFalse((failed / "complete.json").exists())
        opts = self.args("--max-new-tokens", "3", "--rank", "2", "--alpha", "4",
                         "--lr", "0.01", "--epochs", "2", "--accumulate", "2")
        with redirect_stdout(io.StringIO()):
            result = finetune.run(copy.copy(opts))
        self.assertEqual(read(self.out / "complete.json"), result)
        self.assertFalse(result["auto_deployed"])
        self.assertEqual(result["training"]["steps"], 2)
        self.assertEqual(result["training"]["samples"], 2)
        self.assertGreater(result["training"]["trainable_parameters"], 0)
        self.assertEqual(finetune._version(self.base), before)
        candidate = self.out / "candidate"
        self.assertNotEqual(result["model_version"], before)
        self.assertEqual(result["model_version"], finetune._version(candidate))
        self.assertEqual(model_release.verify_run(self.out, self.base),
                         (before, result["model_version"], candidate.resolve()))
        changed = set()
        for shard in self.base.glob("*.safetensors"):
            source = load_file(str(shard))
            target = load_file(str(candidate / shard.name))
            self.assertEqual(set(source), set(target))
            changed.update(k for k in source if not torch.equal(source[k], target[k]))
        self.assertEqual(changed, {k+".weight" for k in finetune._targets(self.base)})
        report = read(self.out / "comparison.json")
        self.assertTrue((self.out / "离线对比.md").is_file())
        self.assertEqual(len(report["pairs"]), 1)
        pair = report["pairs"][0]
        self.assertEqual(pair["baseline"]["key"][0], self.data.val["clip_id"])
        self.assertEqual(pair["baseline"]["key"], pair["candidate"]["key"])
        self.assertNotEqual(pair["baseline"]["nll"], pair["candidate"]["nll"])
        with self.assertRaisesRegex(ValueError, "全新输出"):
            finetune.run(opts)
        opts.compare_only, opts.output = candidate, self.root / "new-comparison"
        with redirect_stdout(io.StringIO()):
            replay = finetune.run(opts)
        self.assertIsNone(replay["training"])
        self.assertEqual(report, read(opts.output / "comparison.json"))
        self.assertEqual(model_release.verify_run(opts.output, self.base)[2], candidate.resolve())
        self.manifest = self.data.write([self.data.train])
        self.bind()
        opts.adapter_only, opts.compare_only = True, None
        opts.output, opts.max_steps = self.root / "adapter-only", 1
        with redirect_stdout(io.StringIO()):
            adapter = finetune.run(opts)
        self.assertFalse(adapter["compared"])
        self.assertEqual(adapter["training"]["steps"], 1)
        self.assertFalse((opts.output / "candidate").exists())
        self.assertFalse((opts.output / "comparison.json").exists())

    @unittest.skipUnless(all(find_spec(m) for m in ("torch", "transformers", "torchvision", "safetensors")),
                         "requires the server PyTorch/Transformers environment")
    def test_tiny_model_with_short_demo_history(self):
        from tests.tiny_vlm import make_base
        import torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        make_base(self.base)
        def adjacent(row, value):
            image, sha = self.data.image(value)
            return [row, dict(row, tick=row["tick"]+1, image=image, image_sha256=sha)]
        self.manifest = self.data.write(adjacent(self.data.train, 6), adjacent(self.data.val, 7))
        self.bind()
        with redirect_stdout(io.StringIO()):
            result = finetune.run(self.args("--context-steps", "2", "--max-new-tokens", "3",
                                            "--rank", "2", "--alpha", "4", "--lr", "0.01"))
        self.assertTrue(result["compared"])
        self.assertEqual(read(self.out / "plan.json")["dataset"]["with_context"],
                         {"train": 1, "validation": 1})
        report = read(self.out / "comparison.json")
        self.assertEqual(report["with_context"], 1)
        # The second example has an extra observation and action in the prompt
        # but exactly the same number of supervised tokens as the first.
        self.assertEqual(report["pairs"][0]["baseline"]["tokens"], report["pairs"][1]["baseline"]["tokens"])


if __name__ == "__main__":
    unittest.main()
