"""Verify the release chain and real paired metrics with isolated synthetic checkpoints."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sash.model_version import checkpoint_version
from sash.special_tokens import ACTION_END, ACTION_SEP, ACTION_START
from tests.test_prepare_model import fixture
from tests.test_trial_metrics import metrics
from tools import action_metrics, auto_release, train_after_case


def score(index, keys=("LB",)):
    def action(slots):
        return (ACTION_START + "0 0 0" + "".join(ACTION_SEP + k for k in slots)
                + ACTION_SEP*(6-len(slots)) + ACTION_END)

    return action_metrics.grade(action(("LB",)), action(keys),
                                dict(nll=.1, correct_tokens=8, tokens=9,
                                     key=("c"*32, index, f"{index:064x}")))


def prepare(base, output, *, gain=True, regress=False, first_task="quest_started", first_pair=None):
    new = output / "candidate"
    shutil.copytree(base, new)
    shard = new / "part-0.safetensors"
    shard.write_bytes(shard.read_bytes()[:-1] + b"\1")
    pair = dict(base_version=checkpoint_version(base, "full")["model_version"],
                model_version=checkpoint_version(new, "full")["model_version"])
    dataset = "a"*64
    scope = checkpoint_version(base, "sampled")["model_version"]
    settings = dict(source="autonomous", dataset_id=dataset, **pair)
    data = dict(dataset_id=dataset, source="autonomous", inference_version=scope,
                sample_ids=dict(train=[f"{i+3:064x}" for i in range(16)],
                                validation=[f"{i:064x}" for i in range(3)]),
                counts=dict(train=16, validation=3))
    before = [score(0, ()) if gain else score(0), score(1), score(2)]
    after = [score(0), score(1, ()) if regress else score(1), score(2)]
    if first_pair:
        before[0], after[0] = first_pair
    rows = [dict(task="quest_started", clip_id=x["key"][0], tick=x["key"][1], sha=x["key"][2])
            for x in before]
    rows[0]["task"] = first_task
    comparison = action_metrics.paired(rows, before, after)
    (new / "merge.json").write_text(json.dumps(dict(schema="lumine2.merge.v1", **pair)))
    (output / "complete.json").write_text(json.dumps(dict(
        schema="lumine2.training_result.v1", compared=True, auto_deployed=False, **settings)))
    (output / "plan.json").write_text(json.dumps(dict(
        schema="lumine2.tuning.v1", base_version=pair["base_version"], settings={}, dataset=data)))
    (output / "comparison.json").write_text(json.dumps(dict(
        schema="lumine2.offline_comparison.v1", **comparison, **settings)))
    return dict(dataset_id=dataset, model_version=scope, cycle_id="c"*32, proof="b"*64, baseline=metrics())


class AutoReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name).resolve() / "data path '中文"
        self.root = self.data / "self-training"
        self.base = self.data / "base"
        self.root.mkdir(parents=True)
        self.base.mkdir()
        for name, body in fixture().items():
            (self.base / name).write_bytes(body)
        self.cache = self.data / ".install-cache"
        self.cache.mkdir()
        self.launch = self.cache / "launch.env"
        self.original = b"ORIGINAL=1\n"
        self.launch.write_bytes(self.original)
        self.digest = sha256(self.original).hexdigest()
        self.marker = self.cache / "train-4278.json"
        self.live = self.cache / "trial-4278.json"
        (self.data / "bin").mkdir()
        (self.data / "bin" / "nvcc").touch()
        self.prepared = self.data / "prepared"
        self.request = prepare(self.base, self.prepared)
        self.calls = 0

    def state(self):
        return json.loads((self.root / "last-training.json").read_bytes())

    def run_job(self, *, change=None, code=86, digest=None):
        def launch(cmd, **kwargs):
            self.calls += 1
            if cmd[0] != "bash":
                shutil.copytree(self.prepared, Path(cmd[-1]))
                return
            config = json.loads(self.live.read_bytes())
            self.assertEqual(config["baseline"], self.request["baseline"])
            self.assertEqual(config["proof"], self.request["proof"])
            self.assertEqual(self.state()["status"], "trial")
            self.assertEqual(self.launch.read_bytes(), self.original)
            self.assertEqual(kwargs["pass_fds"], (9,))
            env = kwargs["env"]
            self.assertEqual(env["MODEL_VERSION_MODE"], "full")
            self.assertEqual(Path(env["MODEL_PATH"]), self.root / config["job"] / "candidate")
            self.assertEqual(env["LUMINE_TRIAL"], "1")
            self.assertEqual(cmd[-1], "instant")
            result = {k: config[k] for k in ("job", "dataset_id", "cycle_id", "candidate_version")}
            result.update(promote=True, reason="实机通过", metrics=metrics(bad=1))
            if change:
                change(result)
            self.marker.write_text(json.dumps(result))
            return subprocess.CompletedProcess(cmd, code)
        self.marker.write_text(json.dumps(self.request))
        with patch("subprocess.run", side_effect=launch), patch.dict(os.environ, CUDA_HOME=str(self.data)):
            promoted = train_after_case.run_job(self.data, self.marker, self.base, "instant",
                                                 launch_sha=digest or self.digest)
        self.assertFalse(self.marker.exists())
        self.assertFalse(self.live.exists())
        saved = self.state()
        self.assertNotIn("proof", saved)
        self.assertEqual(promoted, saved["auto_deployed"])
        if not promoted:
            self.assertEqual(self.launch.read_bytes(), self.original)
        return saved

    def test_live_success_supports_exact_restore_and_checks_previous_model(self):
        record = self.run_job()
        self.assertEqual(record["status"], "promoted")
        self.assertIn(record["candidate_version"], self.launch.read_text(encoding="utf8"))
        self.assertEqual(self.request["cycle_id"], record["cycle_id"])
        report = self.root / record["job"] / "auto-review.json"
        audit = json.loads(report.read_bytes())
        self.assertEqual(audit["baseline"], self.request["baseline"])
        self.assertEqual(audit["trial"], metrics(bad=1))
        self.assertNotIn("proof", audit)
        restore = lambda: auto_release.restore(self.data, self.base, record["candidate_version"],
                                                train_after_case.publish)
        old = self.base / "part-0.safetensors"
        data = old.read_bytes()
        old.write_bytes(data[:-1] + b"\2")
        with self.assertRaises(ValueError):
            restore()
        old.write_bytes(data)
        restore()
        self.assertEqual(self.launch.read_bytes(), self.original)
        self.assertEqual(self.state()["status"], "reverted")
        self.assertEqual(json.loads(report.read_bytes())["status"], "reverted")

    def test_no_automatic_release_for_ordinary_case(self):
        self.request = {k: self.request[k] for k in ("dataset_id", "model_version")}
        self.assertEqual(self.run_job()["status"], "candidate")
        self.assertEqual(self.calls, 1)

    def test_changed_launch_settings_and_missing_baseline_block_trial(self):
        self.assertEqual(self.run_job(digest="f"*64)["status"], "offline_rejected")
        self.request["baseline"] = {}
        self.assertEqual(self.run_job()["status"], "offline_rejected")
        self.assertEqual(self.calls, 2)

    def test_flat_or_regressed_actions_cannot_pass_on_token_loss(self):
        for i, kwargs in enumerate(({"gain": False}, {"regress": True})):
            self.prepared = self.data / f"run{i}"
            self.request = prepare(self.base, self.prepared, **kwargs)
            self.assertEqual(self.run_job()["status"], "offline_rejected")
        self.assertEqual(self.calls, 2)

    def test_auxiliary_action_alone_cannot_start_a_mainline_trial(self):
        for task in ("power_up", "level_up", "count_up"):
            self.prepared = self.data / task
            self.request = prepare(self.base, self.prepared, first_task=task)
            record = self.run_job()
            self.assertEqual(record["status"], "offline_rejected")
            self.assertIn("主线", record["reason"])
        self.assertEqual(self.calls, 3)

    def test_idle_slices_cannot_replace_a_real_press_or_win_on_their_own(self):
        wait = score(0, ())
        self.assertEqual((wait["key_hits"], wait["active_key_hits"]), (5, 0))
        for i, keys in enumerate((("LB", "LB", "LB"), ("", "LB"))):
            baseline = score(0, keys)
            self.assertLess(baseline["key_hits"], wait["key_hits"])
            self.prepared = self.data / f"idle{i}"
            self.request = prepare(self.base, self.prepared, first_pair=(baseline, wait))
            record = self.run_job()
            self.assertEqual(record["status"], "offline_rejected")
            self.assertIn("漏掉" if i == 0 else "主线", record["reason"])
        self.assertEqual(self.calls, 2)

    def test_in_flight_legacy_comparison_requires_all_candidate_keys_to_match(self):
        comparison = self.prepared / "comparison.json"
        data = json.loads(comparison.read_bytes())
        del data["pairs"][0]["baseline"]["active_key_hits"]
        comparison.write_text(json.dumps(data))
        self.assertEqual(self.run_job()["status"], "offline_rejected")
        for pair in data["pairs"]:
            for side in ("baseline", "candidate"):
                pair[side].pop("active_key_hits", None)
        original = data["pairs"][0]["candidate"]
        data["pairs"][0]["candidate"] = dict(original, exact=False, key_hits=5)
        comparison.write_text(json.dumps(data))
        self.assertIn("旧版记录", self.run_job()["reason"])
        data["pairs"][0]["candidate"] = original
        comparison.write_text(json.dumps(data))
        self.assertEqual(self.run_job()["status"], "promoted")

    def test_corrupt_comparison_cannot_override_paired_evidence(self):
        comparison = self.prepared / "comparison.json"
        data = json.loads(comparison.read_bytes())
        data["overall"]["gained"] = 17
        comparison.write_text(json.dumps(data))
        self.assertEqual(self.run_job()["status"], "offline_rejected")
        self.assertEqual(self.calls, 1)

    def test_crash_or_refusal_never_switch_and_discard_marker(self):
        self.assertEqual(self.run_job(code=1)["status"], "reverted")
        self.assertEqual(self.run_job(change=lambda r: r.update(promote=False))["status"], "reverted")
        self.assertEqual(self.run_job(change=lambda r: r.update(job="stale"))["status"], "reverted")
        self.assertEqual(self.calls, 6)

    def test_promotion_flag_alone_or_evidence_of_a_tie_cannot_publish(self):
        for data in (None, metrics(), metrics(bad=7), metrics(bad=0, unsafe=1)):
            saved = self.run_job(change=lambda r: r.update(metrics=data))
            self.assertEqual(saved["status"], "reverted")
        self.assertEqual(self.calls, 8)

    def test_recheck_both_weights_before_live_approval(self):
        def mutate(result):
            shard = (self.root / result["job"] / "candidate" / "part-0.safetensors")
            shard.write_bytes(shard.read_bytes()[:-1] + b"\3")
        self.assertEqual(self.run_job(change=mutate)["status"], "reverted")
        self.assertEqual(self.calls, 2)
