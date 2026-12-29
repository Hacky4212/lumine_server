"""Exercise feedback ranking without a model, GPU or live service."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import learn_feedback as learner
from tools.validate_dataset import DatasetError, validate_dataset


def sample(run, failed="装备", alternative="技能", **kwargs):
    row = dict(schema="lumine2.feedback.v1", run_id=f"{run:032x}", episode=1,
               context="mirm/power", failed=failed, alternative=alternative,
               failed_step=1, alternative_step=4, observed_step=6,
               signal="power_up", autonomous=True)
    row.update(kwargs)
    return row


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.output = self.folder / "离线 经验"
        self.source = self.folder / "反馈.jsonl"

    def write(self, rows, name="反馈.jsonl"):
        path = self.folder / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        return path

    def test_cross_run_learning_and_independent_validation(self):
        paths = [self.write([sample(1), sample(1, episode=2, failed_step=11,
                               alternative_step=13, observed_step=16)]),
                 self.write([sample(1), sample(2)], "另一次.jsonl")]
        validation = [self.write([sample(3), sample(4, alternative="称号"),
                                  sample(5, context="mirm/mainline", signal="task_changed")], "留出.jsonl")]
        summary = learner.build(paths, validation, self.output)
        self.assertEqual((summary["runs"], summary["episodes"], summary["duplicates"]), (2, 3, 1))
        self.assertEqual(summary["validation"], dict(pairs=3, matches=1, different=1, uncovered=1))
        self.assertEqual(summary["sha256"], learner.build(paths[::-1])["sha256"])
        policy = (self.output / "experience.json").read_bytes()
        self.assertEqual(hashlib.sha256(policy).hexdigest(), summary["sha256"])
        self.assertEqual(json.loads(policy), dict(schema="lumine2.experience.v1", rules=[
            dict(context="mirm/power", avoid="装备", prefer="技能", runs=2)]))
        audit = json.loads((self.output / "feedback_report.json").read_bytes())
        self.assertEqual(audit["evidence"][0]["signals"], {"power_up": 3})
        self.assertEqual(audit["summary"], summary)
        self.assertNotIn(sample(1)["run_id"], str(audit))
        self.assertFalse((self.output / "train.jsonl").exists())
        with self.assertRaises(DatasetError):
            validate_dataset(self.output)

    def test_one_run_repeated_cannot_vote_twice_or_cross_goals(self):
        rows = [sample(1, episode=i) for i in range(1, 15)]
        rows.append(sample(2, context="mirm/mainline", signal="task_changed"))
        self.write(rows)
        self.assertEqual(learner.build([self.source])["rules"], 0)
        rows.append(sample(3, context="mirm/mainline", signal="level_up"))
        self.write(rows)
        self.assertEqual(learner.build([self.source], output=self.output)["rules"], 1)
        rule, = json.loads((self.output / "experience.json").read_bytes())["rules"]
        self.assertEqual((rule["context"], rule["runs"]), ("mirm/mainline", 2))

    def test_ties_reverse_and_cycles_do_not_train_a_loop(self):
        pairs = [("装备", "技能"), ("技能", "称号"), ("称号", "装备"),
                 ("武器", "防具"), ("防具", "武器"), ("外观", "坐骑"), ("外观", "时装")]
        rows = [sample(2 * i + k, a, b) for i, (a, b) in enumerate(pairs) for k in (1, 2)]
        result, evidence = learner.learn(rows)
        self.assertEqual(result["rules"], [])
        self.assertEqual({r["status"] for r in evidence}, {"no_majority", "reverse_evidence", "cycle"})
        result, _ = learner.learn(rows + [sample(15, "外观", "时装")])
        self.assertEqual(result["rules"], [dict(context="mirm/power", avoid="外观", prefer="时装", runs=3)])

    def test_matches_client_case_folding_and_keeps_best_supported_candidates(self):
        rows = [sample(1, "slotA", "skillB"), sample(2, "SLOTA", "Skillb"),
                sample(3, "装备", "技能"), sample(4, "装备", "技能"), sample(5, "装备", "技能")]
        self.assertEqual(learner.build([self.write(rows)])["rules"], 2)
        with patch.object(learner, "MAX_RULES", 1):
            summary = learner.build([self.source], output=self.output)
        self.assertEqual((summary["rules"], summary["withheld"]), (1, 1))
        audit = json.loads((self.output / "feedback_report.json").read_bytes())
        best, limited = audit["evidence"]
        self.assertEqual((best["avoid"], best["status"]), ("装备", "accepted"))
        self.assertEqual((limited["avoid"], limited["status"]), ("slota", "limit"))

    def test_strict_fields_order_and_autonomous_evidence(self):
        for fields in (dict(autonomous=False), dict(autonomous=1), dict(episode=0), dict(episode=True),
                       dict(run_id="not-a-run"), dict(context="mirm/sandbox"), dict(signal="task_changed"),
                       dict(context="mirm/mainline"), dict(signal="uncertain"), dict(approved=True),
                       dict(alternative="装备"), dict(alternative="1A"), dict(alternative="非法\n指令"),
                       dict(alternative="A"), dict(alternative="A" * 17), dict(failed="win+R"),
                       dict(observed_step=4), dict(alternative_step=0), dict(failed_step=4),
                       dict(observed_step=6.0), dict(action="A"), dict(analysis="private data")):
            with self.subTest(fields=fields), self.assertRaises(DatasetError):
                learner.build([self.write([sample(1, **fields)])], output=self.output)
            self.assertFalse(self.output.exists())

    def test_no_conflicting_labels_or_validation_leakage(self):
        with self.assertRaisesRegex(DatasetError, "冲突"):
            learner.build([self.write([sample(1), sample(1, alternative="称号")])])
        with self.assertRaisesRegex(DatasetError, "共用运行编号"):
            learner.build([self.write([sample(1)])], [self.write([sample(1, episode=2)], "留出.jsonl")])

    def test_reversed_holdout_is_disagreement_and_never_modifies_rules(self):
        inputs = [self.write([sample(1), sample(2)])]
        held_out = [self.write([sample(3, "技能", "装备")], "留出.jsonl")]
        report = learner.build(inputs, held_out)
        self.assertEqual(report["validation"], dict(pairs=1, matches=0, different=1, uncovered=0))
        self.assertEqual(report["sha256"], learner.build(inputs)["sha256"])
        with self.assertRaisesRegex(DatasetError, "反馈为空"):
            learner.build(inputs + [self.write([], "空.jsonl")])
        with self.assertRaises(DatasetError):
            learner.build([], held_out)

    def test_malformed_inputs_and_unsafe_file_rejected_before_output(self):
        for raw in (b"", b"\n", b"\xff", b'{"key":1,"key":2}\n', b'{"key":NaN}\n', b"x" * 4097):
            self.source.write_bytes(raw)
            with self.assertRaises(DatasetError):
                learner.build([self.source], output=self.output)
            self.assertFalse(self.output.exists())
        self.write([sample(1)])
        with self.assertRaises(DatasetError):
            learner.build([self.source], output=self.folder)
        with self.assertRaises(DatasetError):
            learner.build([self.source], output=learner.ROOT / "unsafe-test-output")
        os.link(self.source, self.folder / "copy")
        with self.assertRaises(DatasetError):
            learner.build([self.source], output=self.output)

    def test_publication_follows_audit_and_never_overwrites(self):
        self.write([sample(1), sample(2)])
        with patch.object(Path, "rename", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                learner.build([self.source], output=self.output)
        self.assertFalse((self.output / "experience.json").exists())
        with self.assertRaises(DatasetError):
            learner.build([self.source], output=self.output)

    def test_cli_runs_with_standard_library_and_does_not_echo_inputs(self):
        def invoke(*extra):
            return subprocess.run([sys.executable, "-S", "-B", "-X", "utf8", str(learner.__file__),
                                   "--input", str(self.source), *extra], cwd=self.folder,
                                  capture_output=True, timeout=15)
        self.write([sample(1), sample(2)])
        check = invoke("--check")
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertFalse(self.output.exists())
        build = invoke("--output", str(self.output))
        self.assertEqual(build.returncode, 0, build.stderr)
        self.assertEqual(json.loads(check.stdout), json.loads(build.stdout))
        self.write([sample(1, failed="private-instruction")])
        error = invoke("--check")
        self.assertEqual(error.returncode, 1)
        self.assertNotIn(b"private-instruction", error.stderr)


if __name__ == "__main__":
    unittest.main()
