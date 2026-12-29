"""The promotion gate sees counts and a settings digest, never game images or model prose."""
import unittest

from tools.trial_metrics import decide, eligible, validate


def metrics(*, bad=5, **overrides):
    scores = dict(schema="lumine2.live.v1", context="a"*64, observations=60, invalid=0,
                  unsafe=0, changes=5, verified=4, phases=dict(
                      quest=dict(frames=30, attempts=16, inputs=10, bad=bad),
                      moving=dict(frames=20, attempts=4, inputs=0, bad=2),
                      combat=dict(frames=10, attempts=7, inputs=5, bad=0),
                      other=dict(frames=0, attempts=0, inputs=0, bad=0)))
    return dict(scores, **overrides)


class TrialMetricsTests(unittest.TestCase):
    def test_evidence_is_required_on_both_sides(self):
        self.assertTrue(eligible(metrics()))
        self.assertTrue(decide(metrics(), metrics(bad=1))[0])
        for field, value in (("changes", 1), ("verified", 1), ("unsafe", 1), ("invalid", 1)):
            row = metrics(**{field: value})
            self.assertFalse(eligible(row), field)
            self.assertFalse(decide(row, metrics(bad=1))[0], field)
            self.assertFalse(decide(metrics(bad=9), row)[0], field)
        self.assertFalse(decide(metrics(), metrics(bad=1, context="b"*64))[0])

    def test_bogus_counts_and_unsolicited_data_are_rejected(self):
        for field, value in (("schema", "v2"), ("phases", 3), ("observations", 61),
                             ("changes", 32), ("verified", 18), ("unsafe", False), ("text", "go"),
                             ("context", "raw game text"), ("invalid", -1), ("verified", float("nan"))):
            self.assertFalse(validate(metrics(**{field: value})), field)
        for field, value in (("attempts", 31), ("inputs", True), ("bad", 17), ("other", 1)):
            row = metrics()
            row["phases"]["quest"][field] = value
            self.assertFalse(validate(row))
        for broken in (None, [], {}, "bad", metrics(phases={"quest":None})):
            self.assertFalse(decide(broken, metrics())[0])
            self.assertFalse(decide(metrics(), broken)[0])

    def test_no_automatic_win_for_smaller_round_or_fewer_inputs(self):
        baseline = metrics()
        trial = metrics(bad=3, observations=45)
        trial["phases"]["quest"].update(frames=15)
        self.assertFalse(decide(baseline, trial)[0])
        trial = metrics(bad=0)
        trial["phases"]["quest"].update(inputs=0, attempts=0)
        self.assertFalse(eligible(trial))
        trial = metrics(bad=0, observations=90)
        trial["phases"]["quest"].update(frames=60)
        self.assertFalse(decide(baseline, trial)[0])

    def test_gain_must_not_hide_a_regression_or_unseen_phase(self):
        baseline = metrics()
        trial = metrics(bad=0)
        trial["phases"]["moving"]["bad"] += 1
        self.assertFalse(decide(baseline, trial)[0])
        trial = metrics(bad=0, observations=70)
        trial["phases"]["other"].update(frames=10, attempts=5, bad=2)
        self.assertFalse(decide(baseline, trial)[0])
        self.assertFalse(decide(baseline, metrics(bad=0, verified=3))[0])
        self.assertFalse(decide(baseline, metrics(bad=0, changes=4))[0])

    def test_fewer_quest_frames_cannot_hide_fewer_real_results(self):
        for key, reduced in (("changes", 3), ("verified", 2)):
            trial = metrics(bad=0, observations=45, **{key: reduced})
            trial["phases"]["quest"].update(frames=15, attempts=10, inputs=5)
            self.assertTrue(eligible(trial))
            self.assertFalse(decide(metrics(), trial)[0], key)

    def test_waiting_cannot_improve_a_score(self):
        trial = metrics(observations=80, bad=0)
        trial["phases"]["moving"]["frames"] = 40
        self.assertFalse(decide(metrics(), trial)[0])
        # Even at the same total exposure, reclassifying observations cannot
        # create a gain with unchanged counts of successes and mistakes.
        trial = metrics(bad=0)
        trial["phases"]["quest"]["frames"] = 20
        trial["phases"]["other"]["frames"] = 10
        self.assertFalse(decide(metrics(bad=0), trial)[0])
        trial = metrics()
        trial["phases"]["moving"]["frames"] = 30
        trial["phases"]["combat"].update(frames=0, inputs=0, attempts=0)
        baseline = metrics()
        for row in (baseline, trial):
            row["phases"]["moving"]["bad"] = 4
        self.assertFalse(decide(baseline, trial)[0])

    def test_ties_and_one_event_swings_keep_the_original(self):
        baseline = metrics()
        for trial in (metrics(), metrics(bad=4), metrics(verified=5)):
            self.assertFalse(decide(baseline, trial)[0])
        self.assertTrue(decide(baseline, metrics(verified=6))[0])
