"""Exercise the actual candidate service and health protocol without a GPU."""
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from sash.auto_trial import LiveTrial, MAX_IDLE
from sash.case_learning import CaseLearning, INDEX
from tests.test_case_learning import Request, TOKEN, VERSION
from tests.test_trial_metrics import metrics


class CandidateServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.marker = self.root / ".install-cache/train-1.json"
        self.marker.parent.mkdir()
        self.source = self.marker.with_name("trial-1.json")
        self.server = SimpleNamespace(should_exit=False)
        self.lock = threading.Lock()
        self.candidate = "full-sha256-v1:" + "9"*64
        self.details = dict(cycle_id="1"*32, dataset_id="2"*64, job="test_0123",
                            model_version=VERSION, candidate_version=self.candidate,
                            proof=sha256(TOKEN.encode()).hexdigest(), baseline=metrics())
        self.source.write_text(json.dumps(self.details))
        self.run_id = "a"*32
        self.env = {"LUMINE_TRAIN_REQUEST":str(self.marker), "LUMINE_TRIAL":"1",
                    "LUMINE_AUTO_TRIAL":str(self.source), "LUMINE_DATA_DIR":str(self.root)}

    def launch(self):
        with patch.dict(os.environ, self.env):
            return CaseLearning.managed("127.0.0.1", self.root, self.candidate, self.server, self.lock)

    def play(self, trial, n=60):
        for i in range(n):
            req = Request({})
            req.headers[INDEX] = str(i)
            index = trial.start_turn(req, (None, self.run_id, "1"))
            trial.remember(index)

    async def test_owner_and_server_fingerprint_and_same_run_required(self):
        trial = self.launch()
        self.assertIsInstance(trial, LiveTrial)
        self.assertNotIn(self.details["proof"], json.dumps(trial.info()))
        self.assertEqual(trial.info()["previous"]["status"], "trial")
        with self.assertRaises(HTTPException):
            trial.authorize(Request({}, "e"*64))
        with self.assertRaises(HTTPException):
            await trial.receive(Request({}))
        self.play(trial, 1)
        bad = Request({})
        bad.headers[INDEX] = "1"
        with self.assertRaises(HTTPException):
            trial.start_turn(bad, (None, "b"*32, "1"))
        with self.assertRaises(HTTPException):
            await trial.finish(Request(dict(trial.public, run_id=self.run_id, job="other", metrics=metrics())))
        self.assertFalse(self.marker.exists())
        self.candidate = VERSION
        with self.assertRaises(ValueError):
            self.launch()

    async def test_trial_needs_improvement_and_observations_no_client_verdict(self):
        for count, score, yes in ((60, metrics(bad=1), True), (60, metrics(), False),
                                  (60, metrics(unsafe=1), False), (1, metrics(bad=1), False),
                                  (1, None, False)):
            self.server.should_exit = False
            trial = self.launch()
            self.play(trial, count)
            body = dict(trial.public, run_id=self.run_id, metrics=score)
            with self.assertRaises(HTTPException):
                await trial.finish(Request(dict(body, promote=True)))
            decision = await trial.finish(Request(body))
            self.assertIs(decision["promote"], yes)
            self.assertTrue(self.server.should_exit)
            marker = json.loads(self.marker.read_text("utf8"))
            self.assertEqual(marker["promote"], yes)
            if yes:
                self.assertEqual(marker["metrics"], score)
            with self.assertRaises(HTTPException):
                await trial.finish(Request(body))
            self.marker.unlink()

    async def test_lost_client_reverts_and_never_trains(self):
        trial = self.launch()
        trial.touched -= MAX_IDLE + 1
        trial.expire()
        self.assertTrue(self.server.should_exit)
        self.assertFalse(json.loads(self.marker.read_bytes())["promote"])

    async def test_reset_authorization_is_checked_and_slot_released(self):
        from tests.test_server_endpoints import EndpointTests
        ns, *_ = EndpointTests()._build_http_env()
        ns.update(_case_learning=self.launch(), _request_slot_lock=self.lock)
        ns["_version_info"] = {"model_version": self.candidate}
        req = Request({})
        req.headers["x-lumine-expected-service"] = "base." + self.candidate
        with self.assertRaises(HTTPException) as wrong_role:
            await ns["reset"](req)
        self.assertEqual(wrong_role.exception.status_code, 412)
        with self.assertRaises(HTTPException):
            await ns["reset"](Request({}, "0"*64))
        self.assertFalse(self.lock.locked())
        req.headers["x-lumine-expected-service"] = "trial." + self.candidate
        self.assertEqual((await ns["reset"](req))["status"], "ok")
        ns["_case_learning"] = None
        with self.assertRaises(HTTPException):
            await ns["reset"](req)

    async def test_promoted_version_exposes_same_job_after_restart(self):
        (self.root / "last-training.json").write_text(json.dumps(dict(self.details, status="promoted")))
        after = CaseLearning(self.root, self.marker, self.root, self.candidate, self.server, self.lock)
        info = after.info()
        self.assertEqual(info["previous"]["cycle_id"], self.details["cycle_id"])
        self.assertEqual(info["previous"]["status"], "promoted")
        self.assertNotIn(TOKEN, json.dumps(info))
        self.assertNotIn("proof", json.dumps(info))

    async def test_finished_round_pins_proof_and_sample_count_while_queued(self):
        guard = CaseLearning(self.root, self.marker, self.root, VERSION, self.server, self.lock)
        guard.key, guard.run = TOKEN, self.run_id
        guard.observations = 60
        guard.accepted = True
        body = dict(run_id=self.run_id, cycle_id=self.details["cycle_id"], baseline=metrics())
        with patch("sash.case_learning.IDLE_SECONDS", 0), patch("sash.case_learning._disk_ready",return_value=True), \
                patch("tools.self_training.status",return_value=dict(ready=True, dataset_id=self.details["dataset_id"],
                  runs=3, train=24, validation=6, new_train=24, samples=30, reason="")):
            state = await guard.receive(Request(body), finish=True)
            self.assertTrue(state["scheduled"])
            await asyncio.sleep(.01)
        marker = json.loads(self.marker.read_bytes())
        self.assertEqual(marker["proof"], self.details["proof"])
        self.assertEqual(marker["baseline"], metrics())
        self.assertTrue(guard.closing)
        self.assertNotIn(TOKEN, self.marker.read_text())

    async def test_unusable_baselines_store_samples_without_interrupting_inference(self):
        guard = CaseLearning(self.root, self.marker, self.root, VERSION, self.server, self.lock)
        guard.key, guard.run = TOKEN, self.run_id
        state = dict(ready=True, dataset_id=self.details["dataset_id"], runs=3, train=24,
                     validation=6, new_train=24, samples=30, reason="")
        with patch("tools.self_training.status", return_value=state), \
                patch("sash.case_learning._disk_ready", return_value=True):
            for seen, score in ((60, metrics(invalid=1)), (60, metrics(unsafe=1)),
                                (60, metrics(verified=1)), (63, metrics()), (60, {})):
                guard.accepted, guard.observations = True, seen
                body = dict(run_id=self.run_id, cycle_id=self.details["cycle_id"], baseline=score)
                result = await guard.receive(Request(body), finish=True)
                self.assertEqual(result["samples"], 30)
                self.assertFalse(result["scheduled"])
                self.assertIn("主线", result["reason"])
                self.assertFalse(guard.info()["queued"])
                self.assertFalse(self.server.should_exit)
                self.assertFalse(self.marker.exists())
                guard.interrupt()
