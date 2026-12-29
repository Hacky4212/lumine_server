"""Run real local HTTP handlers and an isolated corpus without GPU resources."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import os
import threading

from fastapi import HTTPException
from sash.case_learning import CaseLearning, KEY, INDEX
from tests.test_self_training import batch, sample, VERSION
from tools import train_after_case

TOKEN = "f"*64


class Request:
    def __init__(self, data, key=TOKEN):
        self.client = SimpleNamespace(host="127.0.0.1")
        self.headers = {KEY: key, "content-type": "application/json"}
        self.raw = json.dumps(data).encode() if not isinstance(data, bytes) else data

    async def stream(self):
        yield self.raw[:100]
        yield self.raw[100:]


def observation(data, after=False):
    image = data["after_jpeg" if after else "before_jpeg"]
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": "data:image/jpeg;base64," + image},
        {"type": "text", "text": data["frame_text"]}]}


class CaseUploads(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name).resolve()
        self.marker = self.data / ".install-cache/train-11.json"
        self.marker.parent.mkdir()
        self.base = self.data / "base"
        self.base.mkdir()
        (self.base / "model.safetensors").write_bytes(b"x")
        self.server = SimpleNamespace(should_exit=False)
        self.lock = threading.Lock()
        self.root = self.data / "self-training"
        self.guard = CaseLearning(self.root, self.marker, self.base, VERSION, self.server, self.lock)
        self.batch = batch(3, [sample(53)])
        self.finish = dict(run_id=self.batch["run_id"])
        self.turns(self.batch)

    def turns(self, b):
        for item in b["samples"]:
            req = Request({})
            for followup in (False, True):
                req.headers[INDEX] = str(item["observation_index"] + int(followup))
                idx = self.guard.start_turn(req, ("", b["run_id"], "1"))
                self.guard.remember(idx, 1, {"content": item["system_prompt"]},
                                    observation(item, followup), item["action"])

    async def test_http_link_matches_case_inputs_outputs_and_followup(self):
        from tests.test_server_endpoints import EndpointTests
        from tests.test_decode_guard import FakeRequest
        ns, _, _, _ = EndpointTests()._build_http_env()
        ns["_case_learning"] = self.guard
        ns["_request_slot_lock"] = self.lock
        self.guard.frames.clear()
        item = self.batch["samples"][0]
        ns["_handle_chat"] = lambda *a, **k: (item["action"], EndpointTests._fake_handle(*a, **k)[1])
        for i in range(2):
            req = FakeRequest({"messages": [{"role": "system", "content": item["system_prompt"]},
                                            observation(item, i)]})
            req.client = SimpleNamespace(host="127.0.0.1")
            req.headers = {KEY: TOKEN, INDEX: str(53+i),
                           "x-evaluation-case-trace": self.batch["run_id"] + ".1"}
            response = await ns["chat_completions"](req)
            self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.guard.frames), 2)
        with self.lock:
            req.headers = {}
            with self.assertRaises(HTTPException) as busy:
                await ns["chat_completions"](req)
            self.assertEqual(busy.exception.status_code, 409)
        self.assertEqual(len(self.guard.frames), 2)
        self.assertEqual((await ns["case_batch"](Request(self.batch)))["accepted"], 1)
        self.assertEqual((await ns["case_batch"](Request(self.batch)))["accepted"], 0)
        self.assertFalse((await ns["finish_case_learning"](Request(self.finish)))["scheduled"])
        self.assertFalse(self.server.should_exit)
        self.assertFalse(self.marker.exists())
        state = self.guard.info()["counts"]
        self.assertEqual((state["runs"], state["samples"], state["train"]), (1, 1, 1))
        restored = CaseLearning(self.root, self.marker, self.base, VERSION, self.server, self.lock)
        self.assertEqual(restored.info()["counts"], state)
        self.assertNotIn(self.batch["run_id"], json.dumps(restored.info()))

    async def test_unverified_data_does_not_open_the_corpus(self):
        req = Request(self.batch)
        req.client.host = "192.0.2.4"
        bad = [req, Request(self.batch, "a"*64), Request(b"x"*4194305),
               Request(b'{"samples":[],"samples":[]}')]
        for k, v in (("frame_text","unseen"), ("system_prompt","other"), ("action","bad"),
                     ("before_jpeg","not an observation"), ("after_jpeg","other"),
                     ("case_step", 2), ("observation_index", 54)):
            bad.append(Request(dict(self.batch, samples=[dict(self.batch["samples"][0], **{k:v})])))
        for request in bad:
            with self.assertRaises(HTTPException):
                await self.guard.receive(request)
        with self.assertRaises(HTTPException):
            await self.guard.receive(Request(self.finish), finish=True)
        self.assertFalse(self.root.exists())

    async def test_idle_handoff_and_cancellation(self):
        from tools.self_training import accept_batch
        for run in (1,2):
            for start in (0,8):
                accept_batch(batch(run, [sample(run*16+i) for i in range(start,min(start+8,14))]),
                             self.root, VERSION)
        # Two extra images go to the independent holdout run.
        b = batch(3, [sample(i) for i in (53,55,57)])
        for cancel in (True, False):
            self.turns(b)
            await self.guard.receive(Request(b))
            with patch("sash.case_learning.IDLE_SECONDS", 0):
                info = await self.guard.receive(Request(self.finish), finish=True)
                self.assertTrue(info["scheduled"])
                if cancel:
                    self.guard.interrupt()
                await asyncio.sleep(.005)
                self.assertEqual(self.marker.exists(), not cancel)
                self.assertEqual(self.server.should_exit, not cancel)
        self.assertEqual(json.loads(self.marker.read_bytes())["dataset_id"], info["dataset_id"])
        with self.assertRaises(HTTPException):
            self.guard.interrupt()

    async def test_worker_does_not_change_launch_settings_on_failure(self):
        self.root.mkdir()
        self.marker.write_text(json.dumps(dict(dataset_id="5"*64, model_version=VERSION)))
        with patch("subprocess.run", side_effect=RuntimeError("training failed")), self.assertRaises(RuntimeError):
            train_after_case.run_job(self.data, self.marker, self.base)
        self.assertFalse(self.marker.exists())
        self.assertEqual(json.loads((self.root/"last-training.json").read_bytes())["status"], "failed")
        self.assertFalse((self.marker.parent/"launch.env").exists())

    async def test_unmanaged_or_trial_server_cannot_request_training(self):
        def managed(host):
            return CaseLearning.managed(host, self.base, VERSION, self.server, self.lock)
        with patch.dict(os.environ, {"LUMINE_TRAIN_REQUEST": str(self.marker),
                                    "LUMINE_DATA_DIR": str(self.data)}, clear=True):
            self.assertIsNone(managed("0.0.0.0"))
            self.assertIsNotNone(managed("127.0.0.1"))
            os.environ["LUMINE_TRIAL"]="1"
            self.assertIsNone(managed("127.0.0.1"))
