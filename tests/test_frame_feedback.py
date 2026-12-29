"""Exercise the evaluation endpoint and history logic without weights or GPU imports."""
import ast
import asyncio
from collections import defaultdict
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import threading
import time
import traceback
import unittest
from unittest.mock import AsyncMock, Mock
import uuid

from sash.protocol.reasoning_history import ReasoningHistory


class FrameFeedbackTests(unittest.TestCase):
    def setUp(self):
        # Load the actual route, reset and cache alignment functions, as in
        # test_sampling_cli. The image is already decoded when the route calls
        # _prepare_chat, so this does not require an image decoder.
        path = Path(__file__).resolve().parents[1] / "sash/server.py"
        names = {"_prepare_chat", "_turn_diagnostics", "_do_reset", "chat_completions",
                 "_record_history", "_reasoning_messages"}
        funcs = [n for n in ast.parse(path.read_text("utf-8")).body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
        for fn in funcs:
            fn.decorator_list = []

        state = SimpleNamespace(history=[], turn_kv_counts=[], req=SimpleNamespace(pos=1, rope_pos=1),
                                reasoning_context=None, context_initialized=False, system_prompt=None,
                                system_prefix=0, total_turns=0, episode_turns=0, steps_since_thinking=0)

        def reset():
            state.history.clear()
            state.turn_kv_counts.clear()
            state.context_initialized = False
            state.reasoning_context = None

        def decode(user):
            return dict(source_content=user["content"], raw=b"frame", is_jpeg=True, image_wh=(80, 40))

        def handle(messages, *args, **kwargs):
            if self.cache_only:
                ns["_do_reset"](source="stateless")
            prefill, _, _, _, cold = ns["_prepare_chat"](ns["_reasoning_messages"](messages))
            self.prefills.append(prefill)
            state.context_initialized = True
            state.turn_kv_counts.append(1)
            state.episode_turns += 1
            return "ok", defaultdict(int, cold_start=cold, image_wh=(80, 40),
                                     kv_before=1, pos_before=1, n_cached=1)

        state.reset = reset
        self.cache_only = False
        self.prefills = []
        self.events = []
        self.ns = ns = dict(
            globals(), Request=object, Req=lambda: SimpleNamespace(pos=0, rope_pos=0),
            JSONResponse=lambda obj, background: SimpleNamespace(body=json.dumps(obj).encode(), headers={}),
            _state=state, _executor=Mock(), _emit=self.events.append, config=Mock(get_int=lambda _: 0),
            _case_learning=None,
            _request_slot_lock=threading.Lock(), _inference_lock=threading.Lock(), _predecoded_tls=threading.local(),
            _drain_pending_context_compact_locked=lambda: None, _case_trace=lambda _: None,
            _predecode_user_image_maybe_async=AsyncMock(side_effect=decode), _handle_chat=handle,
            _parse_user_content=lambda _: ("", (b"frame", True)),
            _measure_system_prefix=lambda _: 1, _async_context_compact_enabled=lambda: False,
            _advance_context_window=lambda: False, parse_action_only=lambda _: False,
            _reasoning=True, _reasoning_history_rounds=5, MODEL_PATH="model", HTTPException=RuntimeError)
        exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), ns)

    def request(self, goal, text=None):
        content = [{"type": "image_url", "image_url": "frame"}]
        if text:
            content.append({"type": "text", "text": text})
        messages = [{"role": "system", "content": goal}, {"role": "user", "content": content}]
        request = SimpleNamespace(headers={}, body=AsyncMock(return_value=json.dumps({"messages": messages}).encode()))
        response = asyncio.run(self.ns["chat_completions"](request))
        return json.loads(response.headers["X-Evaluation-Timing"])

    def test_frame_text_keeps_warm_history_and_never_appears_in_diagnostics(self):
        self.assertTrue(self.request("goal")["cold_start"])
        report = self.request("goal", "private input notice")
        self.assertTrue(report["has_frame_text"])
        self.assertFalse(report["cold_start"])
        self.assertEqual(report["context_reset_sources"], [])
        self.assertEqual(len(self.prefills[-1]), 1)
        self.assertEqual(self.prefills[-1][-1]["content"][-1]["text"], "private input notice")
        self.assertEqual(len(self.ns["_state"].history), 4)
        self.assertNotIn("private input notice", str([report, self.events]))
        self.assertFalse(self.request("goal")["has_frame_text"])

    def test_reset_reason_is_request_local_and_cache_only_flush_is_distinct(self):
        self.request("first")
        changed = self.request("second", "feedback")
        self.assertEqual(changed["context_reset_sources"], ["system_prompt_changed"])
        self.assertEqual(self.events[-1]["context_reset_sources"], ["system_prompt_changed"])
        self.assertTrue(changed["cold_start"])
        self.assertEqual(len(self.ns["_state"].history), 2)
        self.assertEqual(self.request("second")["context_reset_sources"], [])
        self.cache_only = True
        refreshed = self.request("second")
        self.assertEqual(refreshed["cache_flush_sources"], ["stateless"])
        self.assertEqual(refreshed["context_reset_sources"], [])
        self.assertEqual(len(self.ns["_state"].history), 6)
