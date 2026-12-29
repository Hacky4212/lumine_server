"""One bounded, client-owned live trial. A decision is valid only for this process."""
import asyncio
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import secrets
import time

from fastapi import HTTPException
from sash import config
from sash.case_learning import KEY, INDEX, _local
from tools.validate_dataset import read_object

LOG = logging.getLogger(__name__)
MAX_IDLE = 300
MAX_DURATION = 7200


class LiveTrial:
    trial = True

    @classmethod
    def managed(cls, host, data, marker, version, server, slot):
        if not (host == "127.0.0.1" and data and marker and config.get_bool("LUMINE_TRIAL", False)):
            raise RuntimeError("Invalid mainline trial launch")
        path = Path(config.get_str("LUMINE_AUTO_TRIAL"))
        dest = Path(marker)
        if (dest.parent != Path(data).resolve() / ".install-cache"
                or not re.fullmatch(r"train-[0-9]+\.json", dest.name)
                or path != dest.with_name(dest.name.replace("train-", "trial-"))
                or path.is_symlink() or not path.is_file() or path.stat().st_size > 12288
                or dest.is_symlink() or dest.exists()):
            raise RuntimeError("Invalid trial receipt")
        fields = read_object(path.read_bytes())
        return cls(fields, dest, version, server, slot)

    def __init__(self, data, marker, version, server, slot):
        from tools.trial_metrics import eligible
        if (not re.fullmatch(r"full-sha256-v1:[0-9a-f]{64}", version)
                or data["candidate_version"] != version or data["model_version"] == version
                or not re.fullmatch("[a-f0-9]{32}", data["cycle_id"])
                or not re.fullmatch("[a-f0-9]{64}", data["proof"])
                or not re.fullmatch("[a-f0-9]{64}", data["dataset_id"])
                or not re.fullmatch("[a-zA-Z0-9_-]{1,96}", data["job"])
                or not eligible(data["baseline"])):
            raise ValueError("Unverified trial identity or baseline")
        self.marker, self.server, self.slot = marker, server, slot
        self.public = {k: data[k] for k in ("cycle_id", "candidate_version", "job", "dataset_id")}
        self.baseline, self.proof = data["baseline"], data["proof"]
        self.run = None
        self.observations = 0
        self.started = self.touched = time.monotonic()
        self.closing = False
        self.last_index = -1
        self.invalid = False

    def info(self):
        return dict(protocol=1, cycles=1, trial=True, queued=False,
                    previous=dict(self.public, status="trial"))

    def authorize(self, request):
        token = request.headers.get(KEY, "") if request is not None else ""
        if (not re.fullmatch("[a-f0-9]{64}", token) or not _local(request)
                or not secrets.compare_digest(sha256(token.encode()).hexdigest(), self.proof)):
            raise HTTPException(403, "Candidate reserved for the originating mainline session")
        if self.closing:
            raise HTTPException(503, "Trial completed")

    def interrupt(self):
        # Reset is allowed only for the owning client. Never switch to a different run.
        self.touched = time.monotonic()

    def start_turn(self, request, trace):
        self.authorize(request)
        index = request.headers.get(INDEX, "")
        if (not trace or not re.fullmatch(r"[0-9]{1,10}", index)
                or self.run is not None and trace[1] != self.run):
            raise HTTPException(403, "Unknown candidate run")
        self.run = trace[1]
        self.touched = time.monotonic()
        return int(index)

    def remember(self, index, *_):
        if index <= self.last_index:
            self.invalid = True
        self.last_index = index
        self.observations += 1
        self.touched = time.monotonic()

    async def receive(self, request, *, finish=False):
        raise HTTPException(409, "Training is disabled during live verification")

    def complete(self, promote, reason, metrics=None):
        if self.closing:
            raise HTTPException(409, "Already decided")
        self.closing = True
        result = dict(self.public, promote=bool(promote), reason=reason[:256])
        try:
            with self.marker.open("x", encoding="utf-8") as f:
                json.dump(dict(result, metrics=metrics), f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
        finally:
            # An absent or incomplete result is a rejection at the launcher.
            self.server.should_exit = True
        return result

    async def finish(self, request):
        from tools.trial_metrics import decide, validate
        self.authorize(request)
        raw = bytearray()
        async for part in request.stream():
            if len(part) + len(raw) > 6144:
                raise HTTPException(413, "Trial report too large")
            raw.extend(part)
        try:
            body = read_object(raw)
            if (set(body) != {"cycle_id", "job", "dataset_id", "candidate_version", "run_id", "metrics"}
                    or any(body[k] != v for k, v in self.public.items())):
                raise ValueError("wrong trial")
        except (TypeError, ValueError, RecursionError) as exc:
            raise HTTPException(422, "Wrong trial") from exc
        metrics = body["metrics"]
        if metrics is None:
            return self.complete(False, "验收中断，恢复原模型")
        if self.slot.locked():
            raise HTTPException(409, "Last inference still active")
        if not self.run or body["run_id"] != self.run:
            raise HTTPException(403, "Unbound trial")
        if (self.invalid or not validate(metrics) or
                not 0 <= self.observations - metrics["observations"] <= 2):
            return self.complete(False, "验收记录与本次推理不一致")
        promote, reason = decide(self.baseline, metrics)
        LOG.info("Mainline trial %s: %s", self.public["job"], reason)
        return self.complete(promote, reason, metrics)

    def expire(self):
        now = time.monotonic()
        if not self.closing and (now - self.touched >= MAX_IDLE or now - self.started >= MAX_DURATION):
            self.complete(False, "验收超时或客户端已离开，恢复原模型")

    async def serve(self):
        async def timeout():
            while not self.server.should_exit:
                await asyncio.sleep(5)
                self.expire()
        watchdog = asyncio.create_task(timeout())
        try:
            await self.server.serve()
        finally:
            watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)
