"""Local case receipts and an idle-only transition to the single-GPU training worker."""
import asyncio
from collections import OrderedDict
from hashlib import sha256
from ipaddress import ip_address
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil

from fastapi import HTTPException
from sash import config
from sash.protocol.action_validation import parse_output

MAX_WIRE = 4 * 1024 * 1024
IDLE_SECONDS = 30
KEY = "x-lumine-learning-id"
INDEX = "x-lumine-observation-index"
LOG = logging.getLogger(__name__)


def _digest(text):
    return sha256(text.encode("utf8")).digest()


def _local(request):
    peer = getattr(request, "client", None)
    try:
        return bool(peer and ip_address(peer.host).is_loopback and "origin" not in request.headers)
    except (AttributeError, ValueError):
        return False


def _receipt(step, system, current, reply):
    parts = current["content"]
    if len(parts) not in (1, 2) or parts[0]["type"] != "image_url":
        raise ValueError("unexpected turn")
    url = parts[0]["image_url"]
    if isinstance(url, dict):
        url = url["url"]
    prefix = "data:image/jpeg;base64,"
    if not url.startswith(prefix):
        raise ValueError("not a case image")
    text = parts[1]["text"] if len(parts) == 2 else ""
    _, slices = parse_output(reply)
    return (step, _digest(url[len(prefix):]), _digest(system["content"]), _digest(text), slices)


def _disk_ready(base, root):
    size = sum(p.stat().st_size for p in base.glob("*.safetensors"))
    return bool(size and shutil.disk_usage(root).free >= size + 2 * 1024**3)


class CaseLearning:
    """One serving process handles a single gameplay stream. Never save raw turns here."""
    trial = False

    def __init__(self, root, marker, base, version, server, slot):
        self.root, self.marker = Path(root), Path(marker)
        self.base, self.version = Path(base), version
        self.server, self.slot = server, slot
        self.key = self.run = None
        self.frames = OrderedDict()
        self.observations = 0
        self.pending = None
        self.closing = self.writing = False
        self.generation = 0
        self.accepted = False
        self.previous = {}
        self.counts = {}
        try:
            from tools.self_training import status
            self._set_counts(status(self.root, self.version))
        except Exception:
            LOG.warning("Could not read training counts, keeping inference available.", exc_info=True)
        previous = self.root / "last-training.json"
        try:
            if previous.is_file() and not previous.is_symlink() and previous.stat().st_size < 4096:
                record = json.loads(previous.read_text("utf8"))
                if (record["model_version"] == version or
                        record.get("status") == "promoted" and record.get("candidate_version") == version):
                    fields = ("job", "status", "dataset_id", "cycle_id", "candidate_version", "reason")
                    self.previous = {k: record[k] for k in fields if k in record}
        except (ValueError, TypeError, OSError, KeyError):
            LOG.warning("Could not read last training result")

    def _set_counts(self, state):
        self.counts = {k: state[k] for k in ("runs", "samples", "train", "validation", "new_train", "reason")}

    def info(self):
        return dict(protocol=1, cycles=1, queued=self.pending is not None, previous=self.previous,
                    counts=dict(self.counts))

    @classmethod
    def managed(cls, host, base, version, server, slot):
        marker = config.get_str("LUMINE_TRAIN_REQUEST")
        data = config.get_str("LUMINE_DATA_DIR")
        if config.get_str("LUMINE_AUTO_TRIAL"):
            from sash.auto_trial import LiveTrial
            return LiveTrial.managed(host, data, marker, version, server, slot)
        if (host != "127.0.0.1" or not marker or not data or config.get_bool("LUMINE_TRIAL", False)
                or not re.fullmatch(r"(?:full|sampled)-sha256-v1:[a-f0-9]{64}", version or "")):
            return None
        folder = Path(data).resolve()
        path = Path(marker)
        root = folder / "self-training"
        if (not folder.is_absolute() or path.parent != folder / ".install-cache"
                or not re.fullmatch(r"train-[0-9]+\.json", path.name)
                or path.exists() or path.is_symlink() or root.is_symlink()):
            return None
        return cls(root, path, base, version, server, slot)

    def interrupt(self):
        if self.closing:
            raise HTTPException(503, "Releasing the GPU for offline training")
        self.generation += 1
        if self.pending:
            self.pending.cancel()
            self.pending = None
            LOG.info("New inference activity, keeping the active model online.")
        self.accepted = False

    def start_turn(self, request, trace):
        self.interrupt()
        token = request.headers.get(KEY, "")
        if not (trace and re.fullmatch("[0-9a-f]{64}", token) and _local(request)):
            self.run = self.key = None
            self.frames.clear()
            return None
        if (trace[1], token) != (self.run, self.key):
            self.frames.clear()
            self.observations = 0
            self.run, self.key = trace[1], token
        index = request.headers.get(INDEX, "")
        return int(index) if re.fullmatch(r"[0-9]{1,10}", index) else None

    def remember(self, index, step, system, current, reply):
        if index is None:
            return
        self.observations += 1
        try:
            self.frames[index] = _receipt(step, system, current, reply)
            if len(self.frames) > 32768:
                self.frames.popitem(last=False)
        except (TypeError, KeyError, ValueError, IndexError, AttributeError):
            self.frames.pop(index, None)  # Missing evidence never breaks gameplay.

    def verify(self, batch):
        if batch.get("run_id") != self.run or batch.get("model_version") != self.version:
            raise ValueError("unknown case or model")
        samples = batch["samples"]
        if not isinstance(samples, list) or not 1 <= len(samples) <= 8:
            raise ValueError("bad sample count")
        # The after-image must also come from a later real inference in this step.
        followups = {(_digest(s["after_jpeg"]), s["case_step"]): -1 for s in samples}
        for i, entry in self.frames.items():
            pair = (entry[1], entry[0])
            if pair in followups:
                followups[pair] = max(i, followups[pair])
        for sample in samples:
            i = sample["observation_index"]
            step = sample["case_step"]
            expected = (step, _digest(sample["before_jpeg"]), _digest(sample["system_prompt"]),
                        _digest(sample["frame_text"]), parse_output(sample["action"])[1])
            if (expected != self.frames.get(i)
                    or followups[_digest(sample["after_jpeg"]), step] <= i):
                raise ValueError("case inference mismatch")

    def _drain(self, generation, dataset, cycle=None):
        self.pending = None
        if (generation != self.generation or self.slot.locked() or self.writing
                or self.server.should_exit or self.closing):
            return
        try:
            if not _disk_ready(self.base, self.root):
                LOG.warning("Skipping training, disk space is low.")
                return
            with self.marker.open("x", encoding="utf8") as out:
                json.dump(dict(dataset_id=dataset, model_version=self.version, **(cycle or {})), out,
                          ensure_ascii=False, allow_nan=False)
                out.flush()
                os.fsync(out.fileno())
        except OSError:
            LOG.exception("Could not queue offline training, leaving inference active.")
            return
        self.closing = True
        self.server.should_exit = True

    async def receive(self, request, *, finish=False):
        token = request.headers.get(KEY, "")
        if (not _local(request) or not self.key or not re.fullmatch("[0-9a-f]{64}", token)
                or not secrets.compare_digest(token, self.key)):
            raise HTTPException(403, "Not the current local evaluation")
        if self.closing or self.slot.locked() or self.writing or self.pending:
            raise HTTPException(409, "Evaluation or upload still active")
        gen = self.generation
        if request.headers.get("content-type") != "application/json":
            raise HTTPException(415, "Expected JSON")
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > (6144 if finish else MAX_WIRE):
                raise HTTPException(413, "Batch too large")
            raw.extend(chunk)
        if self.slot.locked() or self.writing or self.pending or gen != self.generation:
            raise HTTPException(409, "Evaluation changed")
        self.writing = True
        try:
            from tools.self_training import accept_batch, status
            from tools.validate_dataset import read_object
            batch = read_object(raw)
            if not isinstance(batch, dict) or batch.get("run_id") != self.run:
                raise ValueError("unknown case")
            cycle = None
            baseline_issue = ""
            if finish:
                if not self.accepted:
                    raise ValueError("submit a verified batch before finalization")
                if set(batch) == {"run_id", "cycle_id", "baseline"}:
                    from tools.trial_metrics import ineligible_reason
                    identifier, metrics = batch["cycle_id"], batch["baseline"]
                    if not re.fullmatch("[a-f0-9]{32}", identifier):
                        raise ValueError("unknown mainline cycle")
                    baseline_issue = ineligible_reason(metrics)
                    if not baseline_issue and not 0 <= self.observations - metrics["observations"] <= 2:
                        baseline_issue = "实机记录与服务端推理次数不符"
                    if not baseline_issue:
                        cycle = dict(cycle_id=identifier, baseline=metrics, proof=sha256(token.encode()).hexdigest())
                elif set(batch) != {"run_id"}:
                    raise ValueError("invalid finish request")
                state = await asyncio.to_thread(status, self.root, self.version)
            else:
                self.verify(batch)
                state = await asyncio.to_thread(accept_batch, batch, self.root, self.version)
            self._set_counts(state)
            if self.slot.locked() or gen != self.generation:
                raise HTTPException(409, "New inference took priority")
            if not finish:
                self.accepted = True
                return state
            self.accepted = False
            result = dict(state, scheduled=False)
            if state["ready"]:
                # Keep verified samples but don't release the GPU for a cycle
                # whose baseline would already fail before the live trial.
                if baseline_issue:
                    result.update(reason=f"{baseline_issue}，已保留样本，等待下一轮可比较的主线记录。")
                elif self.previous.get("dataset_id") == state["dataset_id"]:
                    result.update(reason="本批已有训练记录，等待新增样本")
                elif not _disk_ready(self.base, self.root):
                    result.update(reason="磁盘空间不足，已保留样本，暂不训练")
                else:
                    self.pending = asyncio.get_running_loop().call_later(
                        IDLE_SECONDS, self._drain, gen, state["dataset_id"], cycle)
                    result.update(scheduled=True, idle_seconds=IDLE_SECONDS)
                    LOG.info("Verified data ready. Training will start after %s idle seconds.", IDLE_SECONDS)
            return result
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, OverflowError) as exc:
            LOG.warning("Rejected a training batch (%s)", type(exc).__name__)
            raise HTTPException(422, "Training batch failed validation") from exc
        except (OSError, ImportError) as exc:
            LOG.exception("Training data unavailable")
            raise HTTPException(503, "Offline training storage unavailable") from exc
        finally:
            self.writing = False
