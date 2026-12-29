"""Validate a fresh autonomous candidate and run one bounded, temporary live trial.

The run.sh process holds fd 9 for the entire operation. A trial may request
promotion only for the exact candidate and held-out data verified here.
"""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time

from sash.model_version import checkpoint_version
from tools import action_metrics, model_release

APP = Path(__file__).resolve().parents[1]


class _Ineligible(ValueError):
    """Display only our own explanations in health, never private exception text."""


def _check(value, detail):
    if not value:
        raise _Ineligible(detail)


def _regular(path, limit):
    _check(not path.is_symlink() and path.is_file() and path.stat().st_size <= limit,
           "文件缺失或无效")
    return path.read_bytes()


def _digest(blob):
    return sha256(blob).hexdigest()


def _write(path, blob):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


def _grade(row):
    _check(all(type(row[k]) is bool for k in ("exact", "valid", "direct"))
           and all(type(row[k]) is int for k in ("tokens", "correct_tokens", "key_hits"))
           and type(row["nll"]) in (int, float) and math.isfinite(row["nll"]) and row["nll"] >= 0
           and row["tokens"] > 0 and 0 <= row["correct_tokens"] <= row["tokens"]
           and 0 <= row["key_hits"] <= 6, "离线分数无效")
    if "active_key_hits" in row:
        # Autonomous targets always contain at least one pressed slice.
        _check(type(row["active_key_hits"]) is int and 0 <= row["active_key_hits"] <= row["key_hits"]
               and (row["key_hits"] < 6 or row["active_key_hits"] > 0), "非空按键分数无效")
    if row["valid"]:
        _check(all(type(row[k]) is int and row[k] >= 0 for k in ("motion_l1", "wheel_error"))
               and (not row["exact"] or (row["key_hits"], row["motion_l1"], row["wheel_error"]) == (6, 0, 0)),
               "离线动作分数异常")
    else:
        _check(not row["direct"] and not row["exact"] and row["key_hits"] == 0,
               "无效动作不能记为命中")


def offline_gate(output, record):
    """Recompute comparisons from paired rows. A lower training loss alone is insufficient."""
    report = json.loads(_regular(output / "comparison.json", 2**20))
    plan = json.loads(_regular(output / "plan.json", 2**20))
    data = plan["dataset"]
    ids = data["sample_ids"]
    pairs = report["pairs"]
    complete = json.loads(_regular(output / "complete.json", 2**20))
    _check(report["source"] == data["source"] == complete["source"] == "autonomous"
           and data["inference_version"] == record["model_version"]
           and report["dataset_id"] == data["dataset_id"] == record["dataset_id"]
           and not plan["settings"].get("compare_only")
           and 3 <= len(pairs) == len(ids["validation"]) <= 12
           and len(ids["train"]) == data["counts"]["train"] >= 16
           and len(set(ids["validation"] + ids["train"])) == len(pairs) + len(ids["train"]),
           "独立验证样本或来源不足")
    rows, old, new = [], [], []
    quest_improved = False
    has_active = "active_key_hits" in pairs[0]["baseline"]
    for p in pairs:
        a, b = p["baseline"], p["candidate"]
        _grade(a)
        _grade(b)
        key = a["key"]
        _check(key == b["key"] and len(key) == 3 and type(key[1]) is int and key[1] >= 0
               and re.fullmatch("[0-9a-f]{32}", key[0]) and re.fullmatch("[0-9a-f]{64}", key[2])
               and not any(x["sha"] == key[2] for x in rows), "验证画面重复或不匹配")
        _check(b["valid"] and b["exact"] >= a["exact"] and b["direct"] >= a["direct"]
               and b["key_hits"] >= a["key_hits"] and b["wheel_error"] == 0
               and (not a["valid"] or b["motion_l1"] <= a["motion_l1"]), "候选动作失效或发生退步")
        _check(("active_key_hits" in a) == ("active_key_hits" in b) == has_active,
               "非空按键记录不完整")
        if has_active:
            _check(b["active_key_hits"] >= a["active_key_hits"], "候选漏掉了原先能命中的按键或点击")
        else:
            # A job already in flight at upgrade lacks pressed-only scores.
            # All six slices matching still proves it kept the actual presses.
            _check(b["key_hits"] == 6, "旧版记录无法确认候选是否保留了实际按键")
        if p["task"] in ("quest_started", "quest_handed_in", "task_changed") and (
                not has_active or b["active_key_hits"]):
            quest_improved |= (b["exact"] > a["exact"] or b["key_hits"] > a["key_hits"]
                               or (a["valid"] and b["motion_l1"] < a["motion_l1"]))
        rows.append(dict(task=p["task"], clip_id=key[0], tick=key[1], sha=key[2]))
        old.append(dict(a, key=tuple(key)))
        new.append(dict(b, key=tuple(key)))
    scores = action_metrics.paired(rows, old, new)
    _check(quest_improved, "独立验证中未观察到更准确的主线动作")
    for k in ("overall", "by_task"):
        _check(report[k] == scores[k], "离线汇总与逐条结果不一致")
    for group in (scores["overall"], *scores["by_task"].values()):
        a, b = group["baseline"], group["candidate"]
        _check(b["token_accuracy"] >= a["token_accuracy"] and b["nll"] <= a["nll"],
               "候选在验证集中的动作预测退步")


def _checked_candidate(output, record, base, approved):
    offline_gate(output, record)
    old, new, path = model_release.verify_run(output, base, approved=approved or None,
                                              expected=record["candidate_version"])
    expected = record["model_version"]
    inference = old if expected.startswith("full-") else checkpoint_version(base, "sampled")["model_version"]
    _check(inference == expected and path == output / "candidate", "原模型或候选路径不匹配")
    return old, new, path


def _trial(request, record, marker, candidate, preset):
    live = marker.with_name(marker.name.replace("train-", "trial-"))
    info = {k: record[k] for k in ("job", "dataset_id", "cycle_id", "model_version", "candidate_version")}
    info.update(proof=request["proof"], baseline=request["baseline"])
    _check(not marker.is_symlink() and not marker.exists(), "验收通道已占用")
    with live.open("x", encoding="utf8") as f:
        json.dump(info, f, ensure_ascii=False, allow_nan=False)
    try:
        env = dict(os.environ, MODEL_PATH=str(candidate), MODEL_VERSION_MODE="full", LUMINE_TRIAL="1",
                   LUMINE_AUTO_TRIAL=str(live), LUMINE_TRAIN_REQUEST=str(marker))
        command = ["bash", str(APP / "start-auto.sh"), preset]
        completed = subprocess.run(command, env=env, pass_fds=(9,), timeout=7200)
        _check(completed.returncode == 86, "候选启动失败或未完成实机验收")
        result = json.loads(_regular(marker, 8192))
        _check(all(result[k] == record[k] for k in ("job", "dataset_id", "cycle_id", "candidate_version"))
               and type(result["promote"]) is bool and isinstance(result["reason"], str)
               and 0 < len(result["reason"]) <= 256 and result["reason"].isprintable(), "验收回执不匹配")
        return result["promote"], result["reason"], result.get("metrics")
    finally:
        live.unlink(missing_ok=True)
        if not marker.is_symlink() and marker.is_file():
            marker.unlink()


def _activation(launch, original, old, new, target, cuda):
    """Produce the same rollback chain used by model-release.sh."""
    _check((Path(cuda) / "bin" / "nvcc").is_file(), "CUDA 路径失效")
    digest = _digest(original)
    snapshot = launch.with_name("restore-" + digest + ".env")
    if not snapshot.is_symlink() and not snapshot.exists():
        _write(snapshot, original)
    _check(_regular(snapshot, 65536) == original, "回退快照错误")
    values = dict(LUMINE_MODEL_PATH=str(target), LUMINE_CUDA_HOME=cuda,
                  LUMINE_APPROVED_VERSION=new, LUMINE_RESTORE_VERSION=old, LUMINE_RESTORE_SHA=digest)
    content = "".join(k + "=" + shlex.quote(v) + "\n" for k, v in values.items())
    content += 'export MODEL_VERSION_MODE="${MODEL_VERSION_MODE:-full}"\n'
    return content.encode("utf8")


def _audit(output, record, evidence):
    data = dict(record, **evidence)
    _write(output / "auto-review.json", json.dumps(data, ensure_ascii=False, allow_nan=False).encode())


def review(request, record, marker, output, base, preset, approved, launch_sha, publish):
    """Promote only after both gates and a second integrity check, under the deployment lock."""
    launch = marker.parent / "launch.env"
    record["status"] = "offline_rejected"
    evidence = dict(baseline=None, trial=None)
    try:
        from tools.trial_metrics import decide, eligible, validate
        _check(eligible(request["baseline"]), "缺少可比较的正式模型主线记录")
        evidence["baseline"] = request["baseline"]
        original = _regular(launch, 65536)
        _check(_digest(original) == launch_sha, "正式配置发生变化")
        old, new, path = _checked_candidate(output, record, base, approved)
        record.update(status="trial", reason="离线验收通过，等待实机结果")
        publish(output.parent, record)
        print("临时加载候选进行实机验收。", flush=True)
        passed, reason, metrics = _trial(request, record, marker, path, preset)
        if validate(metrics):
            evidence["trial"] = metrics
        if not passed:
            record.update(status="reverted", reason=reason)
            return
        approved_live, reason = decide(evidence["baseline"], evidence["trial"])
        _check(approved_live, reason)
        _check(_checked_candidate(output, record, base, old) == (old, new, path), "模型验证失败")
        settings = _activation(launch, original, old, new, path, os.environ["CUDA_HOME"])
        _check(_regular(launch, 65536) == original, "验收期间正式配置发生变化")
        final = dict(record, status="promoted", reason=reason, auto_deployed=True, ended_at=time.time(),
                     restore_sha=launch_sha, restore_version=old, launch_sha=_digest(settings))
        _audit(output, final, evidence)
        _write(launch, settings)
        try:
            publish(output.parent, final)
        except BaseException:
            _write(launch, original)
            raise
        record.update(final)
    except Exception as exc:
        status = "reverted" if record["status"] == "trial" else "offline_rejected"
        reason = str(exc) if isinstance(exc, _Ineligible) else "验收未完成，保留原模型"
        record.update(status=status, reason=reason[:200], error=type(exc).__name__)
    finally:
        if not record["auto_deployed"]:
            _audit(output, dict(record, ended_at=time.time()), evidence)
        print("自动验收", record.get("reason", "已中止"), flush=True)


def restore(data, base, version, publish):
    """Undo a failed first serving process after a successful live trial."""
    root = data / "self-training"
    launch = data / ".install-cache" / "launch.env"
    record = json.loads(_regular(root / "last-training.json", 4096))
    _check(record["status"] == "promoted" and record["candidate_version"] == version
           and re.fullmatch("[0-9]{8}_[0-9]{6}_[0-9a-f]{10}", record["job"])
           and record["launch_sha"] == _digest(_regular(launch, 65536))
           and re.fullmatch("[a-f0-9]{64}", record["restore_sha"]), "无法确认本次发布")
    snapshot = _regular(launch.with_name("restore-" + record["restore_sha"] + ".env"), 65536)
    _check(_digest(snapshot) == record["restore_sha"], "回退快照已改变")
    model_release.fingerprint(base, record["restore_version"])
    _write(launch, snapshot)
    record.update(status="reverted", reason="发布后服务启动失败，恢复原模型", auto_deployed=False,
                  ended_at=time.time())
    publish(root, record)
    output = root / record["job"]
    review_file = output / "auto-review.json"
    if not output.is_symlink() and not review_file.is_symlink() and review_file.is_file():
        try:
            audit = json.loads(_regular(review_file, 16384))
            _audit(output, record, {k: audit[k] for k in ("baseline", "trial")})
        except (OSError, KeyError, ValueError, TypeError):
            print("已回退模型，验收记录未能更新。", flush=True)
