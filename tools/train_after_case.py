"""One offline training job per verified server handoff. Owned by run.sh."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid


def publish(root, data):
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=root, delete=False) as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    Path(stream.name).replace(root / "last-training.json")


def run_job(data, marker, base, preset="quest", approved="", launch_sha=""):
    root = data / "self-training"
    if (root.is_symlink() or not root.is_dir() or marker.parent != data / ".install-cache"
            or not re.fullmatch(r"train-[0-9]+\.json", marker.name)
            or marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 8192):
        raise ValueError("训练请求路径异常")
    request = json.loads(marker.read_text("utf8"))
    marker.unlink()
    dataset = request["dataset_id"]
    version = request["model_version"]
    if not (re.fullmatch("[0-9a-f]{64}", dataset) and
            re.fullmatch("(?:full|sampled)-sha256-v1:[0-9a-f]{64}", version)):
        raise ValueError("模型或样本编号无效")
    name = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:10]
    output = root / name
    record = dict(job=name, dataset_id=dataset, model_version=version, status="training",
                  started_at=time.time(), auto_deployed=False)
    if "cycle_id" in request:
        if not re.fullmatch("[a-f0-9]{32}", request["cycle_id"]):
            raise ValueError("持续主线编号无效")
        record["cycle_id"] = request["cycle_id"]
    publish(root, record)
    print("训练输出", output, flush=True)
    args = [sys.executable, "-B", "-m", "tools.self_training", "--root", str(root), "--base",
            str(base), "--model-version", version, "--dataset-id", dataset, "--output", str(output)]
    try:
        if "cycle_id" in record and (not re.fullmatch("[a-f0-9]{64}", request["proof"])
                                     or not isinstance(request["baseline"], dict)):
            raise ValueError("缺少主线数据")
        env = dict(os.environ, TOKENIZERS_PARALLELISM="false", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1")
        subprocess.run(args, check=True, timeout=7200, env=env)
        result = json.loads((output / "complete.json").read_text("utf8"))
        if (result.get("dataset_id") != dataset or result.get("compared") is not True
                or result.get("auto_deployed") is not False):
            raise ValueError("未完成独立对比")
        record["status"] = "candidate"
        if "cycle_id" in record:
            from tools.auto_release import review
            record["candidate_version"] = result["model_version"]
            review(request, record, marker, output, base, preset, approved, launch_sha, publish)
        else:
            print("候选训练及离线对比已完成。实机验证前不发布。", flush=True)
    except BaseException as exc:
        record.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        if not record["auto_deployed"]:
            publish(root, dict(record, ended_at=time.time()))
    return record["status"] == "promoted"


if __name__ == "__main__":
    data = Path(os.environ["LUMINE_DATA_DIR"]).resolve()
    if sys.argv[1:2] == ["--restore"]:
        from tools.auto_release import restore
        restore(data, Path(sys.argv[2]), sys.argv[3], publish)
    elif run_job(data, Path(os.environ["LUMINE_TRAIN_REQUEST"]),
                 Path(os.environ["MODEL_PATH"]).resolve(strict=True), *sys.argv[1:]):
        raise SystemExit(87)
