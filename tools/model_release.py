"""Offline integrity checks for a completed training or comparison run."""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from sash.model_version import checkpoint_version
from tools.prepare_model import read_config, validate


def fingerprint(path, expected=None):
    validate(path)
    version = checkpoint_version(path, "full")["model_version"]
    if not version or (expected is not None and expected != version):
        raise ValueError(f"模型完整指纹不匹配 {path}")
    return version


def verify_run(run, base, approved=None, expected=None):
    """Allow only the exact old/new pair evaluated on the same holdout."""
    run = run.resolve(strict=True)
    done = read_config(run / "complete.json")
    plan = read_config(run / "plan.json")
    report = read_config(run / "comparison.json")
    if (done.get("schema") != "lumine2.training_result.v1" or done.get("compared") is not True
            or done.get("auto_deployed") is not False or plan.get("schema") != "lumine2.tuning.v1"
            or report.get("schema") != "lumine2.offline_comparison.v1"):
        raise ValueError("缺少完整的离线对比结果")
    dataset = plan["dataset"]
    n = dataset["counts"]["validation"]
    if (type(n) is not int or n <= 0 or len(report["pairs"]) != n
            or any(report["overall"][side]["samples"] != n for side in ("baseline", "candidate"))
            or not re.fullmatch("[a-f0-9]{64}", dataset["dataset_id"])
            or any(r["dataset_id"] != dataset["dataset_id"] for r in (done, report))):
        raise ValueError("验证集或报告与完成记录不匹配")

    # For a separately merged adapter, --compare-only records its absolute path.
    external = plan["settings"].get("compare_only")
    target = Path(external) if external else run / "candidate"
    if not target.is_absolute() or target.is_symlink() or any(c in str(target) for c in "\n\r"):
        raise ValueError("请使用独立的候选模型绝对路径")
    target = target.resolve(strict=True)
    if target == ROOT or ROOT in target.parents or target == base.resolve():
        raise ValueError("候选模型目录不可与正式模型或仓库重叠")
    merge = read_config(target / "merge.json")
    if merge.get("schema") != "lumine2.merge.v1":
        raise ValueError("候选模型合并记录缺失")
    old = fingerprint(base, approved)
    new = fingerprint(target, expected)
    if old == new or plan["base_version"] != old or any(
            r["base_version"] != old or r["model_version"] != new for r in (merge, report, done)):
        raise ValueError("当前正式模型、候选模型指纹与训练或对比记录不一致")
    return old, new, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--approved")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--expected")
    args = parser.parse_args()
    try:
        if args.run is None:
            print(fingerprint(args.base, args.approved))
        else:
            old, new, target = verify_run(args.run, args.base, args.approved, args.expected)
            print(f"正式模型 {old}\n候选模型 {new}", file=sys.stderr)
            print(old, target, sep="\n")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        sys.exit(f"模型校验未通过 {exc}")


if __name__ == "__main__":
    main()
