"""Learn offline rankings from verified changes of approach. Never create action labels."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tools.validate_dataset import DatasetError, checked, read_object, require


FIELDS = frozenset(("schema", "run_id", "episode", "context", "failed", "alternative",
                    "failed_step", "alternative_step", "observed_step", "signal", "autonomous"))
SIGNALS = {"mirm/mainline": ("task_changed", "level_up"), "mirm/power": ("power_up",)}
NAME = re.compile(r"[A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff]{1,15}")
MAX_LINE = 4096
MAX_ROWS = 100_000
MAX_RULES = 256


def validate(row):
    """Only structured evidence is allowed. No prompts, actions, labels or screenshots."""
    require(set(row) == FIELDS and row["schema"] == "lumine2.feedback.v1", "反馈字段或版本不匹配")
    run = row["run_id"]
    require(isinstance(run, str) and re.fullmatch("[0-9a-f]{32}", run), "运行编号无效")
    require(row["autonomous"] is True, "需要模型独立操作记录")
    context = row["context"]
    require(isinstance(context, str) and context in SIGNALS and row["signal"] in SIGNALS[context],
            "推进信号与目标不匹配")
    steps = [row[key] for key in ("episode", "failed_step", "alternative_step", "observed_step")]
    require(all(type(n) is int and 1 <= n <= 2**31 - 1 for n in steps)
            and steps[1] < steps[2] < steps[3], "事件编号或操作与观察顺序无效")
    failed, alternative = row["failed"], row["alternative"]
    require(all(isinstance(v, str) and NAME.fullmatch(v) for v in (failed, alternative))
            and failed.casefold() != alternative.casefold(), "需要两个不同的有效功能名")


def _parents(path):
    for parent in reversed(path.parents):
        if parent.exists() or parent.is_symlink():
            checked(parent, directory=True)


def read_feedback(paths):
    episodes, sources = {}, []
    total = 0
    for number, path in enumerate(paths, 1):
        path = Path(path).absolute()
        _parents(path)
        digest = hashlib.sha256()
        count = 0
        with checked(path).open("rb") as stream:
            while data := stream.readline(MAX_LINE + 1):
                total += 1
                count += 1
                digest.update(data)
                try:
                    require(total <= MAX_ROWS and len(data) <= MAX_LINE, "单行或总记录数超过上限")
                    row = read_object(data)
                    validate(row)
                    # Client feature identifiers use the same case folding.
                    for field in ("failed", "alternative"):
                        row[field] = row[field].casefold()
                    key = row["run_id"], row["episode"]
                    require(episodes.setdefault(key, row) == row, "相同运行编号与事件编号存在冲突")
                except DatasetError as exc:
                    raise DatasetError(f"第 {number} 份反馈第 {count} 行，{exc}") from exc
        require(count, f"第 {number} 份反馈为空，尚无可学习的记录")
        sources.append(dict(sha256=digest.hexdigest(), rows=count))
    return list(episodes.values()), sources


def _cycles(choices):
    """A ranking must not send the client back to the original failed choice."""
    visited, cyclic = set(), set()
    for key in choices:
        path = {}
        while key in choices and key not in visited:
            if key in path:
                cyclic.update(list(path)[path[key]:])
                break
            path[key] = len(path)
            key = key[0], choices[key]
        visited.update(path)
    return cyclic


def learn(rows):
    runs, signals = defaultdict(set), defaultdict(Counter)
    for row in rows:
        pair = row["context"], row["failed"], row["alternative"]
        runs[pair].add(row["run_id"])
        signals[pair][row["signal"]] += 1
    votes = Counter()
    for (context, avoid, _), support in runs.items():
        votes[context, avoid] += len(support)
    rankings, reasons = {}, {}
    # Each run supports a particular pair at most once. A tie or any evidence
    # for reversing that pair must not produce contradictory guidance.
    for pair, support in runs.items():
        context, avoid, prefer = pair
        if len(support) < 2:
            reasons[pair] = "insufficient_runs"
        elif (context, prefer, avoid) in runs:
            reasons[pair] = "reverse_evidence"
        elif 2 * len(support) <= votes[context, avoid]:
            reasons[pair] = "no_majority"
        else:
            rankings[context, avoid] = prefer
    cycles = _cycles(rankings)
    rules, evidence = [], []
    for pair in sorted(runs, key=lambda p: (-len(runs[p]), p)):
        context, avoid, prefer = pair
        record = dict(context=context, avoid=avoid, prefer=prefer, runs=len(runs[pair]))
        reason = reasons.get(pair)
        if not reason:
            if (context, avoid) in cycles:
                reason = "cycle"
            elif len(rules) >= MAX_RULES:
                reason = "limit"
            else:
                rules.append(record)
        evidence.append(dict(record, signals=dict(signals[pair]), status=reason or "accepted"))
    return dict(schema="lumine2.experience.v1", rules=rules), evidence


def evaluate(rules, validation):
    """Rank agreement on independent runs is not a live success rate."""
    ranking = {(r["context"], r["avoid"]): r["prefer"] for r in rules}
    counts = Counter()
    pairs = {(r["run_id"], r["context"], r["failed"], r["alternative"]) for r in validation}
    for _, context, failed, alternative in pairs:
        preferred = ranking.get((context, failed))
        if preferred == alternative:
            counts["matches"] += 1
        elif preferred or ranking.get((context, alternative)) == failed:
            # The held-out run may have progressed by reversing a learned rule.
            counts["different"] += 1
        else:
            counts["uncovered"] += 1
    return dict(pairs=len(pairs), matches=counts["matches"], different=counts["different"],
                uncovered=counts["uncovered"])


def _json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def build(inputs, validation=(), output=None):
    rows, sources = read_feedback(inputs)
    require(rows, "缺少学习反馈")
    held_out, checks = read_feedback(validation)
    runs = {r["run_id"] for r in rows}
    require(not any(r["run_id"] in runs for r in held_out), "学习和验证不能共用运行编号")
    experience, evidence = learn(rows)
    data = _json(experience)
    summary = dict(runs=len(runs), episodes=len(rows), duplicates=sum(s["rows"] for s in sources) - len(rows),
                   rules=len(experience["rules"]), withheld=len(evidence) - len(experience["rules"]),
                   validation=evaluate(experience["rules"], held_out), sha256=hashlib.sha256(data).hexdigest())
    if output is not None:
        folder = Path(output).absolute()
        _parents(folder)
        require(not folder.resolve().is_relative_to(ROOT), "请将经验文件保存在仓库外")
        require(not folder.exists() and not folder.is_symlink(), "输出需要全新目录")
        folder.mkdir(parents=True, exist_ok=False)
        audit = dict(schema="lumine2.feedback-report.v1", summary=summary, inputs=sources,
                     validation_inputs=checks, evidence=evidence)
        with (folder / "feedback_report.json").open("xb") as stream:
            stream.write(_json(audit))
        # Only publish a complete policy. Never replace existing client data.
        pending = folder / "experience.pending"
        with pending.open("xb") as stream:
            stream.write(data)
        pending.rename(folder / "experience.json")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True, help="反馈 JSONL，可重复")
    parser.add_argument("--validation", type=Path, action="append", default=[], help="独立验证 JSONL，可重复")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="只校验和预览统计")
    mode.add_argument("--output", type=Path, help="全新输出目录")
    args = parser.parse_args(argv)
    try:
        summary = build(args.input, args.validation, args.output)
    except DatasetError as exc:
        print(f"反馈校验失败，{exc}", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"反馈读写失败（{type(exc).__name__}）", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
