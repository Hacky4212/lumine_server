"""Per-observation, paired offline scores. This does not judge game completion."""

import math

from sash.protocol.action_validation import NUM_CHUNK, parse_output
from sash.protocol.reasoning_history import check_thought_format
from sash.special_tokens import ACTION_START, THOUGHT_START, THOUGHT_END


def _totals(slices):
    return tuple(map(sum, zip(*(movement for movement, _ in slices))))


def grade(expected, answer, scores):
    """Use runtime semantics, including signed motion and the six key states."""
    _, target = parse_output(expected)
    try:
        _, guess = parse_output(answer)
        prefix = answer.partition(ACTION_START)[0].strip()
        if prefix:
            check = check_thought_format(prefix)
            if (not check or not check["accepted"] or not prefix.startswith(THOUGHT_START)
                    or not prefix.endswith(THOUGHT_END)):
                raise ValueError("invalid thought prefix")
    except ValueError:
        return dict(scores, valid=False, direct=False, exact=False, key_hits=0, active_key_hits=0,
                    motion_l1=None, wheel_error=None)
    matched = [t[1] for g, t in zip(guess, target) if set(g[1]) == set(t[1])]
    key_hits = len(matched)
    exact = key_hits == len(target) and all(g[0] == t[0] for g, t in zip(guess, target))
    motion = [abs(a-b) for a, b in zip(_totals(guess), _totals(target))]
    return dict(scores, valid=True, direct=not prefix, exact=exact, key_hits=key_hits,
                active_key_hits=sum(bool(keys) for keys in matched),
                motion_l1=sum(motion[:2]), wheel_error=motion[2])


def summarize(items):
    n = len(items)
    valid = [v for v in items if v["valid"]]
    tokens = sum(v["tokens"] for v in items)
    if not n or not tokens or any(not math.isfinite(v["nll"]) for v in items):
        raise ValueError("缺少有效的验证数据或损失值异常")
    return dict(samples=n, target_tokens=tokens, nll=sum(v["tokens"]*v["nll"] for v in items)/tokens,
                token_accuracy=sum(v["correct_tokens"] for v in items)/tokens,
                format_rate=len(valid)/n, exact_rate=sum(v["exact"] for v in items)/n,
                direct_action_rate=sum(v["direct"] for v in items)/n,
                key_slice_accuracy=sum(v["key_hits"] for v in items)/(NUM_CHUNK*n),
                motion_l1_valid=sum(v["motion_l1"] for v in valid)/len(valid) if valid else None,
                wheel_error_valid=sum(v["wheel_error"] for v in valid)/len(valid) if valid else None)


def _group(pairs):
    old, new = ([p[key] for p in pairs] for key in ("baseline", "candidate"))
    return dict(baseline=summarize(old), candidate=summarize(new),
                gained=sum(not a["exact"] and b["exact"] for a, b in zip(old, new)),
                regressed=sum(a["exact"] and not b["exact"] for a, b in zip(old, new)),
                format_regressions=sum(a["valid"] and not b["valid"] for a, b in zip(old, new)))


def paired(rows, baseline, candidate):
    if not rows or len(baseline) != len(rows) or len(candidate) != len(rows):
        raise ValueError("验证集为空或模型记录不成对")
    pairs = []
    for row, old, new in zip(rows, baseline, candidate):
        key = row["clip_id"], row["tick"], row["sha"]
        if old["key"] != key or new["key"] != key or old["tokens"] != new["tokens"]:
            raise ValueError("新旧模型的样本或目标分词不一致")
        pairs.append(dict(task=row["task"], baseline=old, candidate=new))
    by_task = {k:_group([p for p in pairs if p["task"] == k]) for k in sorted({p["task"] for p in pairs})}
    return dict(overall=_group(pairs), by_task=by_task, pairs=pairs)


def markdown(report):
    keys = [("nll", "动作词元平均负对数似然 ↓"), ("token_accuracy", "给定正确前文的词元准确率 ↑"),
            ("format_rate", "自由生成可解析率 ↑"), ("direct_action_rate", "直接输出有效动作比例"),
            ("exact_rate", "整批动作完全一致率 ↑"),
            ("key_slice_accuracy", "按键切片一致率 ↑"), ("motion_l1_valid", "有效动作平均位移绝对误差 ↓"),
            ("wheel_error_valid", "有效动作平均滚轮绝对误差 ↓")]
    lines = ["# 微调前后离线验证", "", f"原模型 \u0060{report['base_version']}\u0060",
             "", f"候选模型 \u0060{report['model_version']}\u0060", "",
             "对两份完整权重使用同一批保留样本和相同提示词。自由生成采用无约束贪心解码。"
             "有效思考块后的动作也参与评分。无效输出按动作错误计，位移和滚轮均值仅统计有效输出。", "",
             "这些结果只衡量动作模仿。游戏通关、风险与延迟需要在实际推理服务中另行复测。"]
    if report.get("context_steps"):
        lines += ["", f"每个窗口最多使用前 {report['context_steps']} 步的真实画面和示范动作。"
                  f"验证集中有 {report['with_context']} 个窗口具备连续历史。测试未使用模型自身生成的历史。"]
    for name, group in [("全部", report["overall"]), *report["by_task"].items()]:
        old, new = group["baseline"], group["candidate"]
        lines += ["", f"## {name} · {old['samples']} 个窗口", "",
                  "| 指标 | 原模型 | 候选模型 | 变化 |", "|---|---:|---:|---:|"]
        for field, title in keys:
            a, b = old[field], new[field]
            fmt = lambda x: "—" if x is None else f"{x:.5f}"
            delta = "—" if a is None or b is None else f"{b-a:+.5f}"
            lines.append(f"| {title} | {fmt(a)} | {fmt(b)} | {delta} |")
        lines += ["", f"由错转对 {group['gained']}，由对转错 {group['regressed']}，"
                  f"可解析转不可解析 {group['format_regressions']}。"]
    return "\n".join(lines) + "\n"
