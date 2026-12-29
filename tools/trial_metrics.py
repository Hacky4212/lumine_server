"""A conservative live gate for one autonomous round after offline evaluation.

Consecutive quests are not replays of the same task. Compare within broad
decision phases and use integer cross-products for rates. No free gain from a
shorter movie, skipping a phase, issuing empty actions or changing settings.
"""
import re

_PHASES = {"quest": "主线交互", "moving": "自动寻路", "combat": "战斗", "other": "其他界面"}
_COUNTS = {"observations", "invalid", "unsafe", "changes", "verified"}


def _counts(data, fields):
    return all(type(data[key]) is int and 0 <= data[key] <= 1000000 for key in fields)


def validate(metrics):
    """Validate only the wire contract. A valid round may be unsafe or inconclusive."""
    if (type(metrics) is not dict or set(metrics) != _COUNTS | {"schema", "context", "phases"}
            or metrics["schema"] != "lumine2.live.v1" or not _counts(metrics, _COUNTS)
            or type(metrics["context"]) is not str or not re.fullmatch("[a-f0-9]{64}", metrics["context"])):
        return False
    phases = metrics["phases"]
    if type(phases) is not dict or set(phases) != set(_PHASES):
        return False
    frames = inputs = 0
    for group in phases.values():
        if (type(group) is not dict or set(group) != {"frames", "attempts", "inputs", "bad"}
                or not _counts(group, group) or group["attempts"] > group["frames"]
                or max(group["inputs"], group["bad"]) > group["attempts"]):
            return False
        frames += group["frames"]
        inputs += group["inputs"]
    return (metrics["observations"] == frames and metrics["unsafe"] <= frames + 1
            and (not metrics["changes"] or 2*(metrics["changes"] + 1) <= frames)
            and metrics["verified"] <= min(32, inputs))


def ineligible_reason(metrics):
    if not validate(metrics):
        return "实机统计格式或计数无效"
    if metrics["invalid"] or metrics["context"] == "0"*64:
        return "实机记录不完整或任务范围、运行条件发生变化"
    if metrics["unsafe"]:
        return "存在风险、干预或接管"
    quest = metrics["phases"]["quest"]
    if (metrics["observations"] < 30 or quest["frames"] < 10 or quest["inputs"] < 4
            or metrics["changes"] < 2 or metrics["verified"] < 2):
        return "可比的主线交互、稳定任务切换或已核实的有效动作不足"
    return ""


def eligible(metrics):
    return not ineligible_reason(metrics)


def _gain(events, delta, expected, old_n):
    # Normalizing by frames alone can reward waiting or skipping opportunities.
    # Require two real events as well as the exposure-adjusted improvement.
    return events >= 2 and delta >= 2 * old_n and 5 * delta >= expected


def decide(baseline, trial):
    """Return (allow, explanation). Never permit a neutral or unverified candidate."""
    for label, row in (("原模型", baseline), ("候选模型", trial)):
        reason = ineligible_reason(row)
        if reason:
            return False, label + reason
    if baseline["context"] != trial["context"]:
        return False, "实机用例、运行档位或操作限制不同"
    gains = []
    old_n = baseline["phases"]["quest"]["frames"]
    new_n = trial["phases"]["quest"]["frames"]
    for field, name in (("changes", "稳定任务切换"), ("verified", "已核实的主线动作")):
        # A shorter quest phase can hide lost progress. Extra waiting in other
        # phases can also lower the number of results per observation.
        events = trial[field] - baseline[field]
        if events < 0:
            return False, f"本轮{name}次数减少"
        if trial[field] * baseline["observations"] < baseline[field] * trial["observations"]:
            return False, f"按整轮观测次数比较，{name}频率下降"
        expected = baseline[field] * new_n
        delta = trial[field] * old_n - expected
        if delta < 0:
            return False, f"每次主线交互对应的{name}减少"
        # Quest text may change automatically. It cannot justify promotion by itself.
        if field == "verified" and _gain(events, delta, expected, old_n):
            gains.append("有效主线动作比例上升")
    for phase, name in _PHASES.items():
        old = baseline["phases"][phase]
        new = trial["phases"][phase]
        a, b = old["frames"], new["frames"]
        if not a or not b:
            if new["bad"]:
                return False, name + "出现新的无效操作"
            continue
        expected = old["bad"] * b
        delta = expected - new["bad"] * a
        if delta < 0:
            return False, name + "的无效提议比例上升"
        if min(a, b) >= 10 and _gain(old["bad"] - new["bad"], delta, expected, a):
            gains.append(name + "的无效提议比例下降")
    if not gains:
        return False, "同类机会未观察到足够改善，保留原模型"
    return True, "、".join(gains)
