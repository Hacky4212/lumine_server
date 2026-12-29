"""Opt-in, single-GPU action LoRA and paired evaluation for Lumine2."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from sash.model_version import _METADATA, checkpoint_version
from sash.provenance import server_revision
from tools import action_metrics, merge_lora, prepare_model, tuning_data


def _write(path, data):
    # An interrupted run cannot accidentally carry a valid completion marker.
    temp = path.with_suffix(".pending")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temp.rename(path)


def _version(path):
    prepare_model.validate(path)
    result = checkpoint_version(path, "full")["model_version"]
    if not result:
        raise ValueError("无法计算权重完整指纹")
    return result


def _targets(base):
    index = prepare_model.read_config(base / "model.safetensors.index.json")["weight_map"]
    names = sorted(key[:-7] for key in index
                   if re.fullmatch(r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)\.weight", key))
    if not names or any(name.rsplit(".", 1)[0] + "." + k + ".weight" not in index
                        for name in names for k in ("q_proj", "v_proj")):
        raise ValueError("基础模型缺少成对的语言层 q_proj / v_proj")
    return names


def _check_space(base, output):
    parent = next(p for p in output.parents if p.exists())
    required = sum(p.stat().st_size for p in base.glob("*.safetensors"))
    required += sum((base / key).stat().st_size for key in _METADATA if (base / key).is_file())
    if shutil.disk_usage(parent).free < required:
        raise ValueError(f"输出盘无法再容纳一份完整模型，至少另需 {required/(1<<30):.2f} GiB 可用空间")


def _with_context(rows, steps):
    """Use only earlier, consecutive accepted windows within this split and clip."""
    if not steps:
        return rows
    index = {(r["clip_id"], r["tick"]): r for r in rows}
    enriched = []
    for row in rows:
        history = []
        for delta in range(1, steps + 1):
            previous = index.get((row["clip_id"], row["tick"] - delta))
            if previous is None or any(row[k] != previous[k] for k in ("prompt", "task")):
                break
            history.append({k: previous[k] for k in ("image", "sha", "action")})
        enriched.append(dict(row, history=list(reversed(history))))
    return enriched


def _evaluate(model, processor, rows, opts, label):
    from tools import action_lora
    model.eval()
    scored = []
    for n, row in enumerate(rows, 1):
        answer, losses = action_lora.predict(model, processor, row, opts)
        item = action_metrics.grade(row["action"], answer, losses)
        item["key"] = row["clip_id"], row["tick"], row["sha"]
        scored.append(item)
        print(f"{label}  {n}/{len(rows)}  NLL {item['nll']:.5f}", flush=True)
    return scored


def _train(model, processor, rows, opts, plan):
    from tools import action_lora
    dest = opts.output / "adapter"
    dest.mkdir()
    with (opts.output / "steps.jsonl").open("x", encoding="utf-8") as progress:
        def record(info):
            progress.write(json.dumps(info, allow_nan=False) + "\n")
            progress.flush()
            print(f"epoch {info['epoch']}  step {info['step']}  loss {info['mean_loss']:.5f}", flush=True)
        result = action_lora.train(model, processor, rows, opts, plan["modules"], dest, record)
    digest = tuning_data.fingerprint(dest / "adapter.safetensors")
    _write(dest / "adapter.json", dict(schema="lumine2.lora.v1", base_version=plan["base_version"],
                                      rank=opts.rank, alpha=opts.alpha, modules=plan["modules"],
                                      dataset_id=plan["dataset"]["dataset_id"], training=result,
                                      sha256={"adapter.safetensors": digest}))
    return result


def run(opts):
    """The human-demo CLI always enforces the original reviewed-human contract."""
    return _fit(opts, tuning_data.read_inputs)


def _fit(opts, read_inputs):
    if not 0 <= opts.context_steps <= 4:
        raise ValueError("context-steps 须在 0 至 4 之间")
    for key in ("epochs", "rank", "alpha", "accumulate", "max_length", "max_new_tokens"):
        if getattr(opts, key) < 1:
            raise ValueError(f"{key} 必须为正整数")
    if opts.max_steps < 0 or not 0 <= opts.seed < 2**32 or not (0 < opts.lr < 1 and math.isfinite(opts.lr)):
        raise ValueError("检查 max-steps、seed 和学习率")
    opts.base = opts.base.expanduser().resolve(strict=True)
    opts.dataset = opts.dataset.expanduser()
    if opts.dataset.is_symlink():
        raise ValueError("请直接指定训练数据目录，避免符号链接")
    opts.dataset = opts.dataset.resolve(strict=True)
    if opts.compare_only:
        opts.compare_only = opts.compare_only.expanduser().resolve(strict=True)
    if not opts.check:
        if opts.output is None:
            raise ValueError("请用 --output 指定全新输出目录")
        if opts.output.is_symlink():
            raise ValueError("输出不能是符号链接")
        opts.output = opts.output.expanduser().resolve()
        if opts.output.exists() or any(opts.output.is_relative_to(x) for x in
                (ROOT, opts.base, opts.dataset, opts.compare_only) if x is not None):
            raise ValueError("请使用仓库、输入数据和模型以外的全新输出目录")
    rows, dataset = read_inputs(opts.dataset)
    autonomous = dataset.get("source") == "autonomous"
    if opts.context_steps:
        rows = {split: _with_context(items, opts.context_steps) for split, items in rows.items()}
        dataset["with_context"] = {split: sum(bool(r["history"]) for r in items)
                                   for split, items in rows.items()}
        print("包含连续前序画面的窗口", dataset["with_context"])
    if not rows["validation"] and not (opts.check or opts.adapter_only):
        raise ValueError("验证集为空。请补独立会话重新筛选，或用 --adapter-only 仅训练适配器。")
    print("校验输入和完整基础权重，请保持文件只读。", flush=True)
    old_version = _version(opts.base)
    if autonomous:
        recorded = dataset["inference_version"]
        actual = old_version if recorded.startswith("full-") else checkpoint_version(opts.base, "sampled")["model_version"]
        if actual != recorded:
            raise ValueError("自主样本与当前推理权重版本不匹配")
    names = _targets(opts.base)
    new_version = None
    if opts.compare_only:
        new_version = _version(opts.compare_only)
        if new_version == old_version:
            raise ValueError("两个模型的完整指纹相同")
        if _targets(opts.compare_only) != names:
            raise ValueError("新旧模型的目标层不同")
        for key in _METADATA:
            if key == "model.safetensors.index.json":
                continue
            a, b = opts.base / key, opts.compare_only / key
            if (a.is_file() or b.is_file()) and (not a.is_file() or not b.is_file() or
                                                tuning_data.fingerprint(a) != tuning_data.fingerprint(b)):
                raise ValueError(f"新旧模型配置或词表不同 {key}")
    scripts = ("finetune.py", "action_lora.py", "action_metrics.py", "merge_lora.py",
               "tuning_data.py", "validate_dataset.py", "prepare_model.py")
    if autonomous:
        scripts += ("self_training.py",)
    plan = dict(schema="lumine2.tuning.v1", dataset=dataset, base_version=old_version,
                modules=names, server_revision=server_revision(),
                tools_sha256={k: tuning_data.fingerprint(ROOT / "tools" / k) for k in scripts},
                settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(opts).items()})
    print(f"训练 {len(rows['train'])} 窗，独立验证 {len(rows['validation'])} 窗，目标层 {len(names)} 个。")
    if opts.check:
        if not rows["validation"]:
            print("当前没有验证集，仅可使用 --adapter-only。请补独立会话后再做对比。")
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return plan
    if not opts.adapter_only and not opts.compare_only:
        _check_space(opts.base, opts.output)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from tools import action_lora
    torch.manual_seed(opts.seed)
    if opts.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    plan["libraries"] = dict(torch=torch.__version__, transformers=transformers.__version__,
                             cuda=torch.version.cuda)
    out = opts.output
    out.mkdir(parents=True)
    _write(out / "plan.json", plan)
    model, processor = action_lora.load(opts.base, opts.device)
    if not opts.adapter_only:
        old = _evaluate(model, processor, rows["validation"], opts, "原模型")
        _write(out / "baseline.json", old)
    training = None
    if not opts.compare_only:
        training = _train(model, processor, rows["train"], opts, plan)
    del model, processor
    gc.collect()
    if opts.device == "cuda":
        torch.cuda.empty_cache()
    if _version(opts.base) != old_version:
        raise ValueError("运行期间基础权重发生变化，不发布结果")
    if not opts.adapter_only:
        candidate = opts.compare_only
        if candidate is None:
            candidate = merge_lora.merge(opts.base, out / "adapter", out / "candidate")
            new_version = json.loads((candidate / "merge.json").read_text(encoding="utf-8"))["model_version"]
        model, processor = action_lora.load(candidate, opts.device)
        new = _evaluate(model, processor, rows["validation"], opts, "候选模型")
        if _version(candidate) != new_version:
            raise ValueError("候选权重在评估期间发生变化")
        report = action_metrics.paired(rows["validation"], old, new)
        report.update(schema="lumine2.offline_comparison.v1", base_version=old_version,
                      model_version=new_version, dataset_id=dataset["dataset_id"])
        if opts.context_steps:
            report["context_steps"] = opts.context_steps
            report["with_context"] = dataset["with_context"]["validation"]
        note = ""
        if autonomous:
            report["source"] = "autonomous"
            note = "本次对比使用有进展证据的模型自主操作。分数衡量动作一致性，实机任务效果需单独复测。\n\n"
        _write(out / "comparison.json", report)
        (out / "离线对比.md").write_text(note + action_metrics.markdown(report), encoding="utf-8")
    result = dict(schema="lumine2.training_result.v1", base_version=old_version,
                  model_version=new_version, training=training, compared=not opts.adapter_only,
                  dataset_id=dataset["dataset_id"], auto_deployed=False)
    if autonomous:
        result["source"] = "autonomous"
    _write(out / "complete.json", result)
    print("运行已完成，未切换线上模型。结果目录", out)
    if not opts.adapter_only:
        print("对比报告", out / "离线对比.md")
        print("候选模型", candidate)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, type=Path, help="客户端菜单 13 的输入目录")
    p.add_argument("--base", required=True, type=Path, help="本地完整 Lumine2 检查点")
    p.add_argument("--output", type=Path, help="项目外的全新输出目录")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="仅验收数据包和基础模型，不加载 GPU")
    mode.add_argument("--adapter-only", action="store_true", help="允许无验证集，仅训练适配器")
    mode.add_argument("--compare-only", type=Path, metavar="CANDIDATE", help="仅比较两份完整检查点")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0, help="最多优化器步数，0 表示按 epochs 完成")
    p.add_argument("--accumulate", type=int, default=4, help="每次更新累积的窗口数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--context-steps", type=int, default=0,
                   help="使用同一真人片段的前序连续画面和动作数，0 至 4，默认 0 保持单帧训练")
    p.add_argument("--max-new-tokens", type=int, default=128)
    return p.parse_args(argv)


def main(argv=None):
    try:
        run(parse_args(argv))
    except (OSError, ValueError, RuntimeError, ImportError, FloatingPointError, KeyError) as exc:
        print(f"微调或对比未完成。{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
