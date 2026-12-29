"""Action supervision with optional short history, independent of the live service."""
import io
import math
from pathlib import Path
import random
import re

from PIL import Image
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from sash import special_tokens as tokens
from tools.tuning_data import image_bytes


TARGET = re.compile(r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)")


class LowRank(nn.Module):
    """FP32 trainable matrices, frozen original projection. B starts at zero."""
    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(base, nn.Linear) or not 0 < rank <= min(base.in_features, base.out_features):
            raise ValueError("目标层或 LoRA 秩不匹配")
        self.base = base
        self.scale = alpha / rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        original = self.base(x)
        delta = F.linear(F.linear(x.float(), self.a), self.b)
        return original + (delta * self.scale).to(original.dtype)


def attach(model, rank, alpha, names):
    model.requires_grad_(False)
    modules = {}
    for name in names:
        if not TARGET.fullmatch(name):
            raise ValueError("适配器目标层不在许可范围内")
        parent, attr = name.rsplit(".", 1)
        layer = model.get_submodule(parent)
        layer_adapter = LowRank(getattr(layer, attr), rank, alpha)
        setattr(layer, attr, layer_adapter)
        modules[name] = layer_adapter
    if not modules or sum(p.requires_grad for p in model.parameters()) != 2 * len(names):
        raise ValueError("未能隔离 LoRA 参数")
    return modules


def load(base, device):
    from transformers import AutoProcessor, GenerationConfig, Qwen3_5ForConditionalGeneration
    processor = AutoProcessor.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    tokens.validate(processor.tokenizer)
    if len(processor.tokenizer.encode(tokens.ACTION_SEP, add_special_tokens=False)) != 1:
        raise ValueError("检查点没有标准动作分隔符")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("需要支持 BF16 的 CUDA 显卡。CPU 模式仅建议小模型测试。")
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(base), local_files_only=True, use_safetensors=True, dtype=dtype, attn_implementation="sdpa",
        output_loading_info=True)
    extras = [key for key in info.get("unexpected_keys", []) if not key.startswith(("mtp.", "model.mtp."))]
    if extras or any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"模型参数加载不完整 {str(info)[:400]}")
    # Do not inherit checkpoint-specific decoding options from generation_config.json.
    model.generation_config = GenerationConfig()
    return model.to(device), processor


def encode(processor, row, device, max_length):
    """Mirror sash.server._tokenise; never append the generic <think> prefix."""
    history = row.get("history", ())
    messages = [{"role": "system", "content": row["prompt"]}]
    for step in history:
        messages.append({"role": "user", "content": [{"type": "image"}]})
        messages.append({"role": "assistant", "content": step["action"]})
    current = [{"type": "image"}]
    if row.get("frame_text"):
        current.append({"type": "text", "text": row["frame_text"]})
    messages.append({"role": "user", "content": current})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    text += "<|im_start|>assistant\n"
    if text.count(tokens.IMAGE_PAD) != 1 + len(history):
        raise ValueError("历史与当前观测图数量不匹配")
    images = []
    for step in (*history, row):
        with Image.open(io.BytesIO(image_bytes(step))) as source:
            images.append(source.convert("RGB"))
    batch = processor(text=[text], images=images, return_tensors="pt", add_special_tokens=False)
    encoded = {k: v.to(device) for k, v in batch.items() if k in
               {"input_ids", "attention_mask", "mm_token_type_ids", "pixel_values", "image_grid_thw"}}
    if "pixel_values" not in encoded or "image_grid_thw" not in encoded:
        raise ValueError("图像预处理没有生成视觉输入")
    ids = encoded["input_ids"]
    if (ids.shape[0] != 1 or not (ids == tokens.IMAGE_PAD_ID).any()
            or encoded["image_grid_thw"].shape[0] != len(images)):
        raise ValueError("图像占位符缺失")
    target_ids = processor.tokenizer.encode(row["action"], add_special_tokens=False)
    if (not target_ids or target_ids[0] != tokens.ACTION_START_ID or target_ids[-1] != tokens.ACTION_END_ID
            or processor.tokenizer.decode(target_ids, skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False) != row["action"]):
        raise ValueError("动作分词无法无损还原")
    if ids.shape[1] + len(target_ids) > max_length:
        raise ValueError("样本超过序列长度上限，请调整 --max-length，工具不会截断动作")
    return encoded, ids.new_tensor([target_ids])


def action_logits(model, prefix, target):
    """Only the assistant action contributes to CE, including its first and last delimiters."""
    batch = dict(prefix)
    tail = target[:, :-1]
    batch["input_ids"] = torch.cat((prefix["input_ids"], tail), dim=1)
    for key, fill in (("attention_mask", 1), ("mm_token_type_ids", 0)):
        if key in prefix:
            batch[key] = torch.cat((prefix[key], prefix[key].new_full(tail.shape, fill)), dim=1)
    # Last prompt position predicts action_start, final input predicts action_end.
    # Computing the LM head for all vision/prompt positions wastes several GB.
    logits = model(**batch, use_cache=False, logits_to_keep=target.shape[1]).logits.float()
    if logits.shape[:2] != target.shape:
        raise ValueError("模型没有返回预期的动作位置")
    return logits


def loss_for(logits, target):
    loss = F.cross_entropy(logits[0], target[0])
    if not torch.isfinite(loss):
        raise FloatingPointError("动作损失非有限值，已中止")
    return loss


def train(model, processor, rows, opts, names, output, log):
    modules = attach(model, opts.rank, opts.alpha, names)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=opts.lr, weight_decay=0.0)
    shuffle = random.Random(opts.seed)
    order = list(range(len(rows)))
    steps = 0
    seen = 0
    for epoch in range(opts.epochs):
        shuffle.shuffle(order)
        for offset in range(0, len(order), opts.accumulate):
            indices = order[offset:offset+opts.accumulate]
            optimizer.zero_grad(set_to_none=True)
            total = 0
            for index in indices:
                prefix, target = encode(processor, rows[index], opts.device, opts.max_length)
                loss = loss_for(action_logits(model, prefix, target), target)
                (loss / len(indices)).backward()
                total += loss.detach().item()
                seen += 1
                del prefix, target, loss
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            log(dict(epoch=epoch+1, step=steps, samples=seen, mean_loss=total/len(indices),
                     grad_norm=norm.item()))
            if opts.max_steps and steps >= opts.max_steps:
                break
        if opts.max_steps and steps >= opts.max_steps:
            break
    tensors = {}
    for name, module in modules.items():
        tensors[name+".lora_A"] = module.a.detach().cpu().contiguous()
        tensors[name+".lora_B"] = module.b.detach().cpu().contiguous()
    if not steps or not all(torch.isfinite(t).all() for t in tensors.values()) or not any(
            t.any() for k, t in tensors.items() if k.endswith(".lora_B")):
        raise RuntimeError("适配器没有产生有效更新")
    save_file(tensors, str(Path(output) / "adapter.safetensors"))
    return dict(steps=steps, samples=seen, trainable_parameters=sum(p.numel() for p in params))


@torch.inference_mode()
def predict(model, processor, row, opts):
    from transformers import GenerationConfig
    prefix, target = encode(processor, row, opts.device, opts.max_length)
    logits = action_logits(model, prefix, target)
    nll = loss_for(logits, target).item()
    correct = int((logits.argmax(-1) == target).sum().item())
    del logits
    # Generate again from the prefix alone. No teacher-forced suffix is reused.
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=opts.max_new_tokens,
                              pad_token_id=tokens.IM_END_ID, eos_token_id=list(tokens.STOP_IDS),
                              use_cache=True)
    generated = model.generate(**prefix, generation_config=config)
    answer = generated[0, prefix["input_ids"].shape[1]:].tolist()
    if answer and answer[-1] == tokens.IM_END_ID:
        answer.pop()
    text = processor.tokenizer.decode(answer, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return text, dict(nll=nll, correct_tokens=correct, tokens=target.numel())
