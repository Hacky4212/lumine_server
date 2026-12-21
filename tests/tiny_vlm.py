"""Build a disposable CPU Qwen3.5 checkpoint using synthetic data only."""

import json
from pathlib import Path

from sash import special_tokens as st
from tools import prepare_model


PAD = "<|endoftext|>"
VIDEO = "<|video_pad|>"
VOCAB_SIZE = max(st._EXPECTED.values()) + 1
HIDDEN = 16
CHAT = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message.role + '\\n' }}"
    "{% if message.content is string %}{{ message.content }}"
    "{% else %}{% for part in message.content %}"
    "{% if part.type in ['image', 'image_url'] %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% elif part.type == 'text' %}{{ part.text }}{% endif %}"
    "{% endfor %}{% endif %}{{ '<|im_end|>\\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def _processor(root):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor

    # A byte-level vocabulary supports arbitrary prompts without learning merges.
    # Fill unused IDs so serialization never renumbers the production boundaries.
    tokens = sorted(pre_tokenizers.ByteLevel.alphabet())
    i = tokens.index("Ċ")  # Byte-level encoding of LF.
    tokens[i], tokens[st.NEWLINE_ID] = tokens[st.NEWLINE_ID], tokens[i]
    tokens.extend(f"_unused_{j}" for j in range(len(tokens), VOCAB_SIZE))
    special = {token: n for token, n in st._EXPECTED.items() if token != "\n"}
    special.update({PAD: st.IM_END_ID - 2, "<|im_start|>": st.IM_END_ID - 1,
                    VIDEO: st.IMAGE_PAD_ID + 1, st.ACTION_SEP: st.ACTION_END_ID + 1})
    for token, n in special.items():
        tokens[n] = token
    backend = Tokenizer(models.BPE(vocab={t: n for n, t in enumerate(tokens)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token=PAD, eos_token=st.IM_END,
                                       extra_special_tokens=list(special), model_max_length=16384)
    st.validate(tokenizer)
    image_processor = Qwen2VLImageProcessor(patch_size=16, temporal_patch_size=2, merge_size=2,
                                            size={"shortest_edge": 4096, "longest_edge": 4096})
    processor = Qwen3VLProcessor(image_processor=image_processor, tokenizer=tokenizer,
                                 video_processor=Qwen3VLVideoProcessor(), chat_template=CHAT)
    processor.save_pretrained(root)
    # Lumine2 also expects a standalone image processor configuration.
    image_processor.to_json_file(root / "preprocessor_config.json")


def make_base(root: Path) -> Path:
    """Populate an empty test directory with a tiny image/text model and unused MTP tensors."""
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Expected an empty test directory: {root}")
    _processor(root)
    config = Qwen3_5Config(
        text_config=dict(vocab_size=VOCAB_SIZE, hidden_size=HIDDEN, intermediate_size=32,
                         # The Qwen3.5 generation cache queries a recurrent layer even on prefill.
                         num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
                         linear_num_key_heads=1, linear_num_value_heads=1,
                         linear_key_head_dim=16, linear_value_head_dim=16, num_attention_heads=1,
                         num_key_value_heads=1, head_dim=16, max_position_embeddings=16384,
                         rope_parameters=dict(rope_type="default", rope_theta=10000.0,
                                              partial_rotary_factor=1.0, mrope_section=[2, 3, 3]),
                         pad_token_id=st.IM_END_ID - 2, eos_token_id=st.IM_END_ID),
        vision_config=dict(hidden_size=HIDDEN, out_hidden_size=HIDDEN, intermediate_size=32,
                           depth=1, num_heads=1, patch_size=16, spatial_merge_size=2,
                           temporal_patch_size=2, num_position_embeddings=16),
        image_token_id=st.IMAGE_PAD_ID, video_token_id=st.IMAGE_PAD_ID + 1,
        vision_start_token_id=st.VISION_START_ID, vision_end_token_id=st.VISION_END_ID,
        tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(7)
        model = Qwen3_5ForConditionalGeneration(config)
        config.architectures = [model.__class__.__name__]
        config.save_pretrained(root)
        state = model.state_dict()
        # HF training ignores the extra MTP head. Its original bytes must survive export.
        state["mtp.norm.weight"] = torch.randn(HIDDEN)
        second = {"lm_head.weight": state.pop("lm_head.weight"),
                  "mtp.fc.weight": torch.randn(HIDDEN, HIDDEN * 2)}
    sizes, mapping = 0, {}
    for i, shard in enumerate((state, second), 1):
        name = f"model-{i:05d}-of-00002.safetensors"
        save_file(shard, root / name, metadata={"format": "pt"})
        sizes += sum(t.nbytes for t in shard.values())
        mapping.update(dict.fromkeys(shard, name))
    index = {"metadata": {"total_size": sizes}, "weight_map": mapping}
    (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    prepare_model.validate(root)
    return root
