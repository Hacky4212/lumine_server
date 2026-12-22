# 离线合并 LoRA

在服务端仓库根目录运行。需要 Python 3.11+ 和 NumPy，可使用项目现有环境。合并仅用 CPU，输入均为本地目录。

~~~bash
python tools/merge_lora.py --base /data/Lumine2 --adapter /data/runs/adapter-01 --output /data/candidates/model-01
python tools/prepare_model.py --check --model-dir /data/candidates/model-01
~~~

输出目录必须尚不存在，且位于基础模型和适配器目录之外。输出盘至少要能再容纳一份完整模型和一份适配器。工具会多次顺序读取分片来计算完整指纹。

## 输入与合并方式

- 基础模型须通过 prepare_model 的本地检查。适配器须有已完成的 **adapter.json**，其中 schema 为 lumine2.lora.v1，base_version 为训练所用基础模型的 full-sha256-v1 完整指纹，rank、alpha 为正整数。sha256 字段须记录 adapter.safetensors 的 SHA-256。抽样指纹不能用于合并。
- modules 列表仅允许语言模型自注意力层的 q_proj 和 v_proj，例如 model.language_model.layers.3.self_attn.q_proj。每个模块必须恰有两个 F32 张量，名称以 .lora_A 和 .lora_B 结尾，形状分别为 [rank, in] 和 [out, rank]。
- 工具先复制原始分片、索引及完整指纹覆盖的配置、分词器和聊天模板资源，核对副本指纹后，再按原始 safetensors 的偏移分块写入 W + (alpha / rank) × (B @ A)。运算用 FP32，结果写回原始 BF16、F16 或 F32。分片头、索引和其他权重保持原字节，所有 mtp.* 张量逐个比对合并前后的 SHA-256。

## 如何确认结果

只有结构检查、指纹和 MTP 校验全部通过后，工具才将临时副本发布到目标目录。出现非有限值、溢出、零增量或舍入后完整指纹没有变化时会失败。成功时 **merge.json** 记录 base_version、model_version、adapter_sha256、适配器清单摘要、目标模块和各 MTP 张量摘要。

摘要用于核对内容一致性。请使用来源可信的基础模型和适配器。导出工具不会下载模型、启动服务或切换线上权重。单独合并的候选需保留 `merge.json`，先用 `finetune.sh --compare-only` 做独立验证，再按[复测与回退说明](FINETUNE.zh-CN.md)用 `bash run.sh --candidate "$compare" quest` 在前台试跑。传入对比输出目录，保留日常启动配置。

在仓库根目录运行合成分片测试。

~~~bash
python -B -m unittest tests.test_merge_lora
~~~
