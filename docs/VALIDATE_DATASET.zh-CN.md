# 离线验收人类示范数据

在服务端仓库根目录使用带 Pillow 的 Python，传入包含 `manifest.json` 的目录。

```bash
python -B tools/validate_dataset.py --dataset /data/selected
```

工具只读取本地筛选包，无需 GPU、模型权重或运行中的服务。通过时退出码为 0，输出一行 JSON，包含两组样本数和去重后的图片数。失败时退出码为 1，标准错误指出首个问题。行内错误会标明文件和行号。修正源数据后重新导出整包。

## 验收范围

- `manifest.json` 采用 `lumine2.dataset.v1`，`counts` 给出 `train` 和 `validation` 的行数，`sha256` 按文件名给出两个 JSONL 文件的原始字节摘要。`train.jsonl` 至少一条，`validation.jsonl` 可为空文件。额外审计文件不参加验收。
- 每行是一个 UTF-8 的 `lumine2.sample.v1` 对象。仅接收已复核、标记成功的人工示范或纠错，核对任务、判定来源、游戏、指令、分组、片段和帧序号。
- 复用服务端动作解析器。动作必须是无思考的六片标准格式，只允许 `LB RB MB W A S D G`。`key_slices` 逐片匹配解析后的键名。`raw_delta` 的前两项为总位移，第三项为滚轮格数乘以 120。
- 输入和结果均使用 `images/<小写 SHA-256>.jpg`。检查文件哈希和 JPEG 完整解码，拒绝路径越界、符号链接、目录连接和硬链接。
- 同一片段只能属于一个分组，片段内帧序号不得重复。训练和验证不能共享分组、片段或任一角色的图片。游戏、指令、输入图片摘要相同的记录，无论动作重复还是冲突都拒收。

验收只能确认包内记录与内容一致。任务是否真实完成仍需依据原始画面与复核记录判断。

运行合成数据测试可执行 `python -B -m unittest tests.test_validate_dataset`。
