# 第三阶段 · 动作微调与新旧模型对比

沿用已部署的单卡 Linux 云机。正常运行仍用 `bash deploy.sh` 准备环境、`bash run.sh` 启动服务。Windows 端仍保留 SSH 隧道和客户端两个窗口。**只有主动执行 `bash finetune.sh` 才会进入离线流程。** 工具不自动切换部署，不上传数据，不修改基础模型。

## 训练前

1. 确保两端代码均已更新。在服务端项目目录正常执行一次 `bash deploy.sh`。如设置了 `LUMINE_DATA_DIR`，所有命令使用同一个值。脚本复用部署环境中的 PyTorch、Transformers 和 safetensors，不安装其他依赖。
2. 记下旧模型完整路径。若要比较实机任务表现，先用 `MODEL_VERSION_MODE=full bash run.sh quest` 启动旧模型，按[配套客户端第三阶段指南](https://github.com/Hacky4212/lumine_client/blob/main/docs/PHASE3.zh-CN.md)的菜单 15 记录旧批次。新旧两批保持代码、档位、采样、画面、指令与游戏起点一致。
3. 客户端用菜单 10 筛选，再用菜单 13 生成 `training_*` 目录。`quest` 与 `balanced` 选择 `reasoning` 并填实际历史轮数，`instant` 选择 `instant`。核对导出提示词、图片和指令，再将**整个目录**通过自己的安全通道传到云机仓库外。不要提交游戏画面、训练数据、云端配置或权重到 Git。
4. 停客户端，正常停止云端推理进程。仅断开 SSH 或退出 tmux 客户端可能留下后台服务。训练与同一检出目录的部署、推理共用互斥锁。训练占用一张支持 BF16 的 GPU，另需主机内存和磁盘空间。完整候选需要额外容纳一份基础模型，另留适配器、缓存和报告空间。推理可运行并不保证训练时显存足够。

## 检查与训练

在云端服务端仓库根目录的同一个 Bash 终端运行。输入绝对路径。输出必须是仓库、输入数据和模型目录之外的全新目录。

~~~bash
read -r -p "已上传的 training_ 目录 " data
read -r -p "全新输出目录 " out
bash finetune.sh --dataset "$data" --check
~~~

检查计划中的 `settings.base`、`base_version`、提示词模式和训练、验证窗口数量。默认基础模型来自上次部署，另选本地基础模型时给检查和训练两条命令都加 `--base "$old"`。`--check` 会复用[第二阶段验收](VALIDATE_DATASET.zh-CN.md)，核对提示词绑定、目标层和完整模型指纹，不加载 GPU，也不估算峰值显存。全量计算指纹需要读取所有分片。

确认验证集非空、基础模型和数据正确后执行。

~~~bash
bash finetune.sh --dataset "$data" --output "$out"
~~~

- 固定视觉编码器与原始模型参数。仅训练语言模型自注意力的 `q_proj`、`v_proj` 两组 LoRA 增量。默认秩 8、alpha 16、学习率 0.0001、1 轮，按单窗口前向，每 4 个窗口累积更新一次，轮末不足 4 个也会更新。可用 `--max-steps 1` 在另一个新目录先验证一次更新。
- 以当前观测图和匹配的系统提示词为输入，损失只计算真人动作词元，包含动作起止标记。后续结果图、判定及备注不作模型输入。即使选择推理提示词，当前训练仍只监督单帧动作，不补写思考内容或多轮历史。
- 默认训练序列上限 4096 个词元。超长样本会中止，核查模板、分辨率与显存后可用 `--max-length` 调整。自由生成默认最多 128 个新词元，截断而无法解析的动作计错。用 `bash finetune.sh --help` 查看参数。
- 缺少独立验证会话时，常规训练和对比会拒绝运行。可先补采并重新筛选。明确只需要适配器时加 `--adapter-only`，这次不生成完整模型或对比结论。后续使用[单独合并工具](MERGE_LORA.zh-CN.md)时，确保验证会话从未用于该模型的训练。

## 怎么读结果

先看 `complete.json`。成功完成默认流程时 `compared` 为 true，`auto_deployed` 为 false。**没有完成记录时不要部署该目录。** 失败或中断后保留原目录供排查，重新运行请换新输出路径。

| 文件 | 用途 |
|---|---|
| `plan.json`、`steps.jsonl` | 核对数据与提示词摘要、代码、基础模型路径、参数、训练损失和更新步数 |
| `adapter/` | 仅含增量与说明，不能直接交给推理服务 |
| `candidate/` | 独立完整模型。`merge.json` 记录原模型和新模型完整指纹及 MTP 权重校验值 |
| `baseline.json`、`comparison.json`、`离线对比.md` | 原模型逐窗得分、成对结果、各任务汇总及退步数量 |

同一组独立验证画面先测旧模型，再测**实际合并并重新加载**的候选模型。合并使用原分片副本，保留 MTP 等非目标权重。以 `clip_id`、`tick` 和输入图摘要配对。

- 给定正确动作前缀时，平均负对数似然越低越好，词元准确率越高越好。两者都按目标词元数加权。
- 自由生成从相同观测和空白助手回复开始，使用贪心解码。检查格式、整批动作、六段按键和位移。可解析的思考块后接动作也可计分。无效输出计作错误，位移与滚轮误差仅在有效输出中计算，需同时看可解析率。
- 离线评分衡量与示范动作的一致性。它不运行在线 SASH 历史、强制思考、MTP 推测或游戏执行。小样本改善不足以证明任务成功率提高。保留一批未参与调参的独立复测任务，并检查新出现的错误、接管、风险和时延。

已有两份同架构、同配置、同词表的完整模型时，可在同一验证集上单独重测。此命令不训练、不合并。对外部模型请自行核实验证集没有参与其历史训练。

~~~bash
read -r -p "旧模型目录 " old
read -r -p "新模型目录 " new
read -r -p "新的对比输出目录 " compare
bash finetune.sh --base "$old" --dataset "$data" --compare-only "$new" --output "$compare"
~~~

## 手动复测和回退

保留 `plan.json` 中 `settings.base` 指向的原目录。检查完成记录与报告后，如决定复测候选，执行已有的本地模型部署命令。启动后在 Windows 运行 `python run.py --check-server`，核对完整指纹与 `complete.json` 中的 `model_version` 相同。

~~~bash
bash deploy.sh --source local --model-dir "$out/candidate" && MODEL_VERSION_MODE=full bash run.sh quest
~~~

客户端菜单 15 分开记录旧、新两批同编号试验并复核，再用菜单 14 比较。若使用 `balanced`，前后都换成 `balanced`。现有 MIR M 编号复测对应这两个推理档位。原始任务、起点和证据可复现性需要人工核对。

切回旧模型时，先停客户端和候选服务，指定保存的旧目录重新部署。裸跑 `bash run.sh` 使用最近一次成功部署的目录。回退后核对服务指纹应与 `base_version` 一致。

~~~bash
read -r -p "旧模型目录 " old
bash deploy.sh --source local --model-dir "$old" && MODEL_VERSION_MODE=full bash run.sh quest
~~~

## 本地测试

在服务端已安装依赖的环境中执行 `python -B -m unittest tests.test_finetune tests.test_merge_lora tests.test_finetune_launch`。集成测试在临时目录生成随机小型 Qwen3.5 多模态模型和合成样本，检查真实反向传播、合并、重载、重复比较与失败保护。缺少训练依赖时该项跳过。启动脚本测试需要 Linux 和 flock。这些测试不下载正式权重，不访问游戏。
