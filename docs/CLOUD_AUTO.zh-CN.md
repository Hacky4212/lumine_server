# 云服务器部署与单卡自适应运行

在 Linux 云机上手动拉好 Server 后，进入项目根目录。游戏和 Client 在本地 Windows 运行。以下示例假定项目位于 `/workspace/lumine_server`，请替换为云机上的实际路径。

| 操作 | 在项目根目录执行 | 结果 |
|---|---|---|
| 首次部署或手动更新代码后 | `bash deploy.sh` | 按当前代码准备环境和模型，验证成功后退出 |
| 日常启动或重连 | `bash run.sh` | 在 SSH 终端中进入已有 tmux 会话，或创建会话并启动推理 |
| 只检查当前环境 | `bash deploy.sh --check` | 检查工具、GPU 和已有环境，不安装 |
| 停服后修复环境 | `bash deploy.sh --repair` | 重新执行依赖安装和检查 |

**代码由你手动管理。** 部署和启动都不会拉取、切换或合并 Server 代码。需要首次手动克隆、配置 Git 读取权限或排查安装问题时，参阅 [Server环境工具与安装命令.txt](Server环境工具与安装命令.txt)。

## 第一次部署

推荐 Ubuntu 22.04 或 24.04 x86_64。先确认 `nvidia-smi` 能看到受支持的 GPU，宿主机驱动分支至少为 580。模型约 18 GiB，另需为系统软件、Python 环境、编译临时文件和缓存预留空间。请确认系统盘和持久化数据盘都有可用空间。

默认数据目录为**仓库绝对路径加 `-data`**。若要使用另一块持久化数据盘，先执行 `export LUMINE_DATA_DIR=/mnt/data/lumine_server-data`。之后每个用于部署、检查、修复或启动的新终端都要先设置相同的值。修改变量不会迁移旧数据。

```bash
cd /workspace/lumine_server
bash deploy.sh
```

脚本检查工具、GPU 和驱动，按需补齐系统包、CUDA Toolkit 和 Python 依赖，运行 GPU 内核自检，然后准备并校验模型和分词器。缺系统包时需要 root 或 sudo。脚本不会替换主机驱动。系统包与 Toolkit 使用系统安装位置。

**已有模型**时，可将上面的部署命令换成 `bash deploy.sh --model-dir /workspace/Lumine2-model --source local`，把示例路径改成已有模型的实际路径。部署成功后会保存路径。`--source local` 仅禁止下载模型，补装依赖仍可能联网。

**需要下载模型**时，默认先尝试 Hugging Face，再尝试 ModelScope。可用 `--source hf` 或 `--source modelscope` 限定来源。下载中断后用原参数重跑，脚本会复用已通过校验的文件。遇到损坏或冲突文件时，保留原目录，用 `--model-dir` 指定新的外部目录。

## 文件存放位置

本例数据目录为 `/workspace/lumine_server-data`。下表均为相对于该目录的路径。**数据和模型都必须放在仓库之外**，不能使用仓库本身、仓库子目录或指向这些位置的软链接。

| 路径 | 内容 |
|---|---|
| `.venv/` | 推理用 Python 环境与依赖 |
| `.install-cache/` | 启动配置、安装工具和编译缓存 |
| `.install-cache/deployment.txt` | 部署成功时记录的实际版本、硬件与安装命令 |
| `models/Lumine2/` | 默认模型目录 |
| `logs/server.jsonl` | 推理服务日志 |

在项目根目录可用下列命令查看当前机器的安装记录。

```bash
cat "${LUMINE_DATA_DIR:-$(pwd -P)-data}/.install-cache/deployment.txt"
```

## 日常启动与检查

在云端项目根目录执行以下命令。默认使用主线任务模式 `quest`，每次启动按可用显存、CPU 配额和系统内存选择参数。

```bash
cd /workspace/lumine_server
bash run.sh
```

通常只需上面这两行，无需手动执行 `tmux new`。`deploy.sh` 会在部署时补装缺少的 tmux。旧环境如果已有 tmux，更新脚本后可直接使用。

| 场景 | 操作和结果 |
|---|---|
| 首次运行或云机重启 | 脚本创建 `lumine-server` 会话并启动推理，等待出现 `Uvicorn running`。云机重启会清空原会话。 |
| 离开并保持推理 | 按 **Ctrl+B**，松开后按 **d**。SSH 断开后服务可继续运行。 |
| 重新连接 | 用同一 Linux 用户在项目目录执行 `bash run.sh`。已有会话时只进入，已在其他 tmux 会话中时自动切换。重连不会更换模式。若指定 `analysis` 时另一个模式正在运行，脚本会提示先停服。 |
| 以前在 `lumine-deploy` 等会话中用旧版 `run.sh` 启动 | 脚本优先回到本项目的推理进程所在窗格。若服务运行在 tmux 外，请到原终端管理，脚本不会再启动一个实例。 |
| 手动建过空的 `lumine-server` 会话 | 进入后若只有命令提示符，在该会话内回到项目目录再执行一次 `bash run.sh`。脚本不会向已有终端发送按键。 |
| 正常停服 | 先停游戏客户端，再在推理窗口按 **Ctrl+C**。自动创建的服务窗口会随程序结束。 |
| 启动失败 | 查看窗口中的错误，看到 `Press Enter` 时按回车关闭该窗口。排除错误后重新运行。 |

在另一个云端终端或离开会话后检查服务。`tmux ls` 只能确认会话是否存在。

```bash
curl -fsS http://127.0.0.1:8000/health
```

确认返回的 `status` 为 `ok`、`engine` 为 `sash`。可查看 `gpu`、`arch_name`、`gpu_total_mib`、`cpu_slots`、`ram_total_mib`、`omp_num_threads` 和 `max_len`，核对本次启动选择的参数。

需要由其他进程管理服务时用 `bash run.sh --foreground`，也可用 `bash run.sh --foreground compact` 指定模式。标准输入或输出没有连接终端时自动采用前台方式，进程退出时返回原退出码。前台模式与 tmux 模式共用部署锁。

服务监听云端 `127.0.0.1:8000`。已有 SSH 转发可继续用。如需新建，在**本地电脑**终端执行以下命令，按实际情况替换 SSH 登录名、主机地址和端口。保持隧道连接，本地 Client 使用 `http://127.0.0.1:8000`。详见[客户端联调教程](https://github.com/Hacky4212/lumine_client/blob/main/docs/CLOUD_PLAY.zh-CN.md)。

```bash
ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 -o ExitOnForwardFailure=yes -p 22 user@host
```

## 手动更新后的操作

先停客户端，在服务端运行窗口按 Ctrl+C 停止服务。自行保存修改并手动拉取需要的版本后，回到原项目根目录执行 `bash deploy.sh`。脚本按当前文件检查依赖和模型，复用已通过检查的内容。完成后按需执行 `bash run.sh`。日常开机使用已部署的版本，直接执行 `bash run.sh` 即可。

## 自动选择规则

先核对计算能力。当前 Linux NVIDIA 安装器支持 **SM89、SM90、SM120**。24、32、48、84 GB 等容量均按实际检测值处理，单凭显存不能推断显卡是否兼容。比如 SM80 即便有 80 GB，也不会被当作 SM90 启动。多卡默认取当前 CUDA 设备，不叠加显存。要指定某张卡，安装和启动前在相应终端设置 `export CUDA_VISIBLE_DEVICES=GPU-实际UUID`。

| 启动时空闲显存 | 上下文上限 | 近期动作帧上限 | 思考历史上限 |
|---|---:|---:|---:|
| 至少 18 GiB | 128K | 120 | 15 |
| 16 到不足 18 GiB | 64K | 48 | 8 |
| 14 到不足 16 GiB | 32K | 22 | 6 |
| 不足 14 GiB | 暂停加载，先排查同卡占用 | — | — |

这些是启动预算。实际能否运行取决于驱动、内核、可用显存和模型加载结果。128K 对应当前检查点的训练长度，显存更多时优先保留余量。引擎根据架构选择具体计算内核。

| 云机规格 | 推理线程设置 | 编译并发示例 |
|---|---:|---:|
| 14C / 48 GB | 7 | 2 |
| 14C / 64 GB | 7 | 3 |
| 16C / 94 GB | 8 | 4 |
| 16C / 96 GB | 8 | 4 |
| 20C / 64 GB | 8 | 3 |
| 20C / 90 GB | 8 | 4 |

表中假设相应 CPU 配额完整可用，系统内存按 GiB 估算并已用约 4 GiB。实际使用进程亲和性和容器配额中较小的 CPU 数，内存按宿主机可用量和容器剩余额度取小值。系统和容器的读数可能包含缓存。

- 运行时给 OpenMP、MKL、OpenBLAS 设置相同的线程上限，取可用 CPU 数的一半向下取整，最少 1、最多 8。剩余系统内存不足 8 GiB 时上限为 2。
- 编译时优先遵循显式 `MAX_JOBS`。自动模式预留 6 GiB，再按每 16 GiB 可用内存、每 4 个 CPU 分配一个编译任务，取较小值并限定 1 到 4。无法读到可用内存时选 1。
- `quest` 默认在连续 24 步未思考时于第 25 步强制思考。`balanced` 改为 120 步。`instant` 关闭思考，最多保留 64 帧。`compact` 将上下文上限再限制到 64K。显存不足时仍遵循更小的自动上限。

## 选择启动模式

同一张卡只运行一个实例。切换前先停客户端，再在 Server 窗口按 Ctrl+C。以下命令任选一条执行。

| 需要 | 启动命令 |
|---|---|
| 主线任务，默认开启思考 | `bash run.sh quest` |
| 复盘疑难用例，逐次请求分析 | `bash run.sh analysis` |
| 降低强制思考频率 | `bash run.sh balanced` |
| 仅生成动作 | `bash run.sh instant` |
| 显存紧张时限制上下文 | `bash run.sh compact` |

`analysis` 沿用 `quest` 的显存、历史和采样设置，仅把强制分析间隔改为 1。每次推理请求都从分析标记开始，一次请求可包含多帧键鼠动作。分析内容仍可能为空。频繁生成分析会改变动作上下文，可能降低响应速度。建议用它复查具体问题，日常跑测可继续使用 `quest`。

排查主线中途反复重置时，可查看非流式推理响应的 `X-Evaluation-Timing`。`has_frame_text` 表示同一条消息包含画面和文字，`context_reset_sources` 记录重置上下文的原因，`cache_flush_sources` 记录保留历史的缓存刷新原因。这些字段不包含提示原文，无需更改启动命令或配置。

启动后用 `curl -fsS http://127.0.0.1:8000/health` 核实 `reasoning` 为 `true`、`force_thinking_steps` 为 `1`。要恢复默认模式，先停客户端和服务端，再执行 `bash run.sh`。旧式 `start.sh` 入口可在原命令后追加 `--force-thinking-steps 1`，请保持推理模式开启。

预热或长局显存不足时，先检查同卡上其他进程的占用，再尝试 `compact`。旧式手动安装和启动参数见[安装参考](INSTALL.zh-CN.md#step-1)。
