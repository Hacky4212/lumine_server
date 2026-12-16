# RTX 4090 24 GB 云端推理指南

换租不同显卡或 CPU 时，优先使用[自动配置](CLOUD_AUTO.zh-CN.md)中的 `bash start-auto.sh`。本文保留固定 4090 档位及原启动命令。

一台 Linux 云机独占 RTX 4090 跑 Server，本地 Windows 跑游戏和 Client。推荐先用 **`quest`**，保留 128K 上下文和思考能力。只需改云端启动命令，本地游戏配置可以沿用。使用 32 GB 卡的旧环境仍可按[原教程](CLOUD_32G.zh-CN.md)操作。

**已装好环境并更新代码**　进入云端含 `start.sh` 的目录，运行 `bash start-4090.sh quest`。等到 `Uvicorn running` 后按[第 3 节](#connect)检查本地连接。SSH 隧道要指向当前这台 4090。

## 1. 首次换机或更新

在 Windows PowerShell 建立隧道并登录。若已连接新云机并转发相同端口，沿用原窗口。

```powershell
$sshPort = Read-Host "平台给出的 SSH 端口"
$sshTarget = Read-Host "用户名@主机名"
ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -p $sshPort -L 127.0.0.1:8000:127.0.0.1:8000 $sshTarget
```

以下命令在云端执行。先看 GPU 名称、总显存、空闲显存和数据盘空间。示例使用 `/workspace`，按平台实际的持久化目录替换。若有多张卡，可提前设置 `export CUDA_VISIBLE_DEVICES=GPU-实际UUID`，让安装、检查和启动使用同一张卡。

```bash
nvidia-smi --query-gpu=name,uuid,memory.total,memory.free --format=csv
df -h /workspace
```

根据当前环境选择下列一种方式。**本次更新包含引擎代码和共用脚本，需更新整个 Server 仓库。** 单独复制 `start-4090.sh` 无法完成升级。

### A. 云端已有独立仓库

核对 `origin` 指向 `Hacky4212/lumine_server`。先停客户端和本次要更新的 Server，在前台按 `Ctrl+C` 即可。确认在 `main` 分支且没有待保留的本地改动，再更新。

```bash
cd /workspace/lumine_server
git remote get-url origin
git status -sb
git pull --ff-only origin main
```

原路径下的环境和权重可继续用。若从其他机型切换到 4090，先做第 2 节的 GPU 检查。虚拟环境缺失或编译扩展不兼容时使用下方的新环境安装方法。

### B. 新租的空白实例，或原来使用上游单仓

在新的目录克隆，旧目录可以保留回退。如果凭据仅在 Windows 上可用，可用后面的本地打包方式将代码送到云端。

```bash
cd /workspace
git clone https://github.com/Hacky4212/lumine_server.git
cd lumine_server
```

**全新实例**　优先复用数据盘上的完整模型目录。若没有权重，按照[模型准备说明](INSTALL.zh-CN.md#step-3)下载。下方第一行仅在已安装 `hf` 且需要下载时执行。确认模型目录包含 `config.json`、权重分片、分词器和处理器文件。Ubuntu 22.04 / 24.04 x86_64 需要可用的 NVIDIA 驱动，自动安装可准备缺失的 CUDA Toolkit 13.0，已有 Toolkit 选择 13.0 或 13.3。

```bash
hf download LumineResearch/Lumine2 --local-dir /workspace/Lumine2-model
```

```bash
bash install.sh --model-path /workspace/Lumine2-model
```

安装会执行 GPU 检查，成功后保存路径。新实例可以复用模型文件，不建议直接搬旧机的 `.venv` 或编译缓存。如果编译时系统内存吃紧，试 `MAX_JOBS=2 bash install.sh --model-path /workspace/Lumine2-model`。

**同一台机器已有可用的原版环境**　可以在新代码目录指定原解释器和模型，保留原来需要的 CUDA 库路径。以下变量仅对当前终端有效，按实际路径填写。

```bash
export PYTHON_BIN=/workspace/Lumine2/server/.venv/bin/python
export MODEL_PATH=/workspace/Lumine2-model
```

<details>
<summary>可选 · 云端无法直接访问仓库时，从 Windows 上传当前提交</summary>

在另一个本地 PowerShell 窗口执行。打包只包含本地已提交的 Server 代码和测试资源。下载模型、配置环境仍按上方说明处理。

```powershell
Set-Location "$env:USERPROFILE\Desktop\lumine2-server"
$sshPort = Read-Host "SSH 端口"
$sshTarget = Read-Host "用户名@主机名"
$archive = Join-Path $env:TEMP "lumine-server-4090.tar.gz"
git archive --format=tar.gz -o "$archive" HEAD
if ($LASTEXITCODE -eq 0) { scp -P $sshPort "$archive" "${sshTarget}:/workspace/lumine-server-4090.tar.gz" }
```

在云端解压到一个新建的空目录，并在该目录按 B 的说明安装或复用环境。此目录不含 Git 历史，后续升级需再次打包。

```bash
mkdir /workspace/lumine-4090 && cd /workspace/lumine-4090 && tar -xzf /workspace/lumine-server-4090.tar.gz
```

</details>

## 2. 检查显卡并启动

在云端 Server 仓库根目录执行。`--dry-run` 只预览参数，不访问 GPU。`--smoke` 使用安装好的 Python 和 CUDA 环境，在选中的显卡上执行小规模计算，不加载权重或启动服务。刚运行完 `install.sh` 且检查已通过时可跳过第二条。

```bash
bash start-4090.sh quest --dry-run
bash start-4090.sh --smoke
```

确认 `gpu` 包含 `RTX 4090`、`capability` 为 `[8, 9]`、`arch_profile.arch_name` 为 `sm89`，以及 `gpu_smoke` 和 `paged_fp8_triton_prefill_smoke` 均为 `passed`。`sm120_fmha` 显示跳过属于正常情况。`gpu_free_mib` 是当前选中设备在模型加载前的空闲显存。低于 16 GiB 时 128K 配置会提示检查其他进程，仍可显式选择档位。

```bash
bash start-4090.sh quest
```

默认监听 `127.0.0.1:8000`。启动日志里的 `cloud-4090-quest` 标记本次配置。首次预热需要等待，保持 SSH 窗口打开。若本地 8000 已占用，隧道用 `-L 127.0.0.1:18000:127.0.0.1:8000`，本地地址换成 `http://127.0.0.1:18000`。

<a id="connect"></a>

## 3. 在 Windows 确认服务并跑短局

打开第二个 PowerShell 窗口。先做只读检查，确认连接的是新显卡。若客户端尚未安装，见[客户端安装](https://github.com/Hacky4212/lumine_client/blob/main/docs/INSTALL.zh-CN.md)。

```powershell
Set-Location "$env:USERPROFILE\Desktop\lumine2-client"
$py = ".\.venv\Scripts\python.exe"
$env:NO_PROXY = "127.0.0.1,localhost,$env:NO_PROXY"
$env:MODEL_API_URL = "http://127.0.0.1:8000"
& $py run.py --check-server
```

`quest` 应显示 `gpu` 包含 `4090`、`arch_name=sm89`、`kv_backend=paged_fp8`、`tp_size=1`、`max_len=131072`、`reasoning=true` 和 `force_thinking_steps=25`。老代码可能把 SM89 显示成 `generic`，这时核对启动目录和运行中的进程。`capacity_left` 是剩余 token 数。

确认游戏已进入可操控画面。下面的命令会发送真实键鼠输入，5 秒内切回游戏，按 `Ctrl+F12` 停止。已有游戏专属配置时可以将 `--game quest_ui_cn` 换成 `--profile "D:\你的目录\游戏.json"`。

```powershell
& $py run.py --game quest_ui_cn --frame-size 1280x720 --jpeg-quality 95 --start-delay 5 --max-steps 30 --user-mouse-pause-ms 750 --no-log-frames
```

30 步用于验证控制链路。正式对比时用[客户端教程里的日志分析方法](https://github.com/Hacky4212/lumine_client/blob/main/docs/CLOUD_PLAY.zh-CN.md)，在同一场景固定画质，只切换云端档位，分别记录操作空档、截图到动作开始的 p95、卡住次数和任务进度。

## 4. 选档、测性能和回退

换档时先停客户端，再停当前 Server，等待显存释放后运行下列一条。每次新启动客户端都会重置本轮历史。

| 云端命令 | 容量 | 动作窗口上限 | 思考历史上限 | 适用场景 |
|---|---:|---:|---:|---|
| `bash start-4090.sh quest` | 128K | 120 帧 | 15 轮 | 默认主线任务。连续 24 步无思考时第 25 步强制思考 |
| `bash start-4090.sh balanced` | 128K | 120 帧 | 15 轮 | 思考上限间隔改回 120 步，对比是否减少长停顿 |
| `bash start-4090.sh instant` | 128K | 64 帧 | 关闭 | 仅动作，用来排查连续操控时的停顿 |
| `bash start-4090.sh compact` | 64K | 48 帧 | 8 轮 | 显存紧张时保留思考，间隔上限 25 步 |

思考会清空近期动作帧并重新计数，120 帧是容量上限。四档都使用同一份模型，单卡 FP8 推理、分页 FP8 KV、GPU 常驻词嵌入和启动预热。推理模式开启异步整理。4090 使用 SM89 的 Triton 预填充，解码分块数为 32。启动脚本清理旧的 FA3 选择，保留显式 FA2 或 portable，禁用 Hopper 专用优化和重复画面特征缓存。切换预设不会改权重。

### 可选的独立基准

**先停服务，确认显存释放。** 在同一目录运行下面的命令。它复用安装时的模型路径和解释器，加载真实权重，重复处理仓库附带的 720p 画面直到接近 128K 容量，结束后退出。显存紧张时改用 `bash start-4090.sh compact --bench` 测 64K。

```bash
bash start-4090.sh --bench
```

末尾 `bench_summary` 中，`first_turn_ms` 单独记录第一步，`turn_p50_ms`、`turn_p95_ms` 统计后续步骤。`load_peak_mib` 和 `turn_peak_mib` 分别表示加载预热阶段和逐步推理阶段的 PyTorch 已分配显存峰值，整卡占用还包括缓存、驱动和其他进程。基准只测动作模式，排除了网络、游戏和思考，不能用它比较 `quest` 与 `balanced` 的任务表现。测完重新运行 `bash start-4090.sh quest`。

在另一个云端终端可以监看显存，按 `Ctrl+C` 停止监看。服务运行时可额外执行 `curl -fsS http://127.0.0.1:8000/health` 查看完整状态。

```bash
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv -l 2
```

| 现象 | 处理 |
|---|---|
| 安装提示不支持 SM89、找不到 `start-cloud.sh` 或仍显示旧架构名 | 核对 `pwd` 和 `git log -1 --oneline`，更新完整仓库，确认旧服务已退出 |
| 显存不足 | 检查同卡重复进程和实际空闲显存。释放占用后重试，必要时用 `compact`。只改 `--kv-window` 不会缩小预分配 |
| 启动时找不到模型或库 | 核对 `MODEL_PATH`、`PYTHON_BIN`、`.install-cache/launch.env` 和 CUDA 路径。新实例缺少依赖时重建环境 |
| 本地连接失败 | 先在云端检查 `/health`，再排查 SSH 转发、端口、客户端地址和代理设置 |
| 频繁卡住或操作延迟高 | 固定 720p 和 JPEG 95 对比 `quest` 与 `balanced`，再单独对比 JPEG 85。检查 `last_compact_error` 和预热后是否仍有大量编译 |
| 需要恢复 | 停止当前服务，恢复原目录及启动参数。原生推理节奏可用 `SERVER_HOST=127.0.0.1 bash start.sh --idle-reset-secs 3600` |

显存规划参考[项目安装指南](INSTALL.zh-CN.md#step-1)。实际延迟、显存和任务效果以所租实例的测量为准。
