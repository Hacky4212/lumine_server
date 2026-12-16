# 32 GB 云端推理使用指南

换租不同显卡或 CPU 时，优先使用[自动配置](CLOUD_AUTO.zh-CN.md)中的 `bash start-auto.sh`。以下保留 32 GB 显卡的手动用法。

适合一张 32 GB 显卡独占跑 Server，Windows 主机负责游戏、截图和操作。下面按 Linux 云端、已有可用模型和 SSH 转发编写。若是全新实例，先按[安装指南](INSTALL.zh-CN.md)装好环境和模型。只知道显存大小还不能确定 GPU 架构或兼容性。

**先试 `quest`**。它适合需要频繁看任务栏、点对话和重新判断目标的游戏。已经在用 `--force-thinking-steps 25` 的用户可以直接沿用这个节奏。想对比原生默认行为，选 `balanced`。

## 1. 更新云端代码

只选与你当前目录匹配的一种方法。以下目录是示例，请替换成实际路径。

**云端还在用旧版 `/workspace/Lumine2/server`**，可保留原目录和启动方式。升级时使用下方的新目录复用方式。新版 `start-32g.sh` 和 `start-4090.sh` 共用 `start-cloud.sh`，请更新完整仓库。不能直接克隆时，可按[本地打包上传步骤](CLOUD_4090.zh-CN.md)上传仓库代码。

**云端已使用独立的 `lumine_server` 仓库**，在该仓库根目录检查远端为 `Hacky4212/lumine_server` 后更新。旧版上游单仓不要在这里执行拉取。

```bash
git remote get-url origin
git status --short
git pull --ff-only origin main
```

**新目录复用旧模型和解释器**，在云端按需执行。旧安装若依赖特定 CUDA 路径、CUPTI 或其他环境变量，保留原配置。第一次在新目录启动可能重新编译缓存。

```bash
cd /workspace
git clone https://github.com/Hacky4212/lumine_server.git
cd lumine_server
export PYTHON_BIN=/workspace/Lumine2/server/.venv/bin/python
export MODEL_PATH=/workspace/Lumine2-model
```

## 2. 进入服务端目录并选档

如果原来的 SSH 隧道还在，继续使用。需要重连时，从本地 PowerShell 执行下面的模板。这个窗口同时用于登录和转发，连接后在其中执行 Linux 命令。

```powershell
ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -p <SSH端口> -L 127.0.0.1:8000:127.0.0.1:8000 <账号>@<云主机>
```

在云端进入含 `start.sh` 的目录。先预览，可以在旧服务仍运行时执行。`--dry-run` 只检查参数，不加载模型或检测显卡。

```bash
cd /workspace/lumine_server
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
bash start-32g.sh quest --dry-run
```

停止本地客户端，再在旧服务的前台窗口按 `Ctrl+C`，等旧进程退出、显存释放后启动新档位。服务由进程管理器托管时，用原管理方式替换启动命令，避免同时加载两份模型。

```bash
bash start-32g.sh quest
```

如果旧命令需要 CUPTI，例如 CUDA 13.2 环境，保留该前缀，并以实际安装位置为准。

```bash
LD_LIBRARY_PATH="/usr/local/cuda-13.2/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}" bash start-32g.sh quest
```

上面两条启动命令二选一。等待 `Uvicorn running`。启动器在加载前打印可见 GPU 的显存信息，随后调用原 `start.sh`，复用原安装检查和模型路径。

**网络**　此脚本默认监听 `127.0.0.1:8000`，适合 SSH 转发。如果原来通过内网直连，按实际地址运行 `SERVER_HOST=原内网地址 PORT=8000 bash start-32g.sh quest`，并保持客户端地址匹配。若本地 8000 被占用，可将 `-L` 改成 `127.0.0.1:18000:127.0.0.1:8000`，客户端改用本地 18000，云端仍是 8000。

## 3. 根据场景选择

| 档位 | 容量（token） | 动作窗口上限 | 思考历史 | 强制思考间隔 | 适用情况 |
|---|---:|---:|---:|---:|---|
| `quest`（省略档名时使用） | 131072 | 120 帧 | 15 轮 | 25 步 | 自动寻路、对话、长时间无进展 |
| `balanced` | 131072 | 120 帧 | 15 轮 | 120 步 | 与原推理节奏对比，减少强制思考 |
| `instant` | 131072 | 64 帧 | 不使用 | 关闭 | 只生成动作，测试连续操控和尾延迟 |
| `compact` | 65536 | 48 帧 | 8 轮 | 25 步 | 显存紧张，仍需任务推理 |

- `quest` 在前 24 步未思考时，第 25 步才强制思考。主动思考会重新计数。按每秒 5 步估算约 5 秒，实际取决于处理速度。思考会清空近期动作帧，并保留思考历史，因此 120 帧是上限。频繁思考也可能增加长停顿。
- `instant` 适合做对照。它取消思考并缩短近期窗口，会丢失一部分任务线索。判断收益时同时看有效进度、卡住次数和客户端日志。
- 四档均使用单卡、FP8 KV、GPU 常驻词嵌入、启动预热和 3600 秒空闲重置。推理模式启用异步上下文整理。保留原安装的自动后端选择和显式采样设置。为保证可复现，脚本覆盖 `MAX_LEN`、`KV_CACHE_DTYPE`、`TP_SIZE`、`PINNED_EMBED_OFFLOAD`、`SKIP_ENGINE_WARMUP` 和 `ASYNC_CONTEXT_COMPACT`。需要自行调这些变量时直接用 `start.sh`。
- 本项目[显存说明](INSTALL.zh-CN.md#step-1)给出的 128K FP8 稳态峰值参考约为 13.1–13.6 GB，启动量化另需余量。实际占用随 GPU、后端和输入变化。128K 已匹配训练长度，扩大缓存不会直接改善小字识别。保留余量，先测正常场景和长局。

## 4. 确认生效与回退

在 Windows 端按[客户端调优教程](https://github.com/Hacky4212/lumine_client/blob/main/docs/CLOUD_PLAY.zh-CN.md)运行 `--check-server`。也可在另一个云端终端执行以下命令。

```bash
curl -fsS http://127.0.0.1:8000/health
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv -l 2
```

第二条每 2 秒刷新，按 `Ctrl+C` 结束监看。检查预热后和游戏运行中的峰值。`/health` 中 `gpu` 是设备名，`kv_backend` 是实际缓存后端。`quest` 应看到 `reasoning=true`、`force_thinking_steps=25` 和 `max_len=131072`。`capacity_left` 单位是 token。`busy=true` 表示当前正在处理请求，`last_compact_error` 正常为空。

| 现象 | 处理 |
|---|---|
| 原先能跑，换目录后找不到模型或模块 | 核对 `PYTHON_BIN`、`MODEL_PATH`、旧版 `.install-cache/launch.env` 与 CUDA 路径。也可把启动脚本放回旧目录 |
| 预热或长局 OOM | 先查同卡其他进程，再单独试 `bash start-32g.sh compact`。仅改 `--kv-window` 不会缩小已分配的缓存 |
| 传输顺畅但经常停顿 | 用同一任务比较 `quest` 与 `balanced` 的含思考步耗时和动作空档，再决定是否使用 `instant` |
| HTTP 409 或提示端口已占用 | 检查旧进程、重复隧道与其他客户端。每个 Server 持有一份游戏历史 |

**回退**　停客户端和当前 Server，恢复之前的启动命令。使用 SSH 转发时，下面是原 120 步节奏的示例。之前已用 25 步时可补上 `--force-thinking-steps 25`。

```bash
SERVER_HOST=127.0.0.1 bash start.sh --idle-reset-secs 3600
```

换档只影响新进程，不修改权重、训练配置或 `launch.env`。每次新启动客户端会重置服务端会话，先结束上一轮再开始下一轮。
