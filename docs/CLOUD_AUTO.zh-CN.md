# 单卡云端自动配置

适合经常换租 Linux 云主机的用户。Windows 跑游戏和 Client，云端只跑一份 Server。**日常在云端仓库根目录运行 `bash start-auto.sh`**。默认按主线任务模式 `quest` 启动，通过 SSH 转发访问 `127.0.0.1:8000`。

每次启动都重新检测当前 CUDA 设备、空闲显存、CPU 配额和系统内存。启动后保持本轮配置，游戏进行中不会自动切换上下文容量或清空会话。容量和线程数采用保守起点，实际性能需用这台机器的日志确认。

## 第一次部署或从旧版升级

**已有独立仓库**　在云端停止旧服务，确认 `origin` 指向 `Hacky4212/lumine_server` 且处于干净的 main 分支，再更新整个仓库。已装好的同一台机器可以继续使用原模型和解释器。

```bash
cd /workspace/lumine_server
git remote get-url origin
git status -sb
git pull --ff-only origin main
```

**空白机器**　建议 Ubuntu 22.04 或 24.04 x86_64，先确认 `nvidia-smi` 能看到显卡。已有仓库访问权限时，在数据盘运行 `git clone https://github.com/Hacky4212/lumine_server.git`。也可在 Windows 直接上传本机代码，省去云端配置 GitHub 凭据。

### Windows 打包上传并建立 SSH 隧道

以下例子上传当前本地已提交的 Server，不包含模型、虚拟环境或本机凭据。已有新版压缩包时，可直接把 `$pkg` 设成它的完整路径，跳过 `git archive`。

```powershell
Set-Location "$env:USERPROFILE\Desktop\lumine2-server"
$port = Read-Host "SSH 端口"
$target = Read-Host "用户名@主机名"
$pkg = Join-Path $env:TEMP "lumine-server-auto.tar.gz"
git archive --format=tar.gz --prefix=lumine_server/ -o "$pkg" HEAD
if ($LASTEXITCODE -ne 0) { throw "打包失败" }
scp -P $port "$pkg" "${target}:lumine-server-auto.tar.gz"
if ($LASTEXITCODE -ne 0) { throw "上传失败" }
ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -p $port -L 127.0.0.1:8000:127.0.0.1:8000 $target
```

### Linux 解压和安装

用实际数据盘路径替换 `/workspace`。下面按新目录解压。若目标已存在，换一个新的目录名，在新目录中复用原模型和环境，保留旧目录供回退。Git 克隆用户跳过解压。

```bash
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.free --format=csv
mkdir -p /workspace
df -h /workspace
mkdir /workspace/lumine_server && tar -xzf ~/lumine-server-auto.tar.gz --strip-components=1 -C /workspace/lumine_server
```

先[准备完整模型](INSTALL.zh-CN.md#step-3)。已有权重时无需再次下载。如果 Ubuntu 镜像还没有 `hf` 命令，可以在独立的下载环境里安装它和 `uv`。以下两行 apt 命令按 root 用户编写，普通用户需加 `sudo`。

```bash
apt-get update
apt-get install -y python3-venv ca-certificates
/usr/bin/python3 -m venv /workspace/download-env
/workspace/download-env/bin/python -m pip install --upgrade pip huggingface_hub uv
export PATH="/workspace/download-env/bin:$PATH"
```

在云端下载到数据盘。

```bash
hf download LumineResearch/Lumine2 --local-dir /workspace/Lumine2-model
```

在新实例中执行安装。脚本会根据 CPU 和可用系统内存自动选编译并发。若上一轮手动设置过 `MAX_JOBS`，想恢复自动选择就执行 `unset MAX_JOBS`。

```bash
cd /workspace/lumine_server
bash install.sh --model-path /workspace/Lumine2-model
```

同一台机器改用新目录且已有兼容的环境时，可跳过安装，在新代码目录提前指定路径。以下路径只作示例。新租空白实例应在本机安装依赖，避免混用旧机的编译缓存。

```bash
export PYTHON_BIN=/workspace/旧服务端/.venv/bin/python
export MODEL_PATH=/workspace/Lumine2-model
```

## 日常启动与检查

以下命令在含 `start-auto.sh` 的目录执行。第一条预览会查询真实 CUDA 设备，需要已安装 PyTorch，不加载模型。第一次换卡可运行第二条检查内核。安装时已完成检查可以直接执行第三条。

```bash
bash start-auto.sh --dry-run
bash start-auto.sh --smoke
bash start-auto.sh
```

等待 `Uvicorn running`，保留 SSH 窗口。打开本地第二个 PowerShell，按[客户端联调教程](https://github.com/Hacky4212/lumine_client/blob/main/docs/CLOUD_PLAY.zh-CN.md)执行 `--check-server`。也可以在云端另一个终端运行 `curl -fsS http://127.0.0.1:8000/health`。确认 `gpu`、`arch_name`、`gpu_total_mib`、`cpu_slots`、`ram_total_mib`、`omp_num_threads` 和 `max_len`。显存数值受驱动保留空间影响，可能略低于标称容量。

## 自动选择规则

先核对计算能力。当前 Linux NVIDIA 安装器支持 **SM89、SM90、SM120**。24、32、48、84 GB 等容量均按实际检测值处理，单凭显存不能推断显卡是否兼容。比如 SM80 即便有 80 GB，也不会被当作 SM90 启动。多卡默认取当前 CUDA 设备，不叠加显存。要指定某张卡，安装和启动前在相应终端设置 `export CUDA_VISIBLE_DEVICES=GPU-实际UUID`。

| 启动时空闲显存 | 上下文上限 | 近期动作帧上限 | 思考历史上限 |
|---|---:|---:|---:|
| 至少 18 GiB | 128K | 120 | 15 |
| 16 到不足 18 GiB | 64K | 48 | 8 |
| 14 到不足 16 GiB | 32K | 22 | 6 |
| 不足 14 GiB | 暂停加载，先排查同卡占用 | — | — |

这些是本项目的启动策略，无法保证所有驱动和显卡都能在临界值下启动。低于 14 GiB 仍可用 `--smoke` 检查内核。128K 对应当前检查点的训练长度，显存更多时优先保留余量。单卡 FP8、预热和异步上下文整理沿用现有实现，具体计算内核由引擎根据架构选择。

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

## 对比和回退

同一张卡只运行一个实例。切换前先停客户端，再停 Server。对比任务停顿可用 `bash start-auto.sh balanced`。预热或长局显存不足先检查其他进程，再试 `bash start-auto.sh compact`。如需独立测延迟，停服后运行 `bash start-auto.sh --bench`，等待 `bench_summary`，测完重新启动。它用固定画面测动作推理，实机网络与思考时间须看客户端日志。

要恢复手动档位，可用 [`start-4090.sh`](CLOUD_4090.zh-CN.md)、[`start-32g.sh`](CLOUD_32G.zh-CN.md) 或以前的 `start.sh` 命令。自动模式只设置当前启动进程的环境变量，不改权重或已保存的安装路径。
