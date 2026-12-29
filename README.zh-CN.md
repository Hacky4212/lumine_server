<h1 align="center">Lumine2 Server</h1>
<p align="center">Lumine 2 实时推理引擎 · SASH 上下文管理</p>
<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="https://github.com/LumineResearch/Lumine2/blob/9c0ab7ea833663fde46939a7f632b48f2326f7bd/README.zh-CN.md">上游项目参考</a> · <a href="#quick-start">快速开始</a> · <a href="docs/INSTALL.zh-CN.md">安装指南</a> · <a href="docs/CONFIGURATION.zh-CN.md">配置附录</a> · <a href="https://github.com/Hacky4212/lumine_client/blob/main/README.zh-CN.md">配套客户端</a></p>

为基于 Qwen3.5-9B 的 Lumine 2 提供实时推理与 OpenAI 兼容接口。通过 **SASH（Sliding-And-Sawtooth Hybrid）推理**维护情节历史与近期历史，支持长时间连续游戏。

**MIR M 用例 Demo**　已部署的服务器先停服，在仓库目录执行 `git pull --ff-only`，再用 `bash run.sh quest` 重启。游戏电脑更新客户端后打开评估菜单 17。要定位某次交付的异常，可在服务端数据目录的 `logs/server.jsonl` 中按 `case_run_id` 和 `case_step` 查找对应的非流式推理请求，再用 `request_id` 匹配客户端记录。未携带有效用例标识的请求沿用原日志格式。

**训练样本验收**　使用 [离线数据包校验工具](docs/VALIDATE_DATASET.zh-CN.md) 检查第二阶段客户端产生的训练集和验证集。无需启动推理服务或加载权重。

**可选换路经验**　客户端有 `换路反馈.jsonl` 时，可按[离线经验指南](docs/LEARN_FEEDBACK.zh-CN.md)合并多次实测，生成能影响同一目标下备选入口排序的 `experience.json`。无须停服或使用 GPU，正常启动命令不变。

**主线循环与自动训练**　按原方式 `bash run.sh` 启动。客户端输入 `跑主线` 默认自动分轮，服务器核验样本，达到条件后暂停推理训练候选。离线对比、实机试跑和权重复核全部通过才切换并保留回退点。指定用例按原方式执行。详见[单卡自主训练](docs/SELF_TRAINING.zh-CN.md)。

**真人示范微调与对比**　按[第三阶段操作指南](docs/FINETUNE.zh-CN.md)使用客户端菜单 13 导出的数据，在停服期间执行 `bash finetune.sh` 训练动作 LoRA。用 `bash run.sh --candidate "$out" quest` 临时试跑，停止后 `bash run.sh` 仍会加载原模型。人工确认发布与回退使用 `bash model-release.sh`，日常部署和启动不变。

**云端单卡部署**　手动拉好 Server 后，在 Linux 云机进入项目目录。以下假定代码位于 `/workspace/lumine_server`。游戏和 [Client](https://github.com/Hacky4212/lumine_client/blob/main/README.zh-CN.md) 在本地 Windows 运行。

```bash
cd /workspace/lumine_server
bash deploy.sh
```

脚本按当前代码准备依赖、检查 GPU 和校验模型，完成后退出。**部署不会拉取或切换 Server 代码。** 需要推理时，在项目根目录单独执行 `bash run.sh`。以后手动更新代码前先停服，拉好后再执行 `bash deploy.sh`。

默认数据目录是仓库绝对路径加 `-data`，本例为 `/workspace/lumine_server-data`。自定义位置时，部署和运行前都要导出相同的 `LUMINE_DATA_DIR`。数据和模型目录必须位于仓库之外。详见[云端使用教程](docs/CLOUD_AUTO.zh-CN.md)、[环境工具与安装命令 TXT](docs/Server环境工具与安装命令.txt)和[来源记录](SOURCE.md)。

<a id="deployment"></a>

**运行环境：** Linux / WSL2 或 **原生 Windows（`win_amd64`，免编译）** · Python 3.13 · NVIDIA RTX 50 系（SM120）/ H100（SM90）/ **RTX 40 系（SM89）**。

<details>
<summary>部署说明：原生 Windows、同机 WSL2 与独立 Linux 服务器</summary>

### 原生 Windows 与 WSL2 / Linux

Server 既可在 **Linux / WSL2** 中配合编译版 FlashAttention / `causal-conv1d` 运行，也支持**原生 Windows（`win_amd64`）免编译运行**——通过 `ATTENTION_BACKEND=portable` + `causal_conv1d_triton` 及官方 PyPI wheel（`triton-windows`、`nvidia-cutlass-dsl[cu13]`），无需安装 Visual Studio 或系统 CUDA Toolkit：
- **RTX 50 系（SM120）**：在原生 Windows 上直接使用 `sm120_fmha` FP8 TMA 预填充，满 128K 上下文性能接近 Linux。
- **RTX 40 系（SM89）**：自动使用 GQA 打包的分页 FP8 split-KV Triton 预填充内核（`fused_prefill_attn_fp8_paged`），直接在 FP8 Tensor Core 上执行。

PowerShell 一键安装与测试命令见[原生 Windows 安装与测试](docs/INSTALL.zh-CN.md#native-windows)。

### 同一台 Windows 电脑：原生 Windows 或 WSL2

在 **RTX 5090 / 4090 Windows 笔记本或台式机**上，你可以直接在 Windows 中运行 Server（[原生 Windows 指南](docs/INSTALL.zh-CN.md#native-windows)），或在 WSL2 中运行 Server；两种方式下 Client 均通过 `http://localhost:8000` 连接 Server。

同机运行时，游戏与模型共享 GPU 资源，需按[环境与显存说明](docs/INSTALL.zh-CN.md#step-1)配置上下文容量。

### Windows 客户端 + Linux 服务器：无需 WSL2

在云机终端执行部署与启动命令。服务默认监听云端 `127.0.0.1:8000`。Windows 电脑通过 [SSH 隧道](docs/CLOUD_AUTO.zh-CN.md#日常启动与检查)连接，双方都无需安装 WSL2。

| 部署方式 | Server 运行位置 | Client 连接地址 |
|---|---|---|
| 同机 · 原生 Windows | Windows 本机（`win_amd64`，免编译） | `http://localhost:8000` |
| 同机 · Windows + WSL2 | 本机 WSL2 的 Linux 环境 | `http://localhost:8000` |
| 分机 · Windows + Linux GPU 主机 | Linux 服务器 | `http://127.0.0.1:8000`（通过 SSH 转发） |

具体安装步骤见[服务端安装指南](docs/INSTALL.zh-CN.md)。

</details>

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="33%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>确认现有环境</strong></a><br><sub>环境与模型</sub></p></td>
    <td width="34%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>启动服务</strong></a><br><sub>加载与预热</sub></p></td>
    <td width="33%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>检查服务</strong></a><br><sub>健康接口</sub></p></td>
  </tr>
</table>

<a id="quick-start"></a>

## 1. 部署与日常维护

<a id="step-1"></a>

### 1.1 首次部署或手动更新后

推荐 Ubuntu 22.04 或 24.04 x86_64，需已挂载受支持的 GPU，NVIDIA 驱动分支至少为 580。在云端项目根目录执行 `bash deploy.sh`，按需补齐环境与模型。若已备好完整模型，可改用 `bash deploy.sh --model-dir /workspace/Lumine2-model --source local` 并替换为实际的仓库外路径。

数据目录下的 `.venv/` 保存推理依赖，`.install-cache/` 保存配置和缓存，`.install-cache/deployment.txt` 记录实际安装情况。模型默认存入 `models/Lumine2/`，服务日志写入 `logs/server.jsonl`。可用 `bash deploy.sh --check` 检查现状，停服后用 `bash deploy.sh --repair` 修复环境。[手动安装参考](docs/INSTALL.zh-CN.md#step-1)另列 WSL2 与原生 Windows 等安装方式。

<a id="step-2"></a>

### 1.2 日常启动

在项目根目录执行以下命令。脚本使用已部署的外部环境与本地模型，每次启动根据可用显存、CPU 和内存选择参数。

```bash
bash run.sh
```

在 SSH 终端中，首次运行会自动创建 `lumine-server` 会话并启动服务。等待出现 `Uvicorn running`，按 **Ctrl+B**，松开后按 **d** 即可离开，服务继续运行。再次执行 `bash run.sh` 会回到原会话。云机重启后重新执行同一命令。

默认使用 `quest` 模式。复盘疑难用例可用 `bash run.sh analysis`，每次请求都让模型尝试输出分析，响应可能变慢。切换模式前先停止游戏客户端，再在服务窗口按 **Ctrl+C** 停服。已有服务不会因重连更换模式。需要前台运行时用 `bash run.sh --foreground`。其他模式和生效检查见[选择启动模式](docs/CLOUD_AUTO.zh-CN.md#选择启动模式)。

<details>
<summary>手动安装参考 · start.sh 采样与模式参数</summary>

下列参数仅适用于[旧式手动安装](docs/INSTALL.zh-CN.md#step-4)的 `start.sh`。云端 `run.sh` 通过上面的模式名选择配置。

采样、模式与窗口均可通过启动参数设置。以下使用默认值，无需调整的参数可以省略；修改后重启服务。命令行参数优先于同名环境变量。

- 思考采样（温度 / top-p）：`--reasoning-temperature 1.0`、`--reasoning-top-p 0.95`。
- 动作采样（温度 / top-p）：`--action-temperature 1.0`、`--action-top-p 0.99`。

以上为默认取值，可以尝试自行调节温度与 top-p，在具体游戏中获得更好的效果。

**Reasoning（默认）**：允许先思考再行动。`--force-thinking-steps 120` 表示连续 119 轮未思考时，在第 120 轮强制思考；设为 `-1` 关闭周期性强制思考，模型仍可自行思考。

```bash
bash start.sh --reasoning \
  --reasoning-temperature 1.0 --reasoning-top-p 0.95 \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 120 --reasoning-history-rounds 15 \
  --force-thinking-steps 120 --idle-reset-secs 3600
```

**Instant**：`--no-reasoning` 只生成动作；`--action-window-frames 135` 保留最近 135 帧（含当前帧）。

```bash
bash start.sh --no-reasoning \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 135 --idle-reset-secs 3600
```

动作窗口限制历史帧数；测试总轮数用 **Client 的 `--max-steps`** 控制，与模式无关。更多说明见[配置附录](docs/CONFIGURATION.zh-CN.md#startup-examples)。

</details>

<a id="step-3"></a>

### 1.3 检查服务

在服务端主机另开一个终端执行：

```bash
curl --fail http://localhost:8000/health
```

返回 `"status": "ok"` 和 `"engine": "sash"` 后，使用已有 SSH 隧道连接本地 Client。按 **Ctrl+C** 停止服务。下次开机直接从 [1.2](#step-2) 启动。

<a id="architecture"></a>

## 2. 核心结构

SASH 将上下文分成两个时间尺度：**情节历史**保存跨越数分钟的观察—推理—动作片段，**近期历史**保存连续的观察—动作对。近期历史随新推理锯齿式重置，情节历史按滑动窗口保留。

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/figures/history_sliding_a_v9.pdf"><img src="docs/figures/history_sliding_a_v9.png" width="100%" alt="SASH 上下文窗口：上层为情节历史，下层为近期历史；新的推理片段保留到上层，并触发下层的锯齿式重置。"></a>
      <p align="center"><strong>（a）SASH&nbsp;上下文窗口</strong><br><sub>情节历史&nbsp;+&nbsp;近期历史</sub></p>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/figures/history_sliding_b_v9.pdf"><img src="docs/figures/history_sliding_b_v9.png" width="100%" alt="历史更新时序：累积近期历史，将新的推理片段保留到情节历史，并在超出保留上限时移除最早片段。"></a>
      <p align="center"><strong>（b）历史更新时序</strong><br><sub>累积&nbsp;→&nbsp;推理&nbsp;→&nbsp;整理</sub></p>
    </td>
  </tr>
</table>

<p align="center"><sub>O = 观察 · R = 推理 · A = 动作 · E = 推理片段。点击图片可查看原始 PDF。</sub></p>

默认保留最多 **15 个推理片段**与 **120 帧近期历史**（5 Hz 下为 24 秒）。完整更新规则、纯动作模式与内核实现见[架构与实现](docs/ARCHITECTURE.zh-CN.md)。

<a id="using-the-server"></a>
<a id="command-line-flags-python--m-sashserver"></a>

## 3. 按需查阅

| 需要做什么 | 文档 |
|---|---|
| 安装、准备模型、启动与检查 | [安装指南](docs/INSTALL.zh-CN.md) |
| 选择存储位置、查看显存要求 | [目录与存储](docs/INSTALL.zh-CN.md#storage) · [环境与显存](docs/INSTALL.zh-CN.md#step-1) |
| 理解 SASH、注意力内核与双卡实现 | [架构与实现](docs/ARCHITECTURE.zh-CN.md) |
| 调整推理模式、上下文与启动参数 | [配置附录](docs/CONFIGURATION.zh-CN.md) · [命令行参数](docs/CONFIGURATION.zh-CN.md#command-line) |
| 接入自己的客户端 | [API 请求、动作解析与会话规则](docs/API.zh-CN.md) |
| 验证 GPU 内核、预热与回归测试 | [开发检查](docs/INSTALL.zh-CN.md#step-5) |

游戏交互使用独立维护的 [Lumine2 Client](https://github.com/Hacky4212/lumine_client/blob/main/README.zh-CN.md)。自行接入时，向 `POST /v1/chat/completions` 发送系统提示词和当前帧；服务端维护历史与 KV 缓存。

## 4. 代码导航

<details>
<summary>展开目录与模块职责</summary>

```text
lumine_server/
├── deploy.sh            云端环境与模型部署
├── run.sh               云端单卡启动
├── install.sh           环境与依赖安装
├── start.sh             模型加载与服务启动
├── sash/
│   ├── server.py        HTTP 接口与会话管理
│   ├── engine.py        推理引擎与模型执行
│   ├── config.py        配置与默认值
│   ├── check_install.py 依赖、内核与预热检查
│   ├── assets/          提示词与 MTP 草稿词表
│   ├── protocol/        动作协议与情节历史
│   ├── kernels/         GPU 计算内核与双卡并行
│   └── diagnostics/     推理诊断
├── tests/               单元、GPU 与服务测试
└── docs/                安装、配置、架构与 API
```

完整模块职责与执行流程见[代码导航](docs/ARCHITECTURE.zh-CN.md#source-map)和[执行栈](docs/ARCHITECTURE.zh-CN.md#execution)。

</details>

## 5. 致谢

感谢 [FlashInfer](https://github.com/flashinfer-ai/flashinfer) 与 [NVIDIA CUTLASS / CuTeDSL](https://github.com/NVIDIA/cutlass) 提供本项目采用的 SM120 FP8 TMA FMHA 实现。引入位置与版权署名收录在 [LICENSE](LICENSE) 末尾。

## 6. 许可证

本项目的代码与文档采用 [Apache License 2.0](LICENSE)。
