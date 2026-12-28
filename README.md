<h1 align="center">Lumine2 Server</h1>
<p align="center">Lumine 2 real-time inference engine · SASH context management</p>
<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>
<p align="center"><a href="https://github.com/LumineResearch/Lumine2/blob/9c0ab7ea833663fde46939a7f632b48f2326f7bd/README.md">Upstream overview</a> · <a href="#quick-start">Quick start</a> · <a href="docs/INSTALL.md">Installation</a> · <a href="docs/CONFIGURATION.md">Configuration</a> · <a href="https://github.com/Hacky4212/lumine_client/blob/main/README.md">Companion Client</a></p>

Real-time inference and an OpenAI-compatible API for Lumine 2, built on Qwen3.5-9B. **Sliding-And-Sawtooth Hybrid (SASH) inference** maintains episodic and recent history for long-running gameplay.

**Single-GPU cloud setup** — Once you have checked out Server yourself, enter its directory on the Linux host. The example uses `/workspace/lumine_server`. Run the game and [Client](https://github.com/Hacky4212/lumine_client/blob/main/README.md) on your local Windows PC.

```bash
cd /workspace/lumine_server
bash deploy.sh
```

Deployment checks the GPU, prepares dependencies and validates the checkpoint, then exits. **It never fetches, switches or merges Server code.** Start inference separately with `bash run.sh` in the same directory. Stop the service before pulling updates yourself, then rerun `bash deploy.sh`.

The default data directory is the absolute checkout path with `-data` appended, here `/workspace/lumine_server-data`. For a custom location, export the same `LUMINE_DATA_DIR` before deployment and startup. Keep both data and models outside the checkout. See the [installation guide](docs/INSTALL.md), [Chinese cloud guide](docs/CLOUD_AUTO.zh-CN.md), [command inventory](docs/Server环境工具与安装命令.txt) and [source history](SOURCE.md).

<a id="deployment"></a>

**Requirements:** Linux / WSL2 or **Native Windows (`win_amd64`, zero C++ build)** · Python 3.13 · NVIDIA RTX 50-series (SM120) / H100 (SM90) / **RTX 40-series (SM89)**.

<details>
<summary>Deployment: native Windows, local WSL2, or a separate Linux server</summary>

### Native Windows vs. WSL2 / Linux

Server runs on **Linux / WSL2** with compiled FlashAttention / `causal-conv1d` extensions, and also runs **natively on Windows (`win_amd64`)** using the zero-C++-build `ATTENTION_BACKEND=portable` + `causal_conv1d_triton` path with official PyPI wheels (`triton-windows` and `nvidia-cutlass-dsl[cu13]`):
- **RTX 50-series (SM120)** on native Windows uses `sm120_fmha` FP8 TMA prefill (near-parity with Linux up to 128K context) with no Visual Studio or CUDA Toolkit required.
- **RTX 40-series (SM89)** uses the GQA-packed paged-FP8 split-KV Triton prefill kernel (`fused_prefill_attn_fp8_paged`) directly on FP8 Tensor Cores.

See the [native Windows installation steps](docs/INSTALL.md#native-windows) to install and test in PowerShell.

### One Windows PC: Native Windows or WSL2

On an **RTX 5090 / 4090 Windows laptop or desktop**, you can either run Server directly on Windows ([native Windows guide](docs/INSTALL.md#native-windows)) or run Server inside WSL2 while the game and Client run on Windows. Client connects to Server at `http://localhost:8000` in both cases.

On one PC, the game and model share GPU resources; size the context according to the [environment and VRAM notes](docs/INSTALL.md#step-1).

### Windows Client + Linux Server: No WSL2 Needed

Run deployment and startup commands in the cloud terminal. The service listens on `127.0.0.1:8000` on the host. Forward the port to your Windows PC over SSH as described in the [cloud guide](docs/CLOUD_AUTO.zh-CN.md#日常启动与检查). Both hosts can use this arrangement without WSL2.

| Deployment | Where Server runs | Client connection URL |
|---|---|---|
| One Windows PC (native) | Native Windows (`win_amd64`, zero build) | `http://localhost:8000` |
| One Windows PC (WSL2) | Linux environment in local WSL2 | `http://localhost:8000` |
| Windows PC + Linux GPU host | Linux server | `http://127.0.0.1:8000` through SSH forwarding |

Follow the [server installation guide](docs/INSTALL.md) for setup commands.

</details>

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="33%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>Review&nbsp;Environment</strong></a><br><sub>Environment&nbsp;&amp;&nbsp;model</sub></p></td>
    <td width="34%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>Start&nbsp;Server</strong></a><br><sub>Loading&nbsp;&amp;&nbsp;warmup</sub></p></td>
    <td width="33%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>Check&nbsp;Server</strong></a><br><sub>Health&nbsp;endpoint</sub></p></td>
  </tr>
</table>

<a id="quick-start"></a>

## 1. Deployment and Maintenance

<a id="step-1"></a>

### 1.1 First deployment and manual updates

Use Ubuntu 22.04 or 24.04 x86_64 with a supported GPU and NVIDIA driver branch 580 or newer. Run `bash deploy.sh` from the checkout to prepare dependencies and the model. To reuse a complete external checkpoint, run `bash deploy.sh --model-dir /workspace/Lumine2-model --source local` with the actual path.

Under the data directory, `.venv/` holds runtime dependencies and `.install-cache/` stores configuration and caches. Each successful deployment writes a machine-specific report to `.install-cache/deployment.txt`. The default model location is `models/Lumine2/` and the service log is `logs/server.jsonl`. Use `bash deploy.sh --check` to inspect the current setup or `bash deploy.sh --repair` after stopping the service to repeat installation checks. See the [manual installation reference](docs/INSTALL.md#step-1) for WSL2 and native Windows options.

<a id="step-2"></a>

### 1.2 Start Server

From the checkout, start inference using the saved environment and local model. The launcher adapts settings to available VRAM, CPU and system memory at each start.

```bash
bash run.sh
```

In an interactive SSH terminal, the first run creates a `lumine-server` tmux session and starts inference. Wait for `Uvicorn running`. Press **Ctrl+B**, release, then **d** to detach and leave the server running. Run `bash run.sh` again to reconnect or start after a reboot.

The default mode is `quest`. To change modes, stop Client, press **Ctrl+C** in the server pane, then use `bash run.sh analysis`, `bash run.sh balanced`, `bash run.sh instant` or `bash run.sh compact`. Reconnecting preserves the active mode. Use `bash run.sh --foreground` to bypass tmux.

For detailed evaluation, `analysis` requests analysis on every inference turn. Text may still be empty and responses can take longer. Verify that `/health` reports `reasoning=true` and `force_thinking_steps=1`. Stop both processes before returning to the default `bash run.sh`.

<details>
<summary>Manual installation reference · start.sh sampling and modes</summary>

These examples apply to `start.sh` with a [manual installation](docs/INSTALL.md#step-4). The cloud launcher `run.sh` takes one of the mode names above.

Set sampling, mode and window options with startup flags. The examples use defaults; omit any flags you do not need to change. Restart Server to apply changes. Explicit flags override the corresponding environment variables.

- Thought sampling (temperature / top-p): `--reasoning-temperature 1.0`, `--reasoning-top-p 0.95`.
- Action sampling (temperature / top-p): `--action-temperature 1.0`, `--action-top-p 0.99`.

These are the defaults; you can try adjusting temperature and top-p yourself for better results in a particular game.

**Reasoning (default)** allows thinking before acting. `--force-thinking-steps 120` forces a thought on turn 120 if the preceding 119 turns had none. Set it to `-1` to disable periodic forcing; the model can still choose to think.

```bash
bash start.sh --reasoning \
  --reasoning-temperature 1.0 --reasoning-top-p 0.95 \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 120 --reasoning-history-rounds 15 \
  --force-thinking-steps 120 --idle-reset-secs 3600
```

**Instant**: `--no-reasoning` generates actions only; `--action-window-frames 135` retains the latest 135 frames, including the current one.

```bash
bash start.sh --no-reasoning \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 135 --idle-reset-secs 3600
```

The action window limits history frames. Use **Client’s `--max-steps`** for the total test length in either mode. See the [configuration appendix](docs/CONFIGURATION.md#startup-examples) for details.

</details>

<a id="step-3"></a>

### 1.3 Check Server

Open another terminal on the server host and run:

```bash
curl --fail http://localhost:8000/health
```

When the response contains `"status": "ok"` and `"engine": "sash"`, connect Client through the SSH tunnel. Press **Ctrl+C** to stop Server. For later sessions, start with [1.2](#step-2).

<a id="architecture"></a>

## 2. Architecture

SASH maintains two timescales of context: **episodic history** holds observation–reasoning–action episodes spanning minutes, while **recent history** holds consecutive observation–action pairs. New reasoning triggers a sawtooth reset of recent history; episodic history is retained in a sliding window.

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/figures/history_sliding_a_v9.pdf"><img src="docs/figures/history_sliding_a_v9.png" width="100%" alt="Two-level context: protected reasoning episodes above recent observation/action frames, with promotion and sawtooth resets."></a>
      <p align="center"><strong>(a)&nbsp;SASH&nbsp;context&nbsp;window</strong><br><sub>Episodic&nbsp;history&nbsp;+&nbsp;recent&nbsp;history</sub></p>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/figures/history_sliding_b_v9.pdf"><img src="docs/figures/history_sliding_b_v9.png" width="100%" alt="Timeline showing recent frames accumulating, a new thought becoming an episode, and the oldest episode sliding out."></a>
      <p align="center"><strong>(b)&nbsp;History&nbsp;updates</strong><br><sub>Accumulate&nbsp;→&nbsp;reason&nbsp;→&nbsp;compact</sub></p>
    </td>
  </tr>
</table>

<p align="center"><sub>O = observation · R = reasoning · A = action · E = reasoning episode. Click either figure to open its original PDF.</sub></p>

Defaults retain up to **15 reasoning episodes** and **120 recent frames** (24 seconds at 5 Hz). See [architecture and implementation](docs/ARCHITECTURE.md) for complete update rules, action-only mode and kernels.

<a id="using-the-server"></a>
<a id="command-line-flags-python--m-sashserver"></a>

## 3. Find the Details

| Your task | Documentation |
|---|---|
| Install, prepare weights, start and verify | [Installation](docs/INSTALL.md) |
| Set up storage locations and check VRAM requirements | [Paths and storage](docs/INSTALL.md#storage) · [Environment and VRAM](docs/INSTALL.md#step-1) |
| Understand SASH, attention kernels and two-GPU execution | [Architecture and implementation](docs/ARCHITECTURE.md) |
| Tune modes, context and startup options | [Configuration](docs/CONFIGURATION.md) · [Command-line arguments](docs/CONFIGURATION.md#command-line) |
| Integrate your own client | [API requests, action parsing and session rules](docs/API.md) |
| Verify GPU kernels, warmup and regression tests | [Developer checks](docs/INSTALL.md#step-5) |

Use the separately maintained [Lumine2 Client](https://github.com/Hacky4212/lumine_client) for game interaction. For a custom integration, send the system prompt and current frame to `POST /v1/chat/completions`; Server maintains history and KV cache.

## 4. Source Map

<details>
<summary>Expand directories and module responsibilities</summary>

```text
lumine_server/
├── deploy.sh            Cloud environment and model setup
├── run.sh               Single-GPU cloud startup
├── install.sh           Environment and dependency setup
├── start.sh             Model loading and server startup
├── sash/
│   ├── server.py        HTTP endpoints and sessions
│   ├── engine.py        Inference engine and model execution
│   ├── config.py        Settings and defaults
│   ├── check_install.py Dependency, kernel and warmup checks
│   ├── assets/          Prompts and MTP draft vocabularies
│   ├── protocol/        Action protocol and episodic history
│   ├── kernels/         GPU kernels and two-GPU parallelism
│   └── diagnostics/     Inference diagnostics
├── tests/               Unit, GPU and server tests
└── docs/                Installation, configuration, architecture and API
```

See the full [source map](docs/ARCHITECTURE.md#source-map) and [execution stack](docs/ARCHITECTURE.md#execution) for module responsibilities and execution details.

</details>

## 5. Acknowledgments

Thanks to [FlashInfer](https://github.com/flashinfer-ai/flashinfer) and [NVIDIA CUTLASS / CuTeDSL](https://github.com/NVIDIA/cutlass) for the SM120 FP8 TMA FMHA implementation used here. Vendored locations and attribution are included at the end of [LICENSE](LICENSE).

## 6. License

Original Lumine 2 code and documentation are licensed under the [Apache License 2.0](LICENSE).
