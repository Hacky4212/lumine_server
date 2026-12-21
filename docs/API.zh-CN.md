<h1 align="center">API 使用指南</h1>
<p align="center">请求格式、动作输出与会话管理</p>
<p align="center"><a href="API.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">服务端首页</a> · <a href="INSTALL.zh-CN.md">安装指南</a> · <a href="CONFIGURATION.zh-CN.md">配置附录</a></p>

以下示例在本仓库根目录执行，连接已启动的服务。需要准备新环境时再参考安装指南。

<a id="using-the-server"></a>

## 1. 发送当前帧

服务端维护一个会话及其历史和 KV 缓存。每次请求只需发送**系统提示词和当前用户轮次（一帧）**；`messages` 中更早的轮次会被忽略。

在本仓库根目录准备 `frame.jpg`，等待服务就绪后运行以下示例。[训练时的提示词模板](../sash/assets/default_prompt.txt)需要替换两处占位符：默认模式将 `<thinking_mode>` 设为 `Adaptive Thinking`，`--no-reasoning` 模式设为 `Instant`；`<instruction>` 填写当前任务。

```python
import base64, json, urllib.request
from pathlib import Path

system = (Path("sash/assets/default_prompt.txt").read_text(encoding="utf-8")
          .replace("<thinking_mode>", "Adaptive Thinking")
          .replace("<instruction>", "Find the car."))
frame = base64.b64encode(Path("frame.jpg").read_bytes()).decode()
body = {
    "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + frame}},
        ]},
    ],
    "max_tokens": 512,
}
request = urllib.request.Request("http://localhost:8000/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(request))["choices"][0]["message"]["content"])
```

## 2. 解析回复

回复由可选的思考内容和一组动作构成，动作覆盖接下来的 **6 个 33 ms 时间片**：

```text
<|thought_start|>…<|thought_end|><|action_start|>dx dy wheel<|action_sep|>keys<|action_sep|>…<|action_sep|>keys<|action_end|>
```

`dx dy wheel` 表示整批鼠标位移和滚轮总量。`dx`、`dy` 均摊到六片，滚轮只均摊到模型给出的 1 至 6 片。余数按原符号从第一片开始每片多分一个单位。缺少的片仍移动鼠标，按键为空，滚轮为零。`sash.protocol.action_validation.parse_output(reply)` 返回 `(thought, actions)`。回复格式不合法时抛出 `ValueError`。

## 3. 管理会话

系统提示词发生变化、调用 `POST /reset`，或达到空闲超时（默认 10 秒）时，会开始新会话。空闲超时可配置。服务一次处理一个请求，并发请求返回 **HTTP 409**。

<details>
<summary><strong>API 接口与请求选项</strong></summary>

| 接口 / 字段 | 说明 |
|---|---|
| `POST /v1/chat/completions` | OpenAI 风格的对话补全；`stream: true` 使用 SSE，但会先校验完整轮次再发送内容 |
| `max_tokens` / `max_completion_tokens` | 输出 token 预算，默认 512 |
| `action_only` | 设为 `true` 时，本次请求跳过思考；`--no-reasoning` 模式下始终启用 |
| `include_reasoning_context` | 设为 `true` 时，响应包含保留的思考历史；仅用于思考模式 |
| `POST /reset` | 清空当前会话 |
| `GET /health` | 查看引擎、模式、缓存与内核状态 |

`/health` 与启动日志报告 HTTP 服务所在的推理进程（`tp_rank`）使用的显卡，包括 `gpu`（名称）、`gpu_device_index`（进程内 CUDA 或 HIP 设备编号）、`gpu_uuid` 和 `gpu_pci_address`（PCI 域、总线和设备槽位）。运行时未提供 UUID 或 PCI 地址时，对应字段为 `null`。

</details>

## 4. 追踪模型和服务版本

`GET /health` 和启动日志包含以下可选字段。服务只在启动时计算一次，采集训练轨迹时可按会话记录。

- `server_revision` 在运行时代码未修改时为完整 Git 提交号。有本地修改时为 `<提交号>+dirty:<摘要>`，源码归档或无法读取 Git 版本时为 `source:<摘要>`。摘要仅覆盖服务端运行源码、启动脚本与内置协议资源，按相对路径和统一换行后的文件内容计算 SHA-256。无法读取源码时返回 `unknown`。启动日志原有的 `git_commit` 仍使用 `git describe --always --dirty`。
- `model_version` 形如 `sampled-sha256-v1:<摘要>`。摘要根据文件名、大小和内容哈希计算，移动整个模型目录不会改变标识。`model_version_scope` 说明覆盖范围。
- 默认 `MODEL_VERSION_MODE=sampled`，对配置、分词器等元数据完整计算哈希，对各权重分片抽读首、中、尾，最多 192 KiB。这个弱标识可能漏掉采样区间外的权重变化。
- 需要比对完整权重时，在停服后执行 `MODEL_VERSION_MODE=full bash run.sh`。启动会额外读一遍全部权重，标识前缀为 `full-sha256-v1:`。设为 `off` 或读取失败时，两个模型字段均为 `null`。旧版服务可能省略这三个字段。
