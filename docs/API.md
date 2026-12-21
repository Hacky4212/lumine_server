<h1 align="center">API Guide</h1>
<p align="center">Requests, action output and session management</p>
<p align="center"><strong>English</strong> · <a href="API.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Server</a> · <a href="INSTALL.md">Installation</a> · <a href="CONFIGURATION.md">Configuration</a></p>

Run these examples from the repository root against the already running service. Use the installation guide only if an environment needs to be prepared.

<a id="using-the-server"></a>

## 1. Send the Current Frame

The server owns one session and its history/KV cache. Send the **system prompt and current user turn (one frame)** with each request; earlier turns in `messages` are ignored.

Prepare `frame.jpg` in the repository root and run this example after the server is ready. The [training prompt template](../sash/assets/default_prompt.txt) requires two replacements: `<thinking_mode>` is `Adaptive Thinking` for the default mode or `Instant` for `--no-reasoning`; `<instruction>` is your task.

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

## 2. Read the Response

A reply contains an optional thought followed by one action covering **six 33 ms slices**:

```text
<|thought_start|>…<|thought_end|><|action_start|>dx dy wheel<|action_sep|>keys<|action_sep|>…<|action_sep|>keys<|action_end|>
```

`dx dy wheel` gives the totals for the batch. X/Y motion spans all six slices. Wheel clicks span the one to six supplied keyboard slices. Signed remainders go to the earliest slices, one unit each. Omitted slices have X/Y motion, no keys and no wheel clicks. `sash.protocol.action_validation.parse_output(reply)` returns `(thought, actions)` or raises `ValueError` for an invalid reply.

## 3. Manage the Session

A changed system prompt, `POST /reset`, or 10 seconds of inactivity by default starts a new session. The idle timeout is configurable. One request runs at a time; a concurrent request receives **HTTP 409**.

<details>
<summary><strong>API endpoints and request options</strong></summary>

| Endpoint / field | Meaning |
|---|---|
| `POST /v1/chat/completions` | OpenAI-style chat completion; `stream: true` returns SSE after the entire turn has been validated |
| `max_tokens` / `max_completion_tokens` | Output budget; default 512 |
| `action_only` | `true` skips thinking for this request; always on with `--no-reasoning` |
| `include_reasoning_context` | `true` includes the retained reasoning history in the response; reasoning mode only |
| `POST /reset` | Drop the session |
| `GET /health` | Engine, mode, cache and kernel status |

For the rank serving the HTTP API (`tp_rank`), `/health` and the startup log report `gpu` (name), `gpu_device_index` (process-local CUDA or HIP index), `gpu_uuid`, and `gpu_pci_address` (PCI domain, bus and slot). The UUID and PCI address can be `null` when the runtime does not provide them.

</details>

## 4. Track model and server versions

`GET /health` and the startup log expose three optional fields computed once at startup. Older servers may omit them.

- `server_revision` is the full Git commit for a clean runtime, `<commit>+dirty:<digest>` for local runtime changes or `source:<digest>` for an archive or missing Git revision. The SHA-256 digest covers relative paths and newline-normalized contents of runtime sources, launch scripts and bundled protocol assets. Unreadable sources yield `unknown`. The original startup log field `git_commit` keeps its `git describe --always --dirty` behavior.
- `model_version` identifies the checkpoint by a sorted manifest of filenames, sizes and content hashes. Moving the entire directory preserves the ID. `model_version_scope` describes coverage.
- The default `MODEL_VERSION_MODE=sampled` hashes model metadata and samples up to 192 KiB per weight shard across the beginning, middle and end. A `sampled-sha256-v1:` fingerprint can miss changes outside those ranges.
- For a full comparison, stop the server and start it with `MODEL_VERSION_MODE=full bash run.sh`. A `full-sha256-v1:` ID includes every byte of each weight shard and costs one extra read at startup. Both model fields are `null` if the mode is `off` or the files cannot be read.
