# Source and provenance / 来源说明

This repository was split from the `server/` directory of the local Lumine2 working-tree snapshot. Its upstream baseline is [LumineResearch/Lumine2 at `9c0ab7ea833663fde46939a7f632b48f2326f7bd`](https://github.com/LumineResearch/Lumine2/tree/9c0ab7ea833663fde46939a7f632b48f2326f7bd). It includes the server changes already present in that workspace when the split was made; it is not an unmodified export of that commit.

本仓库从本地 Lumine2 工作区快照的 `server/` 目录拆出，上游基线为以上固定提交。拆分时保留了工作区已有的服务端改动，并非该提交的原样导出。

- The independent repository starts with its own history; upstream Git history is not included. / 新仓库独立记录后续历史，不包含上游 Git 历史。
- Server code, protocol assets, documentation, figures and test fixtures are retained. The game client is maintained separately and connects through the existing HTTP API. / 保留服务端代码、协议资源、文档、插图和测试样例；游戏客户端独立维护，通过现有 HTTP API 连接。
- Model weights, virtual environments, credentials, installation caches and runtime logs are local deployment data and are excluded from version control. Existing cloud deployment and model files can be kept. / 模型、虚拟环境、凭据、安装缓存与运行日志属于本地部署数据，不纳入版本控制；可继续沿用现有云端部署和模型文件。
- Repository adaptation changes documentation paths, script display text and ignore rules. It does not change inference or client/server protocol behavior. / 拆仓适配调整文档路径、脚本提示和忽略规则，不改变推理与客户端通信行为。

The original license and bundled third-party notices remain in [LICENSE](LICENSE). The attribution applies to the retained upstream code and documentation; starting a new Git history does not replace it.

原许可证及引入的第三方版权声明完整保留在 [LICENSE](LICENSE)。新建 Git 历史不改变这些代码和文档的署名及许可要求。

Upstream links in this repository are explicitly marked as references and pinned to the baseline commit. They describe the upstream monorepo layout; current local commands use this repository root. The companion client is maintained at [Hacky4212/lumine_client](https://github.com/Hacky4212/lumine_client).

本仓库中的上游链接均标为参考并固定到基线提交，其内容仍使用上游单仓目录结构；本仓库命令从当前仓库根目录执行。配套客户端独立维护于 [Hacky4212/lumine_client](https://github.com/Hacky4212/lumine_client)。
