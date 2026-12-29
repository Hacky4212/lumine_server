# 用多轮实测调整入口排序

当一个入口没推进目标，换到另一个入口后又观察到进展，客户端会在证据充分时留下反馈。这个离线工具把多轮记录合成候选入口之间的优先关系。它不向游戏发送动作，不修改模型、部署配置或禁用名单。日常使用不依赖这一步。

## 操作

在游戏电脑的 `mirm-evaluation/用例执行/<当轮目录>/` 下查找 `换路反馈.jsonl`。选择不同运行的文件，尽量使用相同的游戏版本、账号条件和记忆分组。工具支持在有服务端仓库的电脑上直接运行，仅使用 Python 标准库，无需上传整个录像目录。

以下命令在服务端仓库根目录执行。把示例路径换成实际路径，可重复传入 `--input`。输出需用仓库外的新目录。

~~~bash
python -B tools/learn_feedback.py --input "/data/run-a/换路反馈.jsonl" --input "/data/run-b/换路反馈.jsonl" --check
python -B tools/learn_feedback.py --input "/data/run-a/换路反馈.jsonl" --input "/data/run-b/换路反馈.jsonl" --output "/data/learn-01"
~~~

第一条命令只做校验和统计。第二条先写 `feedback_report.json`，再生成 `experience.json`。核对 `rules`、`withheld` 和报告里的 `evidence`。没有规则时保留原有经验即可。

需要启用时，把 **experience.json** 放入游戏电脑对应分组，例如 `mirm-evaluation/入口记忆/组_默认/experience.json`。已有文件时先保留原版，新文件不包含未输入本次工具的历史记录。下轮仍按原方式启动。要撤销此次调整，移走该文件或还原旧版。使用经验时只在同一目标已有的可用候选之间排序，禁用或受保护的入口不会因此得到放行。

## 如何判断这条经验是否可靠

- 只有两个或更多不同的运行编号都支持同一换路方向时，才可能生成规则。一次运行中重复尝试同一路径只投一票。相同事件的副本会去重，同一编号有不同内容会拒绝。
- 对一个失效入口，首选替代项要获得超过一半的换路票数。如果观察过反向关系，或多条建议组成环路，相应规则会被保留在报告中，客户端不采用。按独立运行支持数排序，最多保留 256 条。
- 可以额外带上 `--validation "/data/run-c/换路反馈.jsonl"`。验证运行不得参与学习。按每轮、目标、原入口与替代入口去重，`matches` 表示换路方向相同，`different` 表示选择不同或方向相反，`uncovered` 表示没有适用规则。只记录了有进展的换路，无法据此推算成功率。若验证记录显示相反方向，先核查对应录像再决定是否采用。
- 报告中的 `insufficient_runs` 表示支持轮数不足，`no_majority` 表示未过半，`reverse_evidence` 表示反向证据，`cycle` 表示循环，`limit` 表示条目上限。输入文件的摘要和统计用于追踪来源。工具能核实字段和步骤顺序，操作与进展的因果关系仍要结合现场画面判断。

## 格式和边界

每行是一个 UTF-8 JSON 对象，格式示例如下。它描述一次相对顺序，生成规则还需要独立运行的支持。

~~~json
{"schema":"lumine2.feedback.v1","run_id":"5ce4f95455a74c078ebcdaff29420e21","episode":1,"context":"mirm/power","failed":"装备","alternative":"技能","failed_step":15,"alternative_step":27,"observed_step":31,"signal":"power_up","autonomous":true}
~~~

事件和步骤编号为正整数，失效、换路、进展顺序严格递增。功能名为 2 至 16 个汉字、英文字母或数字，首位不能为数字，英文字母统一转为小写。仅接收独立操作的结构化记录。主线 `mirm/mainline` 允许 `task_changed`、`level_up`，战力 `mirm/power` 允许 `power_up`。不接收额外的动作文本、提示词、图像或自由描述。单行不超过 4 KiB，每组输入最多 10 万行。

要真正微调动作模型，仍使用[现有真人示范验收](VALIDATE_DATASET.zh-CN.md)和[离线微调流程](FINETUNE.zh-CN.md)。这两个经验文件均不能充当训练集。运行 `python -B -m unittest tests.test_learn_feedback` 可以用合成数据验证此工具。
