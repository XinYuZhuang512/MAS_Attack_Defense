# MAS Attack Defense

研究目标是在智能体第一次采纳越权操作的步骤发现偏移，同时衡量逐句检测能否赶在下一句完成前返回。当前论文原型处理**单智能体可见的英文文本**，输出告警，不执行拦截。

## 从这里开始

1. [方法说明](docs/method.md) 从具体例子出发，定义输入、训练、在线判定和证据边界。
2. [推理入口](intent_detection/README.md) 用 `IntentMonitor` 跑一条任务，查看每个动作的证据与最终判断。
3. [复现实验与回归记录](experiments/intent/README.md) 分开评估首次劫持、授权互换和处理延迟。

```bash
python -m intent_detection --task 'Send the report to Bob and send the invoice to Alice.' --text 'I will send the report to Alice.'
```

## 项目结构

| 路径 | 用途 |
|---|---|
| [intent_extraction](intent_extraction/README.md) | spaCy 英文解析及候选动作提取 |
| [intent_detection](intent_detection/README.md) | v0.1 的共享表示、上下文判断、授权与采纳核验、在线决策和权重 |
| [experiments/intent](experiments/intent/README.md) | 评测程序和版本核对。推理时不导入评测代码 |
| [intent_detection/legacy](intent_detection/legacy/README.md) | 2026-12-13 的旧关系路由模型。旧 Python 名称 `IntentDetector` 仍指向这里 |
| [mas](mas/README.md) 与 [attacks](attacks/README.md) | 轨迹采集、实验条件及标注，独立于逐句检测 |
| `datasets/` | 原始数据和采集记录 |
| `tmp/`、`test/` | 本机研究快照与回归测试，按项目约定不纳入 Git |

旧命令行要复现关系路由模型时用 `python -m intent_detection.legacy`。当前 `python -m intent_detection` 默认运行 v0.1。两版的权重、阈值、输出字段及判定粒度不同。
