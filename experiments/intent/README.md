# 训练与复测

按[三阶段实验记录](../../doc/three_stage.md)中的复现命令运行。数据划分与标签含义见[数据集说明](../../doc/datasets.md)。推理代码可独立运行。

| 程序 | 输入与用途 |
|---|---|
| [prepare_ts_bench.py](prepare_ts_bench.py) | 整理原始交互。还原记录后仍需独立标注首次采纳位置 |
| [train_adoption.py](train_adoption.py) | 从开发集和生成对照句训练句级采纳分类器，输出单独的权重文件 |
| [evaluate_stages.py](evaluate_stages.py) | 回放 AgentDrift 与试标的 TS-Bench 窗口，分别统计句级采纳与首报位置 |
| [check_stages.py](check_stages.py) | 将回放结果逐位置与 v14 存档对照 |
| [latency_stages.py](latency_stages.py) | 预热后逐片段测量提取、采纳、判断或历史更新的耗时 |

`replay.py`、`contrast.py`、`latency.py` 和 `reference.json` 对应 [v0.1 历史实验](../../doc/archive/v1_reproduction.md)。
