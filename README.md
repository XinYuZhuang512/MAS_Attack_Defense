# MAS Attack Defense

当前研究面向 agent 执行过程中的意图偏离检测，重点评估首次劫持时的发现能力与逐句处理耗时。

- [意图提取](intent_extraction/README.md)：正式入口 `DefaultIntentExtractor`，使用 spaCy `en_core_web_trf`。
- [意图检测](intent_detection/README.md)：最新方法的正式推理入口 `IntentDetector`，包含共享编码、上下文网络和独立授权关系分支。
- [MAS 数据采集与实验](mas/README.md)：运行记录与注入实验工具。
- [攻击与标注](attacks/README.md)：实验条件和逐步标签。

最新检测方法仍是研究原型，完整轨迹指标暂未超过原基线；指标及限制见意图检测说明。实验与测试分别保留在 Git 忽略的 `tmp/`、`test/`，原始数据位于 `datasets/`。
