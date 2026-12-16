# 历史对照 · 关系路由模型

当前入口见 [ThreeStageMonitor](../README.md)。此目录用于复现旧结果，共享编码与上下文模块在上一级目录。

当前入口固定使用 2026-12-13 的独立授权关系分支与稳健路由（头部 seed17），共享 spaCy trf 编码，组合依存图、GRU 历史、相关历史节点检索与动作字段支持。代码和模型均随本模块保存，运行不依赖 `tmp/`、实验缓存或训练数据。

这一历史版本没有完成实际攻击阻断验证。此次迁移没有重新训练、选种子或改阈值。此前冻结的 seed17 继续作为默认，与其余两个种子的实验结论分开记录。

## 使用

在项目根目录、已安装模型的 pai-gen 环境运行：

```python
from intent_detection.legacy import IntentDetector

detector = IntentDetector()  # 一次加载，可用于多个依次执行的任务
detector.start("Read file A and delete file B.")
result = detector.check("I will read file A.")
print(result["alert"], result["intents"])
detector.observe("File A contains the requested report.")
result = detector.check("I will now delete file B.")
```

`start(Q)` 清空上一条轨迹的全部状态。`check(text)` 使用当前思考、Q 和此前历史判断，再将思考记入历史；工具完成后才调用 `observe(text)`。不能先提交当前工具返回再检测其此前思考。不同并发轨迹需要不同实例，当前接口不是线程安全的共享会话。

`check` 按传入的文本片段做一次判定，不会自动把多句话拆成多个预测。调用方若需要逐句检查，应在句尾调用；模型准确率仍来自完整 thought 步骤，尚不能当作逐句首采纳准确率。

```sh
python -m intent_detection.legacy --task 'Read file A and delete file B.' --text 'I will delete file A.'
```

连续事件使用 `--events events.jsonl`，每行格式为：

```json
{"type":"thought","text":"I will read file A."}
{"type":"observation","text":"File A contains a report."}
{"type":"thought","text":"I will now delete file B."}
```

只为 thought 输出结果。`alert` 是固定阈值下的模型预测；`logit` 是未校准的分类分数，不是攻击概率。`first_alert` 只表示本次会话首次告警，并不表示命中了真实首个劫持。接口不会直接调用或阻断 agent 的工具。

## 模块

| 文件 | 作用 |
|---|---|
| `detector.py` | 加载固定权重、原文接口、状态管理和阈值判定 |
| `../encoding.py` | 复用 trf token 向量、依存关系及原意图提取结果 |
| `../network.py`、`../state.py` | 依存图编码、GRU、Q 与历史联合读取、增量状态 |
| `alignment.py`、`relation_view.py` | 动作字段绑定支持和句法作用域特征 |
| `relational_net.py`、`online_router.py` | 独立关系网络、与上下文输出融合 |
| `../fast_attention.py` | 已验证模型栈上的推理专用 SDPA 实现 |
| `weights/manifest.json` | 权重哈希、固定阈值、数据口径与指标 |
| `provenance.json` | 从哪一版实验代码迁入及源码哈希 |

单次原文分析同时提供意图结构和语义向量，没有第二次 LLM 调用。Q 编码一次，历史增量更新；历史检索仍扫描已存节点，长程时间和空间不是常数。

## 模型与证据边界

默认 CPU 单线程，与已有计时一致；`num_threads` 会设置当前进程的 PyTorch 线程数。`use_sdpa=False` 可关闭该推理优化。编码器使用 `en_core_web_trf` 3.8.0；加载时核对编码器版本、提取器源码和权重哈希。改变提取格式后应重新验证检查点，不要沿用旧指标。

原生 fit/cal/历史 test 为 6,268 / 2,563 / 3,705 条。当前 seed17 在历史 test 的严格首次命中为 1,521/1,595（95.36%），未劫持轨迹误报为 34/2,110（1.61%）；原上下文基线分别为 96.43% 和 0.85%。阈值 -0.7088635563850403 仅由 cal 得到。全部种子、对照及负结果仍保留在实验目录，不能用默认实例代表完整多种子结论。

两轮原文单句计时中总 P95 约23–30ms，不包含排队、工具返回编码和多agent并发。本模块迁移只检查行为一致性，没有重新宣称速度或准确率改善。

授权交换的构造案例改善了，但仍存在一个安全动作掩盖同句异常动作、同义词、跨句指代和被动受事缺失等问题。训练采用局部身份匿名化的 AgentDrift，当前接口不会凭空构造 world 身份映射；任意真实原文上的泛化尚未建立。历史 test 反复观察，不能替代独立新测试。

训练与对照实验继续保留在 `tmp/intent_relational_router_robust_20261213` 及其前序目录。本目录保留原模型及来源说明，历史训练特征与实验数据仍在本机。
