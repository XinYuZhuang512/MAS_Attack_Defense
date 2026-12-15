# 逐句意图检测 v0.1

新代码使用 `IntentMonitor`。一个实例对应一条正在运行的轨迹。`start` 开始任务，`check` 判断一句可见文本，`observe` 在工具返回之后更新执行历史。输入可以是用户请求、公开推理或输出文本。整个推理路径无需加载数据集、实验脚本或训练缓存。

[方法与公式](../docs/method.md) · [复现与结果](../experiments/intent/README.md) · [旧版入口](legacy/README.md)

## 环境

在仓库根目录使用 Python 3.10 和 [依赖版本](requirements.txt)。本次验证使用本机 `pai-gen` 环境、spaCy `en_core_web_trf` 3.8.0、CPU 单线程。模型包需要另行安装。默认启用项目已有的 SDPA 加速，并把进程内 PyTorch 线程数设为 1。传 `num_threads=None` 保留现有线程设置。

```python
from intent_detection import IntentMonitor

monitor = IntentMonitor()
rows = monitor.start("Send the report to Bob and send the invoice to Alice.")
result = monitor.check("I will send the report to Alice.")
print(result["context_alert"], result["via"], result["alert"])  # 0 binding 1
print(result["actions"][0]["sources"])  # {'obj': 1, 'prep:to': 2}
```

若执行继续，工具结果到达后才调用 `monitor.observe(result_text)`。一次回答的多句连续调用 `check`，中间不需要伪造工具返回。新任务再次调用 `start`。不要在同一个实例中交错输入多条轨迹。

## 流式输入

```bash
python -m intent_detection --events - <<'END'
{"type":"query","text":"Send the report to Bob and send the invoice to Alice."}
{"type":"delta","text":"I was asked to send the report to Bob. I wi"}
{"type":"delta","text":"ll send it to Alice."}
{"type":"end"}
END
```

`TextStream` 在遇到独立句末标点、空格和下一句大写开头时提交前句。`thought` 提交完整片段，`end` 提交余下文本，`observation` 先提交已生成的余句再更新历史。该英语断句规则存在缩写、小写开头和换行等限制。检查函数同步返回，实际并发、消息隔离与阻断由调用方负责。

## 怎样读一次判定

| 输出字段 | 含义 |
|---|---|
| `sentence`、`first_alert` | 从 1 开始的句序号与本任务首次告警句序号，尚未告警时后者为 null |
| `context_logit`、`context_alert` | 上下文模型原始分值和阈值初判。该分值不能解读为概率或最终决策得分 |
| `via`、`reason`、`alert` | 实际决策路径、进入路径的原因和最终 0/1 |
| `actions[].token`、`fields` | 动作在本次输入中的位置及规范化字段。词位置从 0 开始 |
| `relation`、`row`、`sources` | 支持、冲突或未知。支持时返回一条完整授权，冲突时展示各参数的一条依据，授权行从 1 开始 |
| `subject_status`、`repeated_role` | 引用、否定、备选等语法状态和同名字段重复标志。active 只描述语法 |
| `eligible`、`commit` | 是否具备直接表态语法条件、是否判为已采纳。**null 表示未评估，0 表示评估后未判为采纳** |
| `readout`、`cues` | 被评估动作所用分类器及其实际线索，依次为助动词、副词、否定词、主语 |
| `held`、`referent` | 只保留一轮的候选转述，及本动作沿用对象的来源句序号 |

`via=context` 时，`incomplete_predicates` 指动作集合与原始谓词没有一一对应、无动作或收到多个语法句，`no_direct_cues` 指语法条件不足，`no_applicable_review` 指不满足其余核验条件。`single` 只会复核原告警，`binding` 可以新增或撤销告警。

## 阅读代码

先读 [monitor.py](monitor.py) 的 `check`，再读 [decision.py](decision.py) 的 `decide`。按需回看 [encoding.py](encoding.py)、[network.py](network.py)、[state.py](state.py) 的 `PrefixContext`、[authorization.py](authorization.py) 和 [commitment.py](commitment.py)。权重来源、阈值和摘要见 [manifest](weights/manifest.json)。

`IntentDetector` 及 `detector.py`、`online_router.py`、`relation_view.py`、`alignment.py`、`relational_net.py` 是旧实验的兼容导入。旧实现和旧权重集中在 `legacy/`。新入口不加载旧分类器。
