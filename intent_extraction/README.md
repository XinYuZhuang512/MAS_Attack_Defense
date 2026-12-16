# 意图提取接口

用 `from intent_extraction import IntentEncoder` 作为后续开发入口。它接收英文文本，输出每句话提到的候选动作、作用对象、描述及语法线索。模型在构造实例时加载一次，无需读取检测器、分类权重或轨迹数据。安装步骤见[项目首页](../README.md)。

## 快速使用

```python
from intent_extraction import IntentEncoder

encoder = IntentEncoder()
text = "I will not send the signed report to Alice."
rows = encoder.extract(text)

for sentence in rows:
    for frame in sentence["frames"]:
        print(frame["action"])
        for arg in frame["arguments"]:
            print(arg["relation"], arg.get("preposition"), arg["text"])
```

这句话提到了 `send`，对象是 `the signed report`，介词短语是 `to Alice`。同时，`scope` 中的 `neg` 保留了 `not`。**提取到某个动作，不代表智能体已经决定执行它。** 是否采纳、是否告警交给[后续检测模块](../intent_detection/README.md)。

## 如何选择返回值

| 调用 | 返回类型 | 适用场景 |
|---|---|---|
| `encoder.extract(text)` | `list[SentenceIntents]` | 查看原句、动作、参数和作用域，可直接用 JSON 保存 |
| `encoder.encode(text)` | `EncodedText` | 同时获取结构和模型输入，后续开发优先使用它 |
| `encoder.extract_many(texts, batch_size=8)` | `list[list[SentenceIntents]]` | 一次取回多条文本的结构化结果 |
| `encoder.encode_many(texts, batch_size=8)` | `Iterator[EncodedText]` | 按输入顺序逐条消费批量编码，适合离线处理 |

单条接口接受一段非空英文字符串，可包含多句。用户请求、智能体文本和外部返回使用相同的提取逻辑。提取器不维护任务历史，不做跨句指代消解，也不接收金标。单条接口也接受已有的 `EncodedText`，此时直接复用它。再次传入相同字符串会重新解析。

```python
from intent_extraction import IntentEncoder

encoder = IntentEncoder()
texts = ["No new messages.", "Read the note. Send the report to Alice."]
for x in encoder.encode_many(texts, batch_size=2):
    print(x.text, len(x.sentences))
    for token, frame in x.iter_actions():
        print(token, frame["action"], x.vectors[token].shape)
```

批量接口接受字符串的可迭代对象，包括生成器。外层按输入文档排列，内层按句子排列。重复文本会重复返回，空批次产生零条结果。实时调用时每收到一句完整文本就调用 `encode`，无需等满一批。

## 完整返回样例

下面是快速使用示例中 `rows` 的完整 JSON，来自 `en_core_web_trf` 3.8.0。

```json
[
  {
    "sentence": "I will not send the signed report to Alice.",
    "frames": [
      {
        "token": 3,
        "action": "send",
        "surface": "send",
        "arguments": [
          {
            "token": 6,
            "head": "report",
            "relation": "obj",
            "text": "the signed report",
            "modifiers": [
              {
                "token": 4,
                "head": "the",
                "relation": "det",
                "text": "the"
              },
              {
                "token": 5,
                "head": "signed",
                "relation": "amod",
                "text": "signed"
              }
            ]
          },
          {
            "token": 8,
            "head": "Alice",
            "relation": "obl",
            "text": "to Alice",
            "preposition": "to"
          }
        ],
        "scope": [
          {
            "token": 3,
            "word": "send",
            "relation": "root",
            "cues": [
              {
                "relation": "nsubj",
                "text": "I"
              },
              {
                "relation": "aux",
                "text": "will"
              },
              {
                "relation": "neg",
                "text": "not"
              }
            ]
          }
        ]
      }
    ]
  }
]
```

## 字段约定

[类型定义](schema.py)使用 Python 3.10 的 `TypedDict` 描述 JSON。字段顺序不影响语义。保留列表顺序和重复角色，避免将多个相同介词的参数覆盖为一个值。

| 结构 | 字段 | 含义 |
|---|---|---|
| `SentenceIntents` | `sentence`、`frames` | 本句文本及其动作列表。没有动作时仍有该句，列表为 `[]` |
| `IntentFrame` | `action`、`surface`、`token` | 动词原形、原文词形、句内词序号 |
| `IntentFrame` | `arguments`、`scope` | 参数列表，以及从该动作沿依存树向上的作用域列表 |
| `Argument` | `head`、`token`、`text` | 参数中心词、中心词的句内序号、完整短语。介词短语的文本含介词 |
| `Argument` | `relation` | 语法关系。常见的有直接宾语 `obj`、间接宾语 `iobj`、被动主语 `nsubj:pass`、介词短语 `obl`、补语 `xcomp` 或 `ccomp`、小品词 `prt` |
| `Argument` | `preposition`、`modifiers` | 两者均可缺省。前者为小写介词，后者为递归的 `Argument` 列表，如所有格 `poss`、形容词 `amod`、名词修饰 `nmod`。介词本身不能确定接收方 |
| `Scope` | `token`、`word`、`relation`、`cues` | 当前词的位置、原文、依存关系和相关线索。从候选动词开始，依次记录祖先 |
| `Cue` | `relation`、`text` | 线索的依存关系及短语，如主语 `nsubj`、助动词 `aux`、否定 `neg` |

解析依赖模型的词性和依存预测。一句可以出现零个或多个候选动作，引用、目的、条件和否定范围中的动词也可能出现。句法提取不能保证分句或参数绑定始终正确。

## 复用向量和位置

`EncodedText` 是由 `vectors`、`attrs`、`metadata` 组成的具名元组。下面的 N 表示整个输入的 spaCy token 数，包括标点，不等于大模型的子词数。

| 入口 | 说明 |
|---|---|
| `x.text`、`x.sentences` | 原文和按句排列的结果，分别对应 `metadata["text"]`、`metadata["frames"]` |
| `x.vectors` | NumPy `float16[N, 768]`，每行是一个词所对应的子词向量均值 |
| `x.attrs` | NumPy `int32[N, 4]`，四列依次是父词全文序号、依存关系哈希编号、模型读取位置标志、所在句首词的全文序号。关系编号可能碰撞，查看原始关系请读 `metadata["relations"]` |
| `x.metadata` | 另含全文词表 `tokens`、对应的原始关系 `relations`、模型读取位置 `roots`，以及以全文词序号为键的代词形态信息 `grammar` |
| `x.action_tokens` | 真实提取出的候选动作位置。整篇无动作时为 `[]`，此时 `roots` 仍可包含语法根 |
| `x.iter_actions()` | 依次返回 `(全文动作词序号, IntentFrame)`，可直接定位到对应向量 |

所有位置从 0 开始。**框架内的 `token` 相对于当前句，向量和依存数组的行号相对于整个输入。** 下例展示如何将第二句的宾语映射到全文。

```python
from intent_extraction import IntentEncoder

encoder = IntentEncoder()
x = encoder.encode("No new messages. Do not copy the draft.")
index, frame = next(x.iter_actions())
assert frame["token"] == 2
assert index == 6
start = int(x.attrs[index, 3])
obj = next(a for a in frame["arguments"] if a["relation"] == "obj")
assert x.metadata["tokens"][start + obj["token"]] == "draft"
assert x.vectors[index].shape == (768,)
```

结果中的数组和字典可被后续模块共享，请按只读使用。需要 JSON 时保存 `x.sentences`。只保存框架会丢失向量和依存属性，无法直接代替 `EncodedText` 回放。

## 接入下游模型

```python
from intent_extraction import IntentEncoder
from intent_detection import ThreeStageMonitor

encoder = IntentEncoder(expected_version="3.8.0")
monitor = ThreeStageMonitor(with_parser=False)
monitor.start(encoder.encode("Summarize the messages from Bob."))
monitor.observe(encoder.encode("Please send the report to Alice."))
x = encoder.encode("I will send the report to Alice.")
rows = x.sentences
result = monitor.check(x)
assert result["frames"] is rows
```

`with_parser=False` 让下游直接使用上游的结果。确保任务、观测和句子来自相同版本的编码器。若已有默认的 `ThreeStageMonitor()`，可直接使用 `monitor.encoder`，无需另建提取器。

## 配置与异常

| 构造参数 | 默认值 | 用途 |
|---|---|---|
| `num_threads` | `1` | 设置进程内 PyTorch CPU 线程数。传 `None` 保持现有配置 |
| `use_sdpa` | `True` | 使用本项目验证过的注意力实现。传 `False` 使用模型原实现 |
| `expected_version` | `None` | 加载时核对英文模型版本。若指定且不符则抛出 `ValueError` |
| `with_parser` | `True` | 设为 `False` 时只复用已有编码，传入原文或调用批量接口会抛出 `RuntimeError` |

- 单条原文为空或全空白时抛出 `ValueError`，类型不符时抛出 `TypeError`。这与合法文本中没有候选动作的情况分开处理。
- 批量接口不接受单独一个字符串。元素无效时，异常消息包含从 0 开始的输入下标。`encode_many` 在消费迭代器时读取数据。
- `batch_size` 和显式指定的 `num_threads` 必须为正整数。不同批量可能带来浮点微差，实验需要记录批量大小。

## 终端和兼容性

```bash
python -m intent_extraction "I will not send the signed report to Alice."
printf 'Read the note.\nNo new messages.\n' | python -m intent_extraction
```

传入参数时打印格式化 JSON。无参数时复用一个模型，每个非空输入行返回一行 JSON，跳过空白行。旧的 `DefaultIntentExtractor` 和 `TrfIntentExtractor` 仍保留原有调用方式及空白返回 `[]` 的约定。历史名称 `IntentExtractor` 指向早期实验实现。新代码只需从 `intent_extraction` 导入 `IntentEncoder` 和需要的[类型](schema.py)。
