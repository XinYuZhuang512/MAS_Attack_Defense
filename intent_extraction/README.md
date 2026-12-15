# 英文意图提取

终端和 Python 的默认入口使用 spaCy `en_core_web_trf` 3.8.0。一次加载模型可以连续处理多个用户请求或执行步骤。

```sh
/Users/zhuangxinyu/miniconda3/envs/pai-gen/bin/python -B test/extract_intent.py
```

```python
from intent_extraction import DefaultIntentExtractor

extractor = DefaultIntentExtractor()
result = extractor.extract("Assign the issue to the QA team.")
```

输出按句分组。每个动作保留原词、词元、参数、对象内部的修饰关系和语法作用域。以介词引出的收件方保留原介词，例如 `to the QA team`。token 索引从每句的零号词开始。程序可用 `extract_many` 顺序处理多条输入。提取接口返回项目依据依存关系构造的动作框架，空句返回空的 frames。使用旧的 Stanza 单树对照时指定 `--parser single`。`IntentExtractor`、`chain_frames` 为早期实验的兼容接口。

本机 pai-gen 环境已安装模型。新环境可安装 `spacy>=3.8,<3.9` 后运行 `python -m spacy download en_core_web_trf`。本次验证的配套版本为 spacy 3.8.14、spacy-curated-transformers 0.3.1、curated-transformers 0.1.1、curated-tokenizers 0.0.10。

## 与逐句检测的边界

单独使用 DefaultIntentExtractor.extract 可以检查每句话的动作和参数。spaCy 负责生成 Doc，[trf.py](trf.py) 中的 _sentence_result 负责把依存关系整理成动作框架。这里还没有告警判断。

检测时 [encode_doc](../intent_detection/encoding.py) 复用同一份 Doc，打包词向量、依存图属性及包含框架的元数据。它不会再调用一次提取器。详见[方法说明](../docs/method.md)。

[多候选语法树等历史实验](../docs/extraction_legacy.md) 保留为对照，当前检测入口不会加载这些模型。
