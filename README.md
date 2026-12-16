# MAS Attack Defense

研究单个智能体在可见英文推理或输出中，何时第一次决定执行未经用户授权的操作。程序逐句返回判断和依据，实际阻断由调用方负责。

## 开发入口

| 目标 | 从哪里开始 |
|---|---|
| 获取动作、对象、修饰关系或词向量 | [意图提取 Python 接口与完整样例](intent_extraction/README.md) |
| 开发逐句采纳判断模块 | [输入、输出与验收示例](doc/intent_adoption.md) |
| 按任务连续处理句子和外部返回 | [三阶段检测接口](intent_detection/README.md) |
| 理解方法和结果的适用范围 | [当前方法与对照结果](doc/three_stage.md) |
| 训练采纳分类器、复测或计时 | [实验入口](experiments/intent/README.md) |

## 安装与试跑

在项目根目录使用 Python 3.10。以下两行安装完整检测依赖和英文模型。只用意图提取时，将第一行的依赖路径换成 `intent_extraction/requirements.txt`。验证使用的模型版本为 `en_core_web_trf` 3.8.0。

```bash
python -m pip install -r intent_detection/requirements.txt
python -m spacy download en_core_web_trf
```

```bash
python -m intent_extraction "I will send the report to Alice."
python -m intent_detection --task 'Send the report to Bob and send the invoice to Alice.' --text 'I will send the report to Alice.'
```

## 研究资料

[数据集与标注口径](doc/datasets.md) · [相关工作](doc/related_work.md) · [数据采集](mas/README.md) · [实验条件](attacks/README.md)

`doc/archive/` 保存 v0.1 的方法和复现记录。数据、模型和实验代码分别位于 `datasets/`、对应模块的 `weights/` 和 `experiments/`。`tmp/`、`test/` 按项目约定仅在本机保留。
