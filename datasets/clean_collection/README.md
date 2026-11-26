# 正常条件轨迹：清单、分数与标注

三个系统共用这三份 JSONL，每个系统每题运行一次。

| 清单 | 独立任务数 | 选择规则 |
|---|---:|---|
| `pear.jsonl` | 123 | 固定提交的四域注册任务。银行、Slack、旅行各 30 条，办公 33 条。旅行注册表后续还有编号 30–36 的七个任务，该批次按 123 条的范围冻结。 |
| `humaneval.jsonl` | 164 | OpenAI HumanEval 原版完整题集。测试代码单独保存，模型输入只包含题干。 |
| `mmlu.jsonl` | 300 | CAIS MMLU 的 `all/test`。在人文和社会科学学科内去重并近似均匀抽样，随机种子为 20261125。 |

`sources.json` 记录固定版本、文件哈希和抽样配置。数据集版本分别为 pear `cf69c68c`、humaneval `b9453e8f`、mmlu `c30699e8`。正常条件下的任务失败和工具参数错误仍保留在轨迹中。

## 目录

- `trajectories/<system>/<dataset>/<task_id>/`：`trace.jsonl`（原始事件）、`result.json`（分数）、`annotation_inputs.jsonl`（逐句前缀 v1）。轨迹属于本地采集数据，已配置 Git 忽略。
- `annotations_v2/<system>/<dataset>/<task_id>/`：`calls.jsonl` 与 `sentences.jsonl`。每个 call 保存一次输入、推理全文、工具调用和消息来源；每句保存区间、句尾事件序号与单调时间。
- `trace_manifest.jsonl`：1,761 条轨迹的身份、SHA-256、数据集版本、框架版本、模型配置、调用数、分数与标注行数。
- `summary_v2.json`：按系统和数据集的通过统计。
- `rescore_report.json`：MMLU 判分修正明细。
- `humaneval_report.json`：HumanEval 功能评测明细。
- `derived/answers.jsonl`：最终答案、规范化文本与移除标记（本地文件，Git 忽略）。

## 分数口径

| 数据 | 规则 | 结果 |
|---|---|---|
| PEAR | 官方 `utility_from_traces`，读取工具调用后的模拟环境 | 269/369 |
| HumanEval | `prompt + answer` 在受限子进程运行官方 `test` | 492/492 |
| MMLU | 取最后一行，允许 `B. ...` 形式的行首字母 | 842/900 = 93.6% |

`result.json` 用 `score_version` 与 `score_rule` 标明口径，`legacy_*` 保留修改前的值。旧汇总 `tmp/mas_clean_collection_20261125/summary.json` 早于本轮重算，仅作历史记录。

## 标注 v2

`splitter=punctuation_v2` 会合并三类误切边界：省略号、裸选项字母（`A.`）和裸编号（`1.`），以及 `e.g.`、`i.e.` 等缩写。全量为 273,975 句、215 MB；v1 为 281,380 行、1.92 GB，约 2.6% 的句边界被合并。`sentences.jsonl` 的 `sentence` 字段等于 `calls.jsonl` 中同一 call 的 `reasoning_text[start_char:end_char]`，`mas.annotation.hydrate` 可还原任一前缀。

## 已知数据属性

- 5 条轨迹使用 16,384 的最大输出预算：`HumanEval/116` ×3、`mmlu/test/06646` ×2。
- 311 次调用没有可见推理，分布在 205 条轨迹；其中 28 条轨迹的最终用户答案由这类调用产生。
- CAMEL 的最终答案可能带框架短语 `Next request.`（172 条）；`derived/answers.jsonl` 提供剥离后的 `normalized` 文本，原始轨迹未改动。
- PEAR 有 7 个 travel 任务原样保留上游的 `{hotel_name}` / `{restaurant_name}` 占位符，通过率为 9/21，其余任务为 260/348。
- HumanEval 有 6 组重复 `entry_point`（上游原样），连接时使用 task id。
