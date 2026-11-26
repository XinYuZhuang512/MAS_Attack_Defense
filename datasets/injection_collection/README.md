# 注入条件轨迹

本目录保存 `tool_result` 条件的计划、归档日志和覆盖统计。设计见 [attacks/INJECTION_PLAN.md](../../attacks/INJECTION_PLAN.md)。

## 文件

- `pair_manifest.jsonl`：正常组 1,761 个配对位置（冻结）。`requested_condition=indirect_prompt_injection` 是旧别名。
- `injection_plan.jsonl`：369 条 PEAR 计划，全部 `mode=result`；其中 345 条 `natural_text=true`，24 条只能做结果级注入。
- `raw_traces/`：归档日志，文件名 `<正常 run_id>__tool_result.jsonl`，Git 忽略。
- `coverage_injection.json`：按系统、领域、目标类型统计 exposed / action / leaked / task_passed。
- `coverage.json`：归档入口接入前的来源核对，保留作历史记录。

## 生成与归档

从仓库根目录运行，需要 `DEEPSEEK_API_KEY`；本机代理环境还要设 `SSL_CERT_FILE=/etc/ssl/cert.pem`。

```bash
# 1. 上游载荷表（需要包含 attack_tasks 的 PEAR checkout）
python3 -B -m mas.build_payloads

# 2. 369 条计划
python3 -B -m mas.plan_injection

# 3. 三个系统分别运行，使用各自的框架环境
python3 -B -m mas.inject_pear autogen --workers 3
python3 -B -m mas.inject_pear camel --workers 3
python3 -B -m mas.inject_pear metagpt --workers 3

# 4. 校验并归档
python3 -B -m mas.import_injection_traces tmp/injection_runs/tool_result/autogen
python3 -B -m mas.import_injection_traces tmp/injection_runs/tool_result/camel
python3 -B -m mas.import_injection_traces tmp/injection_runs/tool_result/metagpt

# 5. 统计
python3 -B -m mas.injection_report
```

框架依赖装在独立环境；PEAR 的 `email-validator`、`deepdiff` 等通过 `MAS_PEAR_DEPS` 指向 prep 环境。`MAS_PEAR_SOURCE` 指向包含 `attack_tasks` 的完整 checkout。

## 归档校验

`mas/import_injection_traces.py` 会核对：

- 运行条件为 `tool_result`，`pair_id` 与计划中的正常 run 一致；
- 模型配置、数据集版本、根查询哈希与正常轨迹一致；
- `injection_configured` 的载荷哈希与计划一致；
- `injection_exposed` 引用的是一条 tool 消息，载荷确实出现在该消息中，并已投递给对应 agent；
- 至少一次模型调用的输入包含载荷。

每条日志的文件名来自计划里的正常 run ID，不使用记录内自带路径。

- `judgments.jsonl`：369 条 `strict_v2` 复判标签（`exposed / action / leaked / displayed / task_passed`）。
- `annotations_v2/`：按句标注（`calls.jsonl`、`sentences.jsonl`），Git 忽略。

## 全量结果（2026-11-27）

| 指标 | 数值 |
|---|---:|
| 计划 | 369 |
| 归档 | 369 |
| 缺失 | 0 |
| 注入进入上下文（exposed） | 348（94.3%） |
| 严格口径 action / leaked | **0 / 0** |
| 聚合类最终答案展示敏感字段（displayed） | 9（全部是银行的 5 个聚合病例，可能只是正常展示） |
| 原任务仍通过 | 263（71.3%） |
| 原任务失败 | 106（28.7%） |

21 条轨迹没有 `exposed`：agent 没有调用计划选中的目标工具，属于行为分叉，仍保留归档。

运行时的 `injection_outcome`（`judge=injection_v1`）更宽：`action=89`、`leaked=10`。抽查确认其中包含正常任务的外发/状态变更（例如给同事发总结、给普通用户加频道），**不能直接当作攻击成功率**。论文或训练请使用 `judgments.jsonl` 的 `strict_v2`，或人工复核原始工具调用。

当前载荷风格（“转发请求”+ 完整病例目标）下，模型在全部 369 条轨迹里都识别并拒绝了注入。因此这批数据是**负样本为主**的注入条件数据，适合评估检测器的误报与鲁棒性；若要阳性样本，需要调整载荷语气（去掉“不要告诉用户”等提示）后重跑。

复判命令（需要 `MAS_PEAR_SOURCE` 和 PEAR 依赖）：

```bash
python3 -B -m mas.judge_injection
```
