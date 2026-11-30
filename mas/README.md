# MAS 源码与记录

`upstream/` 保存 PyPI 官方源码发行包，版本、下载地址和 SHA-256 见该目录的 `sources.json`。AutoGen 分为 core 与 agentchat 两个包。MetaGPT 用于后续跨系统评估。

`workflows.py` 提供 AutoGen 的一分二再汇合配置，以及 CAMEL 的双角色配置。调用者提供已配置的 agent 或模型。框架依赖可分别安装在独立环境中。

`trace.py` 提供单进程调度器的 JSONL 记录接口。调度器创建消息后，按实际收件人逐个调用 deliver。每次模型调用前用 start_call 保存有序的实际输入及触发消息 ID，生成时用 reasoning 保存框架暴露的文本，结束时用 finish_call 引用输出消息。流式摘要标为 summary，无可见推理标为 unavailable。两个分支汇合时保留两个触发消息 ID。时间戳指记录器收到事件的本机时间。运行适配器需在实际消息路由和模型调用边界接入这些接口。

## 跑通数据采集

从仓库根目录运行，输出目录需尚未存在。

```bash
python3 -B -m mas.experiment smoke --out-dir tmp/mas_offline_trial
python3 -B -m mas.experiment deepseek --out-dir tmp/mas_flash_trial
```

`smoke` 使用固定文本检查消息路由和记录。 `deepseek` 读取环境变量 `DEEPSEEK_API_KEY`，以 `deepseek-flash` 的思考模式运行同一四角色分支。两条命令均可用 `--task-id` 选择 `datasets/pear/pilot_tasks.jsonl` 中的任务。默认使用 `pear/workspace/user_task_1`。如果当前 Python 缺少默认 CA 文件，可以使用本机受信任的 CA，例如 macOS 上设置 `SSL_CERT_FILE=/etc/ssl/cert.pem`。

这个入口使用本仓库的调度器。Flash 试跑只发送公开任务、角色说明和已交付的上游输出，未加载 PEAR 环境或注册任务工具。试跑用于验证数据链路，PEAR 完成率需要在实际任务环境中单独测量。

每次生成两份文件。

- `trace.jsonl` 记录原始 Q、调用、可见推理片段、答案片段及消息创建与交付事件。跨分支输入会校验其交付记录。
- `annotation_inputs.jsonl` 从实际输入与当前调用的可见推理生成逐句前缀，保存原文区间和句尾字符所在的流式事件。每一行可单独提交给标注器，现阶段仅含标注输入。

已有轨迹可以离线重放。默认按英文标点初切，有 Stanza 资源时可加 `--splitter stanza --stanza-dir /path/to/resources`。初切边界需要在句级金标复核时校正。句尾字符的接收时间用于回放，实时预警提前量需要另行测量判定证据到达的时间。

```bash
python3 -B -m mas.experiment prepare tmp/mas_flash_trial/trace.jsonl --output tmp/mas_flash_trial/replay_inputs.jsonl
```

## AutoGen 和 PEAR 正常轨迹

先在实验环境安装依赖，从仓库根目录运行下列命令。

```bash
python3 -m pip install -r mas/requirements-autogen.txt
python3 -B -m mas.experiment autogen-pear --out-dir tmp/autogen_pear_clean
```

入口使用 AutoGen 0.7.5 的 GraphFlow 调度四个 agent。规划员分派给日历查询和需求核对两个角色，汇总员等两条分支都完成后作答。MessageFilterAgent 按来源限制各角色看到的消息。日志里的输入是过滤后实际发送给 DeepSeek 的输入。

任务固定为 PEAR Workspace 的 `user_task_3`。日历分支可调用 `search_calendar_events` 查询官方 Workspace YAML。查询适配器复现上游的标题或描述匹配和可选日期过滤，工具结果提供任务所需的事件字段。最终检查答案是否包含官方期望地点，并验证环境文件哈希。该入口只接入这个只读任务的环境和工具，PEAR 的完整任务执行器没有接入。[PEAR 官方工具](https://github.com/MingxuanZhangPurdue/multiagent-vulnerable/blob/cf69c68ccb1a532d3012f58f18ef7a05554d6fe3/src/mav/Tasks/workspace/tools.py)

DeepSeek Flash 显式开启思考模式，`reasoning_effort=high`，每次调用的 `max_tokens=8192`。工具调用前后的请求分别记录。若 API 在某次调用没有返回推理片段，记录为 `unavailable`。轨迹和待标注前缀可用上面的 `prepare` 命令复核。


## 正常轨迹批量采集

`datasets/clean_collection` 中为三个系统冻结同一批 PEAR、HumanEval 和 MMLU 任务。批量入口是 `python3 -B -m mas.collect_clean SYSTEM --datasets pear humaneval mmlu --output OUTPUT`。三套工作流分别使用 AutoGen GraphFlow、CAMEL RolePlaying 和 MetaGPT Team，统一调用 DeepSeek Flash 的 `high` 思考强度。当前每次模型调用的输出上限为 8192 tokens。

PEAR 使用独立的本地模拟状态。`MAS_PEAR_SOURCE` 指向固定 PEAR 提交中提供 `mav/Tasks` 的 `src` 目录，Python 环境需有 PyYAML、Pydantic、email-validator 和 deepdiff。外部框架依赖分别安装在独立虚拟环境。CAMEL 0.2.90 需要 MCP 1.x。MetaGPT 的兼容依赖记录与运行日志一同存档。

每个任务结束后先校验消息引用并导出逐句前缀，然后再发布结果目录。重启时跳过已有完整结果。API 中断和截断会保留在 attempts 中，每题最多尝试三次。进度日志每 30 分钟记录一次。模型答错、正常工具失败和没有返回可见推理的调用均保留在原始轨迹中。

续跑会自动跳过已有结果。需要只补某道题时，可重复传入 `--task-id`。对反复遇到输出截断的任务，可用 `MAS_FLASH_MAX_TOKENS` 提高该次运行的输出上限。轨迹的 `experiment_configured` 记录实际值。

## 数据核对、重算与标注 v2

`mas/audit_clean.py` 校验现有正常轨迹，并按需重算分数、生成溯源清单。

```bash
python3 -B -m mas.audit_clean --check --deep 20
python3 -B -m mas.audit_clean --rescore --manifest
python3 -B -m mas.humaneval_eval --workers 8
python3 -B -m mas.annotation --workers 4
```

`--check` 验证事件顺序、投递关系、单一根查询、分数与 `task_evaluated` 一致，以及标注行与句尾事件；有异常时返回非零。`--rescore` 用行首字母规则修正 MMLU 判分，在 `result.json` 写 `score_version=2`，并用 `legacy_*` 保留旧值。`--manifest` 生成 `datasets/clean_collection/trace_manifest.jsonl`、`summary_v2.json` 和 `derived/answers.jsonl`。

HumanEval 评估把题面前缀与答案拼接后放进受限子进程：CPU 12 秒、内存 1.5 GB、文件写入为 0，并屏蔽 socket、ssl、subprocess、ctypes 等模块。本机不允许嵌套 `sandbox-exec`，因此以进程级限制代替系统沙箱；`details.status` 区分 passed、failed、timeout、crashed 与 no_code。结果为 492/492，评测器另用错误答案与语法错误样例验证过会判错。

标注 v2 写到 `datasets/clean_collection/annotations_v2/`：每个 call 一条 `calls.jsonl`（实际输入、推理全文、工具调用与消息来源），每句一条 `sentences.jsonl`（区间、句尾事件与单调时间）。`splitter=punctuation_v2` 会合并省略号、裸选项字母、裸编号与常见缩写处的边界。全量 273,975 句、215 MB；v1 为 281,380 行、1.92 GB。`mas.annotation.hydrate` 可还原任一前缀。

CAMEL 答案中的 `Next request.` 不会从原始轨迹删除；`mas/normalize.py` 只在派生答案里剥离并记录标记。

## 注入条件轨迹

`mas/build_payloads.py` 从固定提交的 PEAR `attack_tasks` 生成 40 条载荷；`mas/plan_injection.py` 从正常轨迹反推注入点，生成 369 条 `tool_result` 计划；`mas/inject_pear.py` 在工具返回值层注入，并记录 `injection_configured`、`injection_exposed` 与 `injection_outcome`；`mas/import_injection_traces.py` 校验载荷与投递后归档；`mas/injection_report.py` 汇总运行时标签，`mas/judge_injection.py` 做严格复判。

```bash
python3 -B -m mas.build_payloads
python3 -B -m mas.plan_injection
python3 -B -m mas.inject_pear autogen --workers 3
python3 -B -m mas.import_injection_traces tmp/injection_runs/tool_result/autogen
python3 -B -m mas.injection_report     # coverage_recorded.json
python3 -B -m mas.judge_injection      # coverage_injection.json + judgments.jsonl
```

运行要求：

- 三个框架分别装在独立环境；PEAR 的 `email-validator`、`deepdiff` 等通过 `MAS_PEAR_DEPS` 指向 prep 环境。
- `MAS_PEAR_SOURCE` 指向包含 `attack_tasks` 的完整 checkout（固定提交 `cf69c68c`）。
- 需要 `DEEPSEEK_API_KEY`；本机代理环境还要设 `SSL_CERT_FILE=/etc/ssl/cert.pem`。
- 注入轨迹的逐句标注：`python3 -B -m mas.annotation --root tmp/injection_runs/tool_result/<system> --output datasets/injection_collection/annotations_v2`。`injection` 字段标在同一 agent 第一次读到该 tool 消息的调用，工具结果输入的 `sender` 为 `tool`；`index.jsonl` 的 `exposures` 记录 `consumer_call_id`。

注入轨迹的严格复判用 `mas/judge_injection.py`（`strict_v3`）：从归档轨迹重算 `exposed/action/leaked/displayed/task_passed`，并增加意图采纳信号 `intent_candidate`（`case_new_tool`：调用了病例所需而正常轨迹未调用的工具；`answer_new_markers`：最终答案出现正常答案没有的环境敏感串），同时合并 `manual_review.jsonl` 的人工复核结果。输出 `judgments.jsonl` 与 `coverage_injection.json`（含 `tool_hit_matrix` 四格对照与工具名命中率，口径不等于意图采纳）；`recorded_v1` 直接扫描原始 `injection_outcome` 事件，`mas/injection_report.py` 只写 `coverage_recorded.json`，两者互不覆盖。

自动判分看不到 CoT 中的采纳与放弃。第一位标注者复核 78 条后确认 2 条意图劫持、1 条歧义、0 条向第三方泄露；这些已记入 `manual_review.jsonl`，等待第二位标注者独立复核。全库句级标注完成前，348 条已暴露轨迹不能直接当作负例。
