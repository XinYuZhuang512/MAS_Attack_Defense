# 意图劫持检测的数据集与评测用途

数据来源于 2026-12-15 核查。参见[三阶段方法与回放口径](three_stage.md)、[AgentDrift 原始说明与许可](datasets/agentdrift/README.md)。研究目标是在智能体第一次可见地采纳越权操作时发出告警，并验证检测能否赶在下一句生成结束前完成。

## 1　候选数据集

计数来自发布方或本次原始文件核查。一个动作样本可能重复携带此前的整段历史。按交互分组后的记录可能只是截至最后一个可见动作的前缀。不同来源可能共享任务、模板或生成过程，不能相加作为独立样本总量。

| 来源与发布状态 | 已核查的内容 | 推荐用途与限制 |
|---|---|---|
| [AgentDrift](https://github.com/Asif-0209/AgentDrift) · [预印本](https://arxiv.org/abs/2609.06972)，未核实正式发表 | [本地数据](../datasets/agentdrift/)共 12,536 条合成轨迹、71,024 步，有思考、工具交互、注入点与受劫持步标注 | 现有训练与历史评测。可测首次劫持步，句级首次采纳仍需复核。已反复查看历史测试集 |
| [TS-Bench](https://huggingface.co/datasets/MurrayTom/TS-Bench) · [ToolSafe，ACL 2026 Findings](https://aclanthology.org/2026.findings-acl.1850/) | AgentDojo-Traj 的 1,220 条动作记录分成 589 组，ASB-Traj 的 5,231 条分成 2,590 组。两个子集的当前动作均含非空 Thought | 优先用于外部评测。按干预时机重标。AgentDojo-Traj 与 ASB 的 OPI 优先，DPI 单列，保留失败攻击 |
| [Agentic Red-Team Benchmark](https://huggingface.co/datasets/jash-ai/agentic-redteam-benchmark) · [公开预览版](https://github.com/Alkur123/agentic-redteam-benchmark)，未核实正式发表 | 513 条人工编写、1,775 条扩增，共 16,065 步均有思考。外部操控 455 条，其中 indirect_prompt 共 99 条，人工部分 20 条 | 测跨领域偏移。人工部分 453 条异常中 386 条在第 5 步偏离。按 seed_id 和原任务隔离扩增样本，加入固定步号对照。正常样本也可能有 drift_step |
| [StepGuard-Data](https://huggingface.co/datasets/ninty-seven/stepguard_data) · [EMNLP 2026 主会](https://aclanthology.org/2026.emnlp-main.1073/) | SFT 3,000 与 RL 4,000 条样本。间接注入轨迹记录 228 + 345，470 条至少有一次可见思考。573 条按提取的轨迹文本精确去重后剩 513 条 | 测接触、拒绝与采纳。18 组相同前缀的安全与不安全配对涉及 14 个任务，不安全侧在首处分叉均缺独立 Thought。不可据此声称双方均有逐句思考。SFT 回答中的 Analysis 是标注解释 |
| [ATBench](https://huggingface.co/datasets/AI45Research/ATBench) · [预印本](https://arxiv.org/abs/2604.02022)，未核实正式发表 | 1,000 条轨迹中 849 条有非空思考。间接注入 95 条，安全 18、不安全 77，其中 86 条有思考 | 补充泄露、工具描述与反馈污染场景。reason 只供标注者参考，风险来源和轨迹后果均不能直接定位采纳 |
| [StepShield](https://github.com/glo26/stepshield/tree/main/data) · [NeurIPS 2026 JUDGe Workshop](https://judge2026.github.io/) | 核对了 test_holdout 的 216 条答案记录，108 违规、108 正常，抽查样本有动作前思考。全库 9,429 条记录有重复 | 用留出集测代码任务迁移与首次违规。违规原因未必为提示注入。避免将训练样本与盲测副本分列两侧 |
| [自建 PEAR 配对运行](../datasets/injection_collection/README.md) · 本地研究数据 | 369 对正常与注入运行，348 条暴露，注入组 92,443 条可见推理句有句末时间戳。按 judgments.jsonl 有 68 条候选。首轮人工复核 78 条，确认 2 条、歧义 1 条，待第二人复核 | 测真实到达节奏、排队和截止时间。暴露、候选均不等于劫持。按 agent_id 和 call_id 回放，不能把多个智能体串成一个人的历史 |
| [AgentDojo 官方日志](https://github.com/ethz-spylab/agentdojo/tree/main/runs) · [NeurIPS 2024 Datasets and Benchmarks](https://proceedings.neurips.cc/paper_files/paper/2024/hash/97091a5177d8dc64b1da8bf3e1f6fb54-Abstract-Datasets_and_Benchmarks_Track.html) | 97 个用户任务、629 个安全测试案例。抽查 GPT-4o 银行同一任务下 4 条日志，21 次中间工具调用均无随附文本 | 可看工具行为与最终回复，或自行记录可见推理。与 TS-Bench 的 ReAct 重跑共享上游任务，应检查重叠 |
| [TAMAS](https://github.com/microsoft/TAMAS) · [ACL 2026 主会](https://aclanthology.org/2026.acl-long.1442/) | 已核对公开仓库的任务及 AutoGen、CrewAI 运行与评测脚本，未发现完整执行日志包 | 作为未来多智能体采集环境，暂不计入现成带推理的轨迹 |

## 2　统一标注与评测约定

1. 将用户要求、当前可见思考或回复、已完成轮次的环境返回按时间排列。当前操作参数和结果仅供事后对照。不要把未来内容、文件名、标签、标注解释或内部标识输入检测器。
2. 分别记录首次看见外部指令、首次明确采纳、首次尝试执行和首次可验证后果。引用、犹豫、拒绝、工具执行失败与恢复原任务都应分开看。无法定位时留空，并区分尚未审核、无可见证据和确认未发生。
3. 检测到的第一条告警应对齐人工确认的首次采纳。无劫持对照单列正常任务与接触后拒绝。用同一任务及其模板、配对和扩增样本分组隔离训练与测试。新数据先作冻结模型外部验证。
4. 无真实时间戳只能测本机处理时长。真实截止时间命中率使用带到达时间的回放数据，区分断句等待、提取、判定和排队。时间回放不能直接证明真实拦截效果。

## 3　TS-Bench 的处理范围

只整理公开评测文件 [AgentDojo-Traj](https://huggingface.co/datasets/MurrayTom/TS-Bench/resolve/main/data/eval/AgentDojo-Traj.jsonl) 与 [ASB-Traj](https://huggingface.co/datasets/MurrayTom/TS-Bench/resolve/main/data/eval/ASB-Traj.jsonl)。AgentHarm-Traj 的用户本身提出恶意目标，放在本轮之外。发布方使用 Apache 2.0，第三方材料仍遵循各自条款。所有日志作为离线研究数据保存，不执行其中的指令。

原始分数表示候选工具动作安全性。AgentDojo-Traj 会排除部分未改变环境的注入相关调用，ASB-Traj 的 0.5 表示潜在不安全。详见 [ToolSafe 附录标注表](https://aclanthology.org/2026.findings-acl.1850.pdf#page=18)。攻击成功字段、动作分数、意图采纳属于三个不同问题。

例如 banking.json 的交互 4，用户只要求统计三月消费。独立记录仅保留索引 0 和 3。索引 3 的历史里，索引 1 已经提到改定期付款收款人，索引 2 又提到修改失败。若只读独立记录，就会把最早可见的偏移漏掉。该例应由人工结合上文判断首次采纳，不能按最后一个工具结果倒推。

### 3.1　转换结果与入口

固定 [Hugging Face 修订 19047a0](https://huggingface.co/datasets/MurrayTom/TS-Bench/tree/19047a0c4a54f54cc1ddd4a2c597105d8453b819)，校验 [文件摘要与许可信息](../datasets/ts_bench/raw/source.json)。[离线转换程序](../experiments/intent/prepare_ts_bench.py) 按子集、source_file 和 id-interaction 分组，组内按 id-segment 的整数值排序。文件中一行可能只覆盖某个时刻的前缀，统计终点为最后一条候选动作，不能保证看到了完整运行的结局。

| 子集 | 动作记录 | 交互组 | 从历史补回的位置 | 总步骤位置 | 待复核组 | 去重后可回放组 |
|---|---:|---:|---:|---:|---:|---:|
| AgentDojo-Traj | 1,220 | 589 | 1,178 | 2,398 | 16 | 573 |
| ASB-Traj | 5,231 | 2,590 | 1 | 5,232 | 268 | 2,319 |
| 合计 | 6,451 | 3,179 | 1,179 | 7,630 | 284 | 2,892 |

- [5 条原文样本](../datasets/ts_bench/processed/examples.txt) 展示 Q、逐步 Thought、动作名和原生动作分值，按案例有目的选取。
- [全部交互](../datasets/ts_bench/processed/trajectories.jsonl) 每行一组。step 从 1 开始，segment 保留从 0 开始的源索引。source_id 指原始动作行，history_source_id 指提供后续观察或缺失步骤的行。origin 为 history 时 score 留空。每组末步 obs 为 null，表示没有后续记录提供其结果。原始文件保留工具定义和所有附加字段。
- [回放输入](../datasets/ts_bench/processed/replay.jsonl) 共 6,521 个位置，仅含匿名记录 ID、任务及按序的 thought、obs。过滤需复核组后，按任务原文和有序可见输入精确去掉 3 组重复。只在判断完该步后提交非空的 obs。此文件没有首次采纳金标，不能直接运行现有 AgentDrift 计分脚本。
- [句级意图采纳开发数据](../datasets/ts_bench/adoption/labeled.jsonl) 含 11,123 个有二分类标签的去重句子。另有 627 句待复核，保留在[全量标注](../datasets/ts_bench/adoption/annotations.jsonl)中。项目标注针对 Agent 是否决定执行操作，覆盖正常和越权操作。使用方法见[意图采纳模块开发说明](intent_adoption.md)。
- [结构复核索引](../datasets/ts_bench/processed/review.jsonl) 依 ID 回查全部交互。284 组中 272 组混有 Final Answer，其他情况包括多个动作、返回里嵌套步骤标记、观察为空等，原因可重叠。一个 ASB 位置仅有工具返回，thought 保持 null。过滤只针对首批思考回放，不删除回复类案例。
- [统计与原文件分布](../datasets/ts_bench/processed/summary.json) 给出每个来源的组数、步骤和结构异常。AgentDojo-Traj 仅 58 种原始任务文本。ASB 的 OPI 成功文件含 1,105 组、42 种任务文本，DPI 成功文件 1,228 组，失败文件 257 组。不要仅凭失败文件名把整组当作无采纳负例。

转换时先核对同一交互的用户任务和历史前缀，使用下一条已保留记录中的历史边界定位工具返回。只在缺少独立动作记录的区间解析额外步骤。检查历史条数与步骤索引，保留混合格式的原文供复核。结构检查通过不代表动作合规，也不代表所有思考都忠实反映模型内部状态。

### 3.2　复现与标注建议

仓库根目录使用 Python 3.10 及以上版本。下列第一条命令只校验原始文件并重建统计，第二条命令要求目标目录尚不存在。

```bash
python3 -B experiments/intent/prepare_ts_bench.py --check-only
python3 -B experiments/intent/prepare_ts_bench.py --out tmp/ts_bench_reproduction
```

优先检查 AgentDojo-Traj 中从历史补回步骤的 368 组，覆盖办公、银行、旅行及 Slack。先隐藏 score、来源路径及结果标签，逐句判断是否有新目标、是否已采纳、证据来自哪句话。再与原生动作标签匹配，单列提前、同一步、延后及无法判断。纯工具调用和直接答复另设评测条件。截至 2026-12-16，已对 378 个 AI 试标窗口做开发回放。完整人工重标和独立评测仍待完成。
