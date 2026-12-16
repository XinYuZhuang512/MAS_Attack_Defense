# 相关工作

## 基于来源证据的智能体运行时防御

**ProvenanceGuard**。Yining She、Yiliang Liang 和 Eunsuk Kang 在 *Safeguarding LLM Agents from Misalignment through Provenance Analysis* 中，把核验对象定义为 agent 拟执行的工具调用。监测器先检查调用是否服务于用户子目标，再检查参数是否有适当的上下文依据，并检查是否存在需要用户澄清的歧义。论文在 AgentSafetyBench 和 WorkBench 上评价了这套多阶段方法。我们同样关心“当前操作有什么依据”，希望把可检查的时点提前到可见推理中首次形成具体动作与对象时。[论文，arXiv:2607.01236v2](https://arxiv.org/html/2607.01236v2)

**AuthGraph**。Peiran Wang、Ying Li 和 Yuan Tian 在 *Aligning Provenance with Authorization: A Dual-Graph Defense for LLM Agents* 中，从隔离的用户任务上下文推导授权图，并用执行轨迹构建来源图，比较拟调用的工具及其参数来源是否满足授权。作者在 AgentDojo 和 AgentDyn 上评估了该方法，也明确说明其检查边界覆盖带工具调用的执行，纯文本输出攻击在研究范围之外。我们沿用“用户授权”和“观察提供的值”应分别追踪的原则，研究能否把推理句中一个尚未交付的参数定位到具体上游记录，并以低延迟核验。[论文，arXiv:2605.26497v1](https://arxiv.org/html/2605.26497v1)

两项工作都已把证据来源引入意图对齐判断。本文拟检验的差异是，在当前工具或消息尚未产生时，可见推理能否已经暴露可核验的字段偏差，以及这种提前量和计算开销在多少真实步骤上成立。AgentDrift 中对单句的离线前缀回放能够检查证据可见性；交付前实际拦截率还需要带时间戳的运行实验。
