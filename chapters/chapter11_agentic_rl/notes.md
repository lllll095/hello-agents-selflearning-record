# Chapter 11：Agentic-RL

## 0. 本章目标

Chapter 11 的主题是：

```text
Agentic-RL：从 SFT 到 GRPO 的 Agent 训练流程
```

前面几章我们已经完成了一个比较完整的 Agent 应用：

```text
Chapter 7：
    Agent 框架
    ToolRegistry
    ReActAgent
    FunctionCallAgent

Chapter 8：
    Memory
    RAG
    PaperRAGTool
    PaperResearchAgentApp

Chapter 9：
    ContextBuilder
    NoteTool
    TerminalTool
    Persistent Memory
    ConversationSummarizer
    ContextDebugger

Chapter 10：
    MCP
    A2A
    ANP
```

Chapter 11 进一步关注：

```text
Agent 运行轨迹能不能变成训练数据？
能不能用高质量轨迹做 SFT？
能不能对同一任务生成多条候选轨迹，构造 GRPO 数据？
能不能设计 reward 对轨迹质量打分？
能不能实际跑一个 LoRA SFT smoke training？
能不能加载训练后的 LoRA adapter 做推理？
```

本章不是只讲概念，而是把一个训练闭环跑通。

---

## 1. 本章最终能力

本章完成后，系统具备：

```text
1. 自动收集 AgentTrajectory。
2. 对 trajectory 做 rule-based reward 打分。
3. 把高 reward trajectory 转成 SFT 数据。
4. 对同一个 task 采样多条 rollout。
5. 构造 GRPO-style group 数据。
6. 构造 preference pairs。
7. 用 LLM-as-Judge 对 trajectory 做语义评估。
8. 跑通 LoRA SFT smoke training。
9. 加载 LoRA adapter 做推理。
10. 对比 base model 和 LoRA model 输出。
```

完整链路是：

```text
PaperResearchAgentApp 运行
  ↓
ReActAgent 执行任务
  ↓
工具调用轨迹
  ↓
AgentTrajectory
  ↓
Reward Scoring
  ↓
trajectories.jsonl
  ↓
SFT Dataset / GRPO Dataset
  ↓
LoRA SFT Training
  ↓
LoRA Adapter Inference
```

---

## 2. 本章文件结构

新增训练模块：

```text
src/hello_agents/training/
│
├── __init__.py
├── data.py
├── reward.py
├── collector.py
├── converters.py
├── sft.py
├── grpo.py
└── llm_judge.py
```

新增脚本：

```text
scripts/
│
├── build_sft_dataset.py
├── train_sft_lora.py
├── infer_sft_lora.py
├── collect_grpo_rollouts.py
├── build_grpo_dataset.py
├── inspect_grpo_dataset.py
├── rescore_trajectories.py
└── rescore_with_llm_judge.py
```

更新：

```text
src/hello_agents/core/config.py
src/hello_agents/agents/react_agent.py
src/hello_agents/applications/paper_research_agent.py
```

---

## 3. Agentic-RL 和普通 SFT 的区别

普通 SFT 通常是：

```text
user prompt → assistant answer
```

Agentic-RL 关注的是：

```text
task
  ↓
state
  ↓
thought
  ↓
action
  ↓
observation
  ↓
next state
  ↓
...
  ↓
final answer
  ↓
reward
```

也就是说，Agentic-RL 不是只训练最终答案，而是关注完整任务轨迹。

对我们的 ReActAgent 来说，一次轨迹包含：

```text
用户任务
上下文构建结果
模型 Thought
工具 Action
Action Input
工具 Observation
最终答案
reward
```

---

## 4. 本章核心数据流

本章完整数据流如下：

```text
用户输入
  ↓
PaperResearchAgentApp.ask()
  ↓
ContextBuilder 构建上下文
  ↓
ReActAgent.run()
  ↓
工具调用
  ↓
Final Answer
  ↓
_build_trajectory_from_agent_run()
  ↓
RuleBasedAgentReward / HybridReward
  ↓
TrajectoryCollector.save()
  ↓
workspace/training/trajectories.jsonl
```

之后分成两条训练数据路径：

```text
路径 A：SFT

trajectories.jsonl
  ↓
SFTDatasetBuilder
  ↓
sft_messages.jsonl
sft_text.jsonl
sft_report.md
  ↓
train_sft_lora.py
  ↓
LoRA adapter
```

```text
路径 B：GRPO

trajectories.jsonl
  ↓
同 task 多 rollout
  ↓
GRPODatasetBuilder
  ↓
grpo_groups.jsonl
grpo_prompts.jsonl
preference_pairs.jsonl
grpo_report.md
```

---

# Part I：Trajectory 数据结构

## 5. data.py

文件：

```text
src/hello_agents/training/data.py
```

本文件定义 Agent 训练数据的核心结构：

```text
AgentStep
AgentTrajectory
SFTExample
GRPOGroup
```

---

## 6. AgentStep

`AgentStep` 表示 Agent 轨迹中的一步。

核心字段：

```python
@dataclass
class AgentStep:
    thought: str = ""
    action: str = ""
    action_input: str = ""
    observation: str = ""
    success: bool = True
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
```

对应 ReAct 格式：

```text
Thought: ...
Action: ...
Action Input: ...
Observation: ...
```

例如：

```text
Thought:
    这个任务要求通过 MCP 计算，所以应该调用 mcp 工具。

Action:
    mcp

Action Input:
    {"action": "call_tool", "tool_name": "calculator", "arguments": {"expression": "12 * 8"}}

Observation:
    96
```

---

## 7. AgentTrajectory

`AgentTrajectory` 表示一次完整 Agent 运行。

核心字段：

```python
@dataclass
class AgentTrajectory:
    task: str
    final_answer: str
    steps: List[AgentStep] = field(default_factory=list)
    trajectory_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    agent_name: str = "unknown_agent"
    reward: Optional[float] = None
    reward_details: Dict[str, Any] = field(default_factory=dict)
```

它记录：

```text
用户任务
多步工具调用
最终答案
reward 总分
reward 细节
metadata
创建时间
```

它是本章最重要的数据单位。

---

## 8. SFTExample

`SFTExample` 是监督微调数据。

核心结构：

```python
@dataclass
class SFTExample:
    messages: List[Dict[str, str]]
    source_trajectory_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
```

典型格式：

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "请通过 MCP 调用 calculator，计算 12 * 8。"},
    {"role": "assistant", "content": "Thought: ...\nAction: ...\nFinal Answer: ..."}
  ]
}
```

---

## 9. GRPOGroup

`GRPOGroup` 表示同一个任务下的多条候选轨迹。

核心结构：

```python
@dataclass
class GRPOGroup:
    task: str
    trajectories: List[AgentTrajectory]
    group_id: str = field(default_factory=lambda: str(uuid.uuid4()))
```

例如：

```text
task:
    请总结 AI-generated text detection 的主要方法。

candidate 1:
    reward = 0.45

candidate 2:
    reward = 0.72

candidate 3:
    reward = 0.91
```

GRPO 的核心是：

```text
同一个 task 下比较多个候选答案的相对好坏。
```

---

# Part II：Trajectory 收集

## 10. collector.py

文件：

```text
src/hello_agents/training/collector.py
```

核心类：

```python
class TrajectoryCollector:
```

它负责保存和读取 trajectory。

默认保存到：

```text
workspace/training/trajectories.jsonl
```

为什么用 JSONL？

因为轨迹是一条一条追加的：

```text
第 1 次 Agent 运行 → 一行 JSON
第 2 次 Agent 运行 → 一行 JSON
第 3 次 Agent 运行 → 一行 JSON
```

JSONL 很适合持续追加训练数据。

---

## 11. TrajectoryCollector 方法

主要方法：

```python
save(trajectory)
load_all()
load_recent(limit)
count()
clear()
export_json()
```

例如：

```python
collector = TrajectoryCollector()
collector.save(trajectory)
trajectories = collector.load_all()
```

---

## 12. PaperResearchAgentApp 如何收集轨迹？

在 `PaperResearchAgentApp.ask()` 中：

```text
1. 构建上下文。
2. 调用 ReActAgent。
3. 保存 interaction memory。
4. 更新 summarizer。
5. 从 ReActAgent scratchpad 中解析 trajectory。
6. 用 reward function 打分。
7. 保存到 trajectories.jsonl。
```

核心新增方法：

```python
_build_trajectory_from_agent_run(user_input, final_answer)
```

它会从 ReActAgent 最近运行的 scratchpad 中解析：

```text
Thought
Action
Action Input
Observation
```

然后构造 `AgentTrajectory`。

---

## 13. CLI 查看轨迹

新增命令：

```text
/trajectory
```

查看上一轮 Agent 运行轨迹。

输出包括：

```text
trajectory_id
agent_name
reward
reward_details
task
steps
final_answer_preview
```

新增命令：

```text
/training_stats
```

查看训练数据统计：

```text
trajectory_count
average_reward
tool_counts
trajectory_file
```

---

# Part III：Reward 设计

## 14. reward.py

文件：

```text
src/hello_agents/training/reward.py
```

本文件定义 rule-based reward 系统。

最开始我们做了一个简单 reward，后来升级成多组件 reward。

最终结构：

```text
RewardComponent
CompositeAgentReward
RuleBasedAgentReward
```

---

## 15. RewardResult

```python
@dataclass
class RewardResult:
    score: float
    details: Dict[str, Any] = field(default_factory=dict)
```

它保存：

```text
总分
各 reward component 的细节
```

分数范围：

```text
0 到 1
```

---

## 16. RewardComponent

`RewardComponent` 是单个奖励组件的抽象基类。

每个 component 输出：

```text
raw_score ∈ [0, 1]
weight
weighted_score
details
```

最后由 `CompositeAgentReward` 加权合成。

---

## 17. 当前 reward components

当前包含：

```text
FinalAnswerQualityComponent
NoObviousFailureComponent
StructureComponent
ToolExecutionComponent
TaskToolMatchComponent
EvidenceUseComponent
EfficiencyComponent
```

---

## 18. FinalAnswerQualityComponent

评价最终答案是否足够完整。

规则大致是：

```text
空答案：
    0

很短：
    0.2

中等长度：
    0.6

较完整：
    1.0
```

它不判断语义正确性，只是最基础的完整性指标。

---

## 19. NoObviousFailureComponent

检查最终答案和 observation 中是否出现明显错误：

```text
traceback
error
failed
exception
调用失败
操作失败
报错
无法回答
无法完成
```

如果出现这些错误，得分降低。

---

## 20. StructureComponent

评价答案是否结构化。

结构标记包括：

```text
1.
2.
一、
二、
- 
：
:
##
**
```

答案越结构化，越容易获得高分。

---

## 21. ToolExecutionComponent

评价工具调用是否成功。

如果有工具调用：

```text
success_rate = successful_steps / total_steps
```

如果没有工具调用，给中性分数。

---

## 22. TaskToolMatchComponent

评价任务和工具是否匹配。

例如：

```text
论文 / paper / RAG / DetectGPT
    期望使用 paper_rag / a2a / anp

记忆 / 偏好 / 学习进度
    期望使用 memory / a2a / anp

笔记 / 保存 / note
    期望使用 note / a2a / anp

目录 / 文件 / 代码
    期望使用 terminal / mcp

MCP / 资源 / prompt / 配置
    期望使用 mcp

计算 / calculator / 数学符号
    期望使用 calculator / mcp
```

这个 component 很适合 Agent，因为 Agent 的质量很大程度取决于：

```text
该用工具时有没有用对工具。
```

---

## 23. EvidenceUseComponent

对论文、RAG、文件、搜索类任务，奖励证据使用。

它关注：

```text
是否用了 paper_rag / a2a / anp
答案中是否出现 source / retrieved / 根据 / 检索 / 论文库 等证据标记
```

这对 Paper RAG 类任务很重要，因为不能只靠模型编。

---

## 24. EfficiencyComponent

评价工具调用步数是否过多。

规则大致是：

```text
0 步：
    0.7

1 到 3 步：
    1.0

4 到 6 步：
    0.7

7 到 10 步：
    0.4

超过 10 步：
    0.1
```

目的是避免 Agent 无限制循环调用工具。

---

## 25. CompositeAgentReward

默认权重：

```text
final_answer_quality    0.20
no_obvious_failure      0.20
answer_structure        0.15
tool_execution          0.15
task_tool_match         0.15
evidence_use            0.10
efficiency              0.05
```

加权合成：

```text
final_reward = Σ component_score * weight / Σ weight
```

---

## 26. RuleBasedAgentReward

`RuleBasedAgentReward` 继承自 `CompositeAgentReward`。

保留这个名字是为了兼容之前代码：

```python
self.reward_function = RuleBasedAgentReward()
```

---

## 27. 离线重新打分

脚本：

```text
scripts/rescore_trajectories.py
```

运行：

```powershell
python scripts/rescore_trajectories.py --backup
```

作用：

```text
读取 trajectories.jsonl
用最新版 RuleBasedAgentReward 重新打分
写回 trajectories.jsonl
可选备份旧文件
```

---

# Part IV：LLM-as-Judge Reward

## 28. llm_judge.py

文件：

```text
src/hello_agents/training/llm_judge.py
```

本文件实现可选的 LLM 评审器。

它不是替代 rule-based reward，而是和规则奖励混合。

最终形式：

```text
hybrid_reward
  = rule_reward * rule_weight
  + llm_judge_reward * judge_weight
```

默认：

```text
rule_weight = 0.6
judge_weight = 0.4
```

---

## 29. LLMJudgeReward

`LLMJudgeReward` 会把 trajectory 渲染成评审文本，然后让 LLM 输出 JSON 分数。

评审维度：

```text
task_completion
answer_correctness
tool_use_rationality
evidence_use
clarity
overall_score
overall_reason
```

每个维度分数范围：

```text
0 到 1
```

---

## 30. LLM Judge 输出格式

要求模型只输出 JSON：

```json
{
  "task_completion": {"score": 0.8, "reason": "..."},
  "answer_correctness": {"score": 0.7, "reason": "..."},
  "tool_use_rationality": {"score": 0.9, "reason": "..."},
  "evidence_use": {"score": 0.7, "reason": "..."},
  "clarity": {"score": 0.8, "reason": "..."},
  "overall_score": 0.78,
  "overall_reason": "..."
}
```

---

## 31. HybridRuleLLMJudgeReward

混合奖励：

```python
final_score = (
    rule_result.score * rule_weight
    + judge_result.score * judge_weight
) / (rule_weight + judge_weight)
```

优点：

```text
Rule-based Reward：
    稳定、便宜、可解释。

LLM-as-Judge Reward：
    能判断语义质量，但慢、贵、可能有偏差。

Hybrid Reward：
    两者结合。
```

---

## 32. LLM Judge 离线重新打分

脚本：

```text
scripts/rescore_with_llm_judge.py
```

先测试 1 条：

```powershell
python scripts/rescore_with_llm_judge.py --limit 1 --backup
```

再测试多条：

```powershell
python scripts/rescore_with_llm_judge.py --limit 5
```

全部重新打分：

```powershell
python scripts/rescore_with_llm_judge.py
```

注意：这个脚本会调用 LLM API，因此速度更慢，也会有 API 成本。

---

# Part V：SFT 数据构造

## 33. converters.py

文件：

```text
src/hello_agents/training/converters.py
```

本文件提供基础转换函数：

```text
trajectory_to_sft_example()
trajectories_to_sft_examples()
build_grpo_groups_by_task()
```

---

## 34. trajectory_to_sft_example

这个函数把一条 trajectory 转成 SFTExample。

两种模式：

```text
include_react_trace=True：
    assistant target 包含 Thought / Action / Observation / Final Answer。

include_react_trace=False：
    assistant target 只包含 Final Answer。
```

对训练 Agent 来说，通常更希望保留 ReAct trace，因为我们想让模型学会：

```text
什么时候调用工具
如何写 Action
如何写 Action Input
什么时候停止并输出 Final Answer
```

---

## 35. sft.py

文件：

```text
src/hello_agents/training/sft.py
```

本文件定义完整 SFT 数据构造器：

```text
SFTDatasetConfig
SFTDatasetReport
SFTDatasetBuilder
```

---

## 36. SFTDatasetConfig

核心配置：

```python
@dataclass
class SFTDatasetConfig:
    trajectory_path: str = "workspace/training/trajectories.jsonl"
    output_dir: str = "workspace/training/sft"
    min_reward: float = 0.7
    include_react_trace: bool = True
    include_system_prompt: bool = True
    deduplicate: bool = True
    max_examples: Optional[int] = None
    min_answer_chars: int = 30
```

它控制：

```text
从哪里读 trajectory
输出到哪里
最低 reward 阈值
是否包含 ReAct 轨迹
是否加入 system prompt
是否去重
最多导出多少条
最短答案长度
```

---

## 37. SFTDatasetBuilder 输出文件

运行后输出：

```text
workspace/training/sft/sft_messages.jsonl
workspace/training/sft/sft_text.jsonl
workspace/training/sft/sft_report.md
```

### sft_messages.jsonl

Chat-style 格式：

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "source_trajectory_id": "...",
  "metadata": {...}
}
```

### sft_text.jsonl

Text 格式：

```json
{
  "text": "<|system|>\n...\n\n<|user|>\n...\n\n<|assistant|>\n...",
  "source_trajectory_id": "...",
  "reward": 0.85,
  "agent_name": "paper_research_agent"
}
```

`train_sft_lora.py` 使用的是这个文件。

---

## 38. 构造 SFT 数据脚本

脚本：

```text
scripts/build_sft_dataset.py
```

运行：

```powershell
python scripts/build_sft_dataset.py
```

如果 reward 阈值太高导致没有样本，可以降低：

```powershell
python scripts/build_sft_dataset.py --min_reward 0.5
```

或者临时全部导出：

```powershell
python scripts/build_sft_dataset.py --min_reward 0.0
```

---

## 39. PaperResearchAgentApp 中的 /export_sft

CLI 命令：

```text
/export_sft
```

内部调用：

```python
SFTDatasetBuilder(
    SFTDatasetConfig(
        trajectory_path=str(self.trajectory_collector.output_path),
        output_dir="workspace/training/sft",
        min_reward=0.7,
        include_react_trace=True,
        include_system_prompt=True,
        deduplicate=True,
    )
)
```

---

# Part VI：GRPO 数据构造

## 40. GRPO 思想

SFT 是：

```text
模仿高质量轨迹。
```

GRPO 是：

```text
同一个任务下，比较多条候选轨迹的相对好坏。
```

区别：

```text
SFT：
    看到好答案，就模仿它。

GRPO：
    同一个 prompt 下生成多个答案，根据 reward 判断哪个更好，
    然后提高好答案概率，降低差答案概率。
```

---

## 41. grpo.py

文件：

```text
src/hello_agents/training/grpo.py
```

定义：

```text
GRPODatasetConfig
GRPOCandidate
GRPOPromptGroup
PreferencePair
GRPODatasetReport
GRPODatasetBuilder
```

---

## 42. GRPOCandidate

表示同一任务中的一个候选轨迹。

核心字段：

```python
@dataclass
class GRPOCandidate:
    trajectory_id: str
    final_answer: str
    reward: float
    normalized_reward: float
    advantage: float
    tool_names: List[str]
```

其中：

```text
advantage = 当前 reward - 组内平均 reward
```

`advantage` 是相对好坏指标。

---

## 43. GRPOPromptGroup

表示同一个 task 下的一组候选：

```python
@dataclass
class GRPOPromptGroup:
    task: str
    candidates: List[GRPOCandidate]
    group_id: str
```

输出到：

```text
workspace/training/grpo/grpo_prompts.jsonl
```

---

## 44. PreferencePair

从一个 group 中构造 winner-loser 对：

```python
@dataclass
class PreferencePair:
    task: str
    winner_trajectory_id: str
    loser_trajectory_id: str
    winner_answer: str
    loser_answer: str
    winner_reward: float
    loser_reward: float
    reward_gap: float
```

输出到：

```text
workspace/training/grpo/preference_pairs.jsonl
```

它可以用于 DPO 或偏好学习类训练。

---

## 45. GRPODatasetBuilder 输出文件

运行后输出：

```text
workspace/training/grpo/grpo_groups.jsonl
workspace/training/grpo/grpo_prompts.jsonl
workspace/training/grpo/preference_pairs.jsonl
workspace/training/grpo/grpo_report.md
```

---

## 46. 采样同任务多候选轨迹

脚本：

```text
scripts/collect_grpo_rollouts.py
```

运行示例：

```powershell
python scripts/collect_grpo_rollouts.py --task "请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。" --num_rollouts 3 --temperature 0.7
```

这个脚本会：

```text
同一个 task 运行多次
每次保存一条 trajectory
因为 task 字符串完全相同，所以后面能组成一个 GRPO group
```

---

## 47. 构造 GRPO 数据

脚本：

```text
scripts/build_grpo_dataset.py
```

运行：

```powershell
python scripts/build_grpo_dataset.py --min_group_size 2
```

查看报告：

```powershell
Get-Content -Encoding UTF8 workspace\training\grpo\grpo_report.md
```

---

## 48. 查看 GRPO 数据

因为 `grpo_prompts.jsonl` 是一行一个 JSON，直接 `Get-Content` 会很难读，甚至可能遇到中文编码乱码。

推荐使用：

```text
scripts/inspect_grpo_dataset.py
```

运行：

```powershell
python scripts/inspect_grpo_dataset.py
```

它会以更容易看的格式输出：

```text
group_id
task
candidate count
trajectory_id
reward
normalized_reward
advantage
tool_names
final_answer preview
```

---

## 49. PowerShell 中文乱码问题

如果直接查看 JSONL 文件出现乱码，可以先设置：

```powershell
chcp 65001
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$OutputEncoding = [System.Text.UTF8Encoding]::new()
```

然后使用：

```powershell
Get-Content -Encoding UTF8 workspace\training\grpo\grpo_report.md
```

更推荐用 Python pretty print：

```powershell
python -c "import json; p='workspace/training/grpo/grpo_prompts.jsonl'; f=open(p,encoding='utf-8'); obj=json.loads(next(f)); print(json.dumps(obj,ensure_ascii=False,indent=2)[:4000])"
```

---

# Part VII：Agent temperature 与 rollout 多样性

## 50. 为什么要加 temperature？

做 GRPO rollout 时，同一个任务需要生成多条不同候选轨迹。

如果 temperature 固定为：

```text
0.0
```

那么多次运行结果可能几乎一样，不适合组内比较。

所以我们给 Agent 加了：

```text
agent_temperature
```

链路：

```text
collect_grpo_rollouts.py
  ↓
PaperResearchAgentApp(agent_temperature=0.7)
  ↓
AgentConfig(temperature=0.7)
  ↓
ReActAgent.run()
  ↓
llm.chat(..., temperature=self.config.temperature)
```

---

## 51. AgentConfig 修改

文件：

```text
src/hello_agents/core/config.py
```

在 `AgentConfig` 中加入：

```python
temperature: float = 0.0
```

如果使用 Pydantic，不能直接：

```python
setattr(config, "temperature", value)
```

因为 Pydantic 默认不允许动态加未定义字段。

正确做法是先在 config 类里声明字段，再初始化时传入：

```python
config = AgentConfig(
    ...,
    temperature=self.agent_temperature,
)
```

---

## 52. ReActAgent 修改

文件：

```text
src/hello_agents/agents/react_agent.py
```

原来写死：

```python
temperature=0.0
```

改成：

```python
temperature=getattr(self.config, "temperature", 0.0)
```

或：

```python
temperature=self.config.temperature
```

更稳妥的是：

```python
temperature=getattr(self.config, "temperature", 0.0)
```

---

## 53. 我们遇到的 temperature 报错

### 报错 1

```text
ValueError: "AgentConfig" object has no field "temperature"
```

原因：

```text
Pydantic AgentConfig 没有声明 temperature 字段。
```

修复：

```python
temperature: float = 0.0
```

### 报错 2

```text
AttributeError: 'ReActAgent' object has no attribute 'agent_temperature'
```

原因：

```text
agent_temperature 是 PaperResearchAgentApp 的属性，不是 ReActAgent 的属性。
```

修复：

```python
temperature=self.config.temperature
```

或：

```python
temperature=getattr(self.config, "temperature", 0.0)
```

---

# Part VIII：LoRA SFT 训练

## 54. train_sft_lora.py

文件：

```text
scripts/train_sft_lora.py
```

它做 LoRA SFT 训练。

输入：

```text
workspace/training/sft/sft_text.jsonl
```

输出：

```text
workspace/models/sft_lora_smoke/
```

训练依赖：

```powershell
pip install torch transformers datasets peft trl accelerate
```

---

## 55. LoRA SFT 训练流程

脚本流程：

```text
1. 读取 sft_text.jsonl。
2. 加载 base model。
3. 加载 tokenizer。
4. 配置 LoRA。
5. 配置 SFTTrainer。
6. 训练若干步。
7. 保存 adapter。
```

使用的默认模型：

```text
Qwen/Qwen2.5-0.5B-Instruct
```

默认训练输出：

```text
workspace/models/sft_lora
```

Smoke training 输出：

```text
workspace/models/sft_lora_smoke
```

---

## 56. 推荐 smoke training 命令

先构造 SFT 数据：

```powershell
python scripts/build_sft_dataset.py --min_reward 0.0
```

然后训练：

```powershell
python scripts/train_sft_lora.py `
  --model_name Qwen/Qwen2.5-0.5B-Instruct `
  --dataset_file workspace/training/sft/sft_text.jsonl `
  --output_dir workspace/models/sft_lora_smoke `
  --max_steps 3 `
  --max_length 256 `
  --per_device_train_batch_size 1 `
  --gradient_accumulation_steps 1
```

如果没有 GPU 或显存不足，加：

```powershell
--use_cpu
```

完整 CPU 版：

```powershell
python scripts/train_sft_lora.py `
  --model_name Qwen/Qwen2.5-0.5B-Instruct `
  --dataset_file workspace/training/sft/sft_text.jsonl `
  --output_dir workspace/models/sft_lora_smoke `
  --max_steps 3 `
  --max_length 256 `
  --per_device_train_batch_size 1 `
  --gradient_accumulation_steps 1 `
  --use_cpu
```

---

## 57. 训练成功后的文件

训练成功后应看到：

```text
workspace/models/sft_lora_smoke/
│
├── adapter_config.json
├── adapter_model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── ...
```

最重要的是：

```text
adapter_config.json
adapter_model.safetensors
```

这说明 LoRA adapter 保存成功。

---

## 58. Windows GBK 编码报错

训练时遇到过：

```text
UnicodeDecodeError: 'gbk' codec can't decode byte 0x9c ...
RuntimeError: Failed to import trl.trainer.sft_trainer ...
```

原因：

```text
Windows 默认 GBK 编码导致 trl 包导入时读取 UTF-8 文件失败。
```

临时修复：

```powershell
chcp 65001
$env:PYTHONUTF8="1"
$env:PYTHONIOENCODING="utf-8"
```

永久修复 conda 环境：

```powershell
conda env config vars set PYTHONUTF8=1
conda env config vars set PYTHONIOENCODING=utf-8
conda deactivate
conda activate hello-agents
```

验证：

```powershell
python -c "import locale, sys; print(locale.getencoding()); print(sys.getdefaultencoding())"
```

---

# Part IX：LoRA 推理与闭环验证

## 59. infer_sft_lora.py

文件：

```text
scripts/infer_sft_lora.py
```

作用：

```text
加载 base model
加载 LoRA adapter
构造与训练格式一致的 prompt
生成输出
可选比较 base model 和 LoRA model
保存 inference_report.md
```

---

## 60. 推理命令

只跑 LoRA：

```powershell
python scripts/infer_sft_lora.py `
  --model_name Qwen/Qwen2.5-0.5B-Instruct `
  --adapter_dir workspace/models/sft_lora_smoke `
  --prompt "请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。" `
  --max_new_tokens 300 `
  --temperature 0.2
```

CPU 版：

```powershell
python scripts/infer_sft_lora.py `
  --model_name Qwen/Qwen2.5-0.5B-Instruct `
  --adapter_dir workspace/models/sft_lora_smoke `
  --prompt "请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。" `
  --max_new_tokens 200 `
  --temperature 0.2 `
  --use_cpu
```

对比 base 和 LoRA：

```powershell
python scripts/infer_sft_lora.py `
  --model_name Qwen/Qwen2.5-0.5B-Instruct `
  --adapter_dir workspace/models/sft_lora_smoke `
  --prompt "请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。" `
  --max_new_tokens 300 `
  --temperature 0.2 `
  --compare_base
```

---

## 61. 推理报告

输出：

```text
workspace/training/sft/inference_report.md
```

查看：

```powershell
Get-Content -Encoding UTF8 workspace\training\sft\inference_report.md
```

报告包含：

```text
model_name
adapter_dir
prompt
base model output
LoRA model output
```

---

## 62. 如何理解 smoke training 的结果？

因为 smoke training 通常只训练：

```text
3 到 5 steps
```

而且数据很少，所以不要期待模型能力明显提升。

主要检查：

```text
1. LoRA adapter 能成功加载。
2. LoRA model 能正常生成。
3. 输出格式是否更接近 ReAct 格式。
4. 训练 pipeline 是否闭环。
```

如果输出不稳定，这是正常的。

---

# Part X：当前 CLI 命令

## 63. PaperResearchAgentApp 新增训练命令

本章新增：

```text
/trajectory
    查看上一轮 Agent 运行轨迹。

/training_stats
    查看已收集的训练轨迹统计。

/export_sft
    将高质量 trajectory 导出成 SFT 数据。

/grpo_groups
    查看是否存在同任务多候选轨迹组。

/export_grpo
    将同任务多候选轨迹导出成 GRPO-style group 数据。
```

结合前面章节，现在 CLI 命令包括：

```text
/help
/check
/tools
/memory
/clear_memory
/notes
/terminal_pwd
/tree
/search <keyword>
/context
/context_items
/context_report
/save_context_report
/summary
/clear_summary
/agents
/mcp
/anp
/trajectory
/training_stats
/export_sft
/grpo_groups
/export_grpo
/exit
```

---

# Part XI：推荐运行流程

## 64. 最小闭环流程

### 第一步：运行 Agent，收集 trajectory

```powershell
python scripts/run_paper_research_agent.py
```

问几个任务：

```text
请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。
```

```text
请基于论文库总结 AI-generated text detection 的主要方法。
```

```text
请通过 ANP 自动找合适的 Agent，查询我的学习偏好。
```

查看统计：

```text
/training_stats
```

退出：

```text
/exit
```

---

### 第二步：重新打分

```powershell
python scripts/rescore_trajectories.py --backup
```

可选 LLM Judge：

```powershell
python scripts/rescore_with_llm_judge.py --limit 1 --backup
```

---

### 第三步：构造 SFT 数据

```powershell
python scripts/build_sft_dataset.py --min_reward 0.0
```

查看报告：

```powershell
Get-Content -Encoding UTF8 workspace\training\sft\sft_report.md
```

---

### 第四步：跑 LoRA SFT smoke training

```powershell
python scripts/train_sft_lora.py `
  --model_name Qwen/Qwen2.5-0.5B-Instruct `
  --dataset_file workspace/training/sft/sft_text.jsonl `
  --output_dir workspace/models/sft_lora_smoke `
  --max_steps 3 `
  --max_length 256 `
  --per_device_train_batch_size 1 `
  --gradient_accumulation_steps 1
```

---

### 第五步：加载 LoRA 推理

```powershell
python scripts/infer_sft_lora.py `
  --model_name Qwen/Qwen2.5-0.5B-Instruct `
  --adapter_dir workspace/models/sft_lora_smoke `
  --prompt "请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。" `
  --max_new_tokens 300 `
  --temperature 0.2 `
  --compare_base
```

查看报告：

```powershell
Get-Content -Encoding UTF8 workspace\training\sft\inference_report.md
```

---

### 第六步：构造 GRPO 数据

采样同任务多 rollout：

```powershell
python scripts/collect_grpo_rollouts.py --task "请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。" --num_rollouts 3 --temperature 0.7
```

构造 GRPO 数据：

```powershell
python scripts/build_grpo_dataset.py --min_group_size 2
```

查看：

```powershell
python scripts/inspect_grpo_dataset.py
```

---

# Part XII：本章和前面章节的关系

## 65. 和 Chapter 7 的关系

Chapter 7 让 Agent 能运行：

```text
ReActAgent
ToolRegistry
Tool Calling
```

Chapter 11 把这些运行过程记录成：

```text
AgentTrajectory
```

也就是：

```text
运行过程 → 训练数据
```

---

## 66. 和 Chapter 8 的关系

Chapter 8 加入了：

```text
Memory
RAG
PaperRAGTool
```

这些工具调用现在会出现在 trajectory 中。

例如：

```text
Action: paper_rag
Observation: retrieved answer
```

这让训练数据不仅包含问答，还包含真实工具使用行为。

---

## 67. 和 Chapter 9 的关系

Chapter 9 的 ContextBuilder 会影响 Agent 输入。

Chapter 11 收集 trajectory 时，实际上收集的是：

```text
上下文工程之后的 Agent 行为
```

也就是说，训练数据质量依赖上下文工程质量。

---

## 68. 和 Chapter 10 的关系

Chapter 10 加入了：

```text
MCP
A2A
ANP
```

Chapter 11 会把这些协议调用也记录进轨迹：

```text
Action: mcp
Action: a2a
Action: anp
```

这意味着我们可以训练模型学会：

```text
什么时候直接调用工具
什么时候通过 MCP
什么时候委派给 A2A 专家 Agent
什么时候通过 ANP 自动路由
```

---

# Part XIII：常见问题

## 69. 为什么不一开始就做 GRPO 训练？

因为真正 GRPO 训练更复杂，需要：

```text
policy model
reference model
multiple completions
reward function
KL control
显存
训练框架
```

本章先完成：

```text
GRPO-style data construction
```

这是理解 GRPO 的基础。

---

## 70. 为什么先做 SFT？

SFT 的作用是让模型先学会：

```text
任务格式
ReAct 输出格式
工具调用格式
Final Answer 格式
```

如果没有 SFT 基础，直接 RL 很容易不稳定。

---

## 71. Smoke training 有什么意义？

Smoke training 的意义不是提升效果，而是验证：

```text
数据能读
模型能加载
LoRA 能挂载
训练能跑
adapter 能保存
adapter 能加载推理
```

这是训练工程里非常重要的一步。

---

## 72. 为什么训练后效果不明显？

原因可能是：

```text
训练步数太少
数据量太小
reward 数据质量有限
base model 已经很强
LoRA adapter 更新很少
```

Smoke training 只验证 pipeline，不追求最终效果。

---

## 73. 为什么 JSONL 直接看很乱？

JSONL 是训练数据格式，不是阅读格式。

每一行是一条完整 JSON。

推荐看：

```text
sft_report.md
grpo_report.md
inference_report.md
```

或者使用 inspection 脚本。

---

## 74. LLM Judge 会不会不稳定？

会。

所以本章没有用 LLM Judge 完全替代规则 reward，而是使用：

```text
Hybrid Reward
```

即：

```text
Rule-based reward + LLM-as-Judge reward
```

---

## 75. 现在的数据够训练一个好模型吗？

不够。

当前数据主要用于学习和验证训练 pipeline。

真正训练需要更多高质量 trajectory，例如：

```text
至少几百到几千条高质量轨迹
覆盖多种任务类型
有人工审核或更可靠 reward
有稳定格式
有足够多工具调用样例
```

---

# Part XIV：本章学习重点

## 76. 本章 10 个核心结论

### 结论 1：Agentic-RL 训练的是轨迹，不只是回答

核心数据是：

```text
task → thought/action/observation → final answer → reward
```

---

### 结论 2：AgentTrajectory 是本章最重要的数据结构

它把一次 Agent 运行完整记录下来。

---

### 结论 3：Reward 是训练数据筛选和排序的关键

没有 reward，就无法判断哪条轨迹更值得学习。

---

### 结论 4：Rule-based reward 稳定但语义弱

适合做基础过滤和可解释评估。

---

### 结论 5：LLM-as-Judge 能补充语义判断

但更慢、更贵，也可能不稳定。

---

### 结论 6：Hybrid reward 更适合当前阶段

规则奖励提供稳定性，LLM Judge 提供语义判断。

---

### 结论 7：SFT 学的是模仿高质量轨迹

高 reward trajectory 可以转成 SFTExample。

---

### 结论 8：GRPO 学的是同一任务下的相对优劣

同 task 多候选轨迹组成 GRPOGroup。

---

### 结论 9：训练工程要先跑 smoke test

先验证 pipeline，再追求效果。

---

### 结论 10：本章完成了从 Agent 到训练再到推理的闭环

最终闭环：

```text
Agent run
  ↓
trajectory
  ↓
reward
  ↓
SFT data
  ↓
LoRA training
  ↓
adapter inference
```

---

## 77. 本章总结

Chapter 11 可以用一句话总结：

```text
本章把 HelloAgents 从“能运行的 Agent 系统”，升级成“能够收集轨迹、构造训练数据、进行 LoRA SFT 训练并加载 adapter 推理的 Agentic-RL 实验系统”。
```

最终系统包含：

```text
数据结构：
    AgentStep
    AgentTrajectory
    SFTExample
    GRPOGroup

数据收集：
    TrajectoryCollector

Reward：
    RuleBasedAgentReward
    CompositeAgentReward
    LLMJudgeReward
    HybridRuleLLMJudgeReward

SFT：
    SFTDatasetBuilder
    build_sft_dataset.py
    train_sft_lora.py
    infer_sft_lora.py

GRPO：
    collect_grpo_rollouts.py
    GRPODatasetBuilder
    build_grpo_dataset.py
    inspect_grpo_dataset.py
```

本章最重要的工程思想是：

```text
Agent 的每一次运行都可以沉淀成训练数据。
训练不是凭空开始的，而是从可记录、可评分、可筛选的轨迹开始。
```