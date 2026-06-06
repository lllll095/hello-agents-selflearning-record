# HelloAgents 系统学习项目总笔记

> 本文档是整个 HelloAgents 学习项目的总 notes，用于放在项目根目录或 `docs/PROJECT_NOTES.md` 中，作为学习记录、项目说明、面试复盘和后续 GitHub 展示材料。

---

## 0. 项目定位

这个项目不是单纯“跑通几个 demo”，而是从零系统学习一个 Agent 框架背后的架构思想，并在学习过程中逐步搭建一个可运行、可扩展、可训练、可评估的 Agent 工程系统。

最终项目从一个简单 LLM 调用程序，逐步演进为：

```text
HelloAgents Learning Project
    ├── LLM Client
    ├── Prompt / Message Abstraction
    ├── Agent Core
    ├── Tool System
    ├── Tool Registry
    ├── ReActAgent
    ├── FunctionCallAgent
    ├── Memory
    ├── RAG
    ├── PaperRAG Integration
    ├── Context Engineering
    ├── MCP / A2A / ANP Protocols
    ├── Agentic-RL Data Pipeline
    └── Agent Evaluation System
```

这个项目和之前已经做过的 Paper RAG / LangGraph workflow 项目的关系是：

```text
之前的 Paper RAG / LangGraph 项目：
    作为一个已经跑通的 RAG 应用和最终保留版本。

当前 HelloAgents 项目：
    作为系统学习 Agent 架构的工程化学习项目。
    后续把之前的 Paper RAG 作为一个工具 / 专家 Agent 接入进来。
```

所以当前项目的价值不是替代之前的 LangGraph 版本，而是帮助理解 Agent 系统内部从底层到高层的设计方式。

---

## 1. 项目学习路线总览

整个学习路线大致分成 12 章：

```text
Chapter 1：项目初始化与 LLM API 调用
Chapter 2：Prompt 与 Message 抽象
Chapter 3：Agent 基础结构
Chapter 4：工具调用基础
Chapter 5：跳过或简单了解
Chapter 6：主流 Agent 框架对比
Chapter 7：自研 AgentCore + ToolRegistry + ReActAgent
Chapter 8：Memory / RAG / Paper RAG 集成
Chapter 9：Context Engineering
Chapter 10：Agent 通信协议 MCP / A2A / ANP
Chapter 11：Agentic-RL：Trajectory / Reward / SFT / GRPO / LoRA
Chapter 12：Agent Evaluation：指标 / benchmark / failure analysis / dashboard
```

学习方式是固定的：

```text
核心概念
  ↓
代码结构
  ↓
运行方式
  ↓
和之前项目的关系
  ↓
学习重点
```

每次生成代码时，不只是给代码，还要解释：

```text
这个文件负责什么？
类和函数怎么协作？
运行时数据流是什么？
后续怎么扩展？
```

---

## 2. 环境与安全注意事项

### 2.1 推荐环境

项目使用 Python + Conda。

常见命令：

```powershell
conda create -n hello-agents python=3.11
conda activate hello-agents
pip install -r requirements.txt
```

如果没有 `requirements.txt`，可以先安装基础依赖：

```powershell
pip install openai python-dotenv pydantic
```

后续训练相关依赖：

```powershell
pip install torch transformers datasets peft trl accelerate
```

可视化相关依赖：

```powershell
pip install matplotlib
```

### 2.2 Windows 编码问题

Windows PowerShell 默认可能是 GBK 编码，处理中文 JSONL、TRL、Markdown 时可能乱码或报错。

临时修复：

```powershell
chcp 65001
$env:PYTHONUTF8="1"
$env:PYTHONIOENCODING="utf-8"
```

永久写入 conda 环境：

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

### 2.3 API Key 安全

`.env` 里会放：

```env
OPENAI_API_KEY=...
OPENAI_BASE_URL=...
OPENAI_MODEL=...
DASHSCOPE_API_KEY=...
LLM_MODEL=...
LLM_BASE_URL=...
```

这些内容绝对不能上传 GitHub。

必须在 `.gitignore` 里加入：

```gitignore
.env
*.env
.env.*
```

如果 API Key 曾经被复制到公开位置，建议去对应平台重新生成 key，并删除旧 key。

---

## 3. 推荐项目结构

当前项目推荐结构：

```text
hello-agents-learning/
│
├── .env
├── .gitignore
├── README.md
├── PROJECT_NOTES.md
│
├── chapters/
│   ├── chapter01_getting_started/
│   ├── chapter02_prompt_message/
│   ├── chapter03_agent_basics/
│   ├── chapter04_tool_calling/
│   ├── chapter06_frameworks/
│   ├── chapter07_agent_core/
│   ├── chapter08_memory_rag/
│   ├── chapter09_context_engineering/
│   ├── chapter10_agent_protocols/
│   ├── chapter11_agentic_rl/
│   └── chapter12_agent_evaluation/
│
├── scripts/
│   ├── run_paper_research_agent.py
│   ├── build_sft_dataset.py
│   ├── train_sft_lora.py
│   ├── infer_sft_lora.py
│   ├── collect_grpo_rollouts.py
│   ├── build_grpo_dataset.py
│   ├── inspect_grpo_dataset.py
│   ├── rescore_trajectories.py
│   ├── rescore_with_llm_judge.py
│   ├── evaluate_paper_agent.py
│   ├── compare_eval_runs.py
│   ├── analyze_eval_failures.py
│   └── plot_eval_results.py
│
├── src/
│   └── hello_agents/
│       ├── core/
│       ├── agents/
│       ├── tools/
│       ├── memory/
│       ├── rag/
│       ├── context/
│       ├── protocols/
│       ├── applications/
│       ├── training/
│       └── evaluation/
│
└── workspace/
    ├── memory/
    ├── notes/
    ├── context_reports/
    ├── training/
    └── evaluation/
```

注意：

```text
src/
    是核心代码。

scripts/
    是运行入口和实验脚本。

chapters/
    是学习笔记。

workspace/
    是运行过程中生成的数据，不建议全部上传。
```

---

## 4. Chapter 1：项目初始化与 LLM API 调用

### 4.1 核心概念

第一章的目标是跑通最小 LLM 调用。

核心问题：

```text
如何读取 .env？
如何创建 LLM Client？
如何向大模型发送 user message？
如何得到 assistant response？
```

这一章的重点不是 Agent，而是先确认：

```text
环境可用
API 可用
模型能返回结果
```

### 4.2 代码结构

通常包括：

```text
src/hello_agents/core/llm.py
scripts/test_llm.py
.env
```

`llm.py` 负责封装：

```text
base_url
api_key
model
chat()
generate()
```

### 4.3 运行方式

```powershell
python scripts/test_llm.py
```

能得到模型回复，说明第一步成功。

### 4.4 和之前项目的关系

之前 Paper RAG 项目也需要 LLM 调用。这里把 LLM 调用单独抽象出来，是为了后续所有 Agent 都能复用。

### 4.5 学习重点

```text
不要把 API 调用散落在每个脚本里。
应该用统一 LLM Client 封装。
```

---

## 5. Chapter 2：Prompt 与 Message 抽象

### 5.1 核心概念

LLM 的输入不是单纯字符串，而是 messages：

```python
[
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
]
```

所以需要抽象：

```text
Message
PromptTemplate
Conversation History
```

### 5.2 代码结构

典型模块：

```text
src/hello_agents/core/message.py
src/hello_agents/core/prompt.py
```

### 5.3 运行方式

测试 prompt 渲染：

```powershell
python scripts/test_prompt.py
```

### 5.4 和之前项目的关系

Paper RAG 项目中的 prompt 往往直接写在函数里。现在把 prompt 抽象出来，更适合 Agent 多轮对话和工具调用。

### 5.5 学习重点

```text
Prompt Engineering 不是随便拼字符串。
Prompt 应该有结构、有变量、有角色。
```

---

## 6. Chapter 3：Agent 基础结构

### 6.1 核心概念

Agent 可以理解为：

```text
LLM + 状态 + 决策循环
```

最基本的 Agent 需要：

```text
name
description
system_prompt
memory/history
run()
```

### 6.2 代码结构

可能包括：

```text
src/hello_agents/core/config.py
src/hello_agents/agents/base.py
```

`AgentConfig` 保存配置：

```text
name
description
system_prompt
max_steps
verbose
temperature
```

### 6.3 运行方式

```powershell
python scripts/test_agent.py
```

### 6.4 和之前项目的关系

之前 Paper RAG 基本是：

```text
query -> retrieve -> answer
```

Agent 则更进一步：

```text
query -> think -> decide -> maybe call tool -> observe -> answer
```

### 6.5 学习重点

```text
Agent 不是一次 LLM 调用，而是一个带状态和决策循环的系统。
```

---

## 7. Chapter 4：工具调用基础

### 7.1 核心概念

工具调用让 Agent 能访问外部能力：

```text
计算器
搜索
RAG
文件读取
记忆
终端
其他 Agent
```

工具的统一抽象通常包括：

```text
name
description
parameters
run(arguments)
ToolResult
```

### 7.2 代码结构

```text
src/hello_agents/tools/base.py
src/hello_agents/tools/builtin/calculator.py
src/hello_agents/tools/builtin/search.py
```

### 7.3 BaseTool

典型接口：

```python
class BaseTool:
    name: str
    description: str
    parameters: list[ToolParameter]

    def run(self, arguments: dict) -> ToolResult:
        ...
```

### 7.4 ToolResult

工具返回不应该只是字符串，而应该包括：

```text
content
success
error
metadata
```

这样 Agent 可以知道工具是否成功。

### 7.5 学习重点

```text
工具系统的核心是接口统一。
只要 Tool 接口统一，Agent 就可以调用各种不同能力。
```

---

## 8. Chapter 6：主流 Agent 框架对比

### 8.1 核心概念

这一章主要了解不同框架：

```text
LangChain / LangGraph
AutoGen
CrewAI
OpenAI Agents / Assistants 风格
自研轻量 AgentCore
```

### 8.2 学习重点

对你来说，最重要的是理解：

```text
LangGraph：
    更适合工作流、状态图、节点边结构。

自研 AgentCore：
    更适合学习 Agent 内部原理。

CrewAI / AutoGen：
    更偏多 Agent 协作场景。
```

### 8.3 和之前项目的关系

你之前最终保留的是 LangGraph workflow 版本，这是合理的，因为它更工程化、更稳定。

当前 HelloAgents 项目不是为了替代 LangGraph，而是为了理解 Agent 框架底层机制。

---

## 9. Chapter 7：自研 AgentCore + ToolRegistry + ReActAgent

### 9.1 核心概念

这一章是整个项目的核心之一。

我们实现了：

```text
AgentConfig
BaseAgent
BaseTool
ToolParameter
ToolResult
ToolRegistry
ReActAgent
FunctionCallAgent
AsyncToolExecutor
ToolChain
```

### 9.2 ToolRegistry

`ToolRegistry` 负责管理工具：

```text
register(tool)
get_tool(name)
list_tools()
run_tool(name, arguments)
```

它让 Agent 不需要直接依赖具体工具类。

运行链路：

```text
Agent
  ↓
Action: calculator
  ↓
ToolRegistry.run_tool("calculator", args)
  ↓
CalculatorTool.run(args)
  ↓
ToolResult
```

### 9.3 ReActAgent

ReActAgent 使用经典格式：

```text
Thought:
Action:
Action Input:
Observation:
...
Final Answer:
```

核心循环：

```text
构造 messages
  ↓
LLM 输出 Thought/Action
  ↓
解析 Action
  ↓
调用 ToolRegistry
  ↓
得到 Observation
  ↓
拼回 scratchpad
  ↓
继续下一步
```

### 9.4 FunctionCallAgent

FunctionCallAgent 更接近 function calling 风格：

```text
模型直接输出结构化 tool call
系统执行 tool
模型整合结果
```

### 9.5 学习重点

```text
ReActAgent 是理解 Agent 决策循环最好的入口。
ToolRegistry 是 Agent 工程可扩展性的关键。
```

### 9.6 常见语法点

```python
@dataclass
```

用于快速定义数据类，自动生成 `__init__` 等方法。

```python
@abstractmethod
```

表示抽象方法，子类必须实现。

```python
super().__init__(...)
```

调用父类初始化逻辑。

```python
try:
    ...
except Exception as e:
    ...
```

用于捕获异常，避免程序崩溃。

```python
error: str | None = None
```

表示 `error` 可以是字符串，也可以是 None。

```python
async def
await
asyncio.to_thread()
```

用于异步执行，适合并发工具调用或把同步函数放到线程里执行。

---

## 10. Chapter 8：Memory / RAG / Paper RAG 集成

### 10.1 核心概念

这一章让 Agent 具备长期信息访问能力：

```text
Memory
RAG
PaperRAGTool
NoteTool
PaperResearchAgentApp
```

### 10.2 MemoryTool

MemoryTool 负责保存和检索长期记忆。

支持：

```text
add
search
summary
stats
update
remove
clear_all
reload
```

后续升级成持久化 JSON：

```text
workspace/memory/memory_store.json
```

### 10.3 RAGTool

RAGTool 是通用 RAG 工具，用于从文档或知识库中检索信息。

### 10.4 PaperRAGTool

PaperRAGTool 是对你之前 Paper RAG 项目的封装。

它把旧项目中的：

```text
EngineeredRAG
rag_engineered.py
```

封装成当前 Agent 可调用的工具：

```text
Action: paper_rag
Action Input: {"action": "ask", "query": "..."}
```

### 10.5 PaperResearchAgentApp

这是完整应用层。

它整合：

```text
ReActAgent
ToolRegistry
PaperRAGTool
MemoryTool
NoteTool
TerminalTool
ContextBuilder
```

运行入口：

```powershell
python scripts/run_paper_research_agent.py
```

### 10.6 和之前项目的关系

之前 Paper RAG 是独立应用。

现在它变成：

```text
当前 Agent 系统中的一个工具
```

以后还能继续封装成：

```text
paper_rag_specialist
A2A Agent
ANP 可发现 Agent
```

### 10.7 学习重点

```text
已有项目不一定要重写。
可以通过 Tool Wrapper 把已有能力接入 Agent。
```

---

## 11. Chapter 9：Context Engineering

### 11.1 核心概念

上下文工程解决的问题是：

```text
每次调用 LLM 前，到底应该给模型放入哪些信息？
```

Agent 可能有很多信息来源：

```text
用户问题
历史对话
Memory
Notes
RAG
Tool Observations
Terminal Results
Conversation Summary
```

不能全部无脑塞进去。

### 11.2 GSSC 流程

我们实现了轻量版：

```text
Gather
Select
Structure
Compress
```

### 11.3 ContextItem

一条上下文：

```python
@dataclass
class ContextItem:
    content: str
    source: str
    priority: float
    metadata: dict
```

### 11.4 ContextBuilder

负责：

```text
add_item()
select by priority
compress long item
structure by source
build final context
```

### 11.5 ConversationSummarizer

用于压缩多轮对话：

```text
recent_turns
  ↓
LLM summarize
  ↓
running_summary
```

### 11.6 ContextDebugger

生成上下文质量报告：

```text
selected_items
dropped_items
estimated_tokens
warnings
section_counts
```

### 11.7 NoteTool

持久化 Markdown 笔记工具，保存到：

```text
workspace/notes/
```

支持：

```text
create
read
update
append
delete
list
search
```

### 11.8 TerminalTool

安全受限终端工具，用于查看项目文件：

```text
pwd
list
tree
read
head
tail
search
run_safe
```

### 11.9 学习重点

```text
Agent 的效果不仅取决于模型，还取决于每次调用模型前给它什么上下文。
```

---

## 12. Chapter 10：智能体通信协议 MCP / A2A / ANP

### 12.1 核心概念

这一章学习三类协议：

```text
MCP：
    Agent 与工具、资源、Prompt 的标准化通信。

A2A：
    Agent 与已知 Agent 的点对点通信。

ANP：
    Agent 网络中的发现与路由。
```

一句话区分：

```text
MCP：找工具 / 资源 / Prompt。
A2A：找已知 Agent 说话。
ANP：不知道找谁时，先发现，再路由。
```

### 12.2 公共协议对象

```text
AgentSkill
AgentCard
AgentMessage
AgentResponse
```

`AgentCard` 是 Agent 的能力说明书：

```text
agent_id
name
description
skills
metadata
```

### 12.3 A2A

本地 A2A 实现：

```text
LocalA2AAgent
LocalA2ANetwork
A2ATool
```

注册三个专家 Agent：

```text
paper_rag_specialist
memory_specialist
note_specialist
```

主 Agent 可以直接发送消息：

```text
Action: a2a
Action Input: {"action": "send_message", "target_agent_id": "paper_rag_specialist", ...}
```

### 12.4 MCP

本地 MCP 风格实现：

```text
LocalMCPServer
LocalMCPClient
MCPTool
MCPResource
MCPPrompt
```

MCP 暴露：

```text
Tools:
    calculator
    search_knowledge
    note
    terminal

Resources:
    hello_agents://project/summary
    hello_agents://runtime/workspace_info
    hello_agents://paper_rag/config

Prompts:
    paper_review_prompt
    method_summary_prompt
```

### 12.5 ANP

本地 ANP 风格实现：

```text
ANPAgentRecord
LocalANPDirectory
LocalANPRouter
ANPTool
```

ANP 流程：

```text
task
  ↓
discover agents
  ↓
route to best agent
  ↓
send through A2A
```

### 12.6 学习重点

```text
当 Agent 系统越来越复杂时，不应该让所有组件直接混在一起调用。
应该用协议层把工具、资源、Prompt 和其他 Agent 的访问标准化。
```

---

## 13. Chapter 11：Agentic-RL

### 13.1 核心概念

Agentic-RL 不是只训练：

```text
prompt -> answer
```

而是训练完整轨迹：

```text
task
  ↓
thought
  ↓
action
  ↓
observation
  ↓
final_answer
  ↓
reward
```

### 13.2 Training 数据结构

```text
AgentStep
AgentTrajectory
SFTExample
GRPOGroup
```

`AgentTrajectory` 是核心：

```text
task
final_answer
steps
reward
reward_details
metadata
```

### 13.3 TrajectoryCollector

保存到：

```text
workspace/training/trajectories.jsonl
```

每次 `PaperResearchAgentApp.ask()` 后自动保存一条 trajectory。

### 13.4 Reward

从简单 rule reward 升级成多组件 reward：

```text
FinalAnswerQualityComponent
NoObviousFailureComponent
StructureComponent
ToolExecutionComponent
TaskToolMatchComponent
EvidenceUseComponent
EfficiencyComponent
```

最终：

```text
CompositeAgentReward
RuleBasedAgentReward
```

### 13.5 LLM-as-Judge

可选模型评审器：

```text
LLMJudgeReward
HybridRuleLLMJudgeReward
```

评审维度：

```text
task_completion
answer_correctness
tool_use_rationality
evidence_use
clarity
```

### 13.6 SFT 数据构造

输入：

```text
workspace/training/trajectories.jsonl
```

输出：

```text
workspace/training/sft/sft_messages.jsonl
workspace/training/sft/sft_text.jsonl
workspace/training/sft/sft_report.md
```

运行：

```powershell
python scripts/build_sft_dataset.py --min_reward 0.0
```

### 13.7 LoRA SFT 训练

脚本：

```text
scripts/train_sft_lora.py
```

Smoke training：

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

### 13.8 LoRA 推理

脚本：

```text
scripts/infer_sft_lora.py
```

运行：

```powershell
python scripts/infer_sft_lora.py `
  --model_name Qwen/Qwen2.5-0.5B-Instruct `
  --adapter_dir workspace/models/sft_lora_smoke `
  --prompt "请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。" `
  --max_new_tokens 300 `
  --temperature 0.2 `
  --compare_base
```

### 13.9 GRPO 数据构造

采样同任务多候选轨迹：

```powershell
python scripts/collect_grpo_rollouts.py --task "请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。" --num_rollouts 3 --temperature 0.7
```

构造 GRPO 数据：

```powershell
python scripts/build_grpo_dataset.py --min_group_size 2
```

输出：

```text
workspace/training/grpo/grpo_groups.jsonl
workspace/training/grpo/grpo_prompts.jsonl
workspace/training/grpo/preference_pairs.jsonl
workspace/training/grpo/grpo_report.md
```

### 13.10 学习重点

```text
Agent 的每一次运行都可以沉淀成训练数据。
训练不是凭空开始的，而是从可记录、可评分、可筛选的轨迹开始。
```

---

## 14. Chapter 12：Agent Evaluation

### 14.1 核心概念

Agent Evaluation 不只看答案，还看：

```text
答案质量
工具调用
工具成功率
协议使用
RAG 证据
轨迹效率
reward
latency
版本对比
失败原因
```

### 14.2 数据结构

```text
EvalCase
MetricResult
EvalResult
EvalSummary
```

### 14.3 Metrics

最终指标包括：

```text
AnswerLengthMetric
KeywordCoverageMetric
RequiredToolUseMetric
ToolCallSuccessMetric
ProtocolUseMetric
RAGEvidenceMetric
TrajectoryEfficiencyMetric
RewardThresholdMetric
LatencyMetric
LLMJudgeEvalMetric
```

### 14.4 EvaluationRunner

流程：

```text
EvalCase
  ↓
app.ask()
  ↓
answer + trajectory
  ↓
metrics
  ↓
EvalResult
```

### 14.5 EvaluationReporter

输出：

```text
eval_results.json
eval_report.md
```

### 14.6 Benchmark 对比

脚本：

```text
scripts/compare_eval_runs.py
```

比较：

```text
baseline_temp0
temp07
```

输出：

```text
comparison_results.json
comparison_report.md
```

### 14.7 Failure Analysis

脚本：

```text
scripts/analyze_eval_failures.py
```

输出：

```text
failure_analysis.json
failure_analysis.md
```

能分析：

```text
failed metrics
task type failure rates
failure modes
missing keywords
improvement suggestions
```

### 14.8 Dashboard

脚本：

```text
scripts/plot_eval_results.py
```

输出图表：

```text
overall_summary.png
metric_scores.png
metric_pass_rates.png
case_scores.png
latency_by_case.png
failure_modes.png
run_comparison.png
dashboard_report.md
```

### 14.9 学习重点

```text
Agent 项目不能只靠“看起来能跑”判断质量。
真正的 Agent 工程必须有固定评估集、可解释指标、版本对比、失败分析和可视化报告。
```

---

## 15. 当前主应用：PaperResearchAgentApp

### 15.1 当前能力

```text
PaperResearchAgentApp
    ├── ReActAgent
    ├── ToolRegistry
    ├── PaperRAGTool
    ├── MemoryTool
    ├── NoteTool
    ├── TerminalTool
    ├── ContextBuilder
    ├── ConversationSummarizer
    ├── ContextDebugger
    ├── MCPTool
    ├── A2ATool
    ├── ANPTool
    ├── TrajectoryCollector
    └── RewardFunction
```

### 15.2 常用命令

运行：

```powershell
python scripts/run_paper_research_agent.py
```

CLI 命令：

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

### 15.3 推荐测试问题

```text
请通过 MCP 查看当前 Paper RAG 的配置。
```

```text
请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。
```

```text
请通过 ANP 自动找一个合适的 Agent，总结论文库中 AI-generated text detection 的主要方法。
```

```text
请基于论文库总结 AI-generated text detection 的主要方法。
```

---

## 16. 与之前 Paper RAG / LangGraph 项目的关系

### 16.1 之前项目

之前已经跑通并最终保留的是：

```text
Paper RAG / LangGraph workflow 版本
```

它是更接近最终应用的版本。

### 16.2 当前项目

当前 HelloAgents 项目主要价值是：

```text
系统学习 Agent 架构
理解 Tool Calling
理解 AgentCore
理解 Memory / RAG / Context
理解 MCP / A2A / ANP
理解 Agentic-RL
理解 Agent Evaluation
```

### 16.3 接入方式

之前的 Paper RAG 被接入为：

```text
PaperRAGTool
paper_rag_specialist
ANP 可发现 Agent
MCP 配置资源
```

也就是说，一个已有 RAG 项目可以被多层封装：

```text
独立 RAG 应用
  ↓
Tool
  ↓
Specialist Agent
  ↓
A2A Service
  ↓
ANP Discoverable Agent
```

---

## 17. GitHub 上传建议

### 17.1 必须加入 .gitignore

建议 `.gitignore`：

```gitignore
# Python
__pycache__/
*.py[cod]
*.pyo
*.pyd
.venv/
venv/
env/
*.egg-info/

# Environment and secrets
.env
*.env
.env.*
secrets/
*.key

# Runtime workspace
workspace/memory/
workspace/notes/
workspace/context_reports/
workspace/training/trajectories.jsonl
workspace/training/**/*.jsonl
workspace/training/**/*.json
workspace/models/
workspace/evaluation/runs/
workspace/evaluation/dashboard/
workspace/evaluation/comparison/
workspace/evaluation/failure_analysis/

# Large model/checkpoint files
*.safetensors
*.bin
*.pt
*.pth
*.ckpt

# Chroma / vector DB
chroma/
chroma_db/
vectorstore/
*.sqlite3

# OS / IDE
.DS_Store
Thumbs.db
.vscode/
.idea/
```

### 17.2 可以上传的内容

推荐上传：

```text
src/
scripts/
chapters/
README.md
PROJECT_NOTES.md
requirements.txt
.gitignore
.env.example
```

### 17.3 不建议上传的内容

不上传：

```text
.env
真实 API Key
workspace/models/
LoRA adapter 权重
大量 JSONL 轨迹
私有论文数据
vector database
```

### 17.4 推荐 .env.example

可以上传 `.env.example`：

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4.1-mini

DASHSCOPE_API_KEY=your_dashscope_key_here
LLM_MODEL=qwen-plus
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

PAPER_RAG_PROJECT_ROOT=path/to/your/paper-rag-project
PAPER_RAG_ENGINE_RELATIVE_PATH=src/rag_engineered.py
PAPER_RAG_ENGINE_CLASS=EngineeredRAG

HELLO_AGENTS_WORKSPACE=workspace
HELLO_AGENTS_TERMINAL_ROOT=.
```

---

## 18. 推荐 README 结构

项目 README 可以这样组织：

```text
# HelloAgents Learning Project

## 1. 项目简介
## 2. 功能特性
## 3. 项目结构
## 4. 环境安装
## 5. 快速开始
## 6. 核心模块
## 7. Paper RAG 集成
## 8. MCP / A2A / ANP
## 9. Agentic-RL
## 10. Agent Evaluation
## 11. 常见问题
## 12. 学习总结
```

---

## 19. 面试讲解稿

可以这样介绍项目：

```text
这个项目是我系统学习 Agent 架构时从零实现的 HelloAgents 学习项目。

它不是只调用一个大模型 API，而是从底层逐步实现了：
LLM Client、Message、AgentConfig、BaseAgent、ToolRegistry、ReActAgent、
Memory、RAG、Context Engineering、MCP/A2A/ANP 协议、Agentic-RL 数据管线和 Agent Evaluation 框架。

项目中我还把之前已经做好的 Paper RAG 项目接入进来，封装成 PaperRAGTool，
并进一步封装成 paper_rag_specialist，使主 Agent 可以通过 A2A 或 ANP 调用它。

后面我还做了 trajectory 收集，把 Agent 的 Thought/Action/Observation/Final Answer 转成可训练数据，
构造了 SFT 和 GRPO-style 数据，并跑通了 Qwen 0.5B 的 LoRA SFT smoke training。

最后我实现了评估系统，包括 EvalCase、metrics、benchmark 对比、failure analysis 和 dashboard，
这样可以客观评估 Agent 的工具调用、协议使用、RAG 证据意识、reward 和 latency。
```

---

## 20. 项目当前水平总结

这个项目已经覆盖了 Agent 工程中非常重要的模块：

```text
1. Agent 框架基础
2. Tool Calling
3. Tool Registry
4. ReAct 推理循环
5. Memory
6. RAG
7. 外部 Paper RAG 项目接入
8. Context Engineering
9. MCP / A2A / ANP 通信协议
10. Agentic-RL 数据收集
11. SFT / GRPO 数据构造
12. LoRA smoke training
13. Agent Evaluation
14. Failure Analysis
15. Dashboard
```

从学习项目角度看，它已经不是简单 demo，而是一个比较完整的 Agent 学习型工程系统。

如果要进一步提升为更强的作品集项目，下一步可以做：

```text
1. 整理 README。
2. 清理 demo 文件和无用实验代码。
3. 加入最小测试集。
4. 用 Streamlit 做简单 Web UI。
5. 固化 Paper RAG 接入配置。
6. 加入 GitHub Actions 基础检查。
7. 整理几张架构图。
8. 录制项目演示流程。
```

---

## 21. 最终总结

这个项目最重要的收获是：

```text
Agent 不是一个“会聊天的模型”，而是一个系统工程。
```

它包括：

```text
模型调用
Prompt 管理
工具接口
工具注册
决策循环
记忆
检索
上下文工程
协议通信
训练数据
奖励函数
评估指标
失败分析
可视化报告
```

整个 HelloAgents 项目的学习主线可以总结成：

```text
能调用模型
  ↓
能组织 prompt
  ↓
能构建 Agent
  ↓
能调用工具
  ↓
能管理工具
  ↓
能接入 RAG
  ↓
能管理上下文
  ↓
能和其他 Agent 通信
  ↓
能收集训练轨迹
  ↓
能构造训练数据
  ↓
能训练和推理
  ↓
能评估和诊断
```

最终形成的理解是：

```text
一个好的 Agent 项目，不只是“跑通回答”，还必须做到：
可扩展、可记录、可训练、可评估、可诊断、可展示。
```
