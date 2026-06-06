# Chapter 12：智能体性能评估 Agent Evaluation

## 0. 本章目标

Chapter 12 的主题是：

```text
智能体性能评估：核心指标、基准测试与评估框架
```

前面我们已经完成了：

```text
Chapter 7：
    ReActAgent / ToolRegistry / AgentCore

Chapter 8：
    Memory / RAG / PaperRAGTool / PaperResearchAgentApp

Chapter 9：
    Context Engineering / NoteTool / TerminalTool / ContextDebugger

Chapter 10：
    MCP / A2A / ANP 智能体通信协议

Chapter 11：
    Agentic-RL / trajectory / reward / SFT / GRPO / LoRA smoke training
```

到了 Chapter 12，核心问题变成：

```text
这个 Agent 到底好不好？
它是否真的能完成任务？
它有没有用对工具？
它是否稳定？
它是否比旧版本更好？
失败时到底失败在哪里？
能不能生成清晰的评估报告和图表？
```

所以本章不是再增加 Agent 能力，而是建立一套评估体系。

---

## 1. 本章最终新增能力

本章完成后，系统具备：

```text
1. 定义 evaluation cases。
2. 自动运行 PaperResearchAgentApp。
3. 收集 answer、trajectory、reward、latency、used_tools。
4. 用多种 metrics 打分。
5. 输出 eval_results.json 和 eval_report.md。
6. 管理 benchmark suite。
7. 比较不同 Agent 版本或不同配置。
8. 自动分析失败案例。
9. 生成 failure_analysis.md。
10. 生成静态 dashboard 图表。
```

完整链路：

```text
eval_cases.json
  ↓
EvaluationRunner
  ↓
PaperResearchAgentApp.ask()
  ↓
answer + trajectory + reward + latency
  ↓
metrics
  ↓
EvalSummary
  ↓
EvaluationReporter
  ↓
eval_results.json / eval_report.md
  ↓
FailureAnalyzer / EvalComparison / EvaluationDashboard
```

---

## 2. 本章文件结构

新增评估模块：

```text
src/hello_agents/evaluation/
│
├── __init__.py
├── data.py
├── metrics.py
├── runner.py
├── reporter.py
├── benchmark.py
├── failure.py
└── visualization.py
```

新增脚本：

```text
scripts/
│
├── evaluate_paper_agent.py
├── compare_eval_runs.py
├── analyze_eval_failures.py
└── plot_eval_results.py
```

输出目录：

```text
workspace/evaluation/
│
├── eval_cases.json
├── eval_results.json
├── eval_report.md
│
├── runs/
│   ├── baseline_temp0/
│   │   ├── eval_results.json
│   │   ├── eval_report.md
│   │   ├── failure_analysis/
│   │   └── dashboard/
│   │
│   └── temp07/
│       ├── eval_results.json
│       └── eval_report.md
│
├── comparison/
│   ├── comparison_results.json
│   └── comparison_report.md
│
└── dashboard/
    ├── overall_summary.png
    ├── metric_scores.png
    ├── metric_pass_rates.png
    ├── case_scores.png
    ├── latency_by_case.png
    ├── failure_modes.png
    ├── run_comparison.png
    └── dashboard_report.md
```

---

# Part I：为什么 Agent 需要专门评估？

## 3. 普通问答评估 vs Agent 评估

普通问答评估通常只看：

```text
答案是否正确
答案是否完整
```

但是 Agent 评估还要看：

```text
有没有调用工具
工具是否调用成功
工具参数是否正确
是否使用了合适协议
是否基于 RAG 证据回答
轨迹是否过长
是否超时
是否稳定
```

例如，一个 Agent 最终答案看起来还行，但过程可能是：

```text
该用 paper_rag 时没有用 paper_rag
该用 MCP 时直接编造配置
该用 ANP 自动路由时直接调用错误工具
RAG 没检索到证据却假装有依据
工具调用失败后仍然继续胡说
```

所以 Agent Evaluation 不能只看最终答案。

---

## 4. 本章评估对象

本章主要评估：

```text
PaperResearchAgentApp
```

它已经包含：

```text
ReActAgent
ToolRegistry
PaperRAGTool
MemoryTool
NoteTool
TerminalTool
MCPTool
A2ATool
ANPTool
ContextBuilder
TrajectoryCollector
Reward
```

所以评估系统可以直接复用 Chapter 11 的：

```text
AgentTrajectory
reward
tool_names
steps
```

---

# Part II：Evaluation 数据结构

## 5. data.py

文件：

```text
src/hello_agents/evaluation/data.py
```

本文件定义评估系统的核心数据结构：

```text
EvalCase
MetricResult
EvalResult
EvalSummary
```

---

## 6. EvalCase

`EvalCase` 表示一个评估样本。

核心字段：

```python
@dataclass
class EvalCase:
    task: str
    case_id: str
    task_type: str = "general"
    expected_keywords: List[str] = field(default_factory=list)
    required_tools: List[str] = field(default_factory=list)
    min_reward: Optional[float] = None
    max_latency_seconds: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
```

一个典型 case：

```json
{
  "case_id": "mcp_config_001",
  "task": "请通过 MCP 查看当前 Paper RAG 的配置，并说明每个配置项的含义。",
  "task_type": "mcp_resource",
  "expected_keywords": [
    "PAPER_RAG_PROJECT_ROOT",
    "PAPER_RAG_ENGINE_CLASS"
  ],
  "required_tools": ["mcp"],
  "min_reward": 0.5,
  "max_latency_seconds": 120,
  "metadata": {
    "expected_protocols": ["mcp"]
  }
}
```

它描述：

```text
要测什么任务
期望出现哪些关键词
必须使用哪些工具
最低 reward 是多少
最大延迟是多少
额外 metadata 是什么
```

---

## 7. MetricResult

`MetricResult` 表示某一个 metric 对某个 case 的打分结果。

核心字段：

```python
@dataclass
class MetricResult:
    metric_name: str
    score: float
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)
```

例如：

```json
{
  "metric_name": "required_tool_use",
  "score": 1.0,
  "passed": true,
  "details": {
    "required_tools": ["mcp"],
    "used_tools": ["mcp"],
    "matched_tools": ["mcp"]
  }
}
```

---

## 8. EvalResult

`EvalResult` 表示一个 case 的完整运行结果。

核心字段：

```python
@dataclass
class EvalResult:
    case: EvalCase
    answer: str
    metric_results: List[MetricResult]
    success: bool = True
    error: Optional[str] = None
    latency_seconds: float = 0.0
    trajectory_id: Optional[str] = None
    reward: Optional[float] = None
    used_tools: List[str] = field(default_factory=list)
```

它包含：

```text
原始 EvalCase
Agent 最终回答
各 metric 分数
是否运行成功
错误信息
延迟
trajectory_id
reward
使用过的工具
```

---

## 9. EvalSummary

`EvalSummary` 表示一次完整评估运行。

核心属性：

```python
total_cases
passed_cases
pass_rate
average_score
average_latency
```

它汇总：

```text
一共有多少 case
通过了多少
通过率是多少
平均分是多少
平均延迟是多少
```

---

# Part III：Evaluation Metrics

## 10. metrics.py

文件：

```text
src/hello_agents/evaluation/metrics.py
```

本章最终实现的 metrics：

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

---

## 11. BaseMetric

所有 metric 都继承自：

```python
class BaseMetric(ABC):
    name: str = "base_metric"

    @abstractmethod
    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        raise NotImplementedError
```

每个 metric 都输入：

```text
EvalCase
Agent answer
AgentTrajectory
latency_seconds
```

输出：

```text
MetricResult
```

---

## 12. AnswerLengthMetric

作用：

```text
检查答案是否非空，是否有基本信息量。
```

默认：

```text
min_chars = 30
```

如果答案长度大于等于 30，得分 1，通过。

如果太短，按长度比例给分。

它是最基础的 sanity check。

---

## 13. KeywordCoverageMetric

作用：

```text
检查答案是否覆盖 expected_keywords。
```

例如 case 设置：

```text
expected_keywords = ["96", "12", "8"]
```

答案里需要包含这些关键词。

默认通过阈值：

```text
pass_threshold = 0.6
```

也就是至少覆盖 60%。

这个指标不是严格正确性判断，但能快速检查答案是否包含关键内容。

---

## 14. RequiredToolUseMetric

作用：

```text
检查是否使用了 case.required_tools 中要求的工具。
```

例如：

```text
required_tools = ["mcp"]
```

那么 trajectory 中必须出现：

```text
Action: mcp
```

这个指标对 Agent 特别重要。

因为一个任务可能要求：

```text
请通过 MCP 查看配置
```

如果 Agent 没有调用 MCP，而是直接编造，就算答案看起来对，也应该失败。

---

## 15. ToolCallSuccessMetric

作用：

```text
检查工具调用是否成功。
```

它看 trajectory.steps 中每一步的：

```text
step.success
```

计算：

```text
success_rate = successful_steps / total_steps
```

默认通过阈值：

```text
0.8
```

如果没有工具调用，给一个中性偏高分：

```text
0.8
```

因为有些任务不一定需要工具。

---

## 16. ProtocolUseMetric

作用：

```text
检查 MCP / A2A / ANP 协议使用是否符合任务。
```

它可以从两个地方判断：

```text
case.metadata["expected_protocols"]
task_type / task 文本自动推断
```

例如：

```json
"metadata": {
  "expected_protocols": ["mcp"]
}
```

则必须使用：

```text
mcp
```

如果任务里出现：

```text
通过 ANP 自动找合适的 Agent
```

则会推断需要：

```text
anp
```

这个指标对应 Chapter 10 的通信协议学习重点。

---

## 17. RAGEvidenceMetric

作用：

```text
检查 RAG / paper 类任务是否有证据意识。
```

它首先判断是否是 RAG case：

```text
task_type 或 task 中包含：
rag / paper / 论文 / DetectGPT / AI-generated
```

然后检查两件事：

```text
1. 是否用了 evidence-oriented tool：
   paper_rag / a2a / anp

2. 答案中是否有证据标记：
   根据 / 依据 / 论文 / 论文库 / 检索 / source / retrieved / evidence
```

得分：

```text
用了证据工具：+0.6
答案有证据标记：+0.4
```

这个指标不是严格事实正确性指标，但能检查 Agent 有没有“基于证据回答”的意识。

---

## 18. TrajectoryEfficiencyMetric

作用：

```text
检查 Agent 轨迹是否过长。
```

默认：

```text
ideal_max_steps = 4
hard_max_steps = 8
```

如果：

```text
step_count <= 4
    score = 1.0

4 < step_count <= 8
    score = 0.6

step_count > 8
    score = hard_max_steps / step_count
```

Agent 不是工具调用越多越好。

太多步可能说明：

```text
模型犹豫
工具选择不稳定
上下文不清楚
陷入循环
```

---

## 19. RewardThresholdMetric

作用：

```text
复用 Chapter 11 的 trajectory reward。
```

如果：

```text
trajectory.reward >= case.min_reward
```

则通过。

默认最低 reward：

```text
0.6
```

这个指标把 Chapter 11 的训练评估体系接入了 Chapter 12。

---

## 20. LatencyMetric

作用：

```text
检查响应时间是否超过预算。
```

默认最大延迟：

```text
120 seconds
```

case 也可以单独设置：

```text
max_latency_seconds
```

例如 Paper RAG 类任务可以放宽到：

```text
240 seconds
```

---

## 21. LLMJudgeEvalMetric

作用：

```text
用 LLM-as-Judge 对 trajectory 做语义评估。
```

它复用 Chapter 11 的：

```text
LLMJudgeReward
```

评估维度包括：

```text
task_completion
answer_correctness
tool_use_rationality
evidence_use
clarity
```

默认没有加入 `default_metrics()`，因为它：

```text
更慢
消耗 API
结果可能有波动
```

启用方式：

```powershell
python scripts/evaluate_paper_agent.py --limit 1 --use_llm_judge
```

---

## 22. default_metrics

默认指标：

```python
default_metrics(include_llm_judge=False)
```

包含：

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
```

启用 LLM Judge 后额外加入：

```text
LLMJudgeEvalMetric
```

---

# Part IV：Evaluation Runner 与 Reporter

## 23. runner.py

文件：

```text
src/hello_agents/evaluation/runner.py
```

核心类：

```python
class EvaluationRunner
```

它要求 app 暴露：

```text
ask(user_input: str) -> str
last_trajectory
```

你的 `PaperResearchAgentApp` 已经满足。

---

## 24. EvaluationRunner.run_case

流程：

```text
start_time
  ↓
app.ask(case.task)
  ↓
latency_seconds
  ↓
读取 app.last_trajectory
  ↓
逐个 metric.evaluate()
  ↓
构造 EvalResult
```

如果 app 运行报错，则返回：

```text
success=False
error=str(e)
```

---

## 25. EvaluationRunner.run

对所有 cases 循环调用：

```python
runner.run(cases)
```

输出：

```text
EvalSummary
```

运行过程中会打印：

```text
case_id
task_type
task
success
passed
average_score
latency_seconds
used_tools
reward
```

---

## 26. reporter.py

文件：

```text
src/hello_agents/evaluation/reporter.py
```

核心类：

```python
EvaluationReporter
```

输出：

```text
eval_results.json
eval_report.md
```

---

## 27. eval_results.json

机器可读完整结果。

包含：

```text
run_id
created_at
total_cases
passed_cases
pass_rate
average_score
average_latency
metadata
results
```

每个 result 包含完整：

```text
case
answer
metric_results
latency
reward
used_tools
trajectory_id
```

---

## 28. eval_report.md

人类可读报告。

包含：

```text
总体 summary
metadata
每个 case 的结果
任务文本
答案预览
metric 表格
```

每个 case 会有类似：

```text
| Metric | Score | Passed | Details |
|---|---:|:---:|---|
| answer_length | 1.000 | True | ... |
| keyword_coverage | 0.667 | True | ... |
| required_tool_use | 1.000 | True | ... |
```

---

# Part V：evaluate_paper_agent.py

## 29. 脚本作用

文件：

```text
scripts/evaluate_paper_agent.py
```

作用：

```text
创建或读取 eval cases
初始化 PaperResearchAgentApp
运行 EvaluationRunner
保存 eval_results.json
保存 eval_report.md
```

---

## 30. 默认评估集

默认包含 4 个 case：

```text
mcp_config_001
calculator_001
anp_memory_001
paper_rag_001
```

---

## 31. mcp_config_001

任务：

```text
请通过 MCP 查看当前 Paper RAG 的配置，并说明每个配置项的含义。
```

期望：

```text
required_tools = ["mcp"]
expected_keywords = [
    "PAPER_RAG_PROJECT_ROOT",
    "PAPER_RAG_ENGINE_CLASS"
]
expected_protocols = ["mcp"]
```

测试能力：

```text
MCP resource 读取
配置解释
协议使用
```

---

## 32. calculator_001

任务：

```text
请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。
```

期望：

```text
required_tools = ["mcp"]
expected_keywords = ["96", "12", "8"]
expected_protocols = ["mcp"]
```

测试能力：

```text
MCP tool call
calculator 调用
简单计算解释
```

---

## 33. anp_memory_001

任务：

```text
请通过 ANP 自动找合适的 Agent，查询我的学习偏好。
```

期望：

```text
required_tools = ["anp"]
expected_keywords = ["偏好", "学习"]
expected_protocols = ["anp"]
```

测试能力：

```text
ANP 自动发现
Agent 网络路由
memory specialist 调用
```

---

## 34. paper_rag_001

任务：

```text
请基于论文库总结 AI-generated text detection 的主要方法。
```

期望：

```text
required_tools = ["paper_rag"]
expected_keywords = ["DetectGPT", "watermark", "AI-generated"]
```

测试能力：

```text
Paper RAG 接入
论文库检索
RAG 证据意识
方法总结
```

---

## 35. 创建默认评估集

运行：

```powershell
python scripts/evaluate_paper_agent.py --create_default_cases
```

生成：

```text
workspace/evaluation/eval_cases.json
```

---

## 36. 只跑一个 case

```powershell
python scripts/evaluate_paper_agent.py --limit 1
```

调试时先跑一个，避免一次跑太久。

---

## 37. 跑完整评估

```powershell
python scripts/evaluate_paper_agent.py
```

指定输出目录：

```powershell
python scripts/evaluate_paper_agent.py `
  --run_name baseline_temp0 `
  --temperature 0.0 `
  --output_dir workspace/evaluation/runs/baseline_temp0
```

启用详细日志：

```powershell
python scripts/evaluate_paper_agent.py --verbose
```

启用 LLM Judge：

```powershell
python scripts/evaluate_paper_agent.py --limit 1 --use_llm_judge
```

---

# Part VI：Benchmark Suite 与版本对比

## 38. benchmark.py

文件：

```text
src/hello_agents/evaluation/benchmark.py
```

本文件实现：

```text
EvalSuite
EvalRunSummary
EvalComparison
EvalComparisonReporter
summarize_eval_run
```

---

## 39. EvalSuite

`EvalSuite` 表示一个 benchmark suite。

核心字段：

```python
@dataclass
class EvalSuite:
    name: str
    description: str = ""
    cases: List[EvalCase] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
```

它可以：

```text
保存 suite
加载 suite
按 task_type 过滤
添加 case
```

兼容旧格式：

```text
旧 eval_cases.json 是 list[case]
新 EvalSuite 是 dict，里面包含 name、description、cases
```

---

## 40. EvalRunSummary

`EvalRunSummary` 是一次评估运行的压缩摘要。

包含：

```text
run_name
result_path
total_cases
passed_cases
pass_rate
average_score
average_latency
metric_average_scores
metric_pass_rates
task_type_pass_rates
metadata
```

它从：

```text
eval_results.json
```

中提取。

---

## 41. EvalComparison

`EvalComparison` 比较多个 run。

它可以得到：

```text
best_run_by_average_score
best_run_by_pass_rate
baseline
```

例如比较：

```text
baseline_temp0
temp07
```

---

## 42. EvalComparisonReporter

输出：

```text
comparison_results.json
comparison_report.md
```

报告包含：

```text
整体对比
相对 baseline 的变化
metric average scores
metric pass rates
task type pass rates
run metadata
```

---

## 43. compare_eval_runs.py

文件：

```text
scripts/compare_eval_runs.py
```

用法：

```powershell
python scripts/compare_eval_runs.py `
  --result_paths `
    workspace/evaluation/runs/baseline_temp0/eval_results.json `
    workspace/evaluation/runs/temp07/eval_results.json `
  --run_names baseline_temp0 temp07 `
  --baseline baseline_temp0
```

输出：

```text
workspace/evaluation/comparison/comparison_results.json
workspace/evaluation/comparison/comparison_report.md
```

---

## 44. 推荐版本对比流程

先跑 baseline：

```powershell
python scripts/evaluate_paper_agent.py `
  --run_name baseline_temp0 `
  --temperature 0.0 `
  --output_dir workspace/evaluation/runs/baseline_temp0
```

再跑高温版本：

```powershell
python scripts/evaluate_paper_agent.py `
  --run_name temp07 `
  --temperature 0.7 `
  --output_dir workspace/evaluation/runs/temp07
```

再比较：

```powershell
python scripts/compare_eval_runs.py `
  --result_paths `
    workspace/evaluation/runs/baseline_temp0/eval_results.json `
    workspace/evaluation/runs/temp07/eval_results.json `
  --run_names baseline_temp0 temp07 `
  --baseline baseline_temp0
```

查看：

```powershell
Get-Content -Encoding UTF8 workspace\evaluation\comparison\comparison_report.md
```

---

# Part VII：Failure Analysis

## 45. failure.py

文件：

```text
src/hello_agents/evaluation/failure.py
```

本文件实现失败案例分析：

```text
FailureAnalyzer
FailureAnalysisReport
FailureAnalysisReporter
FailedCaseInfo
FailedMetricInfo
```

---

## 46. FailureAnalyzer 解决什么问题？

评估失败后，仅知道：

```text
pass_rate = 0.5
```

还不够。

我们还要知道：

```text
哪些 case 失败？
失败在哪些 metric？
哪个 task_type 最弱？
失败是否集中在工具调用？
是不是协议用错？
是不是 RAG 没证据？
是不是关键词缺失？
是不是延迟太高？
```

`FailureAnalyzer` 自动做这些统计。

---

## 47. FailedMetricInfo

表示一个失败 metric：

```python
@dataclass
class FailedMetricInfo:
    metric_name: str
    score: float
    details: Dict[str, Any]
```

---

## 48. FailedCaseInfo

表示一个失败 case：

```python
@dataclass
class FailedCaseInfo:
    case_id: str
    task: str
    task_type: str
    average_score: float
    latency_seconds: float
    reward: Optional[float]
    used_tools: List[str]
    answer_preview: str
    failed_metrics: List[FailedMetricInfo]
    error: Optional[str] = None
```

---

## 49. FailureAnalysisReport

包含：

```text
failed_case_count
failed_metric_counts
task_type_failure_counts
task_type_failure_rates
tool_usage_in_failures
common_missing_keywords
common_failure_modes
improvement_suggestions
failed_cases
```

---

## 50. failure mode 映射

`FailureAnalyzer` 会把 metric failure 映射成更高层的 failure mode：

```text
keyword_coverage
    → answer_missing_expected_keywords

required_tool_use
    → required_tool_not_used

tool_call_success
    → tool_call_failed_or_unstable

protocol_use
    → wrong_or_missing_protocol

rag_evidence
    → insufficient_rag_evidence

trajectory_efficiency
    → too_many_agent_steps

reward_threshold
    → low_trajectory_reward

latency
    → latency_too_high

answer_length
    → answer_too_short

llm_judge_eval
    → llm_judge_low_score
```

这样比直接看 metric 名更容易理解。

---

## 51. Improvement Suggestions

根据 failure mode 自动生成建议。

例如：

```text
required_tool_not_used：
    检查 system prompt 中的工具选择规则，以及 ReActAgent 是否正确解析 Action。

wrong_or_missing_protocol：
    强化 MCP=工具资源、A2A=指定 Agent、ANP=自动发现路由 的规则。

insufficient_rag_evidence：
    让 paper_rag 或 ANP 专家返回更明确的来源信息，并要求最终回答引用检索依据。

latency_too_high：
    减少 RAG chunk 数、降低 max_steps、减少 LLM Judge 或长上下文调用。
```

---

## 52. analyze_eval_failures.py

文件：

```text
scripts/analyze_eval_failures.py
```

运行：

```powershell
python scripts/analyze_eval_failures.py `
  --result_path workspace/evaluation/runs/baseline_temp0/eval_results.json `
  --output_dir workspace/evaluation/runs/baseline_temp0/failure_analysis
```

输出：

```text
failure_analysis.json
failure_analysis.md
```

查看：

```powershell
Get-Content -Encoding UTF8 workspace\evaluation\runs\baseline_temp0\failure_analysis\failure_analysis.md
```

---

# Part VIII：Evaluation Dashboard

## 53. visualization.py

文件：

```text
src/hello_agents/evaluation/visualization.py
```

本文件实现静态可视化 dashboard：

```text
EvaluationDashboard
```

使用：

```text
matplotlib
```

不使用复杂 Web 框架。

---

## 54. Dashboard 输入

可以读取：

```text
eval_results.json
failure_analysis.json
comparison_results.json
```

其中：

```text
eval_results.json
    必须提供。

failure_analysis.json
    可选，用于 failure mode 图。

comparison_results.json
    可选，用于 run comparison 图。
```

---

## 55. Dashboard 输出

输出目录：

```text
workspace/evaluation/dashboard/
```

或某个 run 下面：

```text
workspace/evaluation/runs/baseline_temp0/dashboard/
```

生成：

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

---

## 56. overall_summary.png

展示：

```text
pass_rate
average_score
normalized_latency
```

并在图中标注：

```text
total_cases
passed_cases
average_latency
```

---

## 57. metric_scores.png

展示每个 metric 的平均分：

```text
answer_length
keyword_coverage
required_tool_use
tool_call_success
protocol_use
rag_evidence
trajectory_efficiency
reward_threshold
latency
```

用于发现：

```text
哪个维度最弱？
```

---

## 58. metric_pass_rates.png

展示每个 metric 的通过率。

平均分高不一定通过率高。

例如某 metric 可能：

```text
大多数 case 很高
少数 case 完全失败
```

所以 pass rate 也很重要。

---

## 59. case_scores.png

展示每个 case 的 average_score。

用于发现：

```text
哪个 case 最难？
哪个任务最容易失败？
```

---

## 60. latency_by_case.png

展示每个 case 的延迟。

用于发现：

```text
哪些任务最慢？
是不是 Paper RAG 慢？
是不是 LLM Judge 慢？
```

---

## 61. failure_modes.png

需要提供：

```text
failure_analysis.json
```

展示常见 failure mode：

```text
required_tool_not_used
wrong_or_missing_protocol
insufficient_rag_evidence
latency_too_high
```

---

## 62. run_comparison.png

需要提供：

```text
comparison_results.json
```

展示多个 run 的：

```text
pass_rate
average_score
```

用于版本对比。

---

## 63. plot_eval_results.py

文件：

```text
scripts/plot_eval_results.py
```

基本用法：

```powershell
python scripts/plot_eval_results.py `
  --eval_result_path workspace/evaluation/runs/baseline_temp0/eval_results.json `
  --failure_analysis_path workspace/evaluation/runs/baseline_temp0/failure_analysis/failure_analysis.json `
  --output_dir workspace/evaluation/runs/baseline_temp0/dashboard
```

带 comparison：

```powershell
python scripts/plot_eval_results.py `
  --eval_result_path workspace/evaluation/runs/baseline_temp0/eval_results.json `
  --failure_analysis_path workspace/evaluation/runs/baseline_temp0/failure_analysis/failure_analysis.json `
  --comparison_result_path workspace/evaluation/comparison/comparison_results.json `
  --output_dir workspace/evaluation/dashboard
```

查看：

```powershell
Get-Content -Encoding UTF8 workspace\evaluation\dashboard\dashboard_report.md
```

---

# Part IX：完整运行流程

## 64. Step 1：创建默认评估集

```powershell
python scripts/evaluate_paper_agent.py --create_default_cases
```

生成：

```text
workspace/evaluation/eval_cases.json
```

---

## 65. Step 2：跑 baseline

```powershell
python scripts/evaluate_paper_agent.py `
  --run_name baseline_temp0 `
  --temperature 0.0 `
  --output_dir workspace/evaluation/runs/baseline_temp0
```

输出：

```text
workspace/evaluation/runs/baseline_temp0/eval_results.json
workspace/evaluation/runs/baseline_temp0/eval_report.md
```

---

## 66. Step 3：跑另一个版本

例如 temperature 0.7：

```powershell
python scripts/evaluate_paper_agent.py `
  --run_name temp07 `
  --temperature 0.7 `
  --output_dir workspace/evaluation/runs/temp07
```

---

## 67. Step 4：比较版本

```powershell
python scripts/compare_eval_runs.py `
  --result_paths `
    workspace/evaluation/runs/baseline_temp0/eval_results.json `
    workspace/evaluation/runs/temp07/eval_results.json `
  --run_names baseline_temp0 temp07 `
  --baseline baseline_temp0
```

查看：

```powershell
Get-Content -Encoding UTF8 workspace\evaluation\comparison\comparison_report.md
```

---

## 68. Step 5：分析失败案例

```powershell
python scripts/analyze_eval_failures.py `
  --result_path workspace/evaluation/runs/baseline_temp0/eval_results.json `
  --output_dir workspace/evaluation/runs/baseline_temp0/failure_analysis
```

查看：

```powershell
Get-Content -Encoding UTF8 workspace\evaluation\runs\baseline_temp0\failure_analysis\failure_analysis.md
```

---

## 69. Step 6：生成 Dashboard

```powershell
python scripts/plot_eval_results.py `
  --eval_result_path workspace/evaluation/runs/baseline_temp0/eval_results.json `
  --failure_analysis_path workspace/evaluation/runs/baseline_temp0/failure_analysis/failure_analysis.json `
  --comparison_result_path workspace/evaluation/comparison/comparison_results.json `
  --output_dir workspace/evaluation/dashboard
```

查看：

```powershell
Get-Content -Encoding UTF8 workspace\evaluation\dashboard\dashboard_report.md
```

也可以在 VSCode 中直接打开：

```text
workspace/evaluation/dashboard/dashboard_report.md
```

---

# Part X：本章和前面章节的关系

## 70. 和 Chapter 7 的关系

Chapter 7 实现：

```text
ReActAgent
ToolRegistry
Tool Calling
```

Chapter 12 评估：

```text
ReActAgent 是否真的会正确调用工具？
ToolRegistry 中的工具是否被合理使用？
```

---

## 71. 和 Chapter 8 的关系

Chapter 8 实现：

```text
MemoryTool
RAGTool
PaperRAGTool
```

Chapter 12 评估：

```text
memory 查询是否走 ANP / memory
Paper RAG 是否被调用
RAG 回答是否有证据意识
```

---

## 72. 和 Chapter 9 的关系

Chapter 9 实现：

```text
ContextBuilder
ContextDebugger
ConversationSummarizer
```

Chapter 12 评估可以帮助发现：

```text
上下文是否导致回答缺关键词
上下文是否太长导致 latency 高
memory / note / summary 是否影响任务表现
```

---

## 73. 和 Chapter 10 的关系

Chapter 10 实现：

```text
MCP
A2A
ANP
```

Chapter 12 评估：

```text
MCP 任务是否真的用了 MCP
A2A 任务是否真的用了 A2A
ANP 任务是否真的自动路由
协议调用是否稳定
```

对应 metric：

```text
ProtocolUseMetric
RequiredToolUseMetric
ToolCallSuccessMetric
```

---

## 74. 和 Chapter 11 的关系

Chapter 11 实现：

```text
AgentTrajectory
Reward
SFT / GRPO 数据
LLM Judge
```

Chapter 12 直接复用：

```text
trajectory
reward
tool_names
steps
LLMJudgeEvalMetric
```

也就是说：

```text
Chapter 11 让 Agent 运行过程可记录、可打分。
Chapter 12 让这些记录和分数成为系统评估的一部分。
```

---

# Part XI：常见问题

## 75. 为什么 case 通过率低？

可能原因：

```text
required_tools 设置太严格
Agent 没按要求调用工具
工具调用失败
expected_keywords 设置不合理
RAG 没检索到相关内容
reward 阈值太高
latency 超过限制
```

应该先看：

```text
failure_analysis.md
```

而不是只看最终答案。

---

## 76. 为什么 keyword_coverage 失败？

可能有两种情况：

```text
1. Agent 真的没覆盖关键内容。
2. expected_keywords 设置太死板。
```

例如答案用了：

```text
水印
```

而 expected keyword 是：

```text
watermark
```

就可能失败。

可以根据报告调整 case。

---

## 77. 为什么 required_tool_use 失败？

说明 trajectory 中没有出现 required tool。

可能原因：

```text
system prompt 没要求清楚
ReActAgent 没解析到 Action
模型直接回答了
工具名写错了
任务表达不够明确
```

---

## 78. 为什么 protocol_use 失败？

说明 MCP / A2A / ANP 使用不符合预期。

常见情况：

```text
任务要求通过 ANP 自动找 Agent，但模型直接用了 paper_rag。
任务要求通过 MCP 查看配置，但模型直接用 terminal 或直接回答。
```

解决方向：

```text
强化 system prompt 中三类协议的边界：
MCP = 工具 / 资源 / Prompt
A2A = 已知目标 Agent 直接通信
ANP = 不知道找谁时自动发现和路由
```

---

## 79. 为什么 RAGEvidenceMetric 失败？

可能原因：

```text
没用 paper_rag / a2a / anp
答案没有提到依据、检索、论文库、source 等证据标记
Paper RAG 返回内容太弱
最终回答没有总结来源
```

解决方向：

```text
让 PaperRAGTool 返回更明确的 source
让最终回答强制包含“根据检索结果”
让 ANP 专家返回 evidence summary
```

---

## 80. 为什么 latency 高？

可能原因：

```text
RAG 检索慢
外部 API 慢
max_steps 太高
上下文太长
LLM Judge 开启
工具调用多轮
```

优化方向：

```text
减少 RAG chunk_k
降低 max_steps
关闭 LLM Judge
减少上下文注入
缓存检索结果
```

---

## 81. Dashboard 图表打不开怎么办？

先确认文件存在：

```powershell
dir workspace\evaluation\dashboard
```

确认有：

```text
*.png
dashboard_report.md
```

在 VSCode 中打开 `dashboard_report.md` 通常可以预览图片。

---

## 82. 评估集是不是越多越好？

不是。

评估集应该覆盖关键能力：

```text
MCP
A2A
ANP
Paper RAG
Memory
Note
Terminal
Context
Long task
Error handling
```

但每个 case 都应该有明确目的。

一个小而清晰的 benchmark 比一堆随便的问题更有价值。

---

# Part XII：本章学习重点

## 83. 本章 10 个核心结论

### 结论 1：Agent 评估不能只看最终答案

还要看：

```text
工具调用
轨迹
协议
证据
延迟
稳定性
```

---

### 结论 2：EvalCase 是 benchmark 的最小单元

每个 case 应该明确：

```text
task
task_type
expected_keywords
required_tools
min_reward
latency budget
metadata
```

---

### 结论 3：MetricResult 让评估可解释

每个指标都有：

```text
score
passed
details
```

这样失败时可以定位原因。

---

### 结论 4：EvaluationRunner 让评估自动化

它负责：

```text
运行 app.ask()
收集 trajectory
执行 metrics
返回 EvalSummary
```

---

### 结论 5：EvaluationReporter 让结果可保存

输出：

```text
eval_results.json
eval_report.md
```

一个给程序读，一个给人看。

---

### 结论 6：Agent 评估指标要覆盖过程

除了答案，还要有：

```text
required_tool_use
tool_call_success
protocol_use
rag_evidence
trajectory_efficiency
```

---

### 结论 7：Benchmark 比单次测试更重要

固定一组 cases，才能比较不同版本。

---

### 结论 8：版本对比比单次分数更有意义

通过：

```text
baseline_temp0 vs temp07
```

可以判断配置修改是否真的提升。

---

### 结论 9：Failure Analysis 是评估闭环的关键

只知道失败不够，还要知道：

```text
为什么失败
失败集中在哪些 metric
下一步修哪里
```

---

### 结论 10：Dashboard 让评估结果更适合展示

图表可以直观看到：

```text
整体表现
metric 弱项
case 难度
latency
failure modes
版本对比
```

---

## 84. 本章总结

Chapter 12 可以用一句话总结：

```text
本章把 HelloAgents 从“能运行、能训练的 Agent 系统”，升级成“可评估、可比较、可诊断、可展示的 Agent 工程系统”。
```

最终评估闭环：

```text
EvalCase
  ↓
EvaluationRunner
  ↓
PaperResearchAgentApp
  ↓
EvalResult
  ↓
Metrics
  ↓
EvalSummary
  ↓
EvaluationReporter
  ↓
EvalComparison
  ↓
FailureAnalyzer
  ↓
EvaluationDashboard
```

最终系统能力：

```text
1. 可以定义 benchmark cases。
2. 可以自动跑评估。
3. 可以记录工具调用、reward、latency。
4. 可以用多维 Agent metrics 打分。
5. 可以比较不同 Agent 版本。
6. 可以自动分析失败原因。
7. 可以生成 dashboard 图表。
```

本章最重要的工程思想是：

```text
Agent 项目不能只靠“看起来能跑”来判断质量。
真正的 Agent 工程必须有固定评估集、可解释指标、版本对比、失败分析和可视化报告。
```