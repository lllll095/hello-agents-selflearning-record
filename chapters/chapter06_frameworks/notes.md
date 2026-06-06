# Chapter 6：框架开发实践

## 0. 本章目标

本章开始从“手写 Agent”进入“Agent 框架”。

前面几章我们已经学习了：

```text
Chapter 1：最小 Agent Loop
Chapter 2：智能体发展史
Chapter 3：LLM 基础
Chapter 4：ReAct / Plan-and-Solve / Reflection
```

这些章节主要是自己写 Python 代码理解底层机制。

本章开始学习：

```text
为什么需要 Agent 框架？
框架如何管理 State、Node、Edge 和工具调用？
LangGraph 如何把 Agent 流程变成图结构？
```

本章当前重点聚焦 LangGraph。

对应代码文件：

```text
chapters/chapter06_frameworks/
│
├── demo_langgraph_basic.py
├── demo_langgraph_reflection.py
├── demo_langgraph_react.py
└── notes.md
```

---

## 1. 为什么需要 Agent 框架

前面我们手写过 Agent Loop：

```text
LLM decides action
    ↓
Tool execution
    ↓
Observation
    ↓
LLM decides next action
    ↓
finish
```

手写版本适合理解原理，但当任务变复杂后会遇到很多问题。

例如：

```text
1. 状态越来越多，不知道该放在哪里。
2. 工具调用越来越多，流程控制容易混乱。
3. 需要条件分支，比如是否检索、是否重写、是否结束。
4. 需要循环，比如 ReAct 循环、Reflection 循环。
5. 需要防止无限循环。
6. 需要更清楚的调试日志。
7. 需要把每个步骤拆成可维护的模块。
```

所以 Agent 框架的价值是：

```text
把 Agent 的状态、节点、流程、条件分支、循环和工具调用组织起来。
```

在本章中，LangGraph 的核心作用就是：

```text
用图结构管理 Agent workflow。
```

---

## 2. LangGraph 的核心思想

LangGraph 可以理解成：

```text
有状态的 LLM Workflow 框架。
```

它的基本元素是：

| 概念 | 作用 |
|---|---|
| State | 保存整个 workflow 的共享状态 |
| Node | 执行一步计算，读取 State，返回 State 更新 |
| Edge | 定义节点之间的流转 |
| Conditional Edge | 根据当前 State 动态选择下一步 |
| END | 图执行结束 |
| compile | 把图编译成可以运行的 app |
| invoke | 输入初始 State，执行整个图 |

最简单的形式是：

```text
Node A → Node B → Node C → END
```

更复杂的形式可以有分支：

```text
understand
  ├── search
  └── answer
```

也可以有循环：

```text
critique
  ├── finalize
  └── revise → critique
```

或者：

```text
reason
  ├── tool → reason
  └── finalize
```

---

## 3. LangGraph 和手写 Agent 的关系

手写 Agent 中，我们常用：

```python
history = []
```

或者：

```python
scratchpad = "..."
```

来保存中间过程。

LangGraph 中，这些都升级成：

```python
State
```

手写 Agent 中，我们用：

```python
for step in range(max_steps):
    ...
```

控制循环。

LangGraph 中，循环通过：

```text
Edge / Conditional Edge
```

表达。

手写 Agent 中，我们写：

```python
if action_name == "finish":
    break
else:
    call_tool()
```

LangGraph 中，写成：

```python
workflow.add_conditional_edges(...)
```

所以可以这样理解：

```text
LangGraph = 把手写 Agent Loop 变成显式图结构。
```

---

## 4. 本章第一个 Demo：LangGraph Basic Workflow

对应文件：

```text
chapters/chapter06_frameworks/demo_langgraph_basic.py
```

这个 demo 实现了一个最小 LangGraph 工作流：

```text
用户问题
    ↓
understand_node：判断是否需要搜索
    ↓
如果需要搜索 → search_node
    ↓
answer_node：生成最终答案
    ↓
END
```

图结构：

```text
understand
   ├── search → answer → END
   └── answer → END
```

---

## 5. demo_langgraph_basic.py 代码结构

整体结构：

```text
demo_langgraph_basic.py
│
├── AgentState
│   └── 定义共享状态
│
├── extract_json()
│   └── 解析 LLM 输出的 JSON decision
│
├── mock_search()
│   └── 模拟搜索工具
│
├── understand_node()
│   └── 判断是否需要搜索
│
├── route_after_understand()
│   └── 条件边：决定 search 还是 answer
│
├── search_node()
│   └── 执行 mock search
│
├── answer_node()
│   └── 生成最终答案
│
├── build_graph()
│   └── 构建 LangGraph 图
│
└── main()
    └── 初始化 State 并运行图
```

---

## 6. AgentState：共享状态

在 `demo_langgraph_basic.py` 中：

```python
class AgentState(TypedDict):
    question: str
    need_search: bool
    search_query: str
    observation: str
    answer: str
```

它保存整个 workflow 的共享信息。

每个字段的作用：

| 字段 | 含义 |
|---|---|
| question | 用户问题 |
| need_search | 是否需要搜索 |
| search_query | 搜索词 |
| observation | 搜索工具返回结果 |
| answer | 最终答案 |

这比手写的 `history` 更清楚。

手写版本可能是：

```python
history.append(...)
```

LangGraph 版本是：

```python
return {
    "need_search": True,
    "search_query": "ReAct LangGraph"
}
```

LangGraph 会自动把节点返回的字段合并进 State。

---

## 7. Node 的基本形式

LangGraph 中的 node 本质上是一个普通 Python 函数。

形式是：

```python
def some_node(state: AgentState) -> Dict[str, Any]:
    ...
    return {
        "some_field": new_value
    }
```

它有两个特点：

```text
1. 输入是当前 State。
2. 输出是对 State 的部分更新。
```

例如：

```python
def search_node(state: AgentState) -> Dict[str, Any]:
    query = state["search_query"]
    observation = mock_search(query)

    return {
        "observation": observation,
    }
```

这个 node 只更新 `observation` 字段。

---

## 8. understand_node：任务理解节点

`understand_node()` 的作用类似 Query Router。

它读取：

```python
state["question"]
```

然后让 LLM 判断：

```text
是否需要搜索？
如果需要，搜索什么？
```

输出类似：

```json
{
  "need_search": true,
  "search_query": "ReAct LangGraph relationship"
}
```

这个节点对应前面章节中的：

```text
LLM as decision maker
Planner
Router
```

它不是最终回答节点，而是负责决定后续流程。

---

## 9. Conditional Edge：条件边

`route_after_understand()` 是条件边函数：

```python
def route_after_understand(state: AgentState) -> str:
    if state["need_search"]:
        return "search"

    return "answer"
```

它根据当前 State 返回下一步节点名称。

如果：

```python
state["need_search"] == True
```

则进入：

```text
search_node
```

否则直接进入：

```text
answer_node
```

这就是 LangGraph 的核心优势之一：

```text
可以根据中间状态动态改变执行路径。
```

---

## 10. search_node：工具节点

`search_node()` 是工具执行节点。

它读取：

```python
state["search_query"]
```

调用：

```python
mock_search(query)
```

然后返回：

```python
{
    "observation": observation
}
```

这和 ReAct 里的：

```text
Action → Observation
```

是同一个思想。

区别是：

```text
ReAct 里 Observation 放在 scratchpad。
LangGraph 里 Observation 放在 State。
```

---

## 11. answer_node：答案生成节点

`answer_node()` 读取：

```python
state["question"]
state["observation"]
```

然后调用 LLM 生成最终答案。

如果 `observation` 不为空，就优先基于搜索结果回答。

如果 `observation` 为空，就直接基于模型已有知识回答。

这个节点对应你之前项目中的：

```text
Generator
Answer Composer
```

---

## 12. build_graph()：构建图

构建流程：

```python
workflow = StateGraph(AgentState)

workflow.add_node("understand", understand_node)
workflow.add_node("search", search_node)
workflow.add_node("answer", answer_node)

workflow.set_entry_point("understand")
```

添加条件边：

```python
workflow.add_conditional_edges(
    "understand",
    route_after_understand,
    {
        "search": "search",
        "answer": "answer",
    },
)
```

添加普通边：

```python
workflow.add_edge("search", "answer")
workflow.add_edge("answer", END)
```

最后编译：

```python
app = workflow.compile()
```

运行：

```python
result = app.invoke(initial_state)
```

---

## 13. Basic Workflow 运行方式

运行：

```powershell
python chapters/chapter06_frameworks/demo_langgraph_basic.py
```

预期流程：

```text
understand_node 判断问题需要搜索
    ↓
search_node 执行 mock search
    ↓
answer_node 生成最终答案
    ↓
END
```

重点观察：

```text
1. understand_node 的 LLM 输出是否是 JSON。
2. route_after_understand 是否选择了 search。
3. search_node 是否产生 observation。
4. answer_node 是否基于 observation 回答。
```

---

## 14. 本章第二个 Demo：LangGraph Reflection Workflow

对应文件：

```text
chapters/chapter06_frameworks/demo_langgraph_reflection.py
```

这个 demo 把 Chapter 4 的 Reflection 范式放进 LangGraph。

Chapter 4 的手写 Reflection 是：

```text
generate_draft()
    ↓
reflect_on_answer()
    ↓
refine_answer()
```

LangGraph 版本是：

```text
draft_node
    ↓
critique_node
    ↓
条件判断：
    如果答案合格 → finalize_node → END
    如果答案不合格 → revise_node → critique_node
```

图结构：

```text
draft
  ↓
critique
  ├── finalize → END
  └── revise → critique
```

---

## 15. ReflectionState：反思工作流状态

在 `demo_langgraph_reflection.py` 中：

```python
class ReflectionState(TypedDict):
    question: str
    current_answer: str
    critique: Dict[str, Any]
    is_good_enough: bool
    revision_count: int
    max_revisions: int
    final_answer: str
```

字段含义：

| 字段 | 含义 |
|---|---|
| question | 用户原始问题 |
| current_answer | 当前答案，可能是初稿，也可能是修改稿 |
| critique | 审查反馈 |
| is_good_enough | 当前答案是否合格 |
| revision_count | 已经修改了几次 |
| max_revisions | 最多允许修改几次 |
| final_answer | 最终答案 |

这个 State 让 Reflection 的中间过程非常清楚。

---

## 16. draft_node：生成初稿

```python
def draft_node(state: ReflectionState) -> Dict[str, Any]:
```

作用：

```text
根据用户问题生成初稿答案。
```

返回：

```python
{
    "current_answer": answer,
    "revision_count": 0,
}
```

它对应 Chapter 4 Reflection 中的：

```text
Draft Answer
```

---

## 17. critique_node：审查答案

```python
def critique_node(state: ReflectionState) -> Dict[str, Any]:
```

作用：

```text
审查当前答案是否适合初学者。
```

审查维度包括：

```text
1. 是否回答了用户问题
2. 概念是否准确
3. 结构是否清楚
4. 是否有对比或例子
5. 是否遗漏关键点
6. 是否需要继续修改
```

输出 JSON：

```json
{
  "score": 8,
  "is_good_enough": true,
  "strengths": ["结构清楚"],
  "weaknesses": ["例子略少"],
  "revision_suggestions": ["补充适用场景"]
}
```

返回：

```python
{
    "critique": critique,
    "is_good_enough": bool(...)
}
```

这个节点对应 Chapter 4 Reflection 中的：

```text
Critique / Reflection
```

---

## 18. route_after_critique：反思循环的条件边

```python
def route_after_critique(state: ReflectionState) -> str:
    if state["is_good_enough"]:
        return "finalize"

    if state["revision_count"] >= state["max_revisions"]:
        return "finalize"

    return "revise"
```

逻辑是：

```text
如果答案合格 → finalize
如果修改次数达到上限 → finalize
否则 → revise
```

这一步非常重要。

它说明 LangGraph 不只是线性流程，还能表示循环：

```text
critique → revise → critique
```

---

## 19. revise_node：修改答案

```python
def revise_node(state: ReflectionState) -> Dict[str, Any]:
```

作用：

```text
根据 critique 修改 current_answer。
```

返回：

```python
{
    "current_answer": revised_answer,
    "revision_count": new_revision_count,
}
```

然后图会进入：

```text
critique_node
```

形成循环。

这就是 Reflection 的图结构实现：

```text
Critique → Revise → Critique
```

---

## 20. finalize_node：结束节点

```python
def finalize_node(state: ReflectionState) -> Dict[str, Any]:
```

它不调用 LLM。

只是把：

```python
state["current_answer"]
```

复制到：

```python
final_answer
```

返回：

```python
{
    "final_answer": state["current_answer"]
}
```

这说明：

```text
不是每个节点都必须调用 LLM。
```

有些节点只负责：

```text
状态整理
格式化
保存结果
路由
终止流程
```

---

## 21. Reflection Workflow 运行方式

运行：

```powershell
python chapters/chapter06_frameworks/demo_langgraph_reflection.py
```

预期可能出现：

```text
[draft_node]
[critique_node raw output]
[revise_node]
[critique_node raw output]
[finalize_node]
Final Answer
```

如果第一次初稿已经合格，可能直接：

```text
draft → critique → finalize
```

如果不合格，则：

```text
draft → critique → revise → critique → finalize
```

重点观察：

```text
1. critique 是否生成结构化反馈。
2. conditional edge 是否正确判断 revise / finalize。
3. revision_count 是否防止无限循环。
4. final_answer 是否来自最终 current_answer。
```

---

## 22. 本章第三个 Demo：LangGraph ReAct Workflow

对应文件：

```text
chapters/chapter06_frameworks/demo_langgraph_react.py
```

这个 demo 把 Chapter 4 的 ReAct 范式放进 LangGraph。

Chapter 4 手写 ReAct 是：

```text
Question
    ↓
Thought
    ↓
Action
    ↓
Action Input
    ↓
Observation
    ↓
Thought
    ↓
...
    ↓
Final Answer
```

LangGraph 版本是：

```text
reason_node
    ↓
条件判断：
    如果需要工具 → tool_node → reason_node
    如果 finish → finalize_node → END
```

图结构：

```text
reason
  ├── tool → reason
  └── finalize → END
```

---

## 23. ReActState：ReAct 工作流状态

在 `demo_langgraph_react.py` 中：

```python
class ReActState(TypedDict):
    question: str
    scratchpad: str

    thought: str
    action_name: str
    action_input: str
    observation: str

    step_count: int
    max_steps: int

    final_answer: str
```

字段含义：

| 字段 | 含义 |
|---|---|
| question | 用户问题 |
| scratchpad | ReAct 工作记录 |
| thought | 当前轮模型思考 |
| action_name | 当前轮选择的动作 |
| action_input | 当前轮动作输入 |
| observation | 当前轮工具结果 |
| step_count | 已经调用工具几次 |
| max_steps | 最大工具调用次数 |
| final_answer | 最终答案 |

这里的 `scratchpad` 对应 Chapter 4 ReAct 中的工作草稿。

区别是：

```text
Chapter 4 手写 ReAct：scratchpad 是普通字符串变量。
Chapter 6 LangGraph ReAct：scratchpad 是 State 的一个字段。
```

---

## 24. reason_node：ReAct 的大脑节点

```python
def reason_node(state: ReActState) -> Dict[str, Any]:
```

它读取：

```text
question
scratchpad
step_count
max_steps
```

然后让 LLM 决定下一步 action。

可选 action：

```text
search_knowledge
calculator
finish
```

输出 JSON：

```json
{
  "thought": "我需要先查询 ReAct 和 LangGraph 的关系。",
  "action_name": "search_knowledge",
  "action_input": "ReAct LangGraph"
}
```

这个节点对应 ReAct 中的：

```text
Thought
Action
Action Input
```

---

## 25. route_after_reason：ReAct 的条件边

```python
def route_after_reason(state: ReActState) -> str:
    if state["action_name"] == "finish":
        return "finalize"

    if state["step_count"] >= state["max_steps"]:
        return "finalize"

    return "tool"
```

逻辑是：

```text
如果模型选择 finish → finalize
如果工具调用次数达到上限 → finalize
否则 → tool
```

它负责控制 ReAct 循环是否继续。

---

## 26. tool_node：工具执行节点

```python
def tool_node(state: ReActState) -> Dict[str, Any]:
```

它读取：

```python
state["action_name"]
state["action_input"]
```

然后调用对应工具：

```python
search_knowledge(action_input)
calculator(action_input)
```

执行完后生成：

```text
Observation
```

并把本轮过程追加进 `scratchpad`：

```text
Thought: ...
Action: ...
Action Input: ...
Observation: ...
```

返回：

```python
{
    "observation": observation,
    "scratchpad": new_scratchpad,
    "step_count": new_step_count,
}
```

然后图回到：

```text
reason_node
```

形成 ReAct 循环：

```text
reason → tool → reason
```

---

## 27. finalize_node：ReAct 结束节点

```python
def finalize_node(state: ReActState) -> Dict[str, Any]:
```

有两种结束方式。

第一种：

```text
reason_node 主动输出 finish
```

此时：

```python
final_answer = state["action_input"]
```

第二种：

```text
达到 max_steps，但模型还没 finish
```

这时再调用 LLM，根据已有 scratchpad 总结一个尽可能好的答案。

这个设计是为了防止：

```text
Agent 无限循环
```

---

## 28. ReAct Workflow 运行方式

运行：

```powershell
python chapters/chapter06_frameworks/demo_langgraph_react.py
```

预期流程：

```text
reason_node 选择 search_knowledge
tool_node 返回 ReAct / LangGraph 信息
reason_node 选择 calculator
tool_node 返回计算结果
reason_node 选择 finish
finalize_node 输出最终答案
```

重点观察：

```text
1. reason_node 是否正确选择工具。
2. tool_node 是否把 Observation 写入 scratchpad。
3. reason → tool → reason 的循环是否正常。
4. max_steps 是否限制最大工具调用次数。
5. finalize_node 是否正确结束。
```

---

## 29. 三个 LangGraph Demo 总对比

| Demo | 图结构 | 对应 Agent 范式 | 核心能力 |
|---|---|---|---|
| Basic Workflow | understand → search / answer | 简单工作流 / Router | 分支 |
| Reflection Workflow | draft → critique → revise → critique | Reflection | 循环 + 条件终止 |
| ReAct Workflow | reason → tool → reason | ReAct | 工具调用循环 |

可以总结为：

```text
Basic Workflow：学分支
Reflection Workflow：学反思循环
ReAct Workflow：学工具循环
```

---

## 30. LangGraph 中的 State、Node、Edge 总结

### 30.1 State

State 是全局共享状态。

它回答：

```text
当前 workflow 已经知道了什么？
```

例如：

```text
question
observation
answer
scratchpad
critique
revision_count
```

---

### 30.2 Node

Node 是一步计算。

它回答：

```text
当前这一步要做什么？
```

例如：

```text
理解问题
搜索资料
生成答案
审查答案
修改答案
调用工具
最终总结
```

Node 的标准形式是：

```python
def node(state: StateType) -> Dict[str, Any]:
    ...
    return {
        "field": new_value
    }
```

---

### 30.3 Edge

Edge 定义固定流转。

例如：

```python
workflow.add_edge("search", "answer")
```

意思是：

```text
search 执行完后，一定进入 answer。
```

---

### 30.4 Conditional Edge

Conditional Edge 定义动态流转。

例如：

```python
workflow.add_conditional_edges(
    "critique",
    route_after_critique,
    {
        "revise": "revise",
        "finalize": "finalize",
    },
)
```

意思是：

```text
critique 后，调用 route_after_critique。
根据返回结果决定进入 revise 还是 finalize。
```

这是 LangGraph 表达 Agent 决策逻辑的重要方式。

---

### 30.5 END

`END` 表示图结束。

例如：

```python
workflow.add_edge("finalize", END)
```

说明：

```text
finalize 之后 workflow 结束。
```

---

## 31. recursion_limit、max_steps、max_revisions

在 LangGraph 中，只要存在循环，就必须考虑停止条件。

本章里有三类限制：

### 31.1 recursion_limit

运行图时：

```python
result = app.invoke(
    initial_state,
    config={"recursion_limit": 20},
)
```

`recursion_limit` 是 LangGraph 层面的最大图递归 / 节点跳转限制。

它防止图无限循环。

---

### 31.2 max_steps

在 ReAct Workflow 中：

```python
"max_steps": 5
```

它限制最多调用几次工具。

对应逻辑：

```python
if state["step_count"] >= state["max_steps"]:
    return "finalize"
```

---

### 31.3 max_revisions

在 Reflection Workflow 中：

```python
"max_revisions": 2
```

它限制最多修改几次答案。

对应逻辑：

```python
if state["revision_count"] >= state["max_revisions"]:
    return "finalize"
```

这些限制非常重要。

真实 Agent 必须有停止条件，否则可能：

```text
无限调用工具
无限反思
无限重写
成本失控
程序卡住
```

---

## 32. LangGraph 和 Chapter 4 三种范式的关系

### 32.1 ReAct

Chapter 4 ReAct：

```text
Thought → Action → Observation → Thought → ...
```

LangGraph ReAct：

```text
reason → tool → reason → finalize
```

对应关系：

| ReAct 概念 | LangGraph 实现 |
|---|---|
| Thought | reason_node 输出 thought |
| Action | reason_node 输出 action_name |
| Action Input | reason_node 输出 action_input |
| Observation | tool_node 输出 observation |
| Scratchpad | state["scratchpad"] |
| Final Answer | finalize_node |

---

### 32.2 Reflection

Chapter 4 Reflection：

```text
Draft → Critique → Refine
```

LangGraph Reflection：

```text
draft → critique → revise → critique → finalize
```

对应关系：

| Reflection 概念 | LangGraph 实现 |
|---|---|
| Draft | draft_node |
| Critique | critique_node |
| Refine | revise_node |
| Stop condition | route_after_critique |
| Final Answer | finalize_node |

---

### 32.3 Plan-and-Solve

本章还没有单独写 LangGraph 版 Plan-and-Solve，但可以自然映射成：

```text
planner_node
    ↓
executor_node
    ↓
synthesizer_node
    ↓
END
```

如果每个 plan step 需要循环执行，也可以设计成：

```text
planner
  ↓
execute_one_step
  ↓
route:
    ├── execute_next_step
    └── synthesize
```

这说明 LangGraph 可以表达 Chapter 4 的多种 Agent 范式。

---

## 33. LangGraph 和之前 Paper RAG / LangGraph 项目的关系

你之前最终保留的是 Paper RAG / LangGraph workflow 版本。

那个项目大概有类似结构：

```text
query router
    ↓
retriever
    ↓
reranker
    ↓
generator
    ↓
evaluator / report
```

从本章角度看：

| 本章概念 | Paper RAG 项目 |
|---|---|
| State | 保存 query、docs、reranked_docs、answer、scores |
| Node | router、retriever、reranker、generator、evaluator |
| Edge | 固定执行顺序 |
| Conditional Edge | 是否检索、是否重写、是否结束 |
| Observation | 检索到的 chunks |
| Answer Node | generator |
| Reflection Node | answer reviewer / citation checker |
| ReAct Tool Node | retriever as tool |

所以你之前项目不是孤立的工程代码，而是 LangGraph 这种框架思想的实际应用。

---

## 34. LangGraph 和低代码平台的关系

虽然我们跳过了 Chapter 5，但可以顺便理解一下。

低代码平台中常见的：

```text
输入节点
LLM 节点
知识库节点
条件判断节点
工具节点
输出节点
```

在 LangGraph 中对应：

```text
State
Node
Edge
Conditional Edge
Tool Node
END
```

区别是：

```text
低代码平台用可视化界面表达工作流。
LangGraph 用 Python 代码表达工作流。
```

对于你这种想做工程项目的人，LangGraph 的优势是：

```text
更可控
更适合 Git 管理
更方便测试
更容易和自定义代码结合
更适合复杂项目
```

---

## 35. 框架开发实践的核心理解

本章最重要的是从“写函数”升级到“设计图”。

手写 Agent 时，我们关注：

```text
这个函数怎么写？
下一步 if 怎么判断？
history 怎么拼？
```

LangGraph 中，我们关注：

```text
State 里应该有哪些字段？
每个 Node 负责什么？
哪些流程是固定 Edge？
哪些流程是 Conditional Edge？
哪里需要循环？
哪里必须设置停止条件？
```

这就是 Agent 工程思维的升级。

---

## 36. 常见问题

### 36.1 LangGraph 是不是替代 ReAct？

不是。

ReAct 是一种 Agent 行为范式。

LangGraph 是一种实现 workflow 的框架。

可以用 LangGraph 实现 ReAct。

---

### 36.2 LangGraph 是不是一定要用 LLM？

不是。

Node 可以是任意 Python 函数。

例如：

```text
搜索节点
计算节点
格式化节点
保存文件节点
判断节点
```

都可以不调用 LLM。

---

### 36.3 为什么 State 要用 TypedDict？

因为 TypedDict 可以让 State 结构更清楚。

它告诉我们：

```text
这个 workflow 需要哪些字段？
每个字段是什么类型？
```

这比随便传一个 dict 更容易维护。

---

### 36.4 为什么需要 Conditional Edge？

因为 Agent 不是固定流水线。

它经常需要根据当前状态决定下一步：

```text
是否需要搜索？
答案是否合格？
是否需要继续调用工具？
是否达到最大步数？
```

这些都需要 Conditional Edge。

---

### 36.5 为什么需要 max_steps / max_revisions？

因为带循环的 Agent 可能无限运行。

必须设置停止条件：

```text
最大工具调用次数
最大反思次数
最大图递归次数
超时时间
最大 token 消耗
```

这是真实 Agent 工程中非常重要的安全设计。

---

## 37. 本章学习重点

本章最重要的 8 个结论：

### 结论 1：框架解决状态和流程复杂度

当 Agent 变复杂后，手写 history 和 if-else 会越来越难维护。

LangGraph 用 State、Node、Edge 把流程结构化。

---

### 结论 2：State 是 LangGraph 的核心

所有节点共享 State。

节点不直接修改全局变量，而是返回 State 的部分更新。

---

### 结论 3：Node 是一步计算

Node 可以调用 LLM，也可以调用工具，也可以只做格式整理。

---

### 结论 4：Edge 表示流程

普通 Edge 表示固定流转。

Conditional Edge 表示根据 State 动态流转。

---

### 结论 5：循环是 Agent 的关键能力

Reflection 需要循环：

```text
critique → revise → critique
```

ReAct 需要循环：

```text
reason → tool → reason
```

LangGraph 能自然表达这些循环。

---

### 结论 6：循环必须有停止条件

必须设置：

```text
max_steps
max_revisions
recursion_limit
```

否则可能无限运行。

---

### 结论 7：LangGraph 可以实现多种 Agent 范式

包括：

```text
Router Workflow
ReAct
Reflection
Plan-and-Solve
RAG Workflow
Multi-Agent Workflow
```

---

### 结论 8：LangGraph 和你之前项目关系很强

你之前的 Paper RAG / Agent 项目就是 LangGraph 思想的真实应用。

本章的三个 demo 是那个项目的最小架构缩影。

---

## 38. 本章总结

本章可以用一句话总结：

```text
LangGraph 把 Agent 从“手写循环和函数调用”，升级成“基于 State、Node、Edge 的显式工作流”。
```

本章实现了三个 LangGraph demo：

```text
1. Basic Workflow
   understand → search / answer
   学习分支结构

2. Reflection Workflow
   draft → critique → revise → critique → finalize
   学习反思循环

3. ReAct Workflow
   reason → tool → reason → finalize
   学习工具调用循环
```

通过本章，我们已经掌握了：

```text
StateGraph
State
Node
Edge
Conditional Edge
END
compile
invoke
recursion_limit
max_steps
max_revisions
```

也理解了：

```text
ReAct / Reflection / Plan-and-Solve 是 Agent 范式。
LangGraph 是把这些范式工程化实现的框架。
```

后续如果继续学习 Chapter 7，就会进入：

```text
从零构建 Agent 框架
```

也就是自己抽象：

```text
BaseTool
ToolRegistry
AgentState
AgentExecutor
Planner
Memory
```

这会和你之前探索过的 AgentCore + ToolRegistry 直接对应。