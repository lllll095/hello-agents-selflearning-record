# Chapter 7：构建你的 Agent 框架

## 0. 本章目标

本章目标是从“会写 Agent demo”进一步升级到“理解并实现一个 Agent 框架”。

前面几章我们已经学习了：

```text
Chapter 1：最小 Agent Loop
Chapter 2：智能体发展史
Chapter 3：LLM 基础
Chapter 4：ReAct / Plan-and-Solve / Reflection
Chapter 6：LangGraph 框架实践
```

Chapter 7 要做的是：

```text
把前面散落在 demo 里的代码，抽象成一个可复用的 Agent 框架。
```

本章最终形成的框架结构是：

```text
src/hello_agents/
│
├── __init__.py
│
├── core/
│   ├── __init__.py
│   ├── message.py
│   ├── config.py
│   ├── exceptions.py
│   ├── llm.py
│   └── agent.py
│
├── agents/
│   ├── __init__.py
│   ├── simple_agent.py
│   ├── react_agent.py
│   ├── reflection_agent.py
│   ├── plan_solve_agent.py
│   └── function_call_agent.py
│
└── tools/
    ├── __init__.py
    ├── base.py
    ├── registry.py
    ├── chain.py
    ├── async_executor.py
    └── builtin/
        ├── __init__.py
        ├── calculator.py
        └── search.py
```

对应 demo 文件：

```text
chapters/chapter07_build_framework/
│
├── demo_core_framework.py
├── demo_agent_patterns.py
├── demo_tool_system.py
├── demo_function_call_agent.py
└── notes.md
```

---

## 1. 本章核心思想

本章最重要的思想是：

```text
Agent 框架不是神秘东西。
它本质上是把反复出现的 Agent 组件抽象成统一接口。
```

前面章节里，我们反复写过：

```text
LLM 调用
Message 列表
System Prompt
Agent history
Tool 函数
Tool registry
Parser
Agent loop
Observation
Reflection
Planning
```

这些东西如果每个 demo 都手写，会导致：

```text
代码重复
接口不统一
扩展困难
调试困难
工具难管理
不同 Agent 之间难复用
```

所以 Chapter 7 的核心目标就是把它们框架化。

---

## 2. 框架分层设计

本章框架分成三层：

```text
core 层：
    框架基础设施

agents 层：
    不同 Agent 范式实现

tools 层：
    工具系统
```

### 2.1 core 层

```text
src/hello_agents/core/
```

负责最基础的框架能力：

| 文件 | 作用 |
|---|---|
| `message.py` | 定义统一消息格式 |
| `config.py` | 定义模型和 Agent 配置 |
| `exceptions.py` | 定义框架异常 |
| `llm.py` | 定义统一 LLM 调用接口 |
| `agent.py` | 定义所有 Agent 的抽象基类 |

---

### 2.2 agents 层

```text
src/hello_agents/agents/
```

负责实现不同 Agent 范式：

| 文件 | 作用 |
|---|---|
| `simple_agent.py` | 普通单轮对话 Agent |
| `react_agent.py` | ReAct Agent |
| `reflection_agent.py` | Reflection Agent |
| `plan_solve_agent.py` | Plan-and-Solve Agent |
| `function_call_agent.py` | 原生 Function Calling Agent |

---

### 2.3 tools 层

```text
src/hello_agents/tools/
```

负责工具系统：

| 文件 | 作用 |
|---|---|
| `base.py` | 工具基类、参数、结果对象 |
| `registry.py` | 工具注册与管理 |
| `chain.py` | 工具链 |
| `async_executor.py` | 异步工具执行 |
| `builtin/calculator.py` | 内置计算器工具 |
| `builtin/search.py` | 内置知识搜索工具 |

---

## 3. core 层：Message

文件：

```text
src/hello_agents/core/message.py
```

核心类：

```python
class Message(BaseModel):
    content: str
    role: MessageRole
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Optional[Dict[str, Any]] = None
```

`Message` 是框架中的统一消息对象。

以前我们直接写：

```python
{"role": "user", "content": "什么是 Agent？"}
```

现在统一写成：

```python
Message.user("什么是 Agent？")
```

或者：

```python
Message.system("你是一个 AI Agent 教学助手。")
Message.assistant("Agent 是一种能够...")
Message.tool("工具返回结果")
```

这样做的好处是：

```text
1. 消息格式统一
2. 不容易写错 role
3. 可以附加 timestamp
4. 可以附加 metadata
5. 后续支持 tool calling 更方便
```

---

## 4. timestamp 字段

代码：

```python
timestamp: datetime = Field(default_factory=datetime.now)
```

含义是：

```text
每创建一条 Message，如果没有手动传 timestamp，
就自动用当前时间 datetime.now() 生成时间戳。
```

为什么不用：

```python
timestamp: datetime = datetime.now()
```

因为这样会在类定义时执行一次，可能导致多个对象共享同一个默认时间。

`Field(default_factory=datetime.now)` 的作用是：

```text
每次创建对象时，重新调用 datetime.now()
```

所以每条消息都有自己的创建时间。

---

## 5. Message 的类方法

代码：

```python
@classmethod
def system(cls, content: str, metadata=None) -> "Message":
    return cls(role="system", content=content, metadata=metadata)
```

这里的 `cls` 表示当前类本身。

所以：

```python
cls(role="system", content=content, metadata=metadata)
```

基本等价于：

```python
Message(role="system", content=content, metadata=metadata)
```

使用 `cls` 的好处是更灵活。如果以后有 `Message` 的子类，调用子类的 `system()` 方法时，返回的也是子类对象。

这些类方法让我们可以更方便地创建消息：

```python
Message.system("你是一个助手")
Message.user("请解释 ReAct")
Message.assistant("ReAct 是...")
```

而不必每次都手写：

```python
Message(role="system", content="...")
```

---

## 6. Message 和 OpenAI-compatible 格式

`Message` 中有方法：

```python
def to_openai_message(self) -> Dict[str, Any]:
```

它把框架内部的 `Message` 对象转换成 OpenAI-compatible API 需要的格式。

普通消息会变成：

```python
{
    "role": "user",
    "content": "什么是 Agent？"
}
```

Function Calling 中，还可能包含：

```python
{
    "role": "assistant",
    "content": "",
    "tool_calls": [...]
}
```

或者：

```python
{
    "role": "tool",
    "content": "10",
    "tool_call_id": "call_xxx"
}
```

所以 `Message` 是框架和模型 API 之间的适配层。

---

## 7. core 层：Config

文件：

```text
src/hello_agents/core/config.py
```

核心类：

```python
class LLMConfig(BaseModel):
    provider: str
    model: str
    api_key: str
    base_url: Optional[str]
    temperature: float
    max_tokens: Optional[int]
    timeout: float
    max_retries: int
```

和：

```python
class AgentConfig(BaseModel):
    name: str
    description: str
    system_prompt: str
    max_steps: int
    verbose: bool
    stop_on_error: bool
```

---

## 8. LLMConfig

`LLMConfig` 负责管理模型调用配置。

它从 `.env` 中读取：

```text
OPENAI_API_KEY
OPENAI_MODEL
OPENAI_BASE_URL
OPENAI_PROVIDER
OPENAI_TEMPERATURE
OPENAI_MAX_TOKENS
```

使用方式：

```python
llm_config = LLMConfig.from_env()
```

这样做的好处是：

```text
1. 模型配置集中管理
2. 不需要到处读取环境变量
3. 后续换模型更方便
4. 不同 Agent 可以复用同一套配置
```

---

## 9. AgentConfig

`AgentConfig` 负责管理 Agent 行为配置。

例如：

```python
AgentConfig(
    name="react_agent",
    system_prompt="你是一个 ReAct Agent。",
    max_steps=6,
    verbose=True,
)
```

其中：

```python
verbose=True
```

表示打印详细运行日志。

如果：

```python
verbose=False
```

则尽量少打印中间过程。

所以：

```python
if self.config.verbose:
    print(...)
```

意思就是：

```text
如果当前 Agent 开启了详细日志，就打印中间过程。
```

---

## 10. core 层：Exceptions

文件：

```text
src/hello_agents/core/exceptions.py
```

定义了：

```python
HelloAgentsError
ConfigError
LLMError
AgentError
MessageError
ToolError
```

这些是框架自定义异常。

作用是：

```text
让错误类型更清楚，方便上层捕获和处理。
```

例如 LLM 调用失败时，不直接暴露底层异常，而是包装成：

```python
LLMError(...)
```

配置缺失时，抛出：

```python
ConfigError(...)
```

这样框架更工程化。

---

## 11. core 层：HelloAgentsLLM

文件：

```text
src/hello_agents/core/llm.py
```

核心类：

```python
class HelloAgentsLLM:
```

它是框架统一的 LLM 调用入口。

它提供三个主要方法：

```python
chat(messages)
generate(user_message, system_message)
chat_with_tools(messages, tools)
```

---

## 12. chat()

```python
def chat(self, messages: List[Message]) -> Message:
```

作用：

```text
输入 Message 列表，调用模型，返回 assistant Message。
```

和之前的 `LLMClient.chat()` 相比，它不再只接收字符串，而是接收框架级的 `Message` 对象。

---

## 13. generate()

```python
def generate(self, user_message: str, system_message: str = "...") -> str:
```

这是一个简化方法。

适合简单单轮调用：

```python
response = llm.generate(
    user_message="什么是 Agent？",
    system_message="你是一个老师。",
)
```

它内部其实还是构造：

```python
[
    Message.system(system_message),
    Message.user(user_message),
]
```

然后调用 `chat()`。

---

## 14. chat_with_tools()

```python
def chat_with_tools(
    self,
    messages: List[Message],
    tools: List[Dict[str, Any]],
    tool_choice="auto",
) -> Message:
```

这个方法用于 Function Calling。

它会把：

```text
messages + tools schema
```

一起传给模型。

如果模型决定调用工具，返回的 assistant Message 中会包含：

```python
metadata["tool_calls"]
```

其中包括：

```text
tool_call_id
tool_name
arguments
```

这就是 FunctionCallAgent 的基础。

---

## 15. core 层：Agent 抽象基类

文件：

```text
src/hello_agents/core/agent.py
```

核心类：

```python
class Agent(ABC):
```

它是所有具体 Agent 的父类。

主要属性：

```python
self.llm
self.config
self.history
```

主要方法：

```python
add_message()
clear_history()
get_history()
build_messages()
run()
```

其中：

```python
@abstractmethod
def run(self, user_input: str) -> str:
    ...
```

表示所有子类都必须实现 `run()`。

---

## 16. @abstractmethod 的作用

`@abstractmethod` 表示抽象方法。

如果一个类继承了 `Agent`，但没有实现 `run()`，那么这个类不能被实例化。

这保证了所有 Agent 都有统一接口：

```python
agent.run(user_input)
```

无论是：

```text
SimpleAgent
ReActAgent
ReflectionAgent
PlanAndSolveAgent
FunctionCallAgent
```

都可以通过同一个方法运行。

---

## 17. agents 层：SimpleAgent

文件：

```text
src/hello_agents/agents/simple_agent.py
```

流程：

```text
User Input → LLM → Answer
```

`SimpleAgent` 不使用工具，不做规划，不做反思。

它的作用是验证：

```text
core 层是否正常工作。
```

运行逻辑：

```python
messages = self.build_messages(user_input)
assistant_message = self.llm.chat(messages)
```

然后把用户输入和模型回答保存进 history。

---

## 18. agents 层：ReflectionAgent

文件：

```text
src/hello_agents/agents/reflection_agent.py
```

流程：

```text
Draft → Critique → Refine
```

对应三个方法：

```python
generate_draft()
critique()
refine()
```

运行逻辑：

```python
draft = self.generate_draft(user_input)
critique = self.critique(user_input, draft)
final_answer = self.refine(user_input, draft, critique)
```

它把 Chapter 4 的 Reflection demo 正式框架化。

---

## 19. ReflectionAgent 的 metadata

最终回答会保存成：

```python
Message.assistant(
    final_answer,
    metadata={
        "agent": self.name,
        "draft": draft,
        "critique": critique,
    },
)
```

这样 history 中不仅保存最终答案，还保存：

```text
初稿
反思反馈
最终答案
```

这有利于调试和复盘。

---

## 20. agents 层：PlanAndSolveAgent

文件：

```text
src/hello_agents/agents/plan_solve_agent.py
```

流程：

```text
Plan → Execute Steps → Synthesize
```

对应方法：

```python
generate_plan()
solve_step()
synthesize()
```

运行逻辑：

```python
plan = self.generate_plan(user_input)

for step in plan["steps"]:
    step_result = self.solve_step(...)

final_answer = self.synthesize(user_input, plan, step_results)
```

这一版先由 LLM 直接完成每个步骤，没有接工具系统。

后续如果扩展，可以把 `solve_step()` 改成：

```text
根据计划选择工具并执行
```

---

## 21. agents 层：ReActAgent

文件：

```text
src/hello_agents/agents/react_agent.py
```

流程：

```text
Thought → Action → Action Input → Observation → Thought → ...
```

它使用正式的：

```python
ToolRegistry
```

而不是普通函数字典。

核心逻辑：

```python
assistant_message = self.llm.chat(messages)
kind, action_name, content = self.parse_react_output(llm_output)

if kind == "finish":
    return final_answer

tool_result = self.tool_registry.run_tool_from_text(
    name=action_name,
    text=content,
)
```

---

## 22. ReActAgent 的 parse_react_output()

模型输出类似：

```text
Thought: 我需要查询 ReAct 的定义。
Action: search_knowledge
Action Input: ReAct 是什么
```

解析代码：

```python
action_match = re.search(r"Action:\s*(.*)", text)
action_name = action_match.group(1).strip()
```

含义是：

```text
从模型输出中找到 Action 后面的内容，去掉空格，作为工具名。
```

例如：

```text
Action: search_knowledge
```

解析后：

```python
action_name = "search_knowledge"
```

---

## 23. agents 层：FunctionCallAgent

文件：

```text
src/hello_agents/agents/function_call_agent.py
```

FunctionCallAgent 使用模型原生 tool calling。

流程：

```text
messages + tool schemas
    ↓
LLM
    ↓
tool_calls?
    ├── no  → final answer
    └── yes → execute tools
              ↓
              append tool messages
              ↓
              call LLM again
```

它和 ReActAgent 的区别：

| 维度 | ReActAgent | FunctionCallAgent |
|---|---|---|
| 工具描述 | 写进 prompt | 传入 tools schema |
| 工具选择 | 模型输出文本 Action | 模型输出结构化 tool_calls |
| 参数格式 | Action Input 文本 | JSON arguments |
| 解析方式 | 正则解析 | 读取 tool_calls |
| 稳定性 | 依赖 prompt 和 parser | 更工程化 |
| 兼容性 | 大多数模型都能跑 | 需要模型/API 支持 tool calling |

---

## 24. tools 层：BaseTool

文件：

```text
src/hello_agents/tools/base.py
```

核心类：

```python
class BaseTool(ABC):
```

所有工具都继承它。

它要求每个工具都有：

```text
name
description
parameters
run(arguments)
```

其中：

```python
@abstractmethod
def run(self, arguments: Dict[str, Any]) -> ToolResult:
```

强制子类必须实现。

---

## 25. tools 层：ToolParameter

```python
@dataclass
class ToolParameter:
    name: str
    type: str
    description: str
    required: bool = True
```

它用于描述工具参数。

例如搜索工具有参数：

```python
ToolParameter(
    name="query",
    type="string",
    description="搜索关键词或问题，例如：ReAct 是什么。",
    required=True,
)
```

意思是：

```text
这个工具需要一个参数，参数名叫 query，类型是 string，必填。
```

计算器工具则是：

```python
ToolParameter(
    name="expression",
    type="string",
    description="需要计算的数学表达式，例如：2 * 5。",
    required=True,
)
```

所以：

```text
搜索工具的参数叫 query
计算器工具的参数叫 expression
```

参数名要和工具内部读取的名字保持一致。

---

## 26. tools 层：ToolResult

```python
@dataclass
class ToolResult:
    content: str
    success: bool = True
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
```

它是工具统一返回结果。

以前工具直接返回字符串：

```python
return "10"
```

现在统一返回：

```python
ToolResult(
    content="10",
    success=True,
    error=None,
)
```

如果失败：

```python
ToolResult(
    content="计算失败：invalid syntax",
    success=False,
    error="invalid syntax",
)
```

这样 Agent 可以判断：

```python
if result.success:
    ...
else:
    ...
```

---

## 27. @dataclass 的作用

`@dataclass` 用于快速定义数据类。

比如：

```python
@dataclass
class ToolResult:
    content: str
    success: bool = True
```

Python 会自动生成初始化方法。

所以可以直接写：

```python
result = ToolResult(content="10", success=True)
```

不用自己手写：

```python
def __init__(self, content, success=True):
    self.content = content
    self.success = success
```

在本章中，`ToolParameter`、`ToolResult`、`ToolChainStep` 等都适合用 `@dataclass`。

---

## 28. BaseTool 的 super().__init__()

在子类中经常看到：

```python
super().__init__(
    name="calculator",
    description="计算简单数学表达式。",
    parameters=[...],
)
```

意思是：

```text
调用父类 BaseTool 的 __init__，初始化公共字段。
```

父类 `BaseTool` 中有：

```python
self.name = name
self.description = description
self.parameters = parameters or []
```

所以子类调用 `super().__init__()` 后，就拥有了这些公共属性。

这样做的好处是：

```text
父类负责公共初始化
子类只负责自己的特殊逻辑
```

---

## 29. tools 层：FunctionTool

```python
class FunctionTool(BaseTool):
```

它可以把普通 Python 函数包装成工具。

例如：

```python
def add(a: int, b: int):
    return a + b
```

可以包装成：

```python
FunctionTool(
    name="add",
    description="计算两个数之和",
    parameters=[...],
    func=add,
)
```

然后统一通过：

```python
tool.run(arguments)
```

执行。

这让普通函数可以接入 HelloAgents 工具系统。

---

## 30. tools 层：ToolRegistry

文件：

```text
src/hello_agents/tools/registry.py
```

核心类：

```python
class ToolRegistry:
```

它负责：

```text
注册工具
删除工具
查找工具
执行工具
渲染工具描述
导出 function calling schema
```

常用方法：

```python
register(tool)
get(name)
has_tool(name)
list_tool_names()
run_tool(name, arguments)
run_tool_from_text(name, text)
render_tool_descriptions()
to_openai_tool_schemas()
```

---

## 31. ToolRegistry 的作用

以前 ReActAgent 可能直接保存：

```python
tools = {
    "calculator": calculator,
    "search_knowledge": search_knowledge,
}
```

现在变成：

```python
registry = ToolRegistry()
registry.register(CalculatorTool())
registry.register(KnowledgeSearchTool())
```

然后 Agent 调用：

```python
self.tool_registry.run_tool_from_text(
    name="calculator",
    text="2 * 5",
)
```

这样 Agent 不关心工具内部怎么实现，只通过统一接口调用。

这就是解耦。

---

## 32. tools 层：CalculatorTool

文件：

```text
src/hello_agents/tools/builtin/calculator.py
```

它是内置计算器工具。

定义：

```python
class CalculatorTool(BaseTool):
```

参数：

```python
expression
```

执行：

```python
CalculatorTool().run({"expression": "2 * 5"})
```

返回：

```python
ToolResult(content="10", success=True)
```

它没有直接使用 `eval()`，而是用 `ast.parse()` 解析数学表达式，并只允许安全的数学操作。

这样可以避免执行危险代码。

---

## 33. tools 层：KnowledgeSearchTool

文件：

```text
src/hello_agents/tools/builtin/search.py
```

它是内置 mock 知识搜索工具。

参数：

```python
query
```

执行：

```python
KnowledgeSearchTool().run({"query": "ReAct 是什么"})
```

返回本地知识库中匹配的内容。

它现在不是真实搜索 API，而是本地 mock 工具。

重点是：

```text
工具接口已经正式框架化。
以后可以替换成 Web Search、RAG Retriever、数据库查询。
```

---

## 34. tools 层：ToolChain

文件：

```text
src/hello_agents/tools/chain.py
```

`ToolChain` 用于顺序执行多个工具。

例如：

```python
chain = ToolChain(registry)

chain.add_step(
    tool_name="search_knowledge",
    arguments={"query": "LangGraph 是什么"},
)

chain.add_step(
    tool_name="calculator",
    arguments={"expression": "3 * 4"},
)

result = chain.run()
```

它和 ReAct 的区别是：

```text
ReAct：LLM 动态决定下一步调用哪个工具
ToolChain：开发者提前写好工具执行顺序
```

适合固定流程任务。

---

## 35. tools 层：AsyncToolExecutor

文件：

```text
src/hello_agents/tools/async_executor.py
```

它用于异步并发执行工具。

核心方法：

```python
async def run_tool(...)
async def run_many(...)
```

其中：

```python
await asyncio.to_thread(
    self.registry.run_tool,
    name,
    arguments,
)
```

表示：

```text
把普通同步工具函数放到单独线程中执行，并等待结果。
```

`run_many()` 使用：

```python
await asyncio.gather(*tasks)
```

表示并发执行多个工具任务。

适合：

```text
Web Search
数据库查询
API 调用
多个 RAG 检索任务
```

---

## 36. async / await 基础理解

`async def` 定义异步函数。

`await` 表示等待异步任务完成。

例如：

```python
async def run_tool(...):
    result = await asyncio.to_thread(...)
    return result
```

普通函数是按顺序阻塞执行。

异步函数可以在等待慢任务时让其他任务继续执行。

如果三个工具都需要 3 秒：

```text
同步执行：约 9 秒
异步并发：约 3 秒
```

---

## 37. Function Calling 工具 schema

每个工具都可以导出 OpenAI-compatible tool schema：

```python
tool.to_openai_tool_schema()
```

格式类似：

```python
{
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "计算简单数学表达式",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "需要计算的数学表达式"
                }
            },
            "required": ["expression"]
        }
    }
}
```

FunctionCallAgent 会把这些 schema 传给模型，让模型原生生成结构化工具调用。

---

## 38. __init__.py 的作用

本章有多个 `__init__.py`。

例如：

```text
src/hello_agents/tools/__init__.py
```

里面写：

```python
from src.hello_agents.tools.base import BaseTool, ToolParameter, ToolResult
from src.hello_agents.tools.registry import ToolRegistry
from src.hello_agents.tools.builtin import CalculatorTool, KnowledgeSearchTool
```

这样外部就可以简洁导入：

```python
from src.hello_agents.tools import ToolRegistry, CalculatorTool
```

而不必写：

```python
from src.hello_agents.tools.registry import ToolRegistry
from src.hello_agents.tools.builtin.calculator import CalculatorTool
```

所以 `__init__.py` 的作用是：

```text
把一个文件夹变成 Python package，并统一管理对外暴露的接口。
```

---

## 39. Demo：core framework

文件：

```text
chapters/chapter07_build_framework/demo_core_framework.py
```

运行：

```powershell
python chapters/chapter07_build_framework/demo_core_framework.py
```

测试内容：

```text
LLMConfig
Message
HelloAgentsLLM
```

主要验证 core 层能否正常调用模型。

---

## 40. Demo：agent patterns

文件：

```text
chapters/chapter07_build_framework/demo_agent_patterns.py
```

运行 SimpleAgent：

```powershell
python chapters/chapter07_build_framework/demo_agent_patterns.py simple
```

运行 ReflectionAgent：

```powershell
python chapters/chapter07_build_framework/demo_agent_patterns.py reflection
```

运行 PlanAndSolveAgent：

```powershell
python chapters/chapter07_build_framework/demo_agent_patterns.py plan
```

运行 ReActAgent：

```powershell
python chapters/chapter07_build_framework/demo_agent_patterns.py react
```

参数读取代码：

```python
mode = sys.argv[1] if len(sys.argv) > 1 else "simple"
```

意思是：

```text
如果命令行传了参数，就用参数作为 mode。
如果没有传参数，默认 mode="simple"。
```

---

## 41. Demo：tool system

文件：

```text
chapters/chapter07_build_framework/demo_tool_system.py
```

测试 ToolRegistry：

```powershell
python chapters/chapter07_build_framework/demo_tool_system.py registry
```

测试 ToolChain：

```powershell
python chapters/chapter07_build_framework/demo_tool_system.py chain
```

测试 AsyncToolExecutor：

```powershell
python chapters/chapter07_build_framework/demo_tool_system.py async
```

测试 ReActAgent + ToolRegistry：

```powershell
python chapters/chapter07_build_framework/demo_tool_system.py react
```

---

## 42. Demo：FunctionCallAgent

文件：

```text
chapters/chapter07_build_framework/demo_function_call_agent.py
```

运行：

```powershell
python chapters/chapter07_build_framework/demo_function_call_agent.py
```

如果模型/API 支持原生 tool calling，会看到模型返回 tool_calls，然后框架执行工具。

如果你的模型接口不支持 tool calling，可能会报错。这种情况下继续使用：

```text
ReActAgent + ToolRegistry
```

即可。

---

## 43. 本章和 Chapter 1 的关系

Chapter 1 是最小 Agent Loop：

```text
LLM decides action
    ↓
Tool execution
    ↓
Observation
    ↓
LLM decides next action
```

Chapter 7 把它框架化成：

```text
Agent
LLM
Message
ToolRegistry
ToolResult
```

第一章是原理，本章是工程抽象。

---

## 44. 本章和 Chapter 4 的关系

Chapter 4 学了三种范式：

```text
ReAct
Plan-and-Solve
Reflection
```

Chapter 7 把它们实现成类：

```text
ReActAgent
PlanAndSolveAgent
ReflectionAgent
```

也就是说：

```text
Chapter 4：学设计模式
Chapter 7：把设计模式变成框架组件
```

---

## 45. 本章和 Chapter 6 的关系

Chapter 6 学了 LangGraph。

LangGraph 是成熟框架：

```text
State
Node
Edge
Conditional Edge
```

Chapter 7 是自建框架：

```text
Message
Agent
LLM
Tool
ToolRegistry
```

两者关系是：

```text
Chapter 6：学习如何使用成熟框架
Chapter 7：理解框架内部可能怎么设计
```

自建框架不一定要替代 LangGraph，它的主要价值是帮助理解底层原理。

---

## 46. 本章和你之前 Paper RAG / LangGraph 项目的关系

你之前的 Paper RAG / LangGraph 项目里有很多组件：

```text
router
retriever
reranker
generator
evaluator
report_exporter
```

从 Chapter 7 的角度看：

```text
retriever 可以封装成 Tool
reranker 可以封装成 Tool
generator 可以封装成 Agent
evaluator 可以封装成 Reflection / Judge Agent
整个 workflow 可以由 LangGraph 管理
```

也就是说，本章的自研框架让你理解：

```text
一个 RAG / Agent 项目里的工具、状态、模型调用、Agent 类应该如何抽象。
```

---

## 47. 本章常见问题

### 47.1 自己写框架有必要吗？

学习阶段有必要。

生产项目中不一定要自己从零写完整框架。

本章的意义是：

```text
通过造轮子理解轮子内部结构。
```

---

### 47.2 ReActAgent 和 FunctionCallAgent 哪个更好？

没有绝对更好。

```text
ReActAgent：
    兼容性更强，大多数模型都能跑。
    但需要文本 parser。

FunctionCallAgent：
    工程上更稳定。
    但依赖模型/API 支持 tool calling。
```

学习阶段两个都应该理解。

---

### 47.3 为什么工具返回 ToolResult 而不是字符串？

因为真实工具可能成功，也可能失败。

`ToolResult` 可以表示：

```text
content：返回给 Agent 的内容
success：是否成功
error：错误信息
metadata：额外结构化信息
```

这比单纯字符串更工程化。

---

### 47.4 为什么需要 ToolRegistry？

因为 Agent 不应该直接管理一堆函数。

`ToolRegistry` 负责：

```text
工具注册
工具查找
工具执行
工具描述渲染
工具 schema 导出
```

Agent 只需要调用 registry。

---

### 47.5 为什么需要 Message，而不是直接用 dict？

因为 Message 可以统一管理：

```text
role
content
timestamp
metadata
tool_calls
tool_call_id
```

它比裸 dict 更可控，更适合框架扩展。

---

## 48. 本章学习重点

本章最重要的 8 个结论：

### 结论 1：Agent 框架是对重复结构的抽象

不是每次都重写 Agent Loop，而是抽象出统一组件。

---

### 结论 2：core 层负责框架基础设施

包括：

```text
Message
Config
LLM
Agent
Exceptions
```

---

### 结论 3：agents 层负责不同范式

包括：

```text
SimpleAgent
ReActAgent
ReflectionAgent
PlanAndSolveAgent
FunctionCallAgent
```

---

### 结论 4：tools 层负责工具系统

包括：

```text
BaseTool
ToolResult
ToolParameter
ToolRegistry
CalculatorTool
KnowledgeSearchTool
ToolChain
AsyncToolExecutor
```

---

### 结论 5：ReAct 是文本工具调用

ReActAgent 通过文本格式：

```text
Action:
Action Input:
```

来选择工具。

---

### 结论 6：FunctionCallAgent 是结构化工具调用

FunctionCallAgent 通过模型原生 tool_calls 获取工具名和参数。

---

### 结论 7：ToolRegistry 是 Agent 和工具之间的解耦层

Agent 不需要知道工具怎么实现，只需要通过 registry 调用。

---

### 结论 8：框架不是为了复杂而复杂

框架的价值是：

```text
统一接口
减少重复
方便扩展
方便调试
提高稳定性
```

---

## 49. 本章总结

本章可以用一句话总结：

```text
Chapter 7 把前面学过的 Agent Loop、LLM 调用、Agent 范式和工具调用，系统抽象成一个小型 HelloAgents 框架。
```

最终形成三层结构：

```text
core 层：
    Message / Config / LLM / Agent

agents 层：
    SimpleAgent / ReActAgent / ReflectionAgent / PlanAndSolveAgent / FunctionCallAgent

tools 层：
    BaseTool / ToolRegistry / Builtin Tools / ToolChain / AsyncToolExecutor
```

通过本章，我们已经不只是会写一个 Agent demo，而是理解了：

```text
一个 Agent 框架内部应该有哪些核心模块，
每个模块负责什么，
这些模块如何协作完成任务。
```

这为后续学习 Memory、RAG、上下文工程、评估和 DeepResearch Agent 打下了基础。