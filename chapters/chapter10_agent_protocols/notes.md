# Chapter 10：智能体通信协议

## 0. 本章目标

Chapter 10 的主题是：

```text
智能体通信协议 Agent Communication Protocols
```

前面几章我们已经完成了：

```text
Chapter 7：
    自研 Agent 框架
    ToolRegistry
    ReActAgent
    FunctionCallAgent

Chapter 8：
    MemoryTool
    RAGTool
    PaperRAGTool
    PaperResearchAgentApp

Chapter 9：
    ContextBuilder
    NoteTool
    TerminalTool
    Persistent Memory
    ConversationSummarizer
    ContextDebugger
```

到了 Chapter 10，重点不再只是：

```text
一个 Agent 怎么调用工具
```

而是进一步学习：

```text
Agent 怎么和工具通信？
Agent 怎么和另一个 Agent 通信？
Agent 怎么在 Agent 网络中发现合适的 Agent？
```

本章核心包括三类协议思想：

```text
MCP：
    Agent 与工具、资源、Prompt 之间的标准化通信。

A2A：
    Agent 与 Agent 之间的点对点通信。

ANP：
    Agent 网络中的发现、路由和连接。
```

---

## 1. 本章最终新增能力

本章我们在 `PaperResearchAgentApp` 中加入了三类通信协议雏形：

```text
MCPTool
A2ATool
ANPTool
```

最终工具系统变成：

```text
PaperResearchAgentApp
    ↓
ToolRegistry
    ├── paper_rag
    ├── memory
    ├── note
    ├── terminal
    ├── search_knowledge
    ├── calculator
    ├── mcp
    ├── a2a
    └── anp
```

三类协议的关系：

```text
MCP：
    找工具、资源、Prompt。

A2A：
    找已知 Agent 直接通信。

ANP：
    不知道找谁时，先发现，再路由。
```

---

## 2. 本章文件结构

本章新增了：

```text
src/hello_agents/protocols/
│
├── __init__.py
├── common.py
│
├── a2a/
│   ├── __init__.py
│   └── local.py
│
├── mcp/
│   ├── __init__.py
│   └── local.py
│
└── anp/
    ├── __init__.py
    └── local.py
```

新增工具：

```text
src/hello_agents/tools/builtin/
│
├── a2a_tool.py
├── mcp_tool.py
└── anp_tool.py
```

更新：

```text
src/hello_agents/tools/builtin/__init__.py
src/hello_agents/tools/__init__.py
src/hello_agents/applications/paper_research_agent.py
```

最终运行入口仍然是：

```powershell
python scripts/run_paper_research_agent.py
```

---

## 3. 为什么需要通信协议？

在简单 Agent 项目里，通常是：

```text
Agent
  ↓
ToolRegistry
  ↓
Tool
```

这已经可以完成很多任务。

但是复杂 Agent 系统会遇到新问题：

```text
1. 工具越来越多，接口不统一。
2. 有些能力不是工具，而是外部资源或 Prompt。
3. 有些任务适合交给另一个 Agent。
4. 主 Agent 不一定知道该找哪个 Agent。
5. 多个 Agent 之间需要发现、协作、路由。
```

所以通信协议的作用是：

```text
把 Agent、工具、资源、Prompt、其他 Agent 之间的交互标准化。
```

---

## 4. 三类协议的定位

| 协议 | 主要解决什么 | 本章实现 |
|---|---|---|
| MCP | Agent 与工具、资源、Prompt 通信 | `LocalMCPServer` + `MCPTool` |
| A2A | Agent 与已知 Agent 点对点通信 | `LocalA2ANetwork` + `A2ATool` |
| ANP | Agent 网络中的发现与路由 | `LocalANPDirectory` + `ANPTool` |

一句话区分：

```text
MCP：
    Agent 如何标准化访问工具和资源？

A2A：
    Agent 如何给另一个已知 Agent 发消息？

ANP：
    Agent 如何发现应该找哪个 Agent？
```

---

## 5. common.py：公共协议对象

文件：

```text
src/hello_agents/protocols/common.py
```

本文件定义了三类协议都会用到的基础对象：

```text
AgentSkill
AgentCard
AgentMessage
AgentResponse
```

---

## 6. AgentSkill

`AgentSkill` 表示一个 Agent 暴露出来的能力。

核心字段：

```python
@dataclass
class AgentSkill:
    name: str
    description: str
    input_format: str = "text"
    output_format: str = "text"
```

例如：

```python
AgentSkill(
    name="paper_question_answering",
    description="Answer questions based on the paper RAG library.",
)
```

这说明某个 Agent 具备“论文问答”能力。

---

## 7. AgentCard

`AgentCard` 是 Agent 的公开说明书。

核心字段：

```python
@dataclass
class AgentCard:
    agent_id: str
    name: str
    description: str
    skills: List[AgentSkill]
    metadata: Dict[str, Any]
```

它告诉其他 Agent：

```text
我是谁？
我能做什么？
我的技能是什么？
我的输入输出格式是什么？
```

例如：

```text
agent_id: paper_rag_specialist
name: Paper RAG Specialist
description: A specialist agent that answers questions using the paper library.
skills:
    paper_question_answering
    paper_method_summary
```

`AgentCard` 是 A2A 和 ANP 的基础。

---

## 8. AgentMessage

`AgentMessage` 表示一个 Agent 发给另一个 Agent 的消息。

核心字段：

```python
@dataclass
class AgentMessage:
    content: str
    sender_agent_id: str
    target_agent_id: str
    task_type: str = "general"
    metadata: Dict[str, Any] = field(default_factory=dict)
```

它比普通字符串更工程化，因为它包含：

```text
消息内容
发送者
接收者
任务类型
额外 metadata
消息 id
创建时间
```

---

## 9. AgentResponse

`AgentResponse` 表示目标 Agent 返回的结果。

核心字段：

```python
@dataclass
class AgentResponse:
    content: str
    source_agent_id: str
    target_agent_id: str
    success: bool = True
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
```

它类似 `ToolResult`，但是面向 Agent-to-Agent 通信。

---

# Part I：A2A

## 10. A2A 是什么？

A2A 是 Agent-to-Agent。

它解决的问题是：

```text
一个 Agent 如何向另一个已知 Agent 发送任务？
```

关键点是：

```text
目标 Agent 是已知的。
```

例如：

```text
主 Agent 知道有一个 paper_rag_specialist。
主 Agent 直接把论文问题发给它。
paper_rag_specialist 返回答案。
```

链路：

```text
main_agent
  ↓
A2ATool
  ↓
LocalA2ANetwork
  ↓
paper_rag_specialist
  ↓
AgentResponse
```

---

## 11. A2A 文件结构

```text
src/hello_agents/protocols/a2a/
├── __init__.py
└── local.py
```

工具：

```text
src/hello_agents/tools/builtin/a2a_tool.py
```

---

## 12. LocalA2AAgent

文件：

```text
src/hello_agents/protocols/a2a/local.py
```

`LocalA2AAgent` 表示一个本地可调用的 Agent 服务。

核心结构：

```python
class LocalA2AAgent:
    def __init__(self, card: AgentCard, handler: AgentHandler):
        self.card = card
        self.handler = handler
```

它包含：

```text
AgentCard：
    说明这个 Agent 能做什么。

handler：
    真正处理消息的函数。
```

---

## 13. LocalA2ANetwork

`LocalA2ANetwork` 是本地 A2A 网络。

它负责：

```text
注册 Agent
列出 AgentCard
根据 Agent ID 获取 AgentCard
根据关键词查找 Agent
向目标 Agent 发送消息
```

核心方法：

```python
register_agent(card, handler)
list_cards()
get_card(agent_id)
find_agents(query)
send_message(sender_agent_id, target_agent_id, content, task_type, metadata)
```

---

## 14. A2A 中注册的专业 Agent

在 `PaperResearchAgentApp` 中，我们注册了三个专业 Agent：

```text
paper_rag_specialist
memory_specialist
note_specialist
```

---

## 15. paper_rag_specialist

它的职责是：

```text
基于用户之前的 EngineeredRAG 论文库回答问题。
```

内部处理逻辑是：

```text
收到 AgentMessage
  ↓
调用 paper_rag 工具
  ↓
paper_rag 调用旧项目 EngineeredRAG
  ↓
返回论文库问答结果
```

适合任务：

```text
论文方法总结
论文内容问答
AI-generated text detection 文献总结
DetectGPT / AdaDetectGPT 等论文问题
```

---

## 16. memory_specialist

它的职责是：

```text
查询用户长期记忆、偏好、学习进度。
```

内部处理逻辑是：

```text
收到 AgentMessage
  ↓
调用 memory 工具
  ↓
搜索 semantic memory
  ↓
返回相关记忆
```

适合任务：

```text
用户喜欢什么讲解方式？
用户学到哪一章了？
用户之前说过什么偏好？
```

---

## 17. note_specialist

它的职责是：

```text
查询持久化 Markdown 笔记。
```

内部处理逻辑是：

```text
收到 AgentMessage
  ↓
调用 note 工具
  ↓
搜索 workspace/notes
  ↓
返回相关笔记
```

适合任务：

```text
搜索 DetectGPT 笔记
查找之前保存的研究总结
查询项目笔记
```

---

## 18. A2ATool

文件：

```text
src/hello_agents/tools/builtin/a2a_tool.py
```

`A2ATool` 把 A2A 网络暴露给主 ReActAgent。

支持 action：

```text
list_agents
get_agent_card
find_agents
send_message
```

---

## 19. A2ATool 调用示例

查看所有可通信 Agent：

```text
Action: a2a
Action Input: {"action": "list_agents"}
```

向论文专家 Agent 发任务：

```text
Action: a2a
Action Input: {
  "action": "send_message",
  "target_agent_id": "paper_rag_specialist",
  "message": "请总结论文库中 AI-generated text detection 的主要方法。",
  "task_type": "paper_qa"
}
```

向记忆专家 Agent 发任务：

```text
Action: a2a
Action Input: {
  "action": "send_message",
  "target_agent_id": "memory_specialist",
  "message": "用户学习偏好是什么？",
  "task_type": "memory_search"
}
```

在 `paper_research_agent.py` 的 `f"""..."""` system prompt 中写 JSON 示例时，需要把 `{}` 写成 `{{}}`，否则会触发 f-string 格式化错误。

---

## 20. A2A 的使用方式

CLI 中可以输入：

```text
/agents
```

查看当前可通过 A2A 调用的专业 Agent。

也可以直接问：

```text
请通过 A2A 调用论文专家 Agent，总结论文库中 AI-generated text detection 的主要方法。
```

理想执行链路：

```text
主 Agent
  ↓
Action: a2a
  ↓
target_agent_id=paper_rag_specialist
  ↓
paper_rag_specialist 调用 paper_rag
  ↓
返回结果
  ↓
主 Agent 综合回答
```

---

# Part II：MCP

## 21. MCP 是什么？

MCP 关注的是：

```text
Agent 如何标准化访问工具、资源和 Prompt。
```

它和 ToolRegistry 不同。

```text
ToolRegistry：
    当前 Agent 内部直接管理工具。

MCP：
    把工具、资源、Prompt 暴露成一个标准服务。
    Agent 通过协议访问。
```

MCP 的核心对象包括：

```text
Tools
Resources
Prompts
```

---

## 22. MCP 文件结构

```text
src/hello_agents/protocols/mcp/
├── __init__.py
└── local.py
```

工具：

```text
src/hello_agents/tools/builtin/mcp_tool.py
```

---

## 23. MCPResource

文件：

```text
src/hello_agents/protocols/mcp/local.py
```

`MCPResource` 表示一个可读取资源。

核心字段：

```python
@dataclass
class MCPResource:
    uri: str
    name: str
    description: str
    content: str
    mime_type: str = "text/plain"
    metadata: Dict[str, Any] = field(default_factory=dict)
```

资源可以是：

```text
项目摘要
运行配置
文件内容
数据库 schema
Paper RAG 配置
Workspace 信息
```

---

## 24. MCPPrompt

`MCPPrompt` 表示一个 Prompt 模板。

核心字段：

```python
@dataclass
class MCPPrompt:
    name: str
    description: str
    template: str
    metadata: Dict[str, Any] = field(default_factory=dict)
```

Prompt 模板可以被 Agent 按需获取。

例如：

```text
paper_review_prompt
method_summary_prompt
```

---

## 25. LocalMCPServer

`LocalMCPServer` 是本地 MCP 风格服务端。

它负责：

```text
注册工具
列出工具
调用工具

注册资源
列出资源
读取资源

注册 Prompt
列出 Prompt
获取 Prompt

记录工具调用历史
```

核心方法：

```python
register_tool(tool)
list_tools()
call_tool(tool_name, arguments)

register_resource(resource)
register_resource_provider(uri, provider)
list_resources()
read_resource(uri)

register_prompt(prompt)
list_prompts()
get_prompt(name)

get_call_history_text(limit)
```

---

## 26. LocalMCPClient

`LocalMCPClient` 是 MCP 客户端。

它和 `LocalMCPServer` 在同一进程里通信。

真实 MCP 可能是外部服务，而我们这里是教学版本地实现。

客户端方法：

```python
list_tools()
call_tool(tool_name, arguments)
list_resources()
read_resource(uri)
list_prompts()
get_prompt(name)
get_call_history_text(limit)
```

---

## 27. MCPTool

文件：

```text
src/hello_agents/tools/builtin/mcp_tool.py
```

`MCPTool` 把 MCP Client 暴露给主 ReActAgent。

支持 action：

```text
list_tools
call_tool
list_resources
read_resource
list_prompts
get_prompt
history
```

---

## 28. MCP 暴露的工具

在我们的 `PaperResearchAgentApp` 中，MCP server 暴露了部分工具：

```text
calculator
search_knowledge
note
terminal
```

我们故意没有暴露：

```text
paper_rag
a2a
mcp
anp
```

原因是：

```text
避免递归调用和复杂循环。
```

例如，如果 MCP 暴露了 MCPTool 自己，就可能出现：

```text
Agent → MCPTool → MCPTool → MCPTool ...
```

---

## 29. MCP 暴露的资源

当前 MCP server 暴露了：

```text
hello_agents://project/summary
hello_agents://runtime/workspace_info
hello_agents://paper_rag/config
```

### project_summary

说明当前 HelloAgents 项目整体情况。

### workspace_info

动态读取：

```text
HELLO_AGENTS_WORKSPACE
HELLO_AGENTS_TERMINAL_ROOT
PAPER_RAG_PROJECT_ROOT
current_cwd
```

### paper_rag_config

动态读取：

```text
PAPER_RAG_PROJECT_ROOT
PAPER_RAG_ENGINE_RELATIVE_PATH
PAPER_RAG_ENGINE_CLASS
```

---

## 30. MCP 暴露的 Prompt

当前 MCP server 暴露了两个 Prompt：

```text
paper_review_prompt
method_summary_prompt
```

### paper_review_prompt

适合基于论文片段做论文阅读总结：

```text
Problem
Related Work
Method
Experiments
Limitations
```

### method_summary_prompt

适合跨论文比较方法：

```text
核心思想
信息来源
是否需要训练数据
是否有统计保证
方法区别与联系
```

---

## 31. MCPTool 调用示例

列出 MCP 工具：

```text
Action: mcp
Action Input: {"action": "list_tools"}
```

列出 MCP 资源：

```text
Action: mcp
Action Input: {"action": "list_resources"}
```

读取 Paper RAG 配置：

```text
Action: mcp
Action Input: {
  "action": "read_resource",
  "uri": "hello_agents://paper_rag/config"
}
```

获取方法总结 Prompt：

```text
Action: mcp
Action Input: {
  "action": "get_prompt",
  "prompt_name": "method_summary_prompt"
}
```

通过 MCP 调用 calculator：

```text
Action: mcp
Action Input: {
  "action": "call_tool",
  "tool_name": "calculator",
  "arguments": {"expression": "2 * 5"}
}
```

---

## 32. MCP 的使用方式

CLI 中输入：

```text
/mcp
```

可以查看 MCP 暴露的工具、资源和 Prompt。

也可以问：

```text
请通过 MCP 查看当前 Paper RAG 的配置。
```

理想工具调用：

```text
Action: mcp
Action Input: {"action": "read_resource", "uri": "hello_agents://paper_rag/config"}
```

---

# Part III：ANP

## 33. ANP 是什么？

ANP 关注的是：

```text
Agent 网络中的发现和路由。
```

A2A 假设你已经知道目标 Agent 是谁：

```text
发给 paper_rag_specialist。
```

ANP 解决的是：

```text
我不知道该找谁。
请根据任务自动发现合适的 Agent。
```

所以 ANP 的核心流程是：

```text
任务
  ↓
Agent Directory
  ↓
发现候选 Agent
  ↓
路由到最合适的 Agent
  ↓
通过 A2A 发送任务
```

---

## 34. ANP 文件结构

```text
src/hello_agents/protocols/anp/
├── __init__.py
└── local.py
```

工具：

```text
src/hello_agents/tools/builtin/anp_tool.py
```

---

## 35. ANPAgentRecord

文件：

```text
src/hello_agents/protocols/anp/local.py
```

`ANPAgentRecord` 是 Agent 在 ANP 目录中的记录。

它包含：

```python
@dataclass
class ANPAgentRecord:
    card: AgentCard
    endpoint_type: str = "local_a2a"
    endpoint_id: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
```

它比 `AgentCard` 多了：

```text
endpoint_type
endpoint_id
tags
metadata
registered_at
```

`AgentCard` 说明能力。

`ANPAgentRecord` 说明：

```text
这个 Agent 如何被网络发现和路由。
```

---

## 36. LocalANPDirectory

`LocalANPDirectory` 是本地 Agent 目录服务。

它负责：

```text
注册 Agent record
列出 Agent record
根据 agent_id 获取 record
根据 query 发现 Agent
根据任务 route 到最合适 Agent
```

核心方法：

```python
register_record(record)
register_card(card, endpoint_type, endpoint_id, tags, metadata)
list_records()
get_record(agent_id)
discover(query, required_skill, limit)
route(task, required_skill)
```

---

## 37. ANP 的发现机制

当前实现是轻量关键词打分。

它会综合匹配：

```text
agent_id
agent name
description
skills
tags
metadata
```

还加入了一些任务启发式：

```text
paper / 论文 / rag / detectgpt
    倾向 paper_rag_specialist

memory / 记忆 / 偏好 / 进度
    倾向 memory_specialist

note / 笔记 / 总结 / 记录
    倾向 note_specialist
```

这不是高级语义路由，但足够说明 ANP 的核心思想。

后续可以升级成：

```text
embedding-based routing
LLM router
hybrid routing
multi-hop routing
```

---

## 38. LocalANPRouter

`LocalANPRouter` 负责：

```text
先用 LocalANPDirectory 路由
再用 LocalA2ANetwork 发送任务
```

核心方法：

```python
send_task(
    sender_agent_id,
    task,
    target_agent_id=None,
    required_skill=None,
    task_type="general",
    metadata=None,
)
```

如果提供了 `target_agent_id`：

```text
直接发给指定 Agent。
```

如果没提供：

```text
先自动路由，再发送。
```

---

## 39. ANPTool

文件：

```text
src/hello_agents/tools/builtin/anp_tool.py
```

`ANPTool` 把 ANP 发现和路由能力暴露给主 Agent。

支持 action：

```text
list_agents
discover_agents
route_task
send_task
```

---

## 40. ANPTool 调用示例

列出 Agent 网络：

```text
Action: anp
Action Input: {"action": "list_agents"}
```

发现合适 Agent：

```text
Action: anp
Action Input: {
  "action": "discover_agents",
  "query": "AI-generated text detection papers",
  "required_skill": "paper_question_answering",
  "limit": 3
}
```

只做路由，不发送任务：

```text
Action: anp
Action Input: {
  "action": "route_task",
  "task": "请总结论文库中 AI-generated text detection 的主要方法。",
  "required_skill": "paper_question_answering"
}
```

自动路由并发送：

```text
Action: anp
Action Input: {
  "action": "send_task",
  "task": "请总结论文库中 AI-generated text detection 的主要方法。",
  "required_skill": "paper_question_answering",
  "task_type": "paper_qa"
}
```

---

## 41. ANP 的使用方式

CLI 中输入：

```text
/anp
```

可以查看 ANP 目录中的 Agent 网络。

也可以直接问：

```text
请通过 ANP 自动找一个合适的 Agent，总结论文库中 AI-generated text detection 的主要方法。
```

理想链路：

```text
主 Agent
  ↓
Action: anp
  ↓
ANP Directory 自动发现 paper_rag_specialist
  ↓
ANP Router 通过 A2A 发送任务
  ↓
paper_rag_specialist 调用 paper_rag
  ↓
返回结果
  ↓
主 Agent 综合回答
```

---

# Part IV：PaperResearchAgentApp 中的集成

## 42. 当前应用的协议结构

最终 `PaperResearchAgentApp` 中，协议层结构是：

```text
PaperResearchAgentApp
  ↓
ToolRegistry
  ├── paper_rag
  ├── memory
  ├── note
  ├── terminal
  ├── search_knowledge
  ├── calculator
  ├── a2a
  ├── mcp
  └── anp
```

其中：

```text
a2a：
    管理本地专业 Agent 通信。

mcp：
    管理工具、资源、Prompt 的标准化访问。

anp：
    管理 Agent 发现和任务路由。
```

---

## 43. 当前 A2A 网络

当前 A2A 网络中有：

```text
paper_rag_specialist
memory_specialist
note_specialist
```

主 Agent 可以直接向它们发送消息。

---

## 44. 当前 MCP Server

当前 MCP server 暴露：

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

---

## 45. 当前 ANP Directory

当前 ANP 目录基于 A2A 网络自动构建。

每个 Agent 增加了 tags 和 metadata：

```text
paper_rag_specialist:
    tags: paper, rag, research, literature, 论文, 论文库, AI-generated text detection

memory_specialist:
    tags: memory, preference, learning progress, 用户偏好, 学习进度, 记忆

note_specialist:
    tags: note, markdown, research notes, 笔记, 总结, 记录
```

这些 tags 用于发现和路由。

---

## 46. 当前 CLI 命令

本章新增了：

```text
/agents
    查看 A2A 可通信 Agent。

/mcp
    查看 MCP 暴露的工具、资源和 Prompt。

/anp
    查看 ANP 目录中的 Agent 网络。
```

结合前面章节，当前 CLI 命令包括：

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
/exit
```

---

## 47. 推荐测试问题

启动：

```powershell
python scripts/run_paper_research_agent.py
```

### 测试 A2A

```text
/agents
```

```text
请通过 A2A 调用论文专家 Agent，总结论文库中 AI-generated text detection 的主要方法。
```

### 测试 MCP

```text
/mcp
```

```text
请通过 MCP 查看当前 Paper RAG 的配置。
```

```text
请通过 MCP 获取 method_summary_prompt，并解释它适合什么任务。
```

```text
请通过 MCP 调用 calculator，计算 12 * 8。
```

### 测试 ANP

```text
/anp
```

```text
请通过 ANP 自动找一个合适的 Agent，总结论文库中 AI-generated text detection 的主要方法。
```

```text
请通过 ANP 自动找合适的 Agent，查询我的学习偏好。
```

```text
请通过 ANP 自动找合适的 Agent，搜索我的 DetectGPT 相关笔记。
```

---

# Part V：和前面章节的关系

## 48. 和 Chapter 7 的关系

Chapter 7 是：

```text
一个 Agent 如何调用工具？
```

Chapter 10 是：

```text
Agent 如何通过协议访问工具、资源、Prompt 和其他 Agent？
```

Chapter 7 的核心是：

```text
ToolRegistry
BaseTool
ReActAgent
```

Chapter 10 在此基础上增加：

```text
A2ATool
MCPTool
ANPTool
```

---

## 49. 和 Chapter 8 的关系

Chapter 8 实现了：

```text
MemoryTool
RAGTool
PaperRAGTool
```

Chapter 10 让这些能力可以被封装成：

```text
专业 Agent
MCP Tool
Agent Network Record
```

例如：

```text
PaperRAGTool
  ↓
paper_rag_specialist
  ↓
A2A / ANP 可调用
```

---

## 50. 和 Chapter 9 的关系

Chapter 9 解决的是：

```text
如何组织上下文？
```

Chapter 10 解决的是：

```text
如何跨工具、资源、Prompt、Agent 获取上下文和能力？
```

结合起来就是：

```text
通信协议负责拿信息和能力。
上下文工程负责把信息组织好再交给模型。
```

---

## 51. 和你之前 Paper RAG 项目的关系

你之前的 Paper RAG 项目现在已经有多种接入方式：

```text
1. 直接作为 Tool：
    paper_rag

2. 作为专业 Agent：
    paper_rag_specialist

3. 通过 A2A 直接调用：
    A2ATool → paper_rag_specialist

4. 通过 ANP 自动发现和路由：
    ANPTool → LocalANPDirectory → paper_rag_specialist

5. 通过 MCP 暴露配置资源：
    hello_agents://paper_rag/config
```

这说明一个已有系统可以在 Agent 框架里被多层封装和复用。

---

# Part VI：常见问题

## 52. A2A 和 Tool Calling 有什么区别？

Tool Calling 是：

```text
Agent 调用一个工具函数。
```

A2A 是：

```text
Agent 向另一个 Agent 发送任务消息。
```

工具通常是被动函数。

Agent 通常有自己的能力说明、任务类型和响应格式。

---

## 53. A2A 和 ANP 有什么区别？

A2A：

```text
我知道目标 Agent 是谁。
我直接发消息。
```

ANP：

```text
我不知道该找谁。
我先发现和路由，再发送。
```

---

## 54. MCP 和 ToolRegistry 有什么区别？

ToolRegistry 是当前程序内部的工具注册表。

MCP 是一种标准化访问层。

MCP 不只包含工具，还包含：

```text
Resources
Prompts
History
Metadata
```

---

## 55. 为什么 MCP 不暴露 paper_rag？

我们当前没有把 `paper_rag` 暴露到 MCP 中，是为了避免复杂递归和重型调用。

当前 MCP 暴露的是轻量工具：

```text
calculator
search_knowledge
note
terminal
```

后续当然可以设计一个独立的 PaperRAG MCP Server。

---

## 56. 我们实现的是官方完整 MCP/A2A/ANP 吗？

不是。

本章实现的是教学版、本地版、轻量版。

目标是理解：

```text
MCP / A2A / ANP 各自解决什么问题
它们在 Agent 系统中处于什么位置
如何用代码表达这些协议思想
```

不是完整复刻官方生产协议。

---

# Part VII：学习重点总结

## 57. 本章 10 个核心结论

### 结论 1：通信协议是复杂 Agent 系统的基础

当系统从单 Agent 变成多 Agent、多工具、多资源后，协议会变得很重要。

---

### 结论 2：AgentCard 是 Agent 的能力说明书

它描述：

```text
Agent 是谁
Agent 能做什么
Agent 有哪些 skill
```

---

### 结论 3：A2A 是已知目标 Agent 的点对点通信

适合：

```text
直接调用 paper_rag_specialist
直接调用 memory_specialist
直接调用 note_specialist
```

---

### 结论 4：MCP 是 Agent 访问工具、资源、Prompt 的标准化接口

MCP 不只是工具调用，还包括：

```text
tools
resources
prompts
history
```

---

### 结论 5：ANP 是 Agent 网络中的发现和路由

适合：

```text
不知道该找哪个 Agent
需要自动发现专家 Agent
需要根据任务路由
```

---

### 结论 6：A2A 是通信，ANP 是发现与路由

ANP 通常可以建立在 A2A 之上。

本项目中：

```text
ANP Directory 负责选 Agent。
A2A Network 负责发消息。
```

---

### 结论 7：MCP 面向工具资源，A2A/ANP 面向 Agent

```text
MCP：
    Agent ↔ Tool / Resource / Prompt

A2A：
    Agent ↔ Agent

ANP：
    Agent Network Discovery / Routing
```

---

### 结论 8：已有系统可以被多层封装

你的 Paper RAG 项目现在既是：

```text
paper_rag tool
```

也是：

```text
paper_rag_specialist agent
```

还可以通过：

```text
A2A
ANP
```

被调用。

---

### 结论 9：协议层让系统更可扩展

未来如果有新的 Agent，只要注册 AgentCard 和 handler，就可以接入 A2A / ANP。

如果有新的工具或资源，也可以接入 MCP。

---

### 结论 10：本章重点是理解架构，不是追求生产级协议实现

我们当前实现的是：

```text
local teaching version
```

它的价值是帮助理解协议思想和工程结构。

---

## 58. 本章总结

Chapter 10 可以用一句话总结：

```text
本章把 HelloAgents 从“单 Agent 调工具的应用”，升级成“具备工具协议、Agent 间通信和 Agent 网络发现能力的多智能体系统雏形”。
```

最终形成三层通信能力：

```text
MCP：
    标准化访问工具、资源和 Prompt。

A2A：
    和已知专业 Agent 点对点通信。

ANP：
    在 Agent 网络中自动发现和路由任务。
```

结合前面章节，现在完整系统已经变成：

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
    ├── LocalMCPServer / MCPTool
    ├── LocalA2ANetwork / A2ATool
    └── LocalANPDirectory / ANPTool
```

本章最重要的工程思想是：

```text
当 Agent 系统越来越复杂时，不应该让所有组件混在一起直接调用。
应该通过协议层把工具、资源、Prompt 和其他 Agent 的访问方式标准化。
```