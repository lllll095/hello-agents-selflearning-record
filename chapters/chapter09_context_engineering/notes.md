# Chapter 9：上下文工程 Context Engineering

## 0. 本章目标

Chapter 9 的核心目标是：在 Agent 已经具备 Memory、RAG、Tool Calling 能力之后，进一步解决一个关键问题：

```text
每次调用 LLM 前，应该给模型放入哪些上下文？
这些上下文应该如何收集、筛选、组织、压缩和调试？
```

前面 Chapter 8 已经实现了：

```text
MemoryTool
RAGTool
PaperRAGTool
NoteTool
PaperResearchAgentApp
```

但如果只是简单地把所有历史、所有记忆、所有笔记、所有检索结果都塞给模型，会出现几个问题：

```text
1. 上下文太长，超过模型窗口。
2. 无关信息太多，干扰模型判断。
3. 重要信息被淹没。
4. 多轮对话越来越乱。
5. 很难知道模型到底看到了什么。
```

所以 Chapter 9 做的是：

```text
Context Engineering
```

也就是：系统地管理模型输入上下文。

---

## 1. 本章最终新增能力

本章我们新增了：

```text
ContextItem
ContextBuilder
ConversationSummarizer
ContextDebugger
NoteTool
TerminalTool
Persistent Memory
PaperResearchAgentApp 上下文增强
```

最终 Agent 的上下文链路变成：

```text
用户问题
  ↓
搜索 memory
  ↓
搜索 notes
  ↓
读取 session summary
  ↓
ContextBuilder 选择、压缩、结构化
  ↓
ContextDebugger 生成质量报告
  ↓
ReActAgent
  ↓
必要时调用 terminal / paper_rag / note / memory
  ↓
保存 memory / notes / context report
```

---

## 2. 本章文件结构

本章新增了：

```text
src/hello_agents/context/
│
├── __init__.py
├── item.py
├── builder.py
├── summarizer.py
└── debugger.py
```

新增工具：

```text
src/hello_agents/tools/builtin/
│
├── note_tool.py
└── terminal_tool.py
```

重点更新：

```text
src/hello_agents/tools/builtin/memory_tool.py
src/hello_agents/applications/paper_research_agent.py
```

最终运行入口仍然是：

```powershell
python scripts/run_paper_research_agent.py
```

---

## 3. Context Engineering 是什么？

上下文工程不是简单写 prompt。

它包括：

```text
1. 从哪里收集上下文？
2. 哪些上下文和当前任务相关？
3. 哪些上下文更重要？
4. 怎么把上下文组织成模型容易理解的结构？
5. 超长上下文怎么压缩？
6. 怎么调试和评估上下文质量？
```

可以把它理解成：

```text
Prompt Engineering：
    重点是写好指令。

Context Engineering：
    重点是管理模型调用前的所有输入信息。
```

对于 Agent 来说，Context Engineering 更重要，因为 Agent 会有：

```text
Memory
RAG
Notes
Tool Observations
Conversation History
Project Files
Terminal Results
```

这些信息都可能进入上下文。

---

## 4. GSSC 流程

本章实现的是一个轻量版 GSSC 流程：

```text
G - Gather
    收集候选上下文。

S - Select
    根据优先级和 token budget 选择上下文。

S - Structure
    把上下文组织成清晰区块。

C - Compress
    对过长上下文进行压缩或截断。
```

对应代码是：

```text
src/hello_agents/context/builder.py
```

---

## 5. ContextItem

文件：

```text
src/hello_agents/context/item.py
```

核心类：

```python
@dataclass
class ContextItem:
    content: str
    source: str
    priority: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)
```

`ContextItem` 表示一条候选上下文。

例如：

```text
当前用户问题
相关 memory
相关 note
RAG 检索片段
Terminal 搜索结果
工具 Observation
会话摘要
```

都可以封装成 `ContextItem`。

---

## 6. ContextItem 的 source

`source` 表示上下文来源。

常见来源：

```text
task
user_input
memory
note
rag
tool_observation
system
terminal
```

这样后面 `ContextBuilder` 可以按来源分组。

例如最终上下文会被组织成：

```text
## Current Task

## User Input

## Relevant Memory

## Relevant Notes

## Retrieved Knowledge

## Tool Observations
```

这比一大坨纯文本更容易被模型理解。

---

## 7. ContextItem 的 priority

`priority` 表示上下文优先级。

例如：

```text
当前用户问题：
    priority = 1.0

任务说明：
    priority = 1.0

相关 memory：
    priority = 0.8

相关 note：
    priority = 0.7

普通历史：
    priority = 0.5
```

上下文窗口有限时，优先保留高优先级内容。

这就是 Select 阶段的核心。

---

## 8. ContextBuilder

文件：

```text
src/hello_agents/context/builder.py
```

核心类：

```python
class ContextBuilder:
```

它负责：

```text
1. Gather：add_item()
2. Select：_select_items()
3. Structure：_structure_items()
4. Compress：_compress_item()
5. Build：build()
```

典型用法：

```python
builder = ContextBuilder()

builder.add_item(
    content=user_input,
    source="user_input",
    priority=1.0,
)

builder.add_item(
    content=memory_context,
    source="memory",
    priority=0.8,
)

built_context = builder.build()
```

---

## 9. ContextBuilderConfig

配置类：

```python
@dataclass
class ContextBuilderConfig:
    max_context_tokens: int = 3000
    max_item_tokens: int = 800
    include_metadata: bool = False
```

含义：

```text
max_context_tokens：
    整体上下文预算。

max_item_tokens：
    单条 context item 的最大长度。

include_metadata：
    是否在最终上下文中显示 metadata。
```

目前 token 估计是近似的，不是严格 tokenizer 计算。

---

## 10. BuiltContext

`ContextBuilder.build()` 返回：

```python
BuiltContext(
    text=...,
    selected_items=...,
    dropped_items=...,
    estimated_tokens=...,
    section_counts=...,
)
```

它记录了：

```text
最终上下文文本
被选中的上下文 item
被丢弃的上下文 item
估计 token 数
各来源数量
```

这为后面的 ContextDebugger 提供了基础。

---

## 11. Select 阶段

`ContextBuilder` 的选择逻辑是：

```text
1. 先压缩过长 item。
2. 按 priority 从高到低排序。
3. 逐条加入上下文。
4. 如果超过 max_context_tokens，就丢弃。
```

这解决了一个问题：

```text
上下文不是越多越好，而是越相关、越重要越好。
```

---

## 12. Structure 阶段

上下文最终会按照来源组织成不同 section：

```text
## Current Task
## User Input
## Relevant Memory
## Relevant Notes
## Retrieved Knowledge
## Tool Observations
## System Context
```

这样比直接拼接更清晰。

模型更容易知道：

```text
哪里是用户问题
哪里是记忆
哪里是笔记
哪里是工具结果
```

---

## 13. Compress 阶段

当前压缩策略是简单截断：

```text
如果单条 item 太长，就保留前面一部分，并加上：
[Context truncated because it was too long.]
```

后续可以升级成：

```text
LLM summarize
句子级压缩
按关键词保留
基于 query 的动态压缩
```

本章先实现轻量版，重点是把架构跑通。

---

## 14. NoteTool

文件：

```text
src/hello_agents/tools/builtin/note_tool.py
```

`NoteTool` 是持久化 Markdown 笔记工具。

它会把笔记保存到：

```text
workspace/notes/
```

支持 action：

```text
create
read
update
append
delete
list
search
```

---

## 15. NoteTool 和 MemoryTool 的区别

| 工具 | 主要用途 | 是否面向人类阅读 |
|---|---|---|
| MemoryTool | 用户偏好、学习进度、对话状态 | 不一定 |
| NoteTool | 研究笔记、项目总结、阶段性结论 | 是 |

例如：

```text
MemoryTool：
    用户喜欢循序渐进的中文解释。

NoteTool：
    # DetectGPT 方法总结
    DetectGPT 利用扰动前后 log probability 曲率判断文本是否由模型生成。
```

Memory 更像 Agent 内部状态。

Note 更像长期项目文档。

---

## 16. TerminalTool

文件：

```text
src/hello_agents/tools/builtin/terminal_tool.py
```

`TerminalTool` 是安全受限的终端工具。

它用于即时查看项目上下文：

```text
查看项目结构
读取文件
搜索代码
查看日志
确认路径
```

支持 action：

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

---

## 17. TerminalTool 的安全设计

`TerminalTool` 不是无限制 shell。

它有几个安全限制：

```text
1. 默认限制在项目根目录、workspace、Paper RAG 项目目录。
2. 阻止危险命令。
3. 主要支持只读操作。
4. 输出会被截断，避免污染上下文。
```

危险命令包括：

```text
rm
del
rmdir
pip install
conda install
curl
wget
>
>>
|
&&
;
```

所以它主要用于“看”，不是用于“改”。

---

## 18. TerminalTool 的目录问题

我们曾遇到一个问题：

```text
TerminalTool 默认目录指向 workspace/
```

导致 Agent 以为当前项目只有：

```text
notes/
```

所以后来改成：

```text
HELLO_AGENTS_TERMINAL_ROOT
```

专门控制 terminal 查看哪个项目目录。

推荐 `.env` 配置：

```env
HELLO_AGENTS_WORKSPACE=workspace
HELLO_AGENTS_TERMINAL_ROOT=C:\Users\22168\Desktop\Working\hello-agents-learning
```

分工：

```text
HELLO_AGENTS_WORKSPACE：
    给 notes 和 memory 存储用。

HELLO_AGENTS_TERMINAL_ROOT：
    给 terminal 查看项目用。
```

---

## 19. Persistent Memory

文件：

```text
src/hello_agents/tools/builtin/memory_tool.py
```

之前 MemoryTool 是进程内记忆：

```text
程序不关，它能记住。
程序关闭，记忆丢失。
```

本章把它升级成 JSON 持久化：

```text
workspace/memory/memory_store.json
```

现在：

```text
Agent 记住用户偏好
  ↓
MemoryTool 写入 JSON

程序重启
  ↓
MemoryTool 自动从 JSON 加载
  ↓
Agent 还能搜索到过去记忆
```

---

## 20. Persistent Memory 的 action

MemoryTool 支持：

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

新增的是：

```text
reload
```

可以从磁盘重新加载记忆。

---

## 21. Persistent Memory 的保存逻辑

每次发生这些操作后都会保存：

```text
add
search
update
remove
clear_all
```

其中 search 也会保存，是因为搜索会更新：

```text
access_count
last_accessed_at
```

这些也是记忆状态的一部分。

---

## 22. ConversationSummarizer

文件：

```text
src/hello_agents/context/summarizer.py
```

`ConversationSummarizer` 用于压缩多轮对话。

它解决的问题是：

```text
长对话历史不能无限增长。
```

它维护：

```python
self.running_summary
self.recent_turns
```

也就是：

```text
running_summary：
    已压缩的长期会话摘要。

recent_turns：
    最近几轮还没压缩的对话。
```

---

## 23. ConversationSummarizer 的工作流程

每次 Agent 回答后：

```text
1. 把 user_input 和 agent_answer 加入 recent_turns。
2. 如果 recent_turns 达到阈值，比如 4 轮。
3. 调用 LLM 把 recent_turns 压缩进 running_summary。
4. 清空 recent_turns。
5. 把摘要保存进 MemoryTool。
```

这样上下文不会无限膨胀。

---

## 24. 会话摘要保留什么？

摘要 prompt 要求保留：

```text
用户长期偏好
当前任务目标
当前任务进度
重要结论
未完成 TODO
```

删除：

```text
重复寒暄
无关细节
重复内容
```

这让摘要适合下一轮继续使用。

---

## 25. Conversation Summary 如何进入上下文？

在 `PaperResearchAgentApp.build_contextual_input()` 中：

```text
session_context = self.summarizer.get_context_text()
```

如果有摘要，就加入：

```text
source="memory"
priority=0.75
metadata={"kind": "conversation_summary"}
```

所以每一轮 Agent 都能看到压缩后的会话状态。

---

## 26. ContextDebugger

文件：

```text
src/hello_agents/context/debugger.py
```

`ContextDebugger` 用于评估和调试上下文质量。

它回答这些问题：

```text
这轮用了多少 token？
选中了几个 context item？
丢弃了几个？
memory / note / user_input 各占多少？
有没有上下文为空？
有没有接近 token budget？
有没有来源过于单一？
```

---

## 27. ContextDebugReport

调试报告包含：

```text
created_at
estimated_tokens
max_context_tokens
selected_count
dropped_count
section_counts
selected_items
dropped_items
warnings
```

可以渲染成 Markdown：

```python
report.to_markdown()
```

并保存到：

```text
workspace/context_reports/
```

---

## 28. Context Warning

`ContextDebugger` 会生成 warning。

常见 warning：

```text
No context items were selected.
The context is close to the token budget.
Some context items were dropped.
User input is missing.
Only user input was included.
A single item takes more than half of the context budget.
```

这让我们知道：

```text
上下文是否质量不好
是否过长
是否缺少重要来源
```

---

## 29. PaperResearchAgentApp 的上下文增强

最终 `PaperResearchAgentApp` 做了这些事：

```text
1. 构建 ToolRegistry。
2. 注册 paper_rag / memory / note / terminal / calculator / search_knowledge。
3. 每轮用户输入前，先搜索 memory。
4. 搜索 notes。
5. 获取 session summary。
6. 用 ContextBuilder 构建结构化上下文。
7. 用 ContextDebugger 生成报告。
8. 调用 ReActAgent。
9. 回答后保存 memory。
10. 达到阈值后压缩会话摘要。
```

---

## 30. 当前 Agent 已注册工具

当前完整应用中的工具包括：

```text
paper_rag
memory
note
terminal
search_knowledge
calculator
```

分工：

```text
paper_rag：
    调用之前的 EngineeredRAG 论文库。

memory：
    保存和检索用户偏好、进度、长期状态。

note：
    保存和搜索持久化 Markdown 笔记。

terminal：
    查看项目结构、读取文件、搜索代码。

search_knowledge：
    查询少量内置 Agent 概念。

calculator：
    简单数学计算。
```

---

## 31. 当前 CLI 命令

运行：

```powershell
python scripts/run_paper_research_agent.py
```

可用命令：

```text
/help
    查看帮助。

/check
    检查 Paper RAG 路径配置。

/tools
    查看当前注册工具。

/memory
    查看当前 memory 摘要。

/clear_memory
    清空当前 memory。

/notes
    查看持久化笔记列表。

/terminal_pwd
    查看 TerminalTool 当前根目录。

/tree
    查看项目目录树。

/search <keyword>
    在项目中搜索关键词。

/context
    查看上一次最终构建的上下文。

/context_items
    查看哪些上下文 item 被选中或丢弃。

/context_report
    查看上下文质量评估报告。

/save_context_report
    保存上下文报告到 workspace/context_reports。

/summary
    查看当前会话压缩摘要。

/clear_summary
    清空当前会话压缩摘要。

/exit
    退出。
```

---

## 32. 本章运行方式

启动 Agent：

```powershell
python scripts/run_paper_research_agent.py
```

检查环境：

```text
/check
```

查看工具：

```text
/tools
```

查看项目结构：

```text
/tree
```

问论文库：

```text
请基于论文库总结 AI-generated text detection 的主要方法。
```

保存笔记：

```text
请把刚才的总结保存成一条笔记，标题叫 AI-generated text detection 方法总结。
```

查看笔记：

```text
/notes
```

查看上下文：

```text
/context
```

查看上下文报告：

```text
/context_report
```

保存上下文报告：

```text
/save_context_report
```

---

## 33. 本章和 Chapter 8 的关系

Chapter 8 做的是信息来源：

```text
Memory
RAG
PaperRAGTool
NoteTool
```

Chapter 9 做的是信息组织：

```text
ContextBuilder
ConversationSummarizer
ContextDebugger
TerminalTool
```

简单说：

```text
Chapter 8：
    Agent 能从哪里拿信息？

Chapter 9：
    Agent 每次调用模型前，应该怎么组织这些信息？
```

---

## 34. 本章和真实 Agent 工程的关系

真实 Agent 工程中，上下文工程非常关键。

因为 Agent 经常会面对：

```text
长期对话
多个工具
多个检索来源
项目文件
笔记
历史任务
用户偏好
```

如果不做上下文工程，就会变成：

```text
越聊越乱
越检索越多
上下文越来越长
模型越来越容易答偏
```

所以真实 Agent 不只是：

```text
LLM + tools
```

更应该是：

```text
LLM + tools + memory + retrieval + context engineering + observability
```

---

## 35. 本章常见问题

### 35.1 ContextBuilder 和 prompt 有什么区别？

prompt 是最终给模型看的文本。

ContextBuilder 是生成这个文本的系统。

它决定：

```text
放什么
不放什么
按什么顺序放
怎么压缩
怎么分区
```

---

### 35.2 Memory 和 Summary 有什么区别？

Memory 是可搜索的长期状态。

Summary 是当前会话的压缩历史。

Memory 可能跨会话保存。

Summary 主要服务当前会话连续性。

---

### 35.3 NoteTool 和 MemoryTool 会不会重复？

有重叠，但定位不同。

```text
MemoryTool：
    Agent 内部状态，偏短语义记忆。

NoteTool：
    人类可读文档，偏项目沉淀。
```

---

### 35.4 TerminalTool 会不会危险？

我们实现的是安全受限版。

它主要只读：

```text
list
tree
read
head
tail
search
```

并阻止危险命令。

真实生产环境还需要更严格的沙箱。

---

### 35.5 为什么需要 ContextDebugger？

因为上下文工程需要可观测性。

如果 Agent 答差了，我们要能看：

```text
它到底看到了什么？
哪些信息没被放进去？
上下文是否过长？
是否没有检索到 memory？
是否 note 搜索失败？
```

否则很难调试。

---

## 36. 本章学习重点

本章最重要的 10 个结论：

### 结论 1：上下文不是越多越好

上下文应该相关、重要、结构清晰。

---

### 结论 2：Context Engineering 比 Prompt Engineering 更工程化

它不只是写一句 system prompt，而是管理整个信息流。

---

### 结论 3：GSSC 是核心流程

```text
Gather → Select → Structure → Compress
```

---

### 结论 4：ContextItem 是上下文最小单元

每条上下文都应该有：

```text
content
source
priority
metadata
```

---

### 结论 5：ContextBuilder 控制模型输入

它决定每轮模型调用前放入什么上下文。

---

### 结论 6：NoteTool 用于长期项目沉淀

它保存 Markdown 笔记，适合研究总结和阶段记录。

---

### 结论 7：TerminalTool 提供 JIT 上下文

不需要一开始读取所有文件，而是在需要时即时查看项目。

---

### 结论 8：Persistent Memory 让 Agent 跨重启保留状态

记忆保存到：

```text
workspace/memory/memory_store.json
```

---

### 结论 9：ConversationSummarizer 防止长对话膨胀

它把多轮历史压缩成 running summary。

---

### 结论 10：ContextDebugger 提供上下文可观测性

它让我们知道上下文用了什么、丢了什么、是否有风险。

---

## 37. 本章总结

Chapter 9 可以用一句话总结：

```text
本章把 HelloAgents 从“具备 Memory 和 RAG 的 Agent”，升级成“能够系统管理上下文的 Agent 应用”。
```

现在 Agent 不再是简单地把用户问题直接交给模型，而是：

```text
用户问题
  ↓
收集 memory / notes / summary / project context
  ↓
筛选和压缩
  ↓
结构化上下文
  ↓
生成上下文质量报告
  ↓
调用 ReActAgent
  ↓
必要时调用工具
  ↓
保存新的记忆、笔记和上下文报告
```

最终形成了一个更接近真实工程的 Agent：

```text
PaperResearchAgentApp
    ├── PaperRAGTool
    ├── MemoryTool
    ├── NoteTool
    ├── TerminalTool
    ├── ContextBuilder
    ├── ConversationSummarizer
    └── ContextDebugger
```

本章最重要的工程思想是：

```text
Agent 的效果不仅取决于模型，也取决于每次调用模型前，给它什么上下文。
```