# Chapter 8：记忆与检索

## 0. 本章目标

Chapter 8 的核心目标是：在 Chapter 7 自研 Agent 框架的基础上，为 Agent 增加 **Memory** 和 **RAG** 能力。

前面我们已经实现了：

```text
Chapter 7：
core 层：
    Message
    Config
    HelloAgentsLLM
    Agent

agents 层：
    SimpleAgent
    ReActAgent
    ReflectionAgent
    PlanAndSolveAgent
    FunctionCallAgent

tools 层：
    BaseTool
    ToolRegistry
    ToolResult
    CalculatorTool
    KnowledgeSearchTool
```

Chapter 8 做的是：

```text
1. 让 Agent 能记住用户偏好、历史信息和学习进度。
2. 让 Agent 能从外部知识库中检索文档内容。
3. 把 Memory 和 RAG 都封装成 Tool，接入 ToolRegistry。
4. 最后把之前已经完成的 Paper RAG 项目接入 HelloAgents。
```

本章最后形成的能力是：

```text
ReActAgent / FunctionCallAgent
    ↓
ToolRegistry
    ├── MemoryTool
    ├── RAGTool
    ├── PaperRAGTool
    ├── CalculatorTool
    └── KnowledgeSearchTool
```

---

## 1. 本章完整文件结构

本章新增了几类模块。

### 1.1 Memory 系统

```text
src/hello_agents/memory/
│
├── __init__.py
├── base.py
├── manager.py
├── embedding.py
├── vector_store.py
└── types/
    ├── __init__.py
    ├── working.py
    └── semantic.py
```

### 1.2 RAG 系统

```text
src/hello_agents/rag/
│
├── __init__.py
├── document.py
├── splitter.py
└── retriever.py
```

### 1.3 新增工具

```text
src/hello_agents/tools/builtin/
│
├── memory_tool.py
├── rag_tool.py
└── paper_rag_tool.py
```

### 1.4 可用应用

```text
src/hello_agents/applications/
│
├── __init__.py
└── paper_research_agent.py
```

### 1.5 运行入口

```text
scripts/
└── run_paper_research_agent.py
```

### 1.6 教学测试文件

```text
chapters/chapter08_memory_rag/
│
├── demo_memory_system.py
├── demo_memory_agent.py
├── demo_semantic_memory.py
├── demo_rag_tool.py
├── demo_rag_agent.py
├── demo_paper_rag_integration.py
└── notes.md
```

后面实际使用时，主要运行：

```powershell
python scripts/run_paper_research_agent.py
```

这些 `demo_xxx.py` 主要用于测试模块。

---

## 2. 为什么 Agent 需要 Memory？

LLM API 本身是无状态的。

也就是说，每次调用模型时，如果你不把历史信息重新传给它，它不会天然记得之前发生过什么。

例如：

```text
用户：请记住我喜欢循序渐进的中文讲解。
Agent：好的，我记住了。

下一轮如果没有外部记忆：
用户：我喜欢什么讲解方式？
Agent：可能不知道。
```

所以我们需要外部 Memory 系统。

Memory 系统解决的是：

```text
1. 用户偏好记忆
2. 历史对话记忆
3. 学习进度记忆
4. 长期任务状态记忆
5. Agent 自己运行过程中的经验记忆
```

---

## 3. Memory 和 RAG 的区别

Memory 和 RAG 都是“检索增强”，但它们存储对象不同。

| 模块 | 主要存什么 | 解决什么问题 |
|---|---|---|
| Memory | 用户偏好、历史对话、任务进度 | 连续性、个性化、长期状态 |
| RAG | 外部文档、论文、知识库 | 知识不足、知识过时、减少幻觉 |

例子：

```text
Memory：
    用户喜欢中文解释。
    用户已经学完 Chapter 7。
    用户希望代码配详细讲解。

RAG：
    论文 PDF 内容。
    Hello Agents 教程文档。
    API 文档。
    公司知识库。
```

在复杂 Agent 系统中，Memory 和 RAG 通常同时存在。

---

## 4. Memory 系统总体架构

Memory 系统的链路是：

```text
MemoryTool
    ↓
MemoryManager
    ↓
WorkingMemory / SemanticMemory
    ↓
MemoryItem
```

各模块作用：

| 模块 | 作用 |
|---|---|
| `MemoryItem` | 单条记忆的数据结构 |
| `MemoryConfig` | 记忆系统配置 |
| `BaseMemory` | 所有记忆类型的统一接口 |
| `WorkingMemory` | 短期工作记忆 |
| `SemanticMemory` | 基于向量检索的语义记忆 |
| `MemoryManager` | 统一管理不同记忆类型 |
| `MemoryTool` | 把记忆系统暴露给 Agent |

---

## 5. MemoryItem

文件：

```text
src/hello_agents/memory/base.py
```

核心结构：

```python
@dataclass
class MemoryItem:
    content: str
    memory_type: MemoryType = "working"
    importance: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    access_count: int = 0
    last_accessed_at: Optional[datetime] = None
```

`MemoryItem` 是单条记忆。

它不仅保存内容，还保存：

```text
id：唯一编号
memory_type：记忆类型
importance：重要性
metadata：额外信息
created_at：创建时间
updated_at：更新时间
access_count：被访问次数
last_accessed_at：上次访问时间
```

这比单纯存字符串更工程化。

---

## 6. MemoryConfig

文件：

```text
src/hello_agents/memory/base.py
```

核心配置：

```python
@dataclass
class MemoryConfig:
    working_memory_capacity: int = 50
    working_memory_ttl_minutes: int = 60
    default_search_limit: int = 5
    min_importance: float = 0.0
    enable_auto_cleanup: bool = True
```

它控制记忆系统的行为。

例如：

```text
working_memory_capacity：
    工作记忆最多保留多少条。

working_memory_ttl_minutes：
    工作记忆多久过期。

default_search_limit：
    默认返回多少条搜索结果。

min_importance：
    低于这个重要性的记忆可以被过滤。
```

---

## 7. BaseMemory

文件：

```text
src/hello_agents/memory/base.py
```

`BaseMemory` 是所有记忆类型的抽象基类。

它要求子类实现：

```text
add
search
update
remove
clear
summary
stats
```

这和 Chapter 7 的 `BaseTool` 思路一样：

```text
先定义统一接口，再实现具体类型。
```

这样后面无论是：

```text
WorkingMemory
SemanticMemory
EpisodicMemory
PerceptualMemory
```

都可以用统一方式管理。

---

## 8. WorkingMemory

文件：

```text
src/hello_agents/memory/types/working.py
```

`WorkingMemory` 是短期工作记忆。

特点：

```text
1. 存在内存中
2. 访问快
3. 容量有限
4. 可以 TTL 过期
5. 适合保存当前会话的短期信息
```

它支持：

```text
add
search
update
remove
clear
summary
stats
```

当前搜索方式是简单关键词匹配。

例如：

```text
query = "用户 偏好"
memory content = "用户喜欢循序渐进的中文讲解"
```

如果关键词有重叠，就可能被检索出来。

---

## 9. WorkingMemory 的容量控制

`WorkingMemory` 中有：

```python
def _enforce_capacity(self) -> None:
```

如果记忆数量超过容量，就会按：

```text
importance
access_count
created_at
```

排序，删除最不重要、访问最少、最旧的记忆。

这模拟了短期记忆的“遗忘机制”。

---

## 10. WorkingMemory 的 TTL 清理

`WorkingMemory` 中有：

```python
def _is_expired(self, item: MemoryItem) -> bool:
```

如果某条记忆超过：

```python
working_memory_ttl_minutes
```

就会被认为过期。

这说明工作记忆适合短期上下文，不适合长期保存。

---

## 11. SemanticMemory

文件：

```text
src/hello_agents/memory/types/semantic.py
```

`SemanticMemory` 是语义记忆。

它和 `WorkingMemory` 最大区别是：

```text
WorkingMemory：
    关键词搜索

SemanticMemory：
    embedding + vector search
```

链路：

```text
添加记忆：
content
    ↓
embedding_service.embed(content)
    ↓
vector_store.add(item, vector)

搜索记忆：
query
    ↓
embedding_service.embed(query)
    ↓
vector_store.search(query_vector)
    ↓
返回相似记忆
```

这就是 RAG 的底层思想。

---

## 12. EmbeddingService

文件：

```text
src/hello_agents/memory/embedding.py
```

我们实现了：

```text
BaseEmbeddingService
HashEmbeddingService
EmbeddingConfig
```

`HashEmbeddingService` 是教学版 embedding。

它不是真正的高质量语义模型，而是为了让整个架构不用下载模型、不调用外部 API 也能跑通。

它做的是：

```text
文本
    ↓
tokenize
    ↓
hash token 到固定维度
    ↓
归一化
    ↓
得到向量
```

真实项目里可以替换成：

```text
bge-small
text-embedding-3-small
sentence-transformers
DashScope embedding
```

但外层接口不用变。

---

## 13. InMemoryVectorStore

文件：

```text
src/hello_agents/memory/vector_store.py
```

它是一个内存向量库。

支持：

```text
add
get
update
remove
clear
search
stats
```

核心相似度计算：

```python
cosine_similarity(vector_a, vector_b)
```

真实项目可以替换成：

```text
Chroma
FAISS
Milvus
Qdrant
pgvector
```

但接口思想一样。

---

## 14. MemoryManager

文件：

```text
src/hello_agents/memory/manager.py
```

`MemoryManager` 是记忆系统的统一协调者。

它管理：

```text
working memory
semantic memory
```

它提供：

```text
add_memory
search_memory
update_memory
remove_memory
clear_all
summary
stats
```

Agent 不应该直接操作 `WorkingMemory` 或 `SemanticMemory`，而是通过：

```text
MemoryTool → MemoryManager
```

间接操作。

---

## 15. MemoryTool

文件：

```text
src/hello_agents/tools/builtin/memory_tool.py
```

`MemoryTool` 把 Memory 系统封装成一个标准工具。

它支持的 action：

```text
add
search
summary
stats
update
remove
clear_all
```

调用示例：

```python
registry.run_tool(
    name="memory",
    arguments={
        "action": "add",
        "content": "用户喜欢循序渐进的中文讲解。",
        "memory_type": "semantic",
        "importance": 0.9,
    },
)
```

搜索示例：

```python
registry.run_tool(
    name="memory",
    arguments={
        "action": "search",
        "query": "用户学习偏好",
        "memory_type": "semantic",
        "limit": 5,
    },
)
```

---

## 16. Agent 如何使用 MemoryTool

我们把 `MemoryTool` 注册到 `ToolRegistry`：

```python
registry.register(MemoryTool(user_id="student_001"))
```

然后 `ReActAgent` 可以输出：

```text
Thought: 用户要求我记住偏好，所以需要调用 memory 工具。
Action: memory
Action Input: {"action": "add", "content": "用户喜欢循序渐进的中文讲解。", "memory_type": "semantic", "importance": 0.9}
```

如果用户问：

```text
我刚才让你记住了什么？
```

Agent 应该调用：

```text
Action: memory
Action Input: {"action": "search", "query": "用户刚才要求记住的信息", "memory_type": "semantic", "limit": 5}
```

---

## 17. ReActAgent 的 JSON Action Input

MemoryTool 有多个参数：

```text
action
content
query
memory_type
importance
memory_id
limit
```

所以 ReAct 的 `Action Input` 不能只是普通文本，最好用 JSON：

```text
Action Input: {"action": "add", "content": "...", "importance": 0.9}
```

因此我们修改了 `BaseTool.run_from_text()`：

```text
如果 Action Input 是 JSON 字符串，就解析成 dict，再传给 tool.run(arguments)。
如果不是 JSON，就按普通文本处理。
```

这让 ReActAgent 可以调用复杂工具。

---

## 18. ReActAgent parser 的容错

我们遇到过一个问题：

```text
模型只输出 Thought，没有输出 Final Answer，也没有输出 Action。
```

这会导致 parser 报错。

所以我们增强了 `parse_react_output()`：

```text
1. 如果有 Final Answer，就结束。
2. 如果有 Action + Action Input，就调用工具。
3. 如果只有 Thought，就把 Thought 后面的内容当成最终回答。
4. 如果什么标签都没有，就把整段输出当成最终回答。
```

这说明 ReActAgent 的文本协议有一个现实问题：

```text
它依赖模型严格输出格式。
```

真实工程里需要：

```text
更严格的 prompt
更鲁棒的 parser
必要时重试
或者使用 FunctionCallAgent
```

---

## 19. RAG 系统总体架构

RAG 系统链路：

```text
Document
    ↓
TextSplitter
    ↓
DocumentChunk
    ↓
Embedding
    ↓
SimpleVectorRetriever
    ↓
Retrieve chunks
    ↓
LLM answer
```

对应文件：

```text
src/hello_agents/rag/
├── document.py
├── splitter.py
└── retriever.py
```

---

## 20. Document 和 DocumentChunk

文件：

```text
src/hello_agents/rag/document.py
```

`Document` 表示完整文档：

```python
Document(
    content="完整文档内容",
    source="agent_patterns.md",
)
```

`DocumentChunk` 表示切分后的片段：

```python
DocumentChunk(
    content="chunk 内容",
    document_id="...",
    chunk_index=0,
    source="agent_patterns.md",
)
```

RAG 通常不直接检索全文，而是检索 chunk。

原因：

```text
1. 全文可能太长。
2. 用户问题往往只需要局部内容。
3. chunk 检索更精准。
```

---

## 21. TextSplitter

文件：

```text
src/hello_agents/rag/splitter.py
```

`TextSplitter` 负责：

```text
长文档 → 多个短 chunk
```

重要参数：

```text
chunk_size：
    每个 chunk 大小。

chunk_overlap：
    相邻 chunk 重叠长度。
```

为什么需要 overlap？

因为切分可能切断语义。重叠可以减少信息丢失。

---

## 22. SimpleVectorRetriever

文件：

```text
src/hello_agents/rag/retriever.py
```

它负责：

```text
添加文档
切分文档
生成 chunk embedding
保存 chunk vector
根据 query 检索相关 chunk
```

方法：

```text
add_document
add_text
search
clear
stats
```

它和 `SemanticMemory` 很像，但区别是：

```text
SemanticMemory：
    存用户记忆和状态。

SimpleVectorRetriever：
    存外部文档 chunk。
```

---

## 23. RAGTool

文件：

```text
src/hello_agents/tools/builtin/rag_tool.py
```

`RAGTool` 把 RAG 系统封装成标准工具。

支持 action：

```text
add_document
search
answer
summary
stats
clear_all
```

其中：

```text
search：
    只返回检索到的片段。

answer：
    先检索片段，再调用 LLM 基于上下文生成答案。
```

调用示例：

```python
registry.run_tool(
    name="rag",
    arguments={
        "action": "answer",
        "query": "Memory 和 RAG 有什么区别？",
        "top_k": 4,
    },
)
```

---

## 24. Agent 如何使用 RAGTool

我们把 `RAGTool` 注册到 `ToolRegistry`：

```python
registry.register(RAGTool())
```

当用户问：

```text
请基于知识库解释 Memory 和 RAG 的区别。
```

ReActAgent 应该输出：

```text
Thought: 这个问题需要基于外部知识库回答，所以调用 rag 工具。
Action: rag
Action Input: {"action": "answer", "query": "Memory 和 RAG 的区别", "top_k": 4}
```

---

## 25. RAGTool 和 MemoryTool 的分工

| 问题类型 | 应该调用 |
|---|---|
| 我喜欢什么讲解方式？ | `memory` |
| 我现在学到哪一章了？ | `memory` |
| 基于知识库解释 RAG 是什么 | `rag` |
| 这篇文档里怎么定义 ReAct？ | `rag` |
| 2 * 5 等于多少？ | `calculator` |
| 简单 Agent 概念查询 | `search_knowledge` |

一句话：

```text
MemoryTool 查用户历史和偏好。
RAGTool 查外部文档和知识库。
```

---

## 26. 接入之前的 Paper RAG 项目

本章最重要的工程整合是：

```text
把之前已经完成的 paper-rag-week1 项目接入 HelloAgents。
```

我们没有把旧项目代码复制进来，而是封装了一个 Adapter：

```text
PaperRAGTool
```

路径：

```text
src/hello_agents/tools/builtin/paper_rag_tool.py
```

它包装旧项目里的：

```text
src/rag_engineered.py
class EngineeredRAG
answer_question(...)
```

最终链路：

```text
用户问题
    ↓
ReActAgent
    ↓
ToolRegistry
    ↓
PaperRAGTool
    ↓
旧项目 EngineeredRAG.answer_question()
    ↓
Chroma + BM25 + reranker + LLM
    ↓
答案和 sources 返回给 Agent
```

---

## 27. 为什么用 PaperRAGTool Adapter？

不应该把旧项目所有代码复制进 HelloAgents。

更好的方式是：

```text
旧项目保持独立。
HelloAgents 只通过 Tool 调用旧项目。
```

好处：

```text
1. 保留旧项目原有结构。
2. 不破坏已经跑通的 RAG 系统。
3. HelloAgents 只关心工具接口。
4. 后续可以替换底层 RAG，而不改 Agent。
5. 这符合真实工程里的 Adapter 思路。
```

---

## 28. PaperRAGTool 配置

当前 `hello-agents-learning/.env` 里需要加：

```env
PAPER_RAG_PROJECT_ROOT="C:\Users\22168\Desktop\Working\LLM Week8\paper-rag-week1"
PAPER_RAG_ENGINE_RELATIVE_PATH=src\rag_engineered.py
PAPER_RAG_ENGINE_CLASS=EngineeredRAG
```

注意：

```text
路径里有空格，所以 Windows 命令和 .env 里要注意引号。
```

安装旧项目依赖时也要加引号：

```powershell
pip install -r "C:\Users\22168\Desktop\Working\LLM Week8\paper-rag-week1\requirements.txt"
```

---

## 29. PaperRAGTool 支持的调用方式

直接调用：

```python
registry.run_tool(
    name="paper_rag",
    arguments={
        "action": "ask",
        "query": "What AI-generated text detection methods are discussed in these papers?",
        "chunk_k": 8,
        "show_debug": False,
    },
)
```

ReActAgent 调用：

```text
Thought: 这个问题需要基于论文库回答，所以调用 paper_rag 工具。
Action: paper_rag
Action Input: {"action": "ask", "query": "What AI-generated text detection methods are discussed in these papers?", "chunk_k": 8, "show_debug": false}
```

也支持普通文本：

```text
Action: paper_rag
Action Input: 请总结论文库中关于 AI-generated text detection 的主要方法。
```

---

## 30. PaperRAGTool 和教学版 RAGTool 的区别

| 工具 | 作用 |
|---|---|
| `RAGTool` | 教学版 RAG，用 HashEmbedding + InMemory retriever |
| `PaperRAGTool` | 真实项目版 RAG，调用之前完成的 EngineeredRAG |

`RAGTool` 的价值是学习结构：

```text
split → embed → retrieve → generate
```

`PaperRAGTool` 的价值是实际使用：

```text
PDF loader
Chroma
BM25
reranker
query router
answer generator
evaluation
```

所以真实使用时，优先用：

```text
PaperRAGTool
```

---

## 31. Paper Research Agent 应用

最后我们不再只写 demo，而是做了一个可直接使用的应用：

```text
src/hello_agents/applications/paper_research_agent.py
scripts/run_paper_research_agent.py
```

运行：

```powershell
python scripts/run_paper_research_agent.py
```

它整合了：

```text
ReActAgent
ToolRegistry
PaperRAGTool
MemoryTool
CalculatorTool
KnowledgeSearchTool
```

---

## 32. PaperResearchAgentApp 功能

`PaperResearchAgentApp` 提供：

```text
1. 多轮终端交互
2. 自动选择 paper_rag / memory / calculator / search_knowledge
3. 可以问论文库问题
4. 可以记住用户偏好
5. 可以查询当前进程中的记忆
6. 可以检查 Paper RAG 路径配置
```

常用命令：

```text
/help
/check
/memory
/clear_memory
/exit
```

---

## 33. PaperResearchAgentApp 的使用方式

启动：

```powershell
python scripts/run_paper_research_agent.py
```

进入后先检查环境：

```text
/check
```

然后可以问：

```text
请基于论文库总结这些论文讨论了哪些 AI-generated text detection 方法。
```

或者：

```text
How does AdaDetectGPT work?
```

也可以让它记住偏好：

```text
请记住：我喜欢循序渐进的中文解释，并且希望代码配详细讲解。
```

查询记忆：

```text
我现在的学习偏好是什么？
```

---

## 34. 当前 Memory 的限制

当前 `MemoryTool` 还是进程内存储。

也就是说：

```text
程序不关闭：
    可以记住。

程序关闭后重启：
    记忆会丢失。
```

这是因为还没有实现持久化。

后续可以升级：

```text
memory_store.json
SQLite
Chroma
向量数据库
```

最简单的下一步是：

```text
给 MemoryTool 增加 JSON 文件持久化。
```

---

## 35. 本章和 Chapter 7 的关系

Chapter 7 实现的是框架基础：

```text
Agent
Tool
ToolRegistry
FunctionCallAgent
ReActAgent
```

Chapter 8 在此基础上扩展：

```text
MemoryTool
RAGTool
PaperRAGTool
PaperResearchAgentApp
```

所以 Chapter 8 的核心思想是：

```text
新增能力不要硬塞进 Agent。
而是封装成 Tool，注册到 ToolRegistry。
```

这就是框架扩展方式。

---

## 36. 本章和之前 Paper RAG 项目的关系

你之前的 Paper RAG 项目是一个完整 RAG 系统：

```text
PDF Loader
Text Splitter
Embedding
Chroma
BM25
Reranker
Query Router
Answer Generator
Evaluation
```

本章没有重写它，而是通过：

```text
PaperRAGTool
```

接入它。

这说明：

```text
已有项目可以通过 Tool Adapter 变成 Agent 能力。
```

这一步非常重要，因为真实工程中经常会有已有系统：

```text
RAG 系统
数据库查询系统
推荐系统
搜索系统
内部 API
```

Agent 不需要重写这些系统，只需要把它们封装成工具。

---

## 37. 本章和真实 Agent 工程的关系

真实 Agent 工程一般不是只有一个 LLM 调用。

它通常包含：

```text
1. Agent 主循环
2. 工具系统
3. 记忆系统
4. 检索系统
5. 外部项目 Adapter
6. 用户交互入口
7. 配置管理
8. 错误处理
```

Chapter 8 做完后，我们的项目已经具备这些雏形。

---

## 38. 本章常见问题

### 38.1 Memory 和 history 是一回事吗？

不是。

`history` 是当前 Agent 对话历史，通常直接放在上下文里。

`Memory` 是外部记忆系统，可以搜索、更新、删除、长期保存。

当前版本 Memory 还没持久化，但结构已经和 history 分开。

---

### 38.2 SemanticMemory 是不是已经是真正语义检索？

当前不是高质量语义检索。

因为我们用的是教学版 `HashEmbeddingService`。

它主要用于跑通架构。

真实项目要换成真正 embedding 模型。

---

### 38.3 RAGTool 能不能替代之前的 Paper RAG？

不能。

当前 `RAGTool` 是教学版。

之前的 Paper RAG 更完整，有 Chroma、BM25、reranker、query router 等。

所以真实使用应该用：

```text
PaperRAGTool
```

---

### 38.4 为什么 ReActAgent 有时候格式不稳定？

因为 ReAct 是文本协议。

模型需要严格输出：

```text
Thought
Action
Action Input
Final Answer
```

但模型偶尔会格式漂移。

所以需要：

```text
1. 更严格 prompt
2. 更鲁棒 parser
3. 必要时重试
4. 或使用 FunctionCallAgent
```

---

### 38.5 为什么 FunctionCallAgent 没有作为主应用？

因为它依赖模型/API 支持原生 tool calling。

如果当前接口不支持 tool calling，就会失败。

ReActAgent 兼容性更强，所以当前主应用使用 ReActAgent。

---

## 39. 本章运行命令汇总

测试 Memory 系统：

```powershell
python chapters/chapter08_memory_rag/demo_memory_system.py
```

测试 Agent + Memory：

```powershell
python chapters/chapter08_memory_rag/demo_memory_agent.py react
```

测试 SemanticMemory：

```powershell
python chapters/chapter08_memory_rag/demo_semantic_memory.py
```

测试教学版 RAGTool：

```powershell
python chapters/chapter08_memory_rag/demo_rag_tool.py
```

测试 Agent + RAGTool：

```powershell
python chapters/chapter08_memory_rag/demo_rag_agent.py react
```

测试 PaperRAGTool：

```powershell
python chapters/chapter08_memory_rag/demo_paper_rag_integration.py direct
```

测试 Agent + PaperRAGTool：

```powershell
python chapters/chapter08_memory_rag/demo_paper_rag_integration.py react
```

运行最终可用 Agent：

```powershell
python scripts/run_paper_research_agent.py
```

---

## 40. 本章学习重点

本章最重要的 10 个结论：

### 结论 1：LLM 本身无状态

如果不提供历史或外部记忆，模型不会真正长期记住用户信息。

---

### 结论 2：Memory 用来保存用户状态

Memory 保存：

```text
用户偏好
历史对话
学习进度
任务状态
长期信息
```

---

### 结论 3：RAG 用来检索外部知识

RAG 保存和检索：

```text
文档
论文
知识库
教程
API 文档
```

---

### 结论 4：Memory 和 RAG 都应该工具化

我们通过：

```text
MemoryTool
RAGTool
PaperRAGTool
```

把它们接入 Agent。

---

### 结论 5：WorkingMemory 是短期记忆

适合保存当前会话临时信息。

---

### 结论 6：SemanticMemory 是向量检索记忆

它使用：

```text
embedding
vector store
cosine similarity
```

来检索相似记忆。

---

### 结论 7：RAG 的核心链路是 split → embed → retrieve → generate

这是所有 RAG 系统的基本结构。

---

### 结论 8：PaperRAGTool 是 Adapter

它把之前已经完成的 Paper RAG 项目包装成 Agent 工具。

---

### 结论 9：完整 Agent 应用不应该只是 demo

最终我们做了：

```text
PaperResearchAgentApp
```

可以直接运行、交互、调用论文库、使用记忆。

---

### 结论 10：框架扩展的正确方式是新增 Tool

新增能力时，不要直接修改 Agent 主体。

而是：

```text
新能力
    ↓
封装成 Tool
    ↓
注册到 ToolRegistry
    ↓
Agent 自动调用
```

---

## 41. 本章总结

Chapter 8 可以用一句话总结：

```text
本章把 HelloAgents 从“会调用工具的 Agent 框架”，升级成“具备记忆、检索和真实 Paper RAG 项目集成能力的 Agent 应用”。
```

完成后的能力包括：

```text
Memory：
    WorkingMemory
    SemanticMemory
    MemoryManager
    MemoryTool

RAG：
    Document
    TextSplitter
    SimpleVectorRetriever
    RAGTool

真实项目集成：
    PaperRAGTool
    EngineeredRAG adapter

最终应用：
    PaperResearchAgentApp
    run_paper_research_agent.py
```

本章最重要的工程思想是：

```text
Agent 不应该什么都自己实现。
Agent 应该通过 ToolRegistry 调用外部能力。
```

而你之前的 Paper RAG 项目，正是通过 `PaperRAGTool` 变成了当前 Agent 框架的一项核心能力。