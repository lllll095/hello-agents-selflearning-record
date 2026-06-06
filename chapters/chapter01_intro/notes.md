# Chapter 1：初识智能体

## 0. 本章目标

本章目标不是做一个复杂项目，而是理解 AI Agent 的最小工作机制。

我们要掌握：

1. 什么是 Agent。
2. Agent 和普通 LLM 调用有什么区别。
3. Agent Loop 是怎么运行的。
4. Tool、Observation、History、Parser 分别起什么作用。
5. 这一章和之前 Paper RAG / LangGraph workflow 项目有什么关系。

本章对应代码文件：

```text
chapters/chapter01_intro/demo_basic_agent.py
```

---

## 1. 核心概念

### 1.1 普通 LLM 调用

普通大模型调用通常是：

```text
User Query
    ↓
LLM
    ↓
Final Answer
```

也就是说，模型直接根据用户输入生成答案。

这种方式适合简单问答，比如：

```text
用户：什么是 AI Agent？
模型：AI Agent 是……
```

但是它的问题是：

1. 不能主动调用外部工具。
2. 不能访问实时信息。
3. 不会显式分步骤执行任务。
4. 没有真正的“行动”和“反馈”机制。

---

### 1.2 Agent 调用

Agent 不是一次性问答，而是一个循环系统：

```text
User Goal
    ↓
LLM decides next action
    ↓
Tool execution
    ↓
Observation
    ↓
LLM decides next action again
    ↓
...
    ↓
Final Answer
```

也就是说，Agent 会不断重复：

```text
思考 → 行动 → 观察 → 再思考
```

英文里经常写成：

```text
Thought → Action → Observation
```

本章代码里使用的是：

```text
LLM Output → Tool Call → Observation → History Update
```

---

### 1.3 Agent 的最小组成

一个最小 Agent 至少包含 5 个部分：

| 组成部分 | 作用 |
|---|---|
| LLM | 理解用户目标，决定下一步动作 |
| Tools | 外部工具，负责执行具体任务 |
| Parser | 把 LLM 输出解析成 Python 可执行的工具调用 |
| Agent Loop | 控制多轮执行过程 |
| History / State | 保存用户目标、工具调用和观察结果 |

在本章代码中，它们对应为：

| Agent 组件 | 代码实现 |
|---|---|
| LLM | `LLMClient` |
| Tools | `get_weather()`、`recommend_activity()` |
| Parser | `extract_json()` |
| Agent Loop | `run_basic_agent()` |
| History / State | `history` 列表 |

---

## 2. 本章代码结构

本章代码文件：

```text
chapters/chapter01_intro/demo_basic_agent.py
```

整体结构如下：

```text
demo_basic_agent.py
│
├── 0. 导入项目根目录
│
├── 1. AGENT_SYSTEM_PROMPT
│   └── 定义 Agent 的行为规则和输出格式
│
├── 2. Tools
│   ├── get_weather()
│   └── recommend_activity()
│
├── 3. Parser
│   └── extract_json()
│
├── 4. Agent Loop
│   └── run_basic_agent()
│
└── 5. main
    └── 设置测试 query 并运行 Agent
```

---

## 3. 关键代码解释

### 3.1 导入项目根目录

代码：

```python
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
```

因为当前文件在：

```text
chapters/chapter01_intro/demo_basic_agent.py
```

而通用的大模型调用类在：

```text
src/core/llm_client.py
```

所以我们需要把项目根目录加入 Python 的模块搜索路径。

否则直接运行：

```powershell
python chapters/chapter01_intro/demo_basic_agent.py
```

可能会报错：

```text
ModuleNotFoundError: No module named 'src'
```

---

### 3.2 System Prompt

代码中的：

```python
AGENT_SYSTEM_PROMPT = """
...
"""
```

是整个 Agent 的行为说明书。

它告诉大模型：

1. 你不是普通聊天助手。
2. 你需要一步一步调用工具。
3. 你每次只能输出一个 action。
4. 你必须用 JSON 格式输出。
5. 你不能编造工具结果。
6. 如果任务完成，就调用 `finish`。

本章使用的工具调用格式是：

```json
{
  "thought": "说明为什么要调用这个工具",
  "action": {
    "name": "工具名",
    "arguments": {
      "参数名": "参数值"
    }
  }
}
```

最终回答格式是：

```json
{
  "thought": "我已经获得足够信息，可以回答用户。",
  "action": {
    "name": "finish",
    "arguments": {
      "answer": "最终回答"
    }
  }
}
```

这个 Prompt 很重要，因为 Agent 的稳定性很大程度取决于输出格式是否清楚。

---

### 3.3 Tools：工具函数

本章有两个工具：

```python
def get_weather(city: str) -> str:
    ...
```

和：

```python
def recommend_activity(city: str, weather: str) -> str:
    ...
```

#### get_weather()

作用是模拟天气查询。

它现在没有调用真实天气 API，而是用了一个假的天气数据库：

```python
weather_database = {
    "北京": "晴天，气温 26 摄氏度，适合户外活动。",
    "上海": "小雨，气温 22 摄氏度，更适合室内活动。",
    "杭州": "多云，气温 24 摄氏度，适合城市漫步。",
    "Seattle": "阴天，气温 16 摄氏度，可能有小雨。",
    "New York": "晴天，气温 23 摄氏度，适合户外游览。",
}
```

这里故意不接真实 API，是为了让我们先专注 Agent 架构本身。

第一章重点不是天气查询，而是理解：

```text
LLM 如何决定调用工具？
Python 如何执行工具？
工具结果如何返回给 LLM？
```

#### recommend_activity()

作用是根据天气推荐活动。

比如：

```text
如果天气中包含“雨”，推荐室内活动。
如果天气中包含“晴”，推荐户外活动。
如果天气中包含“多云”或“阴天”，推荐轻量户外活动加室内备选。
```

这说明工具不一定非得是外部 API。

工具可以是：

1. 一个普通 Python 函数。
2. 一个数据库查询。
3. 一个搜索引擎 API。
4. 一个 RAG 检索器。
5. 一个代码执行器。
6. 一个文件读写模块。

---

### 3.4 AVAILABLE_TOOLS：工具注册表

代码：

```python
AVAILABLE_TOOLS = {
    "get_weather": get_weather,
    "recommend_activity": recommend_activity,
}
```

这个字典就是最简单的 Tool Registry。

它的作用是把：

```text
工具名称字符串
```

映射到：

```text
真正的 Python 函数
```

例如模型输出：

```json
{
  "action": {
    "name": "get_weather",
    "arguments": {
      "city": "北京"
    }
  }
}
```

Python 就可以通过：

```python
tool_func = AVAILABLE_TOOLS["get_weather"]
```

找到真正要执行的函数：

```python
get_weather
```

然后执行：

```python
tool_func(city="北京")
```

这就是 Tool Calling 的最小原理。

---

### 3.5 Parser：解析模型输出

代码：

```python
def extract_json(text: str) -> Dict[str, Any]:
    ...
```

作用是把 LLM 输出的文本解析成 Python 字典。

虽然我们要求模型输出纯 JSON，但模型有时候可能会输出：

```text
好的，下面是工具调用：

{
  "thought": "...",
  "action": {
    ...
  }
}
```

所以 `extract_json()` 做了两层处理：

第一层，尝试直接解析：

```python
json.loads(text)
```

如果失败，第二层用正则表达式从文本里提取 JSON：

```python
re.search(r"\{.*\}", text, re.DOTALL)
```

这一步很重要。

因为大模型输出的是自然语言文本，而 Python 程序需要结构化对象。

Parser 就是连接：

```text
LLM 文本输出
```

和：

```text
Python 程序执行
```

之间的桥梁。

---

### 3.6 Agent Loop：核心循环

核心函数：

```python
def run_basic_agent(user_query: str, max_steps: int = 5) -> str:
    ...
```

它的执行流程是：

```text
1. 初始化 LLMClient
2. 把用户请求放入 history
3. 开始循环
4. 把当前 history 发给 LLM
5. LLM 输出 thought 和 action
6. Parser 解析 action
7. 如果 action 是 finish，则返回最终答案
8. 如果 action 是工具，则执行工具
9. 把 Observation 加入 history
10. 进入下一轮循环
```

对应代码逻辑：

```python
for step in range(1, max_steps + 1):
    current_context = "\n\n".join(history)

    llm_output = llm.chat(
        user_message=current_context,
        system_message=AGENT_SYSTEM_PROMPT,
    )

    parsed = extract_json(llm_output)

    action = parsed["action"]
    action_name = action["name"]
    arguments = action.get("arguments", {})

    if action_name == "finish":
        return arguments.get("answer", "")

    tool_func = AVAILABLE_TOOLS[action_name]
    observation = tool_func(**arguments)

    history.append(...)
    history.append(f"Observation: {observation}")
```

这就是最小 Agent Loop。

---

## 4. 运行方式

### 4.1 激活 conda 环境

在项目根目录运行：

```powershell
conda activate hello-agents
```

如果成功，终端前面会出现：

```text
(hello-agents)
```

---

### 4.2 运行第一章 demo

确保当前在项目根目录：

```powershell
cd C:\Users\22168\Desktop\Working\hello-agents-learning
```

运行：

```powershell
python chapters/chapter01_intro/demo_basic_agent.py
```

---

### 4.3 预期输出

正常情况下会看到类似：

```text
========== Step 1 ==========

[LLM Output]
{
  "thought": "用户想在北京玩半天，我需要先查询北京的天气。",
  "action": {
    "name": "get_weather",
    "arguments": {
      "city": "北京"
    }
  }
}

[Thought]
用户想在北京玩半天，我需要先查询北京的天气。

[Action]
get_weather {'city': '北京'}

[Observation]
晴天，气温 26 摄氏度，适合户外活动。
```

然后第二轮：

```text
========== Step 2 ==========

[LLM Output]
{
  "thought": "我已经知道北京天气是晴天，需要根据天气推荐活动。",
  "action": {
    "name": "recommend_activity",
    "arguments": {
      "city": "北京",
      "weather": "晴天，气温 26 摄氏度，适合户外活动。"
    }
  }
}

[Observation]
北京 今天天气不错，适合户外活动，比如公园散步、城市骑行或参观历史街区。
```

最后第三轮：

```text
========== Step 3 ==========

[LLM Output]
{
  "thought": "我已经获得足够信息，可以回答用户。",
  "action": {
    "name": "finish",
    "arguments": {
      "answer": "今天北京天气晴朗，气温约 26 摄氏度，适合户外活动。你可以考虑去公园散步、城市骑行，或者参观历史街区。"
    }
  }
}

[Final Answer]
今天北京天气晴朗，气温约 26 摄氏度，适合户外活动。你可以考虑去公园散步、城市骑行，或者参观历史街区。
```

---

## 5. 和之前 Paper RAG / LangGraph 项目的关系

本章的天气 Agent 虽然很简单，但结构上和之前的 Paper RAG / LangGraph workflow 是同一类思想。

### 5.1 本章 Agent

本章流程是：

```text
用户：我想在北京玩半天
    ↓
LLM 决定：需要查天气
    ↓
get_weather("北京")
    ↓
Observation：北京晴天
    ↓
LLM 决定：根据天气推荐活动
    ↓
recommend_activity("北京", weather)
    ↓
Observation：推荐户外活动
    ↓
LLM 决定：finish
    ↓
最终回答
```

### 5.2 之前 Paper RAG / LangGraph 项目

你的 Paper RAG 项目流程可以理解为：

```text
用户：问一个论文相关问题
    ↓
Router / Planner 判断是否需要检索
    ↓
Retriever 检索论文 chunk
    ↓
Reranker 重排证据
    ↓
Generator 生成回答
    ↓
Evaluator / Reporter 记录结果
```

### 5.3 对应关系

| Chapter 1 Basic Agent | Paper RAG / LangGraph |
|---|---|
| User request | 用户论文问题 |
| LLM decides action | Query Router / Planner |
| get_weather | Retriever |
| recommend_activity | Generator / Answer Composer |
| Observation | Retrieved chunks / reranked evidence |
| history | LangGraph State |
| finish | END node |
| AVAILABLE_TOOLS | Tool Registry / Node Registry |
| Agent Loop | Graph execution |

所以，第一章的意义是帮助我们理解：

```text
LangGraph workflow 本质上是一个更工程化、更稳定、更可控的 Agent Loop。
```

---

## 6. 本章学习重点

### 6.1 Agent 是循环，不是单次问答

普通 LLM：

```text
输入 → 输出
```

Agent：

```text
输入 → 决策 → 工具 → 观察 → 再决策 → 最终输出
```

本章最重要的是看懂这个循环。

---

### 6.2 LLM 负责决策，工具负责执行

LLM 本身不会真的查天气，也不会真的访问数据库。

它只是决定：

```text
下一步应该调用什么工具？
参数是什么？
什么时候停止？
```

真正执行的是 Python 函数。

所以 Agent 架构里，大模型更像“大脑”，工具更像“手脚”。

---

### 6.3 Observation 会影响下一步

工具执行结果不是装饰，而是下一轮推理的重要输入。

例如：

```text
Observation: 北京晴天
```

会影响下一步选择户外活动。

如果 Observation 是：

```text
Observation: 北京小雨
```

Agent 下一步应该推荐室内活动。

这就是 Agent 和工具之间的反馈闭环。

---

### 6.4 Parser 是关键工程组件

大模型输出的是文本，但程序执行需要结构化数据。

所以必须有 Parser：

```text
LLM text
    ↓
JSON parser
    ↓
Python dict
    ↓
tool_func(**arguments)
```

后面更成熟的做法包括：

1. JSON mode
2. Function Calling
3. Pydantic schema
4. LangChain Tool
5. LangGraph ToolNode

本章先用手写 JSON Parser，是为了看清底层原理。

---

### 6.5 History 是最原始的 State

本章用：

```python
history = []
```

保存所有中间过程。

它包含：

```text
User request
Assistant action
Observation
Assistant action
Observation
...
```

在 LangGraph 里，这个东西会升级成：

```python
AgentState
```

或者：

```python
TypedDict / Pydantic State
```

所以本章的 `history` 是最原始、最简单的状态管理方式。

---

## 7. 常见问题

### 7.1 为什么不用真实天气 API？

因为第一章重点是 Agent Loop，不是 API 接入。

如果一开始就接真实 API，容易被以下问题干扰：

1. 网络问题。
2. API Key 问题。
3. 接口格式问题。
4. 请求超时问题。
5. 数据清洗问题。

所以先用 mock tool，更容易看清 Agent 架构。

---

### 7.2 为什么要求 LLM 输出 JSON？

因为 Python 程序需要知道：

```text
工具名是什么？
参数是什么？
```

如果模型输出普通自然语言，例如：

```text
我觉得应该先查一下北京天气。
```

Python 无法稳定判断要执行什么。

如果模型输出 JSON：

```json
{
  "action": {
    "name": "get_weather",
    "arguments": {
      "city": "北京"
    }
  }
}
```

Python 就可以稳定解析并执行。

---

### 7.3 为什么需要 max_steps？

代码中有：

```python
max_steps: int = 5
```

这是为了防止 Agent 无限循环。

如果模型一直不输出 `finish`，程序可能一直运行。

所以实际 Agent 系统中通常都会设置：

1. 最大步数。
2. 最大 token 数。
3. 最大工具调用次数。
4. 超时时间。
5. 错误重试次数。

---

### 7.4 为什么有时候模型不按格式输出？

因为大模型本质上是生成文本，不是严格程序。

即使 Prompt 要求输出 JSON，它也可能输出：

```text
好的，我将调用工具：
{
  ...
}
```

或者输出不合法 JSON。

所以工程中通常需要：

1. 更严格的 prompt。
2. JSON parser 容错。
3. Function Calling。
4. 输出校验。
5. 失败重试。

---

## 8. 可以做的小实验

### 实验 1：换城市

把代码最后的 query 改成：

```python
query = "我今天想在上海玩半天，请先查一下天气，再根据天气推荐一个合适的活动。"
```

观察 Agent 是否会：

```text
get_weather("上海")
```

并根据“小雨”推荐室内活动。

---

### 实验 2：增加一个城市

在 `weather_database` 中加入：

```python
"南京": "阴天，气温 20 摄氏度，适合轻量户外活动。",
```

然后把 query 改成：

```python
query = "我今天想在南京玩半天，请先查一下天气，再根据天气推荐一个合适的活动。"
```

观察工具结果是否正确影响最终回答。

---

### 实验 3：测试未知城市

把 query 改成：

```python
query = "我今天想在巴黎玩半天，请先查一下天气，再根据天气推荐一个合适的活动。"
```

因为 mock 数据库里没有巴黎，所以 `get_weather()` 会返回：

```text
巴黎 的天气信息暂时未知，可以选择室内外都比较灵活的活动。
```

观察 Agent 是否能处理不完整信息。

---

### 实验 4：修改 max_steps

把：

```python
run_basic_agent(query)
```

改成：

```python
run_basic_agent(query, max_steps=2)
```

观察 Agent 是否可能因为步数不够而无法 finish。

这个实验可以帮助理解为什么真实 Agent 系统需要控制最大执行步数。

---

## 9. 本章总结

本章实现了一个最小 Agent：

```text
User request
    ↓
LLM decides action
    ↓
Python executes tool
    ↓
Observation
    ↓
LLM continues
    ↓
Final answer
```

本章最重要的收获是：

1. Agent 的核心是循环。
2. LLM 负责决策，不直接执行外部动作。
3. Tool 是 Agent 连接外部世界的接口。
4. Observation 是工具返回给 Agent 的反馈。
5. Parser 是模型输出和程序执行之间的桥梁。
6. History 是最简单的状态管理。
7. LangGraph workflow 可以看作更工程化的 Agent Loop。

---

## 10. 和后续章节的关系

本章是后面所有内容的基础。

后续章节会在这个最小 Agent 上逐步升级：

| 后续主题 | 对本章的升级 |
|---|---|
| ReAct | 更规范的 Thought-Action-Observation 推理格式 |
| Plan-and-Solve | 先规划任务，再逐步执行 |
| Reflection | 执行后自我反思和修正 |
| Tool Calling | 用模型原生函数调用替代手写 JSON Parser |
| Memory | 保存长期上下文和用户偏好 |
| RAG Agent | 把检索器作为工具接入 Agent |
| LangGraph | 用图结构管理复杂 Agent 流程 |
| Evaluation | 评估 Agent 的工具选择、过程和最终答案 |
| DeepResearch Agent | 多步搜索、阅读、综合、写报告 |

因此，本章虽然代码简单，但它是整个 Agent 架构的最小原型。
