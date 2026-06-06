# Chapter 3：大语言模型基础

## 0. 本章目标

本章目标是理解：

```text
为什么大语言模型可以作为现代 Agent 的“大脑”？
```

第一章我们实现了一个最小 Agent Loop：

```text
User Request
    ↓
LLM decides action
    ↓
Tool execution
    ↓
Observation
    ↓
LLM decides next action
    ↓
Final Answer
```

第二章我们学习了早期规则系统和 ELIZA，知道了传统规则系统的局限：

```text
规则写不完
开放域语义难处理
缺少动态推理能力
缺少工具调用能力
```

第三章要补上的就是：

```text
LLM 到底提供了什么能力？
为什么它能承担 Agent 中的决策角色？
为什么它仍然需要工具、状态和输出解析器配合？
```

本章对应代码文件：

```text
chapters/chapter03_llm_basics/demo_llm_basics.py
```

本章还更新了通用 LLM 客户端：

```text
src/core/llm_client.py
```

---

## 1. 本章核心概念

本章重点掌握 5 个概念：

```text
1. messages 结构
2. system prompt
3. temperature
4. 结构化 JSON 输出
5. LLM 作为 Agent 决策器
```

这 5 个概念是后面 ReAct、Tool Calling、LangGraph、Memory、RAG Agent 的基础。

---

## 2. LLM 的输入不是单纯字符串

调用大语言模型时，我们不是简单传入一个字符串，而是传入一组 messages。

典型结构是：

```python
messages = [
    {"role": "system", "content": "你是一个擅长解释 AI 概念的老师。"},
    {"role": "user", "content": "什么是 AI Agent？"},
]
```

其中：

| role | 作用 |
|---|---|
| system | 定义模型角色、行为规则、输出格式 |
| user | 用户输入 |
| assistant | 模型历史回复 |

普通问答中，我们常用：

```text
system + user
```

多轮对话中，会出现：

```text
system + user + assistant + user + assistant ...
```

Agent 中还会把工具结果放入上下文，例如：

```text
Observation: 北京当前天气是晴天，26 摄氏度。
```

所以 Agent 的 history / state 本质上也是在组织 messages。

---

## 3. system prompt 的作用

system prompt 是模型行为的上层约束。

例如同样的问题：

```text
什么是 AI Agent？
```

如果 system prompt 是：

```text
你是一个耐心的大学老师，请用适合初学者的方式解释。
```

模型会更偏教学风格。

如果 system prompt 是：

```text
你是一个面试官，请用简洁、项目导向的方式解释。
```

模型会更偏面试回答风格。

这说明 system prompt 可以影响：

```text
角色
语气
详细程度
输出格式
任务边界
是否调用工具
什么时候停止
```

在第一章 Agent 中，system prompt 告诉模型：

```text
你有哪些工具
工具参数是什么
必须输出 JSON
每次只能调用一个 action
不能编造 Observation
任务完成时调用 finish
```

所以 Agent 的 system prompt 不只是提示语，而是 Agent 的行为协议。

---

## 4. temperature 的作用

temperature 控制输出随机性。

简单理解：

```text
temperature 越低，输出越稳定。
temperature 越高，输出越发散。
```

常见选择：

| 场景 | 建议 temperature |
|---|---|
| 工具调用 | 0 或接近 0 |
| JSON 输出 | 0 |
| 分类判断 | 0 |
| Query Router | 0 |
| 代码生成 | 0 到 0.3 |
| 头脑风暴 | 0.7 左右 |
| 创意写作 | 0.8 或更高 |

为什么 Agent 里通常用低 temperature？

因为 Agent 需要稳定执行：

```text
输出合法 JSON
选择正确工具
参数格式稳定
不要随意编造工具名
不要改变协议
```

如果 temperature 太高，模型可能更容易输出多余解释、格式不稳定，导致 parser 失败。

---

## 5. 结构化输出为什么重要

普通聊天只需要自然语言回答。

但是 Agent 不一样。

Agent 需要模型输出可以被程序读取的结构，例如：

```json
{
  "thought": "我需要先查询天气。",
  "action": {
    "name": "get_weather",
    "arguments": {
      "city": "北京"
    }
  }
}
```

Python 程序需要读取：

```python
action_name = parsed["action"]["name"]
arguments = parsed["action"]["arguments"]
```

然后才能执行：

```python
tool_func(**arguments)
```

所以结构化输出是连接：

```text
LLM 决策
```

和：

```text
Python 执行
```

之间的桥梁。

---

## 6. JSON 输出和 Parser

本章代码里有一个函数：

```python
def extract_json(text: str) -> Dict[str, Any]:
    ...
```

它的作用是从模型输出中解析 JSON。

虽然我们要求模型只输出 JSON，但实际模型可能输出：

```text
好的，下面是结果：

{
  "task": "...",
  "need_tool": true
}
```

所以 `extract_json()` 先尝试：

```python
json.loads(text)
```

如果失败，再用正则表达式提取文本中的 JSON 部分：

```python
re.search(r"\{.*\}", text, re.DOTALL)
```

这个函数体现了一个重要工程事实：

```text
LLM 输出不一定完全稳定，所以 Agent 系统需要 parser 和容错机制。
```

后面更成熟的方式包括：

```text
JSON mode
Function Calling
Pydantic schema
LangChain Tool
LangGraph ToolNode
输出校验与重试
```

但第三章先用手写 parser，是为了理解底层原理。

---

## 7. LLM 作为 Agent 决策器

本章最后一个 demo 是：

```python
demo_agent_decision(llm)
```

它让 LLM 判断：

```text
用户请求是否需要工具？
如果需要，调用哪个工具？
参数是什么？
```

例如：

```text
什么是 AI Agent？
```

这类问题不需要实时信息，模型可以输出：

```json
{
  "reason": "这是概念解释，不需要调用外部工具。",
  "tool": "no_tool",
  "arguments": {
    "query": ""
  }
}
```

但是：

```text
今天北京天气怎么样？
```

需要实时天气工具，模型应该输出：

```json
{
  "reason": "用户询问实时天气，需要调用天气工具。",
  "tool": "get_weather",
  "arguments": {
    "query": "北京天气"
  }
}
```

这说明 LLM 不只是回答器，也可以是决策器。

在 Agent 中，LLM 的核心作用往往是：

```text
理解任务
判断是否需要工具
选择工具
填写参数
根据 Observation 决定下一步
判断是否 finish
```

---

## 8. 本章代码结构

本章代码文件：

```text
chapters/chapter03_llm_basics/demo_llm_basics.py
```

代码结构如下：

```text
demo_llm_basics.py
│
├── 0. Make project root importable
│
├── 1. extract_json()
│   └── 从 LLM 输出中解析 JSON
│
├── 2. demo_basic_chat()
│   └── 最普通的大模型问答
│
├── 3. demo_system_prompt_effect()
│   └── 演示 system prompt 对输出风格的影响
│
├── 4. demo_temperature_effect()
│   └── 演示 temperature 对输出随机性的影响
│
├── 5. demo_structured_output()
│   └── 演示结构化 JSON 输出
│
├── 6. demo_agent_decision()
│   └── 演示 LLM 如何作为 Agent 决策器
│
└── 7. main()
    └── 依次运行所有 demo
```

---

## 9. 通用 LLMClient 的升级

本章我们更新了：

```text
src/core/llm_client.py
```

主要升级是让 `chat()` 支持：

```python
temperature: float = 0.0
max_tokens: Optional[int] = None
```

现在可以这样调用：

```python
response = llm.chat(
    user_message="什么是 AI Agent？",
    system_message="你是一个 AI 老师。",
    temperature=0.0,
    max_tokens=300,
)
```

这样做的好处是：

```text
1. 不同章节可以复用同一个 LLMClient
2. 可以控制输出稳定性
3. 可以限制输出长度
4. 后面 Agent 工具调用可以统一设置 temperature=0
```

---

## 10. Demo 1：Basic Chat

函数：

```python
demo_basic_chat(llm)
```

作用：

```text
演示最普通的大模型调用。
```

流程：

```text
user message
    ↓
LLM
    ↓
answer
```

这和第一章 Agent 的区别是：

```text
没有工具
没有 Observation
没有循环
没有 action
```

它只是最基础的 LLM 问答。

---

## 11. Demo 2：System Prompt Effect

函数：

```python
demo_system_prompt_effect(llm)
```

它用同一个问题：

```text
什么是 AI Agent？
```

分别测试两个 system prompt：

```text
你是一个耐心的大学老师，请用适合初学者的方式解释。
```

和：

```text
你是一个面试官，请用简洁、项目导向的方式解释。
```

观察重点：

```text
同样的 user message，因为 system prompt 不同，输出风格会明显不同。
```

这说明 system prompt 是控制 Agent 行为的重要手段。

---

## 12. Demo 3：Temperature Effect

函数：

```python
demo_temperature_effect(llm)
```

它比较：

```text
temperature = 0.0
temperature = 0.8
```

观察重点：

```text
低 temperature 更稳定
高 temperature 更发散
```

但是也要注意：

```text
不同模型对 temperature 的敏感程度不同。
有些模型即使 temperature 较高，输出也可能比较稳定。
```

对 Agent 来说，重点不是追求多样性，而是追求：

```text
稳定
可解析
可执行
可复现
```

所以 Agent 工具调用通常用：

```python
temperature=0.0
```

---

## 13. Demo 4：Structured JSON Output

函数：

```python
demo_structured_output(llm)
```

它要求模型从用户输入中抽取结构化信息：

```json
{
  "task": "用户想完成的任务",
  "location": "地点",
  "time": "时间",
  "need_tool": true
}
```

例如用户输入：

```text
我明天想去北京玩半天，帮我查一下天气并推荐活动。
```

模型应该输出类似：

```json
{
  "task": "查询天气并推荐活动",
  "location": "北京",
  "time": "明天",
  "need_tool": true
}
```

这个 demo 的意义是：

```text
让 LLM 从自然语言中抽取程序可用的信息。
```

这正是 Agent 里工具参数生成的基础。

---

## 14. Demo 5：LLM as Agent Decision Maker

函数：

```python
demo_agent_decision(llm)
```

它给模型三个工具选项：

```text
get_weather
search_web
no_tool
```

然后让模型判断用户请求应该用哪个工具。

测试输入包括：

```text
什么是 AI Agent？
今天北京天气怎么样？
请查询一下 OpenAI 最近发布了什么新模型。
```

观察重点：

```text
概念解释 → no_tool
天气查询 → get_weather
实时信息 → search_web
```

这个 demo 直接连接到第一章的 Agent Loop。

第一章是：

```text
LLM 输出 action → Python 执行 tool
```

第三章这个 demo 只做前半部分：

```text
LLM 判断应该输出哪个 action
```

---

## 15. 运行方式

在项目根目录运行：

```powershell
python chapters/chapter03_llm_basics/demo_llm_basics.py
```

如果想少消耗 token，可以临时修改 `main()`：

```python
def main():
    llm = LLMClient()

    demo_basic_chat(llm)
    demo_system_prompt_effect(llm)
    # demo_temperature_effect(llm)
    # demo_structured_output(llm)
    # demo_agent_decision(llm)
```

等前两个跑通后，再逐个打开后面的 demo。

---

## 16. 预期输出

运行后会依次看到：

```text
Demo 1: Basic Chat
Demo 2: System Prompt Effect
Demo 3: Temperature Effect
Demo 4: Structured JSON Output
Demo 5: LLM as Agent Decision Maker
```

每个 demo 会打印对应结果。

特别要重点观察：

```text
Demo 2：同一个问题，不同 system prompt 输出不同
Demo 4：模型是否输出合法 JSON
Demo 5：模型是否能正确判断是否需要工具
```

---

## 17. 和第一章的关系

第一章实现的是完整 Agent Loop：

```text
User Request
    ↓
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

第三章把第一章中的 LLM 决策能力拆开看：

```text
system prompt 如何控制模型？
temperature 如何影响稳定性？
结构化输出如何被程序解析？
LLM 如何判断是否需要工具？
```

所以第三章是在解释：

```text
第一章里的“大脑”为什么能工作。
```

---

## 18. 和第二章的关系

第二章的 ELIZA 是：

```text
用户输入
    ↓
规则匹配
    ↓
模板回复
```

第三章的 LLM 是：

```text
用户输入
    ↓
模型理解语义
    ↓
生成回答或结构化决策
```

核心区别是：

```text
ELIZA 只能匹配人写好的规则。
LLM 可以处理更开放的表达，并能根据 prompt 输出不同形式的结果。
```

但现代 Agent 并不是完全抛弃规则。

第三章也说明：

```text
system prompt 是规则
JSON schema 是规则
tool list 是规则
temperature 设置是控制策略
parser 是工程规则
```

所以现代 Agent 是：

```text
LLM 的开放式理解能力
+
工程规则的稳定约束
```

---

## 19. 和之前 Paper RAG / LangGraph 项目的关系

你之前的 Paper RAG / LangGraph 项目里，有很多组件本质上也是 LLM 调用。

例如：

```text
Query Router
Answer Generator
Evaluator
Report Writer
```

这些组件是否稳定，主要取决于：

```text
1. system prompt 是否清晰
2. 输入上下文是否充分
3. 输出格式是否可解析
4. temperature 是否合适
5. 是否有 parser 和错误处理
```

例如 Query Router 本质上就是：

```text
用户问题
    ↓
LLM 判断任务类型
    ↓
输出结构化 routing decision
```

这和本章的 `demo_agent_decision()` 非常像。

---

## 20. 本章常见问题

### 20.1 为什么模型没有严格输出 JSON？

因为 LLM 本质上是生成文本，不是严格程序。

解决方式包括：

```text
1. 更明确的 system prompt
2. temperature=0
3. extract_json() 容错解析
4. 输出失败时重试
5. 使用 function calling 或 JSON mode
6. 使用 Pydantic 做 schema 校验
```

---

### 20.2 为什么 temperature=0 也不一定完全一样？

因为不同 API、不同模型服务商、不同后端实现可能仍然有微小差异。

但是总体上：

```text
temperature=0 会比高 temperature 稳定得多。
```

---

### 20.3 为什么不直接让 LLM 自由回答？

因为 Agent 需要程序执行。

自由回答适合聊天。

但 Agent 需要：

```text
选择工具
填写参数
等待 Observation
继续决策
停止执行
```

这些都需要结构化输出。

---

### 20.4 为什么不把所有逻辑都写成规则？

这会退化成第二章的规则系统。

规则系统的问题是：

```text
开放域表达太多
任务变化太多
规则维护困难
语义理解不足
```

所以现代 Agent 的做法是：

```text
LLM 负责语义理解和动态决策
规则负责边界、格式和安全
工具负责外部执行
状态负责过程记录
```

---

## 21. 本章学习重点

本章最重要的 6 个结论：

### 结论 1：LLM 输入是 messages

不是简单字符串，而是由 system/user/assistant 等角色组成的消息序列。

---

### 结论 2：system prompt 控制模型行为

它定义模型角色、任务边界、输出格式和行为规则。

---

### 结论 3：temperature 影响稳定性

Agent 工具调用通常应该使用低 temperature。

---

### 结论 4：结构化输出是 Agent 的基础

没有结构化输出，Python 程序就很难稳定执行工具调用。

---

### 结论 5：LLM 可以做决策器

LLM 可以判断是否需要工具、调用哪个工具、参数是什么、什么时候停止。

---

### 结论 6：LLM 不是完整 Agent

LLM 只是 Agent 的大脑。

完整 Agent 还需要：

```text
Tools
Parser
State / History
Loop
Error Handling
Evaluation
Memory
```

---

## 22. 本章总结

本章可以用一句话总结：

```text
LLM 之所以能成为 Agent 的大脑，是因为它能够理解自然语言目标，并根据 prompt 输出可执行的结构化决策。
```

但是：

```text
LLM 本身不是完整 Agent。
```

完整 Agent 需要：

```text
LLM 负责理解和决策
Tool 负责执行
Observation 负责反馈
State 负责记录
Parser 负责结构化转换
Loop 负责推进任务
```

这也为 Chapter 4 做准备。

Chapter 4 会进入经典 Agent 范式：

```text
ReAct
Plan-and-Solve
Reflection
```

这些范式本质上都是在回答：

```text
如何组织 LLM 的思考、行动、观察、规划和反思？
```