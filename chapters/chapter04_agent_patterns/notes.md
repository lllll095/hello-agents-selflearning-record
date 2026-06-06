# Chapter 4：智能体经典范式构建

## 0. 本章目标

本章是 Hello Agents 前半部分最重要的一章之一。

前面三章分别解决了：

```text
Chapter 1：什么是 Agent Loop
Chapter 2：Agent 为什么从规则系统发展到 LLM Agent
Chapter 3：LLM 为什么能作为 Agent 的“大脑”
```

本章开始学习经典 Agent 范式，也就是：

```text
如何组织 LLM 的思考、行动、规划和反思？
```

本章重点学习三种范式：

```text
1. ReAct
2. Plan-and-Solve
3. Reflection
```

对应代码文件：

```text
chapters/chapter04_agent_patterns/
│
├── demo_react_agent.py
├── demo_plan_and_solve.py
├── demo_reflection.py
└── notes.md
```

---

## 1. 本章核心概念

现代 Agent 不只是简单调用 LLM。

它需要把 LLM 的能力组织成某种稳定流程。

本章三种范式分别回答三个问题：

| 范式 | 解决的问题 |
|---|---|
| ReAct | 如何让模型边推理、边行动、边观察 |
| Plan-and-Solve | 如何让模型先规划，再执行 |
| Reflection | 如何让模型先生成，再检查，再改进 |

可以简单记成：

```text
ReAct：
    Thought → Action → Observation → Thought → ...

Plan-and-Solve：
    Plan → Execute → Synthesize

Reflection：
    Draft → Critique → Refine
```

---

## 2. ReAct：Reasoning + Acting

### 2.1 ReAct 是什么

ReAct 来自：

```text
Reasoning + Acting
```

也就是：

```text
推理 + 行动
```

它的核心思想是：

```text
不要让模型直接给最终答案。
让模型先思考下一步需要什么，
然后调用工具，
再根据工具返回的 Observation 继续思考。
```

典型流程：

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
Action
    ↓
Action Input
    ↓
Observation
    ↓
Final Answer
```

---

### 2.2 ReAct 和第一章 Agent Loop 的关系

第一章的 Agent Loop 是：

```text
LLM Output
    ↓
Tool Execution
    ↓
Observation
    ↓
LLM Output
    ↓
Tool Execution
    ↓
Observation
    ↓
Finish
```

ReAct 是把这个过程规范成：

```text
Thought
Action
Action Input
Observation
```

所以可以理解为：

```text
ReAct = 更标准、更清晰、更可读的 Agent Loop。
```

---

### 2.3 ReAct 代码文件

对应文件：

```text
chapters/chapter04_agent_patterns/demo_react_agent.py
```

核心结构：

```text
demo_react_agent.py
│
├── REACT_SYSTEM_PROMPT
│   └── 定义 ReAct 输出格式
│
├── search_knowledge()
│   └── mock 知识检索工具
│
├── calculator()
│   └── 安全数学计算工具
│
├── parse_react_output()
│   └── 解析 Thought / Action / Action Input / Final Answer
│
└── run_react_agent()
    └── 执行 ReAct 循环
```

---

### 2.4 ReAct 中的 System Prompt

ReAct prompt 要求模型输出两种格式之一。

如果需要调用工具：

```text
Thought: 说明下一步需要做什么。
Action: 工具名。
Action Input: 工具输入。
```

如果已经可以回答：

```text
Thought: 我已经获得足够信息，可以回答用户。
Final Answer: 最终答案。
```

这就是 ReAct 的行为协议。

---

### 2.5 ReAct 中的工具

本章 ReAct demo 有两个 mock 工具：

```text
search_knowledge
calculator
```

其中：

```python
search_knowledge(query: str) -> str
```

用于查询本地小知识库。

例如：

```text
Action: search_knowledge
Action Input: ReAct paper year
```

工具返回：

```text
ReAct 论文发表于 2023 年。
```

另一个工具：

```python
calculator(expression: str) -> str
```

用于安全计算数学表达式。

例如：

```text
Action: calculator
Action Input: 3 * 4
```

工具返回：

```text
12
```

---

### 2.6 为什么 calculator 不直接用 eval()

代码里没有直接使用：

```python
eval(expression)
```

因为 `eval()` 可以执行任意 Python 代码，有安全风险。

本章使用：

```python
ast.parse(expression, mode="eval")
```

把表达式解析成语法树，然后只允许：

```text
加法
减法
乘法
除法
乘方
负号
```

这说明真实 Agent 工程中，工具执行一定要考虑安全边界。

---

### 2.7 ReAct Parser

函数：

```python
parse_react_output(text)
```

作用是从模型输出中解析：

```text
Action
Action Input
Final Answer
```

例如模型输出：

```text
Thought: 我需要先查询 ReAct 论文年份。
Action: search_knowledge
Action Input: ReAct paper year
```

Parser 解析出：

```python
kind = "action"
action_name = "search_knowledge"
action_input = "ReAct paper year"
```

如果模型输出：

```text
Thought: 我已经获得足够信息，可以回答用户。
Final Answer: ReAct 论文发表于 2023 年。
```

Parser 解析出：

```python
kind = "finish"
action_name = None
action_input = "ReAct 论文发表于 2023 年。"
```

---

### 2.8 scratchpad

ReAct 中有一个重要概念：

```text
scratchpad
```

可以理解成：

```text
工作草稿纸
```

它保存当前问题、模型每一步的 Thought、Action、Observation。

代码中：

```python
scratchpad = f"Question: {question}"
```

每轮执行后追加：

```text
Thought: ...
Action: ...
Action Input: ...
Observation: ...
```

所以 scratchpad 会逐渐变成：

```text
Question: ...

Thought: ...
Action: search_knowledge
Action Input: ReAct paper year
Observation: ReAct 论文发表于 2023 年。

Thought: ...
Action: calculator
Action Input: 3 * 4
Observation: 12
```

这就是 ReAct 的短期工作记忆。

---

### 2.9 ReAct 运行方式

运行：

```powershell
python chapters/chapter04_agent_patterns/demo_react_agent.py
```

预期流程：

```text
ReAct Step 1
Action: search_knowledge
Observation: ReAct 论文发表于 2023 年。

ReAct Step 2
Action: calculator
Observation: 12

ReAct Step 3
Final Answer: ReAct 论文发表于 2023 年；总共需要 12 小时。
```

---

### 2.10 ReAct 适合什么场景

ReAct 适合：

```text
需要工具调用的问题
需要边查边判断的问题
需要多步观察反馈的问题
信息不确定、需要探索的问题
```

例如：

```text
查询资料后回答
搜索网页后总结
查数据库后计算
调用多个工具完成任务
```

ReAct 的优点是灵活。

缺点是：

```text
可能循环
可能选错工具
可能因为 Observation 理解错误而走偏
需要 parser 和停止条件
```

---

## 3. Plan-and-Solve

### 3.1 Plan-and-Solve 是什么

Plan-and-Solve 的核心思想是：

```text
先规划，再执行。
```

它不像 ReAct 那样每一步动态决定下一步，而是先让模型生成一个完整计划。

流程：

```text
User Question
    ↓
Planner 生成计划
    ↓
Executor 按计划执行
    ↓
Synthesizer 汇总结果
    ↓
Final Answer
```

可以简化成：

```text
Plan → Execute → Synthesize
```

---

### 3.2 ReAct 和 Plan-and-Solve 的区别

ReAct 更像：

```text
边走边想
```

Plan-and-Solve 更像：

```text
先画路线图，再按路线走
```

对比：

| 维度 | ReAct | Plan-and-Solve |
|---|---|---|
| 决策方式 | 每一步动态决策 | 先生成完整计划 |
| 中间状态 | scratchpad | plan + observations |
| 灵活性 | 更灵活 | 更结构化 |
| 风险 | 容易循环或走偏 | 初始计划错了会影响后续 |
| 适合任务 | 探索型任务 | 步骤明确的复杂任务 |

---

### 3.3 Plan-and-Solve 代码文件

对应文件：

```text
chapters/chapter04_agent_patterns/demo_plan_and_solve.py
```

核心结构：

```text
demo_plan_and_solve.py
│
├── search_knowledge()
│   └── mock 知识检索工具
│
├── calculator()
│   └── 数学计算工具
│
├── PLANNER_SYSTEM_PROMPT
│   └── 让 LLM 输出结构化计划
│
├── SYNTHESIZER_SYSTEM_PROMPT
│   └── 让 LLM 基于执行结果综合答案
│
├── generate_plan()
│   └── Planner
│
├── execute_plan()
│   └── Executor
│
├── synthesize_answer()
│   └── Synthesizer
│
└── run_plan_and_solve_agent()
    └── 总流程控制
```

---

### 3.4 Planner

函数：

```python
generate_plan(llm, question)
```

作用是让 LLM 先生成结构化计划。

Planner 输出 JSON：

```json
{
  "goal": "回答 ReAct 论文年份并计算项目总耗时",
  "steps": [
    {
      "step_id": 1,
      "description": "查询 ReAct 论文年份",
      "tool": "search_knowledge",
      "tool_input": "ReAct paper year"
    },
    {
      "step_id": 2,
      "description": "计算 3 天每天 4 小时的总时长",
      "tool": "calculator",
      "tool_input": "3 * 4"
    },
    {
      "step_id": 3,
      "description": "综合事实和计算结果，生成最终答案",
      "tool": "no_tool",
      "tool_input": ""
    }
  ]
}
```

Planner 只负责计划，不执行工具。

---

### 3.5 Executor

函数：

```python
execute_plan(plan)
```

作用是机械执行 Planner 给出的每一步。

如果：

```text
tool = search_knowledge
```

就调用：

```python
search_knowledge(tool_input)
```

如果：

```text
tool = calculator
```

就调用：

```python
calculator(tool_input)
```

如果：

```text
tool = no_tool
```

就记录：

```text
该步骤不需要调用外部工具，等待最终综合。
```

Executor 本身不做开放式推理。

它只负责：

```text
读计划
执行工具
记录 Observation
```

---

### 3.6 Synthesizer

函数：

```python
synthesize_answer(llm, question, plan, observations)
```

作用是把：

```text
用户原始问题
计划
每一步执行结果
```

交给 LLM，生成最终答案。

这一阶段不再调用工具，只做综合。

---

### 3.7 为什么这里大量使用 json.dumps()

Plan-and-Solve 里有这样的代码：

```python
user_message = json.dumps(
    {
        "question": question,
        "plan": plan,
        "observations": observations,
    },
    ensure_ascii=False,
    indent=2,
)
```

作用是把 Python 字典和列表转换成结构清楚的 JSON 字符串，再发给 LLM。

其中：

```text
ensure_ascii=False
```

表示保留中文，不把中文转成 Unicode 编码。

```text
indent=2
```

表示用 2 个空格缩进，让内容更清楚。

在 Agent 项目中，`json.dumps()` 经常用于：

```text
把工具调用记录放进 history
把 plan 发给 LLM
把 observations 发给 LLM
打印调试信息
保存结构化中间结果
```

---

### 3.8 Plan-and-Solve 运行方式

运行：

```powershell
python chapters/chapter04_agent_patterns/demo_plan_and_solve.py
```

预期输出分三段：

```text
Planning
Solving / Executing
Synthesizing Final Answer
```

理想过程：

```text
Planning:
Step 1 search_knowledge
Step 2 calculator
Step 3 no_tool

Executing:
Observation 1: ReAct 论文发表于 2023 年。
Observation 2: 12

Final Answer:
ReAct 论文发表于 2023 年；3 天每天 4 小时，总共需要 12 小时。
```

---

### 3.9 Plan-and-Solve 适合什么场景

适合：

```text
任务可以拆成明确步骤
需要先列计划
需要多阶段处理
需要结构化执行
```

例如：

```text
写学习计划
调研一个主题
做多步数据分析
分步骤生成报告
先查资料再总结
先规划代码结构再实现
```

优点：

```text
结构清楚
可解释
方便调试
适合复杂任务
```

缺点：

```text
初始计划质量很关键
如果计划错了，后续可能一直错
不如 ReAct 灵活
对突发 Observation 的自适应能力较弱
```

---

## 4. Reflection

### 4.1 Reflection 是什么

Reflection 的核心思想是：

```text
不要完全相信模型第一次生成的答案。
让模型先生成初稿，再审查初稿，再根据审查结果改进。
```

流程：

```text
User Question
    ↓
Draft Answer
    ↓
Critique / Reflection
    ↓
Refined Answer
```

可以简化成：

```text
Generate → Critique → Refine
```

---

### 4.2 Reflection 代码文件

对应文件：

```text
chapters/chapter04_agent_patterns/demo_reflection.py
```

核心结构：

```text
demo_reflection.py
│
├── DRAFT_SYSTEM_PROMPT
│   └── 生成初稿
│
├── REFLECTION_SYSTEM_PROMPT
│   └── 审查初稿
│
├── REFINE_SYSTEM_PROMPT
│   └── 根据反馈改进答案
│
├── generate_draft()
│   └── Stage 1：生成初稿
│
├── reflect_on_answer()
│   └── Stage 2：反思 / 审查
│
├── refine_answer()
│   └── Stage 3：修改答案
│
└── run_reflection_agent()
    └── 总流程控制
```

---

### 4.3 Stage 1：Generate Draft

函数：

```python
generate_draft(llm, question)
```

作用是先生成一个初稿答案。

这一步类似普通 LLM 回答。

代码中使用：

```python
temperature=0.3
```

因为初稿生成可以稍微自然一点，不需要像工具调用那样完全固定。

---

### 4.4 Stage 2：Reflect / Critique

函数：

```python
reflect_on_answer(llm, question, draft)
```

作用是让 LLM 扮演严格审查器，检查初稿质量。

审查维度包括：

```text
是否回答了用户问题
概念是否清楚
结构是否清楚
是否有具体例子
是否遗漏关键点
是否有含糊或误导表达
```

它要求模型输出 JSON：

```json
{
  "overall_quality": "good / medium / poor",
  "strengths": ["优点1", "优点2"],
  "weaknesses": ["问题1", "问题2"],
  "missing_points": ["遗漏点1", "遗漏点2"],
  "revision_suggestions": ["修改建议1", "修改建议2"]
}
```

结构化审查结果的好处是：

```text
后续 refine 阶段可以更稳定地使用这些反馈。
```

---

### 4.5 Stage 3：Refine Answer

函数：

```python
refine_answer(llm, question, draft, reflection)
```

作用是把：

```text
用户原始问题
初稿答案
结构化反思反馈
```

一起发给 LLM，让它生成最终答案。

这一步不是简单说“再写一遍”，而是明确要求：

```text
补上遗漏点
修正含糊表达
结构更清楚
面向初学者
```

---

### 4.6 Reflection 运行方式

运行：

```powershell
python chapters/chapter04_agent_patterns/demo_reflection.py
```

预期输出三段：

```text
Stage 1: Generate Draft
Stage 2: Reflect / Critique
Stage 3: Refine Answer
```

重点观察：

```text
[Draft Answer]
[Parsed Reflection]
[Final Answer]
```

尤其要看：

```text
Reflection 是否指出了初稿的问题
Final Answer 是否真的根据问题改进了
```

---

### 4.7 Reflection 适合什么场景

适合：

```text
写作润色
答案质量提升
代码解释优化
论文摘要修改
面试回答改进
复杂概念讲解
检查遗漏点
```

优点：

```text
能提升答案完整性
能发现部分遗漏
能改善结构和表达
适合教学、写作、总结
```

缺点：

```text
会增加 LLM 调用次数和成本
反思器本身也可能犯错
不能保证事实正确
不等于真实外部验证
```

特别要注意：

```text
Reflection 能提升表达和结构质量，但不是事实验证器。
```

如果任务涉及事实性信息，最好结合：

```text
搜索工具
RAG
数据库
引用来源
外部校验
```

---

## 5. 三种范式总对比

| 范式 | 基本流程 | 主要优势 | 主要风险 | 适合场景 |
|---|---|---|---|---|
| ReAct | Thought → Action → Observation | 灵活，能边做边查 | 可能循环或走偏 | 工具调用、信息查询、探索型任务 |
| Plan-and-Solve | Plan → Execute → Synthesize | 结构清楚，适合复杂任务 | 初始计划错会影响后续 | 多步骤任务、计划生成、报告型任务 |
| Reflection | Draft → Critique → Refine | 提升答案质量 | 不能保证事实正确，成本更高 | 写作、总结、解释、代码审查 |

---

## 6. 三种范式如何选择

### 6.1 什么时候用 ReAct

如果任务需要：

```text
查资料
调用工具
根据工具结果继续判断
信息不确定
边探索边执行
```

优先考虑 ReAct。

例子：

```text
帮我查一下某个技术的最新进展并总结
查询天气后推荐活动
搜索资料后回答问题
调用计算器和检索工具完成问题
```

---

### 6.2 什么时候用 Plan-and-Solve

如果任务需要：

```text
步骤拆解
先做计划
按计划执行
最终汇总
```

优先考虑 Plan-and-Solve。

例子：

```text
制定学习计划
设计项目结构
完成调研报告
分步骤处理一个复杂任务
```

---

### 6.3 什么时候用 Reflection

如果任务需要：

```text
提高回答质量
检查遗漏
优化表达
改进结构
二次修改
```

优先考虑 Reflection。

例子：

```text
润色文章
改进论文摘要
检查代码解释是否清楚
优化面试回答
让答案更适合初学者
```

---

## 7. 三种范式可以组合使用

真实 Agent 系统中，这三种范式不是互斥的。

可以组合成：

```text
Plan → ReAct Execute → Reflection
```

也就是说：

```text
先规划整体任务
每一步用 ReAct 调用工具
最后用 Reflection 检查和改进答案
```

例如一个 Deep Research Agent 可以是：

```text
1. Plan
   先规划需要查哪些方面

2. ReAct
   每一步搜索、阅读、提取信息

3. Synthesize
   汇总资料生成报告

4. Reflection
   检查报告是否完整、是否有遗漏、是否表达清楚
```

这也是后面更复杂 Agent 项目的核心思想。

---

## 8. 和第一章的关系

第一章实现的是最小 Agent Loop：

```text
LLM decides action
    ↓
Tool execution
    ↓
Observation
    ↓
LLM decides next action
```

第四章是在第一章基础上进一步规范：

```text
ReAct：
    把 Agent Loop 显式写成 Thought / Action / Observation

Plan-and-Solve：
    把 Agent 拆成 Planner / Executor / Synthesizer

Reflection：
    把 Agent 输出拆成 Draft / Critique / Refine
```

所以第一章是底层循环，本章是经典组织方式。

---

## 9. 和第二章的关系

第二章学习了规则系统和 ELIZA。

ELIZA 是：

```text
用户输入
    ↓
规则匹配
    ↓
模板回复
```

第四章这些范式是：

```text
用户目标
    ↓
LLM 推理 / 规划 / 反思
    ↓
工具调用或答案生成
    ↓
反馈或改进
```

区别在于：

```text
ELIZA 是被动匹配输入。
现代 Agent 是围绕目标主动组织行动。
```

但现代 Agent 仍然保留规则：

```text
ReAct 输出格式是规则
Plan JSON schema 是规则
Reflection 审查维度是规则
max_steps 是规则
tool list 是规则
```

所以现代 Agent 不是完全抛弃规则，而是：

```text
用规则约束流程，用 LLM 负责开放式理解和决策。
```

---

## 10. 和第三章的关系

第三章学习了：

```text
messages
system prompt
temperature
structured output
LLM as decision maker
```

第四章全部用到了：

```text
ReAct 依赖 system prompt 规定格式
Plan-and-Solve 依赖 JSON 结构化输出
Reflection 依赖结构化 critique
temperature=0 用于稳定工具调用和 JSON 输出
parser 用于把模型输出转换成程序行为
```

所以第三章是 LLM 调用基础，第四章是 Agent 范式应用。

---

## 11. 和之前 Paper RAG / LangGraph 项目的关系

你之前的 Paper RAG / LangGraph workflow 已经体现了这些思想。

### 11.1 和 ReAct 的关系

如果你的系统需要让 LLM 动态决定：

```text
是否检索
检索什么
是否重排
是否继续查
是否生成答案
```

这就接近 ReAct。

---

### 11.2 和 Plan-and-Solve 的关系

你的 workflow：

```text
query router
retriever
reranker
generator
evaluator
report exporter
```

本质上是一个固定计划：

```text
先判断任务
再检索
再重排
再生成
再评估
```

这更接近工程化的 Plan-and-Solve / Workflow Agent。

---

### 11.3 和 Reflection 的关系

如果你在生成答案后再加一个：

```text
answer reviewer
faithfulness checker
citation checker
rewrite node
```

那就是 Reflection 思想。

它可以用于：

```text
检查回答是否基于证据
检查有没有遗漏
检查引用是否合理
改写最终答案
```

---

## 12. 工程实现角度的理解

从工程角度看：

```text
ReAct = 循环控制 + 工具解析 + scratchpad
Plan-and-Solve = 结构化 plan + executor + observations
Reflection = 多阶段 LLM 调用 + critique schema
```

这三种范式都不是神秘算法，而是：

```text
Prompt 设计
输出格式约束
状态管理
工具调用
流程控制
```

的组合。

---

## 13. 常见问题

### 13.1 ReAct 的 Thought 一定要显示出来吗？

学习阶段可以显示，因为它帮助理解模型如何决策。

真实产品中，有时不直接展示完整 Thought，而是展示简洁解释或执行日志。

---

### 13.2 Plan-and-Solve 的计划一定正确吗？

不一定。

Plan 是 LLM 生成的，也可能：

```text
漏步骤
工具选错
顺序不合理
参数不完整
```

所以真实系统中常常需要：

```text
plan validation
plan revision
human approval
execution feedback
```

---

### 13.3 Reflection 一定能让答案变好吗？

不一定。

Reflection 常常能改善结构和表达，但不能保证事实正确。

如果初稿事实错了，反思模型也可能没发现。

所以事实型任务最好结合：

```text
RAG
search
database
citation
external verifier
```

---

### 13.4 三种范式哪种最好？

没有绝对最好。

应该根据任务选择：

```text
需要工具探索：ReAct
步骤明确复杂任务：Plan-and-Solve
答案质量改进：Reflection
```

复杂系统通常组合使用。

---

## 14. 本章学习重点

本章最重要的是掌握以下结论：

### 结论 1：ReAct 是标准 Agent Loop

ReAct 把 Agent 执行过程显式写成：

```text
Thought → Action → Observation
```

它适合工具调用和动态探索。

---

### 结论 2：Plan-and-Solve 强调先规划

Plan-and-Solve 把任务拆成：

```text
Planner → Executor → Synthesizer
```

适合步骤明确的复杂任务。

---

### 结论 3：Reflection 强调自我改进

Reflection 把生成过程拆成：

```text
Draft → Critique → Refine
```

适合提升答案质量和检查遗漏。

---

### 结论 4：范式本质是流程组织

这些范式不是魔法，而是：

```text
Prompt + State + Parser + Tool + Loop
```

的不同组织方式。

---

### 结论 5：真实 Agent 往往组合多种范式

复杂系统常见结构是：

```text
Plan → ReAct Execute → Reflection
```

也就是：

```text
先规划
再边执行边观察
最后审查和改进
```

---

## 15. 本章总结

本章可以用一句话总结：

```text
Chapter 4 学的是如何把 LLM 的推理、工具调用、规划和反思组织成稳定的 Agent 工作流。
```

三种经典范式分别是：

```text
ReAct：
    让模型边思考边行动，适合工具调用。

Plan-and-Solve：
    让模型先规划再执行，适合复杂多步骤任务。

Reflection：
    让模型先生成再审查再改进，适合提升答案质量。
```

本章之后，我们已经掌握了现代 Agent 的几个核心构件：

```text
LLM
Tool
Observation
History / State
Parser
Agent Loop
Planner
Executor
Synthesizer
Critic
Refiner
```

后续章节会进一步学习：

```text
Agent 框架
LangGraph
自建 AgentCore
Memory
RAG
上下文工程
评估
DeepResearch Agent
```

也就是说，从本章开始，我们已经不只是“会跑 Agent demo”，而是在学习 Agent 架构的基本设计模式。