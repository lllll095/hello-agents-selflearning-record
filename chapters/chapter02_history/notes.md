# Chapter 2：智能体发展史

## 0. 本章目标

本章目标不是背 AI 历史，而是理解：

```text
为什么现代 Agent 会发展成 LLM + Tool + Memory + Planning + Feedback 的结构？
```

第一章我们已经实现了一个最小 Agent Loop：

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

第二章要回答的是：

```text
Agent 为什么不是一开始就是这样？
早期智能体是什么样？
规则系统为什么会失败？
LLM 为什么让 Agent 重新变得可行？
现代 Agent 和早期 Agent 到底有什么联系？
```

本章对应代码文件：

```text
chapters/chapter02_history/demo_eliza_rule_bot.py
```

---

## 1. 智能体发展的主线

智能体的发展可以粗略理解为：

```text
符号主义 / 规则系统
    ↓
专家系统
    ↓
早期对话机器人
    ↓
多模块协作思想
    ↓
神经网络与强化学习
    ↓
预训练大语言模型
    ↓
LLM Agent
```

这一条线背后的核心变化是：

```text
从“人手写规则”
变成“模型从数据中学习能力”
再变成“模型通过工具和环境反馈完成任务”
```

也就是说，现代 Agent 并不是凭空出现的。

它继承了早期 AI 的很多思想，比如：

1. 规则系统中的流程控制。
2. 专家系统中的知识组织。
3. 早期对话机器人中的模式匹配。
4. 强化学习中的智能体-环境交互。
5. 多智能体思想中的模块协作。
6. 大语言模型中的通用语言理解和推理能力。

---

## 2. 早期符号主义智能体

### 2.1 基本思想

早期 AI 的一个重要路线是符号主义。

它认为智能可以被表示成：

```text
符号
逻辑
规则
推理
```

典型形式是：

```text
IF 条件 THEN 结论
```

例如：

```text
IF 用户发烧 AND 用户咳嗽
THEN 用户可能有呼吸道感染
```

或者：

```text
IF 任务需要天气信息
THEN 调用天气查询模块
```

这种系统的优势是：

1. 可解释性强。
2. 行为可控。
3. 适合封闭领域。
4. 规则明确，容易调试。

但是它的问题也很明显：

1. 规则需要人工编写。
2. 规则数量会快速爆炸。
3. 很难覆盖开放世界。
4. 缺乏常识。
5. 对语言变化非常敏感。
6. 遇到规则外输入时容易失效。

---

### 2.2 知识获取瓶颈

符号主义和专家系统最大的问题是：

```text
知识获取瓶颈
```

也就是说，系统需要大量人工知识。

但是现实世界中的知识太多、太碎、太动态，很难完全写进规则库。

例如，如果要写一个医学专家系统，需要专家不断提供：

```text
症状规则
诊断规则
药物规则
禁忌规则
病史规则
风险规则
```

这非常昂贵，也很难维护。

这也是为什么后来的 AI 逐渐转向：

```text
从数据中学习
```

而不是完全依赖人工规则。

---

## 3. 专家系统

专家系统可以看作早期智能体的重要形式。

它通常包含：

```text
知识库
推理机
规则集合
用户输入接口
解释模块
```

其中：

```text
知识库：保存专家知识
推理机：根据规则进行推理
```

例如：

```text
用户输入症状
    ↓
系统匹配医学规则
    ↓
推理可能疾病
    ↓
输出诊断建议
```

专家系统在一些封闭领域曾经非常有用。

但是它的问题是：

```text
开放世界太复杂，规则写不完。
```

所以它更适合：

1. 规则稳定的领域。
2. 输入格式比较规范的领域。
3. 任务边界清楚的领域。

不适合：

1. 开放域对话。
2. 长链复杂任务。
3. 模糊语义理解。
4. 需要大量常识的任务。

---

## 4. ELIZA：早期对话机器人的代表

### 4.1 ELIZA 的基本思想

ELIZA 是早期对话机器人的代表。

它看起来像是在和用户聊天，但本质上主要是：

```text
模式匹配 + 模板回复
```

例如用户输入：

```text
I need help
```

系统匹配规则：

```text
I need (.*)
```

捕获到：

```text
help
```

然后套用模板：

```text
Why do you need {0}?
```

最终输出：

```text
Why do you need help?
```

这看起来有点像理解了用户，但其实它只是规则匹配。

---

### 4.2 本章代码中的 ELIZA

本章代码文件是：

```text
chapters/chapter02_history/demo_eliza_rule_bot.py
```

核心代码结构：

```text
demo_eliza_rule_bot.py
│
├── RULES
│   └── 规则库：输入模式 → 回复模板
│
├── PRONOUN_SWAP
│   └── 人称转换表
│
├── swap_pronouns()
│   └── 把 my/me/I 等转换成 your/you
│
├── respond()
│   └── 根据规则生成回复
│
└── chat()
    └── 交互式聊天循环
```

---

### 4.3 RULES：规则库

代码中的：

```python
RULES = {
    r"I need (.*)": [
        "Why do you need {0}?",
        "Would it really help you to get {0}?",
        "Are you sure you need {0}?",
    ],
    ...
}
```

就是一个简单规则库。

每条规则包含：

```text
正则表达式模式
回复模板列表
```

例如：

```python
r"I need (.*)"
```

可以匹配：

```text
I need help
I need my family
I need more time
```

其中 `(.*)` 会捕获后面的内容。

---

### 4.4 respond()：规则匹配核心

核心函数是：

```python
def respond(user_input: str) -> str:
    for pattern, responses in RULES.items():
        match = re.search(pattern, user_input, re.IGNORECASE)

        if match:
            captured = match.group(1) if match.groups() else ""
            transformed = swap_pronouns(captured)
            template = random.choice(responses)
            return template.format(transformed)

    return "Please go on."
```

它的流程是：

```text
用户输入
    ↓
逐条匹配规则
    ↓
找到第一条匹配规则
    ↓
提取匹配内容
    ↓
做人称转换
    ↓
随机选择一个回复模板
    ↓
生成回复
```

所以 ELIZA 的“智能”来自：

```text
人工规则 + 模板回复
```

而不是模型理解。

---

### 4.5 人称转换

代码中的：

```python
PRONOUN_SWAP = {
    "i": "you",
    "me": "you",
    "my": "your",
    "you": "I",
    "your": "my",
}
```

用于把用户的话转换成系统回复中的第二人称。

例如用户说：

```text
I need my family
```

捕获内容是：

```text
my family
```

转换后是：

```text
your family
```

于是回复可以是：

```text
Why do you need your family?
```

这让回复看起来更自然。

---

## 5. 运行方式

在项目根目录运行：

```powershell
python chapters/chapter02_history/demo_eliza_rule_bot.py
```

然后输入：

```text
I need help
```

可能得到：

```text
ELIZA: Why do you need help?
```

输入：

```text
I am nervous
```

可能得到：

```text
ELIZA: How long have you been nervous?
```

输入：

```text
My mother makes me sad
```

可能得到：

```text
ELIZA: Tell me more about your mother.
```

退出：

```text
quit
```

或者：

```text
exit
```

---

## 6. ELIZA 和现代 LLM Agent 的区别

ELIZA 的流程是：

```text
User Input
    ↓
Rule Matching
    ↓
Template Response
```

第一章的现代 Agent Loop 是：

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

核心区别：

| 对比维度 | ELIZA / 规则系统 | 现代 LLM Agent |
|---|---|---|
| 决策方式 | 人工规则匹配 | LLM 动态判断 |
| 知识来源 | 人写规则 | 预训练知识 + 工具 + 记忆 |
| 是否能规划 | 基本不能 | 可以分解任务 |
| 是否能调用工具 | 一般不能 | 可以 |
| 是否有 Observation | 没有真正环境反馈 | 有工具反馈 |
| 是否能处理开放问题 | 很弱 | 更强 |
| 可扩展性 | 规则越多越难维护 | 可以通过工具和状态扩展 |
| 主要问题 | 僵硬、脆弱、覆盖不足 | 幻觉、稳定性、成本、评估困难 |

---

## 7. 为什么规则系统会失败

规则系统失败的主要原因不是“规则没用”，而是：

```text
开放世界太复杂，规则写不完。
```

具体来说：

### 7.1 输入变化太多

用户可能用很多方式表达同一个意思：

```text
I need help.
Can you help me?
I don't know what to do.
I'm stuck.
Could you give me advice?
```

如果靠手写规则，需要覆盖大量表达方式。

---

### 7.2 语义理解困难

规则系统主要看表面模式。

它不真正理解：

```text
用户真正的意图
上下文关系
隐含信息
常识
情绪
目标
```

比如：

```text
I am not unhappy.
```

规则系统可能只看到：

```text
unhappy
```

然后误判用户很难过。

---

### 7.3 组合爆炸

规则之间可能互相影响。

随着规则越来越多，会出现：

```text
规则冲突
优先级混乱
维护困难
边界情况越来越多
```

这就是规则系统的扩展性问题。

---

### 7.4 缺少学习能力

传统规则系统不会自动从大量数据中学习。

如果遇到新表达、新知识、新领域，通常需要人重新写规则。

而 LLM 可以通过预训练获得大量语言模式和世界知识。

---

## 8. 现代 Agent 并没有完全抛弃规则

这一点非常重要。

现代 Agent 不是：

```text
完全不用规则，全靠 LLM
```

而是：

```text
LLM + 规则 + 工具 + 状态 + 反馈
```

例如第一章的代码中，仍然有很多规则：

```text
必须输出 JSON
每次只能调用一个 action
工具名必须在列表里
最大步数 max_steps
如果 action 是 finish 就停止
如果工具名不存在就返回错误
```

这些都是规则。

区别是：

```text
早期系统：规则负责几乎全部智能
现代 Agent：规则负责边界和流程，LLM 负责开放式理解和决策
```

这是第二章最重要的理解。

---

## 9. 多模块协作思想

早期 AI 中还有一个重要思想：

```text
复杂智能可以由多个简单模块协作产生。
```

这和现代 Agent 很接近。

现代系统里常见的分工是：

```text
Planner：负责规划
Retriever：负责检索
Generator：负责生成
Verifier：负责验证
Executor：负责执行工具
Memory：负责保存长期信息
```

复杂任务不是由一个函数完成，而是由多个模块协作完成。

这也解释了为什么后面会出现：

```text
Multi-Agent
Workflow Agent
LangGraph
AutoGen
AgentScope
```

这些框架。

---

## 10. 强化学习中的 Agent 思想

强化学习里的 Agent 通常包含：

```text
Agent
Environment
Action
State
Reward
Policy
```

基本循环是：

```text
Agent observes state
    ↓
Agent chooses action
    ↓
Environment returns next state and reward
    ↓
Agent updates policy
```

这和 LLM Agent 的循环非常像：

```text
LLM observes history
    ↓
LLM chooses tool action
    ↓
Tool returns observation
    ↓
LLM continues reasoning
```

对应关系：

| 强化学习 | LLM Agent |
|---|---|
| State | History / AgentState |
| Action | Tool Call |
| Environment | Tools / External World |
| Observation | Tool Result |
| Policy | LLM decision behavior |
| Reward | Evaluation / Feedback |

虽然现代 LLM Agent 不一定真的在线学习 policy，但它借用了很多“智能体-环境交互”的思想。

---

## 11. LLM 为什么改变了 Agent

大语言模型让 Agent 重新变得有用，主要因为它提供了三种能力：

### 11.1 通用语言理解

LLM 可以理解开放式自然语言输入。

用户不需要按照固定格式说话。

例如：

```text
帮我看看今天北京适合去哪玩
```

LLM 可以理解这里隐含了：

```text
需要查询天气
需要推荐活动
需要根据天气调整推荐
```

---

### 11.2 通用知识和推理能力

LLM 通过大规模文本训练，获得了很多语言模式和世界知识。

它可以做：

```text
分类
总结
推理
规划
改写
解释
代码生成
```

这让它可以作为 Agent 的“大脑”。

---

### 11.3 工具调用决策能力

LLM 不仅可以回答问题，还可以判断：

```text
什么时候需要调用工具？
应该调用哪个工具？
工具参数是什么？
工具结果够不够？
是否需要继续执行？
什么时候 finish？
```

这正是第一章 Agent Loop 的核心。

---

## 12. 从规则系统到 LLM Agent 的思想升级

可以这样总结：

```text
早期规则系统：
    人写规则，系统按规则反应。

现代 LLM Agent：
    人定义工具和边界，LLM 动态决定行动。
```

或者：

```text
ELIZA:
    用户输入 → 规则匹配 → 模板回复

LLM Agent:
    用户目标 → LLM 决策 → 工具执行 → Observation → 再决策 → 最终答案
```

关键变化是：

```text
系统从“被动匹配输入”
变成“主动围绕目标行动”
```

这就是智能体思想的核心进化。

---

## 13. 和第一章的关系

第一章我们做的是：

```text
LLM + Tool + Observation + Loop
```

第二章告诉我们：

```text
为什么这个结构不是简单聊天机器人，而是智能体。
```

因为它继承并升级了过去的思想：

| 历史阶段 | 对现代 Agent 的影响 |
|---|---|
| 符号主义 | 规则、逻辑、流程控制 |
| 专家系统 | 知识库、推理系统 |
| ELIZA | 对话接口、模式匹配 |
| 多模块思想 | 多 Agent / 多节点工作流 |
| 强化学习 | Agent-Environment-Action-Observation 循环 |
| 预训练模型 | 通用语言理解和推理能力 |
| LLM | Agent 的通用决策大脑 |

---

## 14. 和之前 Paper RAG / LangGraph 项目的关系

你之前做的 Paper RAG / LangGraph 项目是现代 Agent 思想的工程化版本。

它不是 ELIZA 式规则系统。

但它也不是完全自由的 LLM。

它是：

```text
LLM + RAG + workflow + state + rules
```

其中：

```text
Query Router       = 部分规则 + 部分语义判断
Retriever          = 工具 / 外部知识访问
Reranker           = 工具 / 排序模块
Generator          = LLM 生成模块
LangGraph State    = 状态管理
Graph Edges        = 流程规则
Evaluation         = 反馈与质量控制
```

所以第二章给你的启发是：

```text
好的 Agent 工程不是完全依赖 LLM。
好的 Agent 工程要把 LLM、规则、工具、状态、评估结合起来。
```

---

## 15. 本章学习重点

本章最重要的不是记住 ELIZA 的代码，而是理解 5 个问题：

### 问题 1：为什么早期 AI 喜欢用规则系统？

因为规则系统可解释、可控，适合封闭领域。

---

### 问题 2：ELIZA 为什么看起来像理解？

因为它能匹配用户输入中的关键词和句式，并套用合适模板回复。

但这不是真正理解。

---

### 问题 3：为什么规则系统在开放域中会失败？

因为开放世界表达太多，知识太多，常识太复杂，规则写不完。

---

### 问题 4：LLM 为什么适合作为 Agent 的大脑？

因为 LLM 具备通用语言理解、推理、规划和工具调用决策能力。

---

### 问题 5：现代 Agent 是否还需要规则？

需要。

现代 Agent 中，规则主要负责：

```text
边界
格式
流程
安全
权限
停止条件
错误处理
```

LLM 负责：

```text
开放式理解
动态决策
自然语言生成
多步任务规划
```

---

## 16. 本章总结

本章可以用一句话总结：

```text
智能体的发展，是从“人写规则的被动反应系统”，逐渐走向“LLM 驱动的目标导向行动系统”。
```

更具体地说：

```text
ELIZA 代表早期模式匹配式对话系统。
专家系统代表规则和知识库驱动的推理系统。
强化学习强调 Agent 与环境交互。
LLM 提供了通用语言理解和决策能力。
现代 Agent 把 LLM、工具、状态、规则和反馈结合起来。
```

因此，现代 Agent 的核心不是单纯聊天，而是：

```text
围绕用户目标，动态选择行动，并根据反馈持续推进任务。
```

---

## 17. 对后续章节的铺垫

后面章节会在第二章的基础上继续展开：

| 后续章节 | 本章铺垫 |
|---|---|
| Chapter 3：大语言模型基础 | LLM 为什么能作为 Agent 大脑 |
| Chapter 4：经典 Agent 范式 | 如何让 LLM 进行 ReAct / Plan / Reflection |
| Chapter 6：主流 Agent 框架 | 如何用框架管理复杂 Agent 流程 |
| Chapter 7：自建 Agent 框架 | 如何把 Tool、Registry、Executor 抽象出来 |
| Chapter 8：记忆与 RAG | 如何给 Agent 接入外部知识和长期记忆 |
| Chapter 12：Agent 评估 | 如何评估 Agent 的过程和结果 |

第二章的最终理解是：

```text
现代 Agent = 历史上多种 AI 思想的融合：
规则控制 + 语言理解 + 工具调用 + 状态管理 + 环境反馈。
```