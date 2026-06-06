from pathlib import Path
import sys
import re
import ast
import operator
from typing import Callable, Dict, Optional, Tuple


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.core.llm_client import LLMClient


# =========================
# 1. ReAct System Prompt
# =========================

REACT_SYSTEM_PROMPT = """
你是一个 ReAct Agent。

你需要通过 Thought、Action、Action Input、Observation 的循环来解决问题。

你可以使用以下工具：

1. search_knowledge
   作用：查询本地知识库中的事实信息。
   输入：一个查询字符串。

2. calculator
   作用：计算简单数学表达式。
   输入：一个数学表达式，例如 3 * 4。

你必须严格遵守以下格式之一。

当你需要调用工具时，输出：

Thought: 说明你下一步需要做什么。
Action: 工具名，只能是 search_knowledge 或 calculator。
Action Input: 工具输入。

当你已经得到最终答案时，输出：

Thought: 我已经获得足够信息，可以回答用户。
Final Answer: 最终答案。

规则：
- 每次只能调用一个工具。
- 不要编造 Observation。
- 必须等待工具返回 Observation 后，才能继续推理。
- 如果问题需要事实信息，优先调用 search_knowledge。
- 如果问题需要数学计算，必须调用 calculator。
- 不要输出 Markdown。
"""


# =========================
# 2. Mock Tools
# =========================

KNOWLEDGE_BASE = {
    "react": (
        "ReAct 是 Reasoning and Acting 的缩写。"
        "ReAct 论文题为《ReAct: Synergizing Reasoning and Acting in Language Models》，"
        "发表于 2023 年。它提出让语言模型交替生成推理轨迹和工具行动。"
    ),
    "rag": (
        "RAG 是 Retrieval-Augmented Generation 的缩写。"
        "它通过先检索外部文档，再基于检索证据生成答案，"
        "缓解大模型知识过时和幻觉问题。"
    ),
    "langgraph": (
        "LangGraph 是一个用于构建有状态 LLM 应用的图式框架。"
        "它用节点表示计算步骤，用边表示流程转移，用 State 保存中间状态。"
    ),
}


def search_knowledge(query: str) -> str:
    """
    Search a small local knowledge base.

    This is a mock search tool.
    In a real Agent, this could be replaced by web search, RAG retriever,
    database query, or document search.
    """
    query_lower = query.lower()

    for keyword, content in KNOWLEDGE_BASE.items():
        if keyword in query_lower:
            return content

    return "本地知识库没有找到相关信息。"


# Safe calculator implementation

ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_eval_math(node):
    """
    Safely evaluate a simple arithmetic expression parsed by ast.

    Supported:
    - addition
    - subtraction
    - multiplication
    - division
    - power
    - unary minus
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers are allowed.")

    if isinstance(node, ast.BinOp):
        left = safe_eval_math(node.left)
        right = safe_eval_math(node.right)
        operator_type = type(node.op)

        if operator_type not in ALLOWED_OPERATORS:
            raise ValueError(f"Operator {operator_type} is not allowed.")

        return ALLOWED_OPERATORS[operator_type](left, right)

    if isinstance(node, ast.UnaryOp):
        operand = safe_eval_math(node.operand)
        operator_type = type(node.op)

        if operator_type not in ALLOWED_OPERATORS:
            raise ValueError(f"Unary operator {operator_type} is not allowed.")

        return ALLOWED_OPERATORS[operator_type](operand)

    raise ValueError(f"Unsupported expression: {type(node)}")


def calculator(expression: str) -> str:
    """
    Calculate a simple arithmetic expression safely.

    We do not use eval() directly because eval() can execute arbitrary code.
    """
    try:
        parsed = ast.parse(expression, mode="eval")
        result = safe_eval_math(parsed.body)
        return str(result)
    except Exception as e:
        return f"计算失败：{e}"


AVAILABLE_TOOLS: Dict[str, Callable[[str], str]] = {
    "search_knowledge": search_knowledge,
    "calculator": calculator,
}


# =========================
# 3. ReAct Output Parser
# =========================

def parse_react_output(text: str) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Parse model output in ReAct format.

    Returns
    -------
    tuple:
        kind:
            "finish" or "action"

        action_name:
            tool name if kind == "action", otherwise None

        action_input:
            tool input if kind == "action", otherwise final answer
    """
    text = text.strip()

    final_match = re.search(r"Final Answer:\s*(.*)", text, re.DOTALL)
    if final_match:
        final_answer = final_match.group(1).strip()
        return "finish", None, final_answer

    action_match = re.search(r"Action:\s*(.*)", text)
    input_match = re.search(r"Action Input:\s*(.*)", text, re.DOTALL)

    if not action_match or not input_match:
        raise ValueError(f"Cannot parse ReAct output:\n{text}")

    action_name = action_match.group(1).strip()
    action_input = input_match.group(1).strip()

    return "action", action_name, action_input


# =========================
# 4. ReAct Agent Loop
# =========================

def run_react_agent(question: str, max_steps: int = 6) -> str:
    """
    Run a minimal ReAct Agent.

    The loop is:

    1. Give the question and current scratchpad to LLM.
    2. LLM outputs Thought + Action + Action Input.
    3. Python executes the tool.
    4. Tool result becomes Observation.
    5. Observation is appended to scratchpad.
    6. Repeat until LLM outputs Final Answer.
    """
    llm = LLMClient()

    scratchpad = f"Question: {question}"

    for step in range(1, max_steps + 1):
        print(f"\n========== ReAct Step {step} ==========")

        llm_output = llm.chat(
            user_message=scratchpad,
            system_message=REACT_SYSTEM_PROMPT,
            temperature=0.0,
        )

        print("\n[LLM Output]")
        print(llm_output)

        kind, action_name, action_input = parse_react_output(llm_output)

        if kind == "finish":
            print("\n[Final Answer]")
            print(action_input)
            return action_input

        print("\n[Parsed Action]")
        print(f"Action      : {action_name}")
        print(f"Action Input: {action_input}")

        if action_name not in AVAILABLE_TOOLS:
            observation = f"错误：未知工具 {action_name}"
        else:
            tool_func = AVAILABLE_TOOLS[action_name]
            observation = tool_func(action_input)

        print("\n[Observation]")
        print(observation)

        scratchpad += "\n\n" + llm_output
        scratchpad += "\nObservation: " + observation

    return "Agent stopped because it reached the maximum number of steps."


if __name__ == "__main__":
    question = (
        "请回答：ReAct 论文是哪一年提出的？"
        "如果一个 Agent 入门项目需要 3 天完成，每天 4 小时，总共需要多少小时？"
    )

    run_react_agent(question)