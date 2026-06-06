from pathlib import Path
import sys
import json
import re
import ast
import operator
from typing import Any, Callable, Dict, TypedDict


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from langgraph.graph import StateGraph, END
from src.core.llm_client import LLMClient


# =========================
# 1. State Definition
# =========================

class ReActState(TypedDict):
    """
    Shared state for the LangGraph ReAct workflow.

    State is the memory shared by all graph nodes.
    Each node reads the state and returns partial updates.
    """
    question: str
    scratchpad: str

    thought: str
    action_name: str
    action_input: str
    observation: str

    step_count: int
    max_steps: int

    final_answer: str


# =========================
# 2. Helper: JSON extraction
# =========================

def extract_json(text: str) -> Dict[str, Any]:
    """
    Extract JSON from model output.

    The reason_node asks the model to return a structured ReAct decision.
    """
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        raise ValueError(f"Cannot find JSON in model output:\n{text}")

    return json.loads(match.group(0))


# =========================
# 3. Mock Tools
# =========================

KNOWLEDGE_BASE = {
    "react": (
        "ReAct 是 Reasoning and Acting 的缩写。"
        "它通过 Thought、Action、Observation 的循环，"
        "让语言模型交替进行推理和工具调用。"
        "ReAct 论文发表于 2023 年。"
    ),
    "plan-and-solve": (
        "Plan-and-Solve 是一种先规划再执行的 Agent 范式。"
        "它通常包含 Planner、Executor、Synthesizer 三个阶段。"
    ),
    "reflection": (
        "Reflection 是一种先生成初稿、再审查、再改进的 Agent 范式。"
        "它适合提升答案质量、检查遗漏和优化表达。"
    ),
    "langgraph": (
        "LangGraph 是一个用于构建有状态 LLM workflow / Agent 的图框架。"
        "它用节点表示计算步骤，用边表示流程转移，用 State 保存中间状态。"
    ),
}


def search_knowledge(query: str) -> str:
    """
    Search a small local knowledge base.

    This simulates a search / retrieval tool.
    """
    query_lower = query.lower()

    for keyword, content in KNOWLEDGE_BASE.items():
        if keyword in query_lower:
            return content

    return "本地知识库没有找到相关信息。"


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
    Safely evaluate a simple arithmetic expression.
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers are allowed.")

    if isinstance(node, ast.BinOp):
        left = safe_eval_math(node.left)
        right = safe_eval_math(node.right)
        op_type = type(node.op)

        if op_type not in ALLOWED_OPERATORS:
            raise ValueError(f"Operator {op_type} is not allowed.")

        return ALLOWED_OPERATORS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        operand = safe_eval_math(node.operand)
        op_type = type(node.op)

        if op_type not in ALLOWED_OPERATORS:
            raise ValueError(f"Unary operator {op_type} is not allowed.")

        return ALLOWED_OPERATORS[op_type](operand)

    raise ValueError(f"Unsupported expression: {type(node)}")


def calculator(expression: str) -> str:
    """
    Calculate a simple arithmetic expression safely.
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
# 4. Node 1: Reason
# =========================

def reason_node(state: ReActState) -> Dict[str, Any]:
    """
    Let the LLM decide the next ReAct step.

    It can choose:
    - search_knowledge
    - calculator
    - finish
    """
    llm = LLMClient()

    system_message = """
你是一个 LangGraph ReAct Agent 的 reasoning node。

你需要根据用户问题和已有 scratchpad，决定下一步 action。

可用 action：

1. search_knowledge
   用于查询 Agent / ReAct / LangGraph 等概念性事实。
   action_input 应该是查询字符串。

2. calculator
   用于计算数学表达式。
   action_input 应该是表达式，例如 3 * 4。

3. finish
   表示已经可以给出最终答案。
   action_input 应该是最终答案。

你必须只输出 JSON，不要输出 Markdown，不要输出额外解释。

输出格式：

{
  "thought": "说明你下一步为什么这样做",
  "action_name": "search_knowledge 或 calculator 或 finish",
  "action_input": "工具输入或最终答案"
}

规则：
- 如果缺少事实信息，调用 search_knowledge。
- 如果需要数学计算，调用 calculator。
- 只有在已经获得足够 Observation 后，才能调用 finish。
- 不要编造 Observation。
- 每次只选择一个 action。
"""

    user_message = json.dumps(
        {
            "question": state["question"],
            "scratchpad": state["scratchpad"],
            "step_count": state["step_count"],
            "max_steps": state["max_steps"],
        },
        ensure_ascii=False,
        indent=2,
    )

    raw_output = llm.chat(
        user_message=user_message,
        system_message=system_message,
        temperature=0.0,
    )

    print("\n[reason_node raw output]")
    print(raw_output)

    decision = extract_json(raw_output)

    thought = decision.get("thought", "")
    action_name = decision.get("action_name", "")
    action_input = decision.get("action_input", "")

    return {
        "thought": thought,
        "action_name": action_name,
        "action_input": action_input,
    }


# =========================
# 5. Conditional Edge
# =========================

def route_after_reason(state: ReActState) -> str:
    """
    Decide the next node after reason_node.

    If the LLM chooses finish, go to finalize.
    If max_steps is reached, finalize anyway.
    Otherwise, execute the selected tool.
    """
    if state["action_name"] == "finish":
        return "finalize"

    if state["step_count"] >= state["max_steps"]:
        return "finalize"

    return "tool"


# =========================
# 6. Node 2: Tool Execution
# =========================

def tool_node(state: ReActState) -> Dict[str, Any]:
    """
    Execute the selected tool and append the result to scratchpad.
    """
    action_name = state["action_name"]
    action_input = state["action_input"]

    print("\n[tool_node]")
    print(f"Action      : {action_name}")
    print(f"Action Input: {action_input}")

    if action_name not in AVAILABLE_TOOLS:
        observation = f"错误：未知工具 {action_name}"
    else:
        tool_func = AVAILABLE_TOOLS[action_name]
        observation = tool_func(action_input)

    print(f"Observation : {observation}")

    new_step_count = state["step_count"] + 1

    new_scratchpad = state["scratchpad"]
    new_scratchpad += "\n\n"
    new_scratchpad += f"Thought: {state['thought']}\n"
    new_scratchpad += f"Action: {action_name}\n"
    new_scratchpad += f"Action Input: {action_input}\n"
    new_scratchpad += f"Observation: {observation}\n"

    return {
        "observation": observation,
        "scratchpad": new_scratchpad,
        "step_count": new_step_count,
    }


# =========================
# 7. Node 3: Finalize
# =========================

def finalize_node(state: ReActState) -> Dict[str, Any]:
    """
    Finalize the answer.

    If the reason_node already produced a final answer, use it.
    If max_steps was reached before finish, ask the LLM to summarize from scratchpad.
    """
    if state["action_name"] == "finish":
        final_answer = state["action_input"]

        print("\n[finalize_node]")
        print("Using final answer from reason_node.")

        return {
            "final_answer": final_answer,
        }

    llm = LLMClient()

    system_message = """
你是一个 Agent 教学助手。

当前 ReAct Agent 已经达到最大工具调用步数，但还没有主动 finish。
请根据用户问题和已有 scratchpad，总结一个尽可能好的最终答案。

要求：
- 用中文回答。
- 基于 scratchpad 中已有 Observation。
- 如果信息不足，要明确说明。
"""

    user_message = json.dumps(
        {
            "question": state["question"],
            "scratchpad": state["scratchpad"],
        },
        ensure_ascii=False,
        indent=2,
    )

    final_answer = llm.chat(
        user_message=user_message,
        system_message=system_message,
        temperature=0.0,
    )

    print("\n[finalize_node]")
    print("Max steps reached. Summarizing from scratchpad.")

    return {
        "final_answer": final_answer,
    }


# =========================
# 8. Build Graph
# =========================

def build_react_graph():
    """
    Build and compile a LangGraph ReAct workflow.

    Graph structure:

        reason
          ├── tool → reason
          └── finalize → END
    """
    workflow = StateGraph(ReActState)

    workflow.add_node("reason", reason_node)
    workflow.add_node("tool", tool_node)
    workflow.add_node("finalize", finalize_node)

    workflow.set_entry_point("reason")

    workflow.add_conditional_edges(
        "reason",
        route_after_reason,
        {
            "tool": "tool",
            "finalize": "finalize",
        },
    )

    workflow.add_edge("tool", "reason")
    workflow.add_edge("finalize", END)

    app = workflow.compile()

    return app


# =========================
# 9. Run Demo
# =========================

def main():
    app = build_react_graph()

    question = (
        "请回答：ReAct 是什么？它和 LangGraph 有什么关系？"
        "如果我每天学习 2 小时，连续学习 5 天，总共学习多少小时？"
    )

    initial_state: ReActState = {
        "question": question,
        "scratchpad": "",
        "thought": "",
        "action_name": "",
        "action_input": "",
        "observation": "",
        "step_count": 0,
        "max_steps": 5,
        "final_answer": "",
    }

    result = app.invoke(
        initial_state,
        config={"recursion_limit": 20},
    )

    print("\n" + "=" * 80)
    print("Final Answer")
    print("=" * 80)
    print(result["final_answer"])

    print("\n" + "=" * 80)
    print("Final Scratchpad")
    print("=" * 80)
    print(result["scratchpad"])


if __name__ == "__main__":
    main()