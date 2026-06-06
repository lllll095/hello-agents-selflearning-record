from pathlib import Path
import sys
import json
import re
import ast
import operator
from typing import Any, Callable, Dict, List


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.core.llm_client import LLMClient


# =========================
# 1. Mock Tools
# =========================

KNOWLEDGE_ITEMS = [
    {
        "keywords": ["react", "reasoning", "acting", "reasoning and acting"],
        "content": (
            "ReAct 是 Reasoning and Acting 的缩写。"
            "ReAct 论文题为《ReAct: Synergizing Reasoning and Acting in Language Models》，"
            "发表于 2023 年。它让语言模型交替生成推理轨迹和工具行动。"
        ),
    },
    {
        "keywords": ["rag", "retrieval", "augmented generation"],
        "content": (
            "RAG 是 Retrieval-Augmented Generation 的缩写。"
            "它通过先检索外部文档，再基于检索证据生成答案。"
        ),
    },
    {
        "keywords": ["langgraph", "graph", "state"],
        "content": (
            "LangGraph 是一个用于构建有状态 LLM 应用的图式框架。"
            "它用节点表示计算步骤，用边表示流程转移，用 State 保存中间状态。"
        ),
    },
    {
        "keywords": ["plan-and-solve", "plan and solve", "planning"],
        "content": (
            "Plan-and-Solve 是一种先规划再求解的 Agent 范式。"
            "它先让模型生成任务分解计划，再按照计划执行，最后综合结果。"
        ),
    },
]


def search_knowledge(query: str) -> str:
    """
    Search a small local knowledge base.

    This mock tool simulates a knowledge retrieval tool.
    """
    query_lower = query.lower()

    for item in KNOWLEDGE_ITEMS:
        for keyword in item["keywords"]:
            if keyword in query_lower:
                return item["content"]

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
# 2. JSON Parser
# =========================

def extract_json(text: str) -> Dict[str, Any]:
    """
    Extract JSON from model output.

    The model is instructed to return pure JSON, but this helper makes
    parsing more robust if the model adds extra text.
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
# 3. Prompts
# =========================

PLANNER_SYSTEM_PROMPT = """
你是一个 Plan-and-Solve Agent 的 Planner。

你的任务是把用户问题拆解成清晰的执行计划。

你可以使用以下工具：

1. search_knowledge
   用于查询事实性知识。
   tool_input 应该是一个查询字符串。

2. calculator
   用于计算数学表达式。
   tool_input 应该是一个数学表达式，例如 3 * 4。

3. no_tool
   表示这个步骤不需要外部工具，只是整理或综合信息。

你必须只输出 JSON，不要输出 Markdown，不要输出额外解释。

输出格式：

{
  "goal": "用户想完成的总体目标",
  "steps": [
    {
      "step_id": 1,
      "description": "这一步要做什么",
      "tool": "search_knowledge 或 calculator 或 no_tool",
      "tool_input": "工具输入；如果不需要工具则为空字符串"
    }
  ]
}

规则：
- 先处理事实查询，再处理数学计算，最后综合答案。
- 如果需要事实信息，必须使用 search_knowledge。
- 如果需要计算，必须使用 calculator。
- 最后一步通常是 no_tool，用于综合最终答案。
"""


SYNTHESIZER_SYSTEM_PROMPT = """
你是一个 Plan-and-Solve Agent 的 Synthesizer。

你会收到：
1. 用户原始问题
2. Planner 生成的计划
3. 每一步工具执行结果

你的任务是基于这些信息生成最终答案。

要求：
- 用中文回答。
- 简洁清楚。
- 不要编造没有出现在 Observation 中的事实。
- 如果某一步工具没有找到信息，要明确说明。
"""


# =========================
# 4. Planner
# =========================

def generate_plan(llm: LLMClient, question: str) -> Dict[str, Any]:
    """
    Ask the LLM to generate a structured plan.
    """
    response = llm.chat(
        user_message=question,
        system_message=PLANNER_SYSTEM_PROMPT,
        temperature=0.0,
    )

    print("\n[Raw Plan Output]")
    print(response)

    plan = extract_json(response)
    return plan


# =========================
# 5. Executor
# =========================

def execute_plan(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Execute each step in the plan.

    This function is deliberately simple:
    - If tool is no_tool, it records that no external action is needed.
    - Otherwise, it calls the corresponding Python tool.
    """
    observations = []

    for step in plan.get("steps", []):
        step_id = step.get("step_id")
        description = step.get("description")
        tool_name = step.get("tool")
        tool_input = step.get("tool_input", "")

        print(f"\n========== Execute Step {step_id} ==========")
        print(f"[Description] {description}")
        print(f"[Tool] {tool_name}")
        print(f"[Tool Input] {tool_input}")

        if tool_name == "no_tool":
            observation = "该步骤不需要调用外部工具，等待最终综合。"
        elif tool_name not in AVAILABLE_TOOLS:
            observation = f"错误：未知工具 {tool_name}"
        else:
            tool_func = AVAILABLE_TOOLS[tool_name]
            observation = tool_func(tool_input)

        print(f"[Observation] {observation}")

        observations.append(
            {
                "step_id": step_id,
                "description": description,
                "tool": tool_name,
                "tool_input": tool_input,
                "observation": observation,
            }
        )

    return observations


# =========================
# 6. Synthesizer
# =========================

def synthesize_answer(
    llm: LLMClient,
    question: str,
    plan: Dict[str, Any],
    observations: List[Dict[str, Any]],
) -> str:
    """
    Ask the LLM to synthesize the final answer based on plan and observations.
    """
    user_message = json.dumps(
        {
            "question": question,
            "plan": plan,
            "observations": observations,
        },
        ensure_ascii=False,
        indent=2,
    )

    response = llm.chat(
        user_message=user_message,
        system_message=SYNTHESIZER_SYSTEM_PROMPT,
        temperature=0.0,
    )

    return response


# =========================
# 7. Plan-and-Solve Agent
# =========================

def run_plan_and_solve_agent(question: str) -> str:
    """
    Run a minimal Plan-and-Solve Agent.

    The pipeline is:
    1. Planner generates a structured plan.
    2. Executor executes the plan step by step.
    3. Synthesizer generates the final answer.
    """
    llm = LLMClient()

    print("\n" + "=" * 80)
    print("Planning")
    print("=" * 80)

    plan = generate_plan(llm, question)

    print("\n[Parsed Plan]")
    print(json.dumps(plan, ensure_ascii=False, indent=2))

    print("\n" + "=" * 80)
    print("Solving / Executing")
    print("=" * 80)

    observations = execute_plan(plan)

    print("\n" + "=" * 80)
    print("Synthesizing Final Answer")
    print("=" * 80)

    final_answer = synthesize_answer(llm, question, plan, observations)

    print("\n[Final Answer]")
    print(final_answer)

    return final_answer


if __name__ == "__main__":
    question = (
        "请回答：ReAct 论文是哪一年提出的？"
        "如果一个 Agent 入门项目需要 3 天完成，每天 4 小时，总共需要多少小时？"
    )

    run_plan_and_solve_agent(question)