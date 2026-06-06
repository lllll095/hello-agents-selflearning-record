from pathlib import Path
import sys
import ast
import operator


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.agents import (
    SimpleAgent,
    ReActAgent,
    ReflectionAgent,
    PlanAndSolveAgent,
)


# =========================
# 1. Mock tools for ReActAgent
# =========================

KNOWLEDGE_BASE = {
    "react": (
        "ReAct 是 Reasoning and Acting 的缩写。"
        "它通过 Thought、Action、Observation 的循环，"
        "让语言模型交替进行推理和工具调用。"
        "ReAct 论文发表于 2023 年。"
    ),
    "langgraph": (
        "LangGraph 是一个用于构建有状态 LLM workflow / Agent 的图框架。"
        "它用节点表示计算步骤，用边表示流程转移，用 State 保存中间状态。"
    ),
    "reflection": (
        "Reflection 是一种先生成初稿、再审查、再改进的 Agent 范式。"
        "它适合提升答案质量、检查遗漏和优化表达。"
    ),
    "plan-and-solve": (
        "Plan-and-Solve 是一种先规划再执行的 Agent 范式。"
        "它通常包含 Planner、Executor 和 Synthesizer 三个阶段。"
    ),
}


def search_knowledge(query: str) -> str:
    """
    Mock knowledge search tool.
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
    Safe calculator tool.
    """
    parsed = ast.parse(expression, mode="eval")
    result = safe_eval_math(parsed.body)
    return str(result)


# =========================
# 2. Demo functions
# =========================

def demo_simple_agent():
    agent = SimpleAgent()

    question = "用三句话解释为什么 Agent 框架需要统一的 Agent 基类。"
    agent.run(question)


def demo_reflection_agent():
    agent = ReflectionAgent()

    question = (
        "请面向初学者解释 ReAct、Plan-and-Solve 和 Reflection "
        "这三种 Agent 范式的区别。"
    )

    agent.run(question)


def demo_plan_and_solve_agent():
    agent = PlanAndSolveAgent()

    question = (
        "请帮我制定一个两天入门 AI Agent 的学习计划，"
        "要求先学概念，再写一个小 demo。"
    )

    agent.run(question)


def demo_react_agent():
    from src.hello_agents.tools import (
        CalculatorTool,
        KnowledgeSearchTool,
        ToolRegistry,
    )

    registry = ToolRegistry()
    registry.register(KnowledgeSearchTool())
    registry.register(CalculatorTool())

    agent = ReActAgent(tool_registry=registry)

    question = (
        "请回答：ReAct 是什么？它和 LangGraph 有什么关系？"
        "如果我每天学习 2 小时，连续学习 5 天，总共学习多少小时？"
    )

    agent.run(question)


# =========================
# 3. Main
# =========================

def main():
    """
    Run one demo by command line argument.

    Usage:
        python chapters/chapter07_build_framework/demo_agent_patterns.py simple
        python chapters/chapter07_build_framework/demo_agent_patterns.py reflection
        python chapters/chapter07_build_framework/demo_agent_patterns.py plan
        python chapters/chapter07_build_framework/demo_agent_patterns.py react
        python chapters/chapter07_build_framework/demo_agent_patterns.py all
    """
    mode = sys.argv[1] if len(sys.argv) > 1 else "simple"

    if mode == "simple":
        demo_simple_agent()
    elif mode == "reflection":
        demo_reflection_agent()
    elif mode == "plan":
        demo_plan_and_solve_agent()
    elif mode == "react":
        demo_react_agent()
    elif mode == "all":
        demo_simple_agent()
        demo_reflection_agent()
        demo_plan_and_solve_agent()
        demo_react_agent()
    else:
        raise ValueError(
            "Unknown mode. Please use one of: simple, reflection, plan, react, all."
        )


if __name__ == "__main__":
    main()