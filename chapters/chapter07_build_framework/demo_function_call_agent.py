from pathlib import Path
import sys


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.agents import FunctionCallAgent
from src.hello_agents.tools import CalculatorTool, KnowledgeSearchTool, ToolRegistry


def build_registry() -> ToolRegistry:
    """
    Build tool registry for FunctionCallAgent.
    """
    registry = ToolRegistry()
    registry.register(KnowledgeSearchTool())
    registry.register(CalculatorTool())
    return registry


def main():
    """
    Run FunctionCallAgent demo.
    """
    registry = build_registry()

    agent = FunctionCallAgent(
        tool_registry=registry,
    )

    question = (
        "请回答：ReAct 是什么？它和 LangGraph 有什么关系？"
        "如果我每天学习 2 小时，连续学习 5 天，总共学习多少小时？"
    )

    agent.run(question)


if __name__ == "__main__":
    main()