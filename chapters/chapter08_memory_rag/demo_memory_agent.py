from pathlib import Path
import sys


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.agents import FunctionCallAgent, ReActAgent
from src.hello_agents.tools import (
    CalculatorTool,
    KnowledgeSearchTool,
    MemoryTool,
    ToolRegistry,
)


def build_registry() -> ToolRegistry:
    """
    Build a tool registry with memory, search, and calculator tools.
    """
    registry = ToolRegistry()

    registry.register(MemoryTool(user_id="student_001"))
    registry.register(KnowledgeSearchTool())
    registry.register(CalculatorTool())

    return registry


def demo_react_agent_with_memory():
    """
    Test ReActAgent with MemoryTool.

    This demo runs the same agent twice:
    1. Ask it to remember something.
    2. Ask it to recall what it remembered.

    Because the same MemoryTool instance stays in the registry,
    the second run can retrieve memories added in the first run.
    """
    print("\n" + "=" * 80)
    print("Demo 1: ReActAgent + MemoryTool")
    print("=" * 80)

    registry = build_registry()
    agent = ReActAgent(tool_registry=registry)

    print("\n--- Turn 1: Ask the agent to remember something ---")

    agent.run(
        "请记住：我正在系统学习 Hello Agents，"
        "我喜欢循序渐进的中文讲解，并且希望生成代码时配详细解释。"
    )

    print("\n--- Turn 2: Ask the agent to recall memory ---")

    agent.run(
        "我刚才让你记住了什么？请先从记忆中搜索，再回答我。"
    )


def demo_function_call_agent_with_memory():
    """
    Test FunctionCallAgent with MemoryTool.

    This requires the model/API endpoint to support native tool calling.
    If your API does not support tool calling, use the ReActAgent demo instead.
    """
    print("\n" + "=" * 80)
    print("Demo 2: FunctionCallAgent + MemoryTool")
    print("=" * 80)

    registry = build_registry()
    agent = FunctionCallAgent(tool_registry=registry)

    print("\n--- Turn 1: Ask the agent to remember something ---")

    agent.run(
        "请记住：我正在学习 Agent 框架，"
        "目前已经完成了 core 层、agents 层和 tools 层。"
    )

    print("\n--- Turn 2: Ask the agent to recall memory ---")

    agent.run(
        "我目前学习 Hello Agents 到哪一步了？请先查看记忆再回答。"
    )


def main():
    """
    Run memory-agent demos.

    Usage:
        python chapters/chapter08_memory_rag/demo_memory_agent.py react
        python chapters/chapter08_memory_rag/demo_memory_agent.py function
    """
    mode = sys.argv[1] if len(sys.argv) > 1 else "react"

    if mode == "react":
        demo_react_agent_with_memory()
    elif mode == "function":
        demo_function_call_agent_with_memory()
    else:
        raise ValueError("Unknown mode. Please use: react or function")


if __name__ == "__main__":
    main()