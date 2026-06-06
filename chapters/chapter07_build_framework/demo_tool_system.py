from pathlib import Path
import sys
import asyncio
import json


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.agents import ReActAgent
from src.hello_agents.tools import (
    AsyncToolExecutor,
    CalculatorTool,
    KnowledgeSearchTool,
    ToolChain,
    ToolRegistry,
)


def build_registry() -> ToolRegistry:
    """
    Build the default tool registry.
    """
    registry = ToolRegistry()
    registry.register(KnowledgeSearchTool())
    registry.register(CalculatorTool())
    return registry


def demo_registry():
    """
    Test ToolRegistry directly.
    """
    print("\n" + "=" * 80)
    print("Demo 1: ToolRegistry")
    print("=" * 80)

    registry = build_registry()

    print("\n[Registered Tools]")
    print(registry.list_tool_names())

    print("\n[Tool Descriptions]")
    print(registry.render_tool_descriptions())

    result_1 = registry.run_tool(
        name="search_knowledge",
        arguments={"query": "ReAct 是什么"},
    )

    print("\n[Search Result]")
    print(result_1.content)

    result_2 = registry.run_tool(
        name="calculator",
        arguments={"expression": "2 * 5"},
    )

    print("\n[Calculator Result]")
    print(result_2.content)


def demo_tool_chain():
    """
    Test deterministic ToolChain.
    """
    print("\n" + "=" * 80)
    print("Demo 2: ToolChain")
    print("=" * 80)

    registry = build_registry()

    chain = ToolChain(registry)
    chain.add_step(
        tool_name="search_knowledge",
        arguments={"query": "LangGraph 是什么"},
    )
    chain.add_step(
        tool_name="calculator",
        arguments={"expression": "3 * 4"},
    )

    result = chain.run()

    print("\n[ToolChain Result]")
    print(f"success: {result.success}")
    print(f"final_content: {result.final_content}")
    print("\n[Steps]")
    print(json.dumps(result.steps, ensure_ascii=False, indent=2))


async def demo_async_executor():
    """
    Test AsyncToolExecutor.
    """
    print("\n" + "=" * 80)
    print("Demo 3: AsyncToolExecutor")
    print("=" * 80)

    registry = build_registry()
    executor = AsyncToolExecutor(registry)

    results = await executor.run_many(
        [
            {
                "name": "search_knowledge",
                "arguments": {"query": "Reflection 是什么"},
            },
            {
                "name": "search_knowledge",
                "arguments": {"query": "Plan-and-Solve 是什么"},
            },
            {
                "name": "calculator",
                "arguments": {"expression": "5 * 2"},
            },
        ]
    )

    for idx, result in enumerate(results, start=1):
        print(f"\n[Async Result {idx}]")
        print(result.content)


def demo_react_with_tool_registry():
    """
    Test ReActAgent with the formal ToolRegistry.
    """
    print("\n" + "=" * 80)
    print("Demo 4: ReActAgent + ToolRegistry")
    print("=" * 80)

    registry = build_registry()
    agent = ReActAgent(tool_registry=registry)

    question = (
        "请回答：ReAct 是什么？它和 LangGraph 有什么关系？"
        "如果我每天学习 2 小时，连续学习 5 天，总共学习多少小时？"
    )

    agent.run(question)


def main():
    """
    Run tool system demos.

    Usage:
        python chapters/chapter07_build_framework/demo_tool_system.py registry
        python chapters/chapter07_build_framework/demo_tool_system.py chain
        python chapters/chapter07_build_framework/demo_tool_system.py async
        python chapters/chapter07_build_framework/demo_tool_system.py react
        python chapters/chapter07_build_framework/demo_tool_system.py all
    """
    mode = sys.argv[1] if len(sys.argv) > 1 else "registry"

    if mode == "registry":
        demo_registry()
    elif mode == "chain":
        demo_tool_chain()
    elif mode == "async":
        asyncio.run(demo_async_executor())
    elif mode == "react":
        demo_react_with_tool_registry()
    elif mode == "all":
        demo_registry()
        demo_tool_chain()
        asyncio.run(demo_async_executor())
        demo_react_with_tool_registry()
    else:
        raise ValueError(
            "Unknown mode. Please use one of: registry, chain, async, react, all."
        )


if __name__ == "__main__":
    main()