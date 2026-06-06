from pathlib import Path
import sys
import json


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.tools import MemoryTool, ToolRegistry


def main():
    """
    Test the basic memory system.

    This demo does not call LLM.
    It directly tests MemoryTool and MemoryManager.
    """
    registry = ToolRegistry()

    memory_tool = MemoryTool(user_id="user123")
    registry.register(memory_tool)

    print("\n" + "=" * 80)
    print("1. Add memories")
    print("=" * 80)

    result1 = registry.run_tool(
        name="memory",
        arguments={
            "action": "add",
            "content": "用户张三是一名 Python 开发者，正在学习 AI Agent。",
            "memory_type": "working",
            "importance": 0.9,
        },
    )
    print(result1.content)

    result2 = registry.run_tool(
        name="memory",
        arguments={
            "action": "add",
            "content": "张三更喜欢循序渐进的中文讲解，并且希望代码配详细解释。",
            "memory_type": "working",
            "importance": 0.8,
        },
    )
    print(result2.content)

    result3 = registry.run_tool(
        name="memory",
        arguments={
            "action": "add",
            "content": "张三之前已经完成 HelloAgents 第七章自研框架，包括 Agent、ToolRegistry 和 FunctionCallAgent。",
            "memory_type": "working",
            "importance": 0.7,
        },
    )
    print(result3.content)

    print("\n" + "=" * 80)
    print("2. Search memory")
    print("=" * 80)

    search_result = registry.run_tool(
        name="memory",
        arguments={
            "action": "search",
            "query": "张三 学习 Agent",
            "limit": 5,
        },
    )
    print(search_result.content)

    print("\n" + "=" * 80)
    print("3. Memory summary")
    print("=" * 80)

    summary_result = registry.run_tool(
        name="memory",
        arguments={
            "action": "summary",
        },
    )
    print(summary_result.content)

    print("\n" + "=" * 80)
    print("4. Memory stats")
    print("=" * 80)

    stats_result = registry.run_tool(
        name="memory",
        arguments={
            "action": "stats",
        },
    )
    print(stats_result.content)

    print("\n[Stats Metadata]")
    print(json.dumps(stats_result.metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()