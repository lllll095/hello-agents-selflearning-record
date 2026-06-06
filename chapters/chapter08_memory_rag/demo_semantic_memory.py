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
    Test semantic memory through MemoryTool.

    This demo does not call LLM.
    It directly tests:
    - semantic memory add
    - semantic memory search
    - memory summary
    - memory stats
    """
    registry = ToolRegistry()

    memory_tool = MemoryTool(user_id="student_001")
    registry.register(memory_tool)

    print("\n" + "=" * 80)
    print("1. Add semantic memories")
    print("=" * 80)

    memories = [
        {
            "content": "用户正在系统学习 Hello Agents，目前已经完成 Chapter 7 自研 Agent 框架。",
            "importance": 0.9,
        },
        {
            "content": "用户喜欢循序渐进的中文讲解，尤其希望生成代码时配详细解释。",
            "importance": 0.9,
        },
        {
            "content": "用户正在学习 Chapter 8 的 Memory 与 RAG，包括 WorkingMemory 和 SemanticMemory。",
            "importance": 0.8,
        },
        {
            "content": "ReActAgent 通过 Thought、Action、Observation 的循环调用工具。",
            "importance": 0.7,
        },
        {
            "content": "FunctionCallAgent 使用模型原生 tool_calls 实现结构化工具调用。",
            "importance": 0.7,
        },
    ]

    for item in memories:
        result = registry.run_tool(
            name="memory",
            arguments={
                "action": "add",
                "content": item["content"],
                "memory_type": "semantic",
                "importance": item["importance"],
            },
        )
        print(result.content)

    print("\n" + "=" * 80)
    print("2. Search semantic memory: 学习进度")
    print("=" * 80)

    result = registry.run_tool(
        name="memory",
        arguments={
            "action": "search",
            "query": "我现在学到 Hello Agents 哪一章了？",
            "memory_type": "semantic",
            "limit": 3,
        },
    )
    print(result.content)

    print("\n" + "=" * 80)
    print("3. Search semantic memory: 用户偏好")
    print("=" * 80)

    result = registry.run_tool(
        name="memory",
        arguments={
            "action": "search",
            "query": "用户喜欢什么样的代码讲解方式？",
            "memory_type": "semantic",
            "limit": 3,
        },
    )
    print(result.content)

    print("\n" + "=" * 80)
    print("4. Memory summary")
    print("=" * 80)

    summary_result = registry.run_tool(
        name="memory",
        arguments={
            "action": "summary",
        },
    )
    print(summary_result.content)

    print("\n" + "=" * 80)
    print("5. Memory stats")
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