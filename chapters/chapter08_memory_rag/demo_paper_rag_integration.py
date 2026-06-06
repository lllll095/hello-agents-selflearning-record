from pathlib import Path
import sys


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.agents import ReActAgent
from src.hello_agents.tools import (
    CalculatorTool,
    KnowledgeSearchTool,
    MemoryTool,
    PaperRAGTool,
    ToolRegistry,
)


def build_registry() -> ToolRegistry:
    """
    Build a ToolRegistry with PaperRAGTool and other basic tools.

    PaperRAGTool wraps the old paper-rag-week1 project.
    MemoryTool, KnowledgeSearchTool, and CalculatorTool are kept here
    so that the Agent has a complete tool set.
    """
    registry = ToolRegistry()

    registry.register(PaperRAGTool())
    registry.register(MemoryTool(user_id="student_001"))
    registry.register(KnowledgeSearchTool())
    registry.register(CalculatorTool())

    return registry


def demo_direct_paper_rag_call():
    """
    Directly call PaperRAGTool through ToolRegistry.

    This should be tested before using ReActAgent.

    If this direct call fails, the problem is usually in:
    - .env path configuration
    - old Paper RAG project dependency
    - EngineeredRAG loading
    - Chroma database path
    - DashScope API configuration

    If this direct call succeeds but ReActAgent fails, the problem is likely
    in Agent tool selection or ReAct output formatting.
    """
    print("\n" + "=" * 80)
    print("Demo 1: Direct PaperRAGTool call")
    print("=" * 80)

    registry = build_registry()

    result = registry.run_tool(
        name="paper_rag",
        arguments={
            "action": "ask",
            "query": (
                "What AI-generated text detection methods are discussed "
                "in these papers?"
            ),
            "chunk_k": 8,
            "show_debug": False,
        },
    )

    print("\n[Success]")
    print(result.success)

    print("\n[Result]")
    print(result.content)

    print("\n[Metadata]")
    print(result.metadata)

    if not result.success:
        print("\n[Error]")
        print(result.error)


def demo_direct_paper_rag_call_chinese():
    """
    Directly call PaperRAGTool with a Chinese query.

    This is useful for checking whether your old RAG pipeline can handle
    Chinese user questions.
    """
    print("\n" + "=" * 80)
    print("Demo 2: Direct PaperRAGTool call with Chinese query")
    print("=" * 80)

    registry = build_registry()

    result = registry.run_tool(
        name="paper_rag",
        arguments={
            "action": "ask",
            "query": "请总结这些论文中讨论的 AI 生成文本检测方法。",
            "chunk_k": 8,
            "show_debug": False,
        },
    )

    print("\n[Success]")
    print(result.success)

    print("\n[Result]")
    print(result.content)

    print("\n[Metadata]")
    print(result.metadata)

    if not result.success:
        print("\n[Error]")
        print(result.error)


def demo_react_agent_with_paper_rag():
    """
    Let ReActAgent call the old Paper RAG project as a tool.

    This tests the complete Agent integration:

        user question
            -> ReActAgent
            -> ToolRegistry
            -> PaperRAGTool
            -> EngineeredRAG.answer_question()
            -> Observation
            -> Final Answer
    """
    print("\n" + "=" * 80)
    print("Demo 3: ReActAgent + PaperRAGTool")
    print("=" * 80)

    registry = build_registry()
    agent = ReActAgent(tool_registry=registry)

    question = (
        "请调用 paper_rag 工具，基于我的论文库回答："
        "这些论文主要讨论了哪些 AI 生成文本检测方法？"
        "请给出结构化总结，并说明依据来自哪些检索片段。"
    )

    agent.run(question)


def demo_react_agent_with_paper_rag_english():
    """
    Same as the previous demo, but with an English query.

    The old Paper RAG project was mainly built around English papers,
    so English queries may retrieve more stable chunks.
    """
    print("\n" + "=" * 80)
    print("Demo 4: ReActAgent + PaperRAGTool with English query")
    print("=" * 80)

    registry = build_registry()
    agent = ReActAgent(tool_registry=registry)

    question = (
        "Please use the paper_rag tool to answer this question based on my paper library: "
        "What AI-generated text detection methods are discussed in these papers? "
        "Give a structured summary and cite the retrieved source numbers."
    )

    agent.run(question)


def main():
    """
    Run PaperRAGTool integration demos.

    Usage:
        python chapters/chapter08_memory_rag/demo_paper_rag_integration.py direct
        python chapters/chapter08_memory_rag/demo_paper_rag_integration.py direct_cn
        python chapters/chapter08_memory_rag/demo_paper_rag_integration.py react
        python chapters/chapter08_memory_rag/demo_paper_rag_integration.py react_en
    """
    mode = sys.argv[1] if len(sys.argv) > 1 else "direct"

    if mode == "direct":
        demo_direct_paper_rag_call()

    elif mode == "direct_cn":
        demo_direct_paper_rag_call_chinese()

    elif mode == "react":
        demo_react_agent_with_paper_rag()

    elif mode == "react_en":
        demo_react_agent_with_paper_rag_english()

    else:
        raise ValueError(
            "Unknown mode. Please use one of: direct, direct_cn, react, react_en."
        )


if __name__ == "__main__":
    main()