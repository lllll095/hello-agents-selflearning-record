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
    RAGTool,
    ToolRegistry,
)


AGENT_DOC = """
AI Agent 是一种能够围绕目标自主执行任务的智能系统。
一个典型的 Agent 通常包含大语言模型、工具、记忆、规划模块和执行循环。
大语言模型负责理解任务和生成决策，工具负责连接外部环境，记忆负责保存历史信息，
规划模块负责把复杂任务拆解成步骤，执行循环负责不断推进任务直到完成。

ReAct 是一种经典 Agent 范式，它把 Reasoning 和 Acting 结合起来。
ReAct Agent 会交替生成 Thought、Action、Observation。
Thought 表示模型当前的推理，Action 表示要调用的工具，
Observation 表示工具返回的结果。通过这个循环，Agent 可以边思考边行动。

Plan-and-Solve 是另一种 Agent 范式，它强调先生成完整计划，再按照计划执行。
它通常包含 Planner、Executor 和 Synthesizer 三个阶段。
Planner 负责拆解任务，Executor 负责执行每一步，Synthesizer 负责综合最终答案。

Reflection 是一种自我改进范式，它让模型先生成初稿，再审查初稿，最后根据反馈改进。
Reflection 适合写作、总结、代码解释、答案质量提升等任务。
"""


MEMORY_RAG_DOC = """
Memory 和 RAG 都是增强 Agent 能力的重要模块，但它们解决的问题不同。

Memory 主要解决 Agent 的个性化和连续性问题。
它保存用户偏好、历史对话、任务进度和长期知识。
例如，Agent 可以记住用户喜欢循序渐进的中文讲解，也可以记住用户已经完成了哪些学习章节。

RAG 是 Retrieval-Augmented Generation 的缩写，即检索增强生成。
它主要解决模型知识不足、知识过时和幻觉问题。
RAG 系统通常先把外部文档切分成 chunks，再为每个 chunk 生成 embedding，
然后存入向量数据库。用户提问时，系统把问题也转成向量，检索最相关的 chunks，
最后让大语言模型基于检索到的上下文生成答案。

Memory 更偏向保存交互历史和用户状态，RAG 更偏向检索外部知识文档。
在复杂 Agent 系统中，Memory 和 RAG 经常同时存在。
"""


def build_registry() -> ToolRegistry:
    """
    Build a tool registry with memory, RAG, search, and calculator tools.

    Important:
    The same RAGTool instance must stay in the registry, because its
    retriever stores documents in memory.
    """
    registry = ToolRegistry()

    memory_tool = MemoryTool(user_id="student_001")
    rag_tool = RAGTool(chunk_size=350, chunk_overlap=60)

    registry.register(memory_tool)
    registry.register(rag_tool)
    registry.register(KnowledgeSearchTool())
    registry.register(CalculatorTool())

    return registry


def preload_rag_documents(registry: ToolRegistry) -> None:
    """
    Add documents to RAGTool before the Agent starts answering questions.
    """
    print("\n" + "=" * 80)
    print("Preload RAG documents")
    print("=" * 80)

    result = registry.run_tool(
        name="rag",
        arguments={
            "action": "add_document",
            "content": AGENT_DOC,
            "source": "agent_patterns.md",
        },
    )
    print(result.content)

    result = registry.run_tool(
        name="rag",
        arguments={
            "action": "add_document",
            "content": MEMORY_RAG_DOC,
            "source": "memory_rag.md",
        },
    )
    print(result.content)


def preload_memory(registry: ToolRegistry) -> None:
    """
    Add one memory item before the Agent starts.
    """
    print("\n" + "=" * 80)
    print("Preload memory")
    print("=" * 80)

    result = registry.run_tool(
        name="memory",
        arguments={
            "action": "add",
            "content": (
                "用户正在系统学习 Hello Agents，"
                "目前进入 Chapter 8：Memory 与 RAG。"
            ),
            "memory_type": "semantic",
            "importance": 0.9,
        },
    )
    print(result.content)


def demo_react_agent_with_rag():
    """
    Test ReActAgent with MemoryTool and RAGTool.
    """
    print("\n" + "=" * 80)
    print("Demo 1: ReActAgent + MemoryTool + RAGTool")
    print("=" * 80)

    registry = build_registry()
    preload_rag_documents(registry)
    preload_memory(registry)

    agent = ReActAgent(tool_registry=registry)

    print("\n--- Question 1: Ask about RAG document knowledge ---")

    agent.run(
        "请基于知识库回答：Memory 和 RAG 有什么区别？"
    )

    print("\n--- Question 2: Ask about user's learning progress ---")

    agent.run(
        "我现在学习 Hello Agents 到哪一章了？请先查记忆再回答。"
    )


def demo_function_call_agent_with_rag():
    """
    Test FunctionCallAgent with MemoryTool and RAGTool.

    This requires the model/API endpoint to support native tool calling.
    If it fails, use ReActAgent instead.
    """
    print("\n" + "=" * 80)
    print("Demo 2: FunctionCallAgent + MemoryTool + RAGTool")
    print("=" * 80)

    registry = build_registry()
    preload_rag_documents(registry)
    preload_memory(registry)

    agent = FunctionCallAgent(tool_registry=registry)

    print("\n--- Question 1: Ask about RAG document knowledge ---")

    agent.run(
        "请基于知识库回答：ReAct、Plan-and-Solve 和 Reflection 分别是什么？"
    )

    print("\n--- Question 2: Ask about user's learning progress ---")

    agent.run(
        "我现在学习 Hello Agents 到哪一章了？请先查记忆再回答。"
    )


def main():
    """
    Run RAG-agent demos.

    Usage:
        python chapters/chapter08_memory_rag/demo_rag_agent.py react
        python chapters/chapter08_memory_rag/demo_rag_agent.py function
    """
    mode = sys.argv[1] if len(sys.argv) > 1 else "react"

    if mode == "react":
        demo_react_agent_with_rag()
    elif mode == "function":
        demo_function_call_agent_with_rag()
    else:
        raise ValueError("Unknown mode. Please use: react or function")


if __name__ == "__main__":
    main()