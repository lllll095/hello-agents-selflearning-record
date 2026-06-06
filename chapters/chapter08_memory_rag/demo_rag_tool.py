from pathlib import Path
import sys
import json


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.tools import RAGTool, ToolRegistry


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
    Build a registry with RAGTool.
    """
    registry = ToolRegistry()
    registry.register(RAGTool(chunk_size=350, chunk_overlap=60))
    return registry


def main():
    """
    Test RAGTool.

    This demo:
    1. Adds two documents.
    2. Searches the knowledge base.
    3. Asks RAGTool to answer a question.
    4. Prints stats.
    """
    registry = build_registry()

    print("\n" + "=" * 80)
    print("1. Add documents")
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

    print("\n" + "=" * 80)
    print("2. Search RAG knowledge base")
    print("=" * 80)

    search_result = registry.run_tool(
        name="rag",
        arguments={
            "action": "search",
            "query": "Memory 和 RAG 有什么区别？",
            "top_k": 3,
        },
    )
    print(search_result.content)

    print("\n" + "=" * 80)
    print("3. RAG answer")
    print("=" * 80)

    answer_result = registry.run_tool(
        name="rag",
        arguments={
            "action": "answer",
            "query": "请解释 Memory 和 RAG 的区别，并说明它们在 Agent 中分别解决什么问题。",
            "top_k": 4,
        },
    )
    print(answer_result.content)

    print("\n[Answer Metadata]")
    print(json.dumps(answer_result.metadata, ensure_ascii=False, indent=2))

    print("\n" + "=" * 80)
    print("4. RAG stats")
    print("=" * 80)

    stats_result = registry.run_tool(
        name="rag",
        arguments={
            "action": "stats",
        },
    )
    print(stats_result.content)


if __name__ == "__main__":
    main()