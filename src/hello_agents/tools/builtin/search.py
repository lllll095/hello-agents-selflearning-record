"""
Built-in mock knowledge search tool for HelloAgents.

This is not a real web search tool.
It is a local knowledge search tool used for framework learning.
"""

from typing import Any, Dict, Optional

from src.hello_agents.tools.base import BaseTool, ToolParameter, ToolResult


DEFAULT_KNOWLEDGE_BASE = {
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
    "function calling": (
        "Function Calling 是让模型根据工具 schema 生成结构化工具调用参数的机制。"
        "它比纯文本 ReAct 更稳定，适合工程化工具调用。"
    ),
}


class KnowledgeSearchTool(BaseTool):
    """
    A local knowledge search tool.

    It simulates retrieval from a small knowledge base.
    Later it can be replaced by:
    - web search
    - vector database
    - RAG retriever
    - SQL database
    """

    def __init__(self, knowledge_base: Optional[Dict[str, str]] = None):
        super().__init__(
            name="search_knowledge",
            description="查询 Agent、ReAct、Reflection、Plan-and-Solve、LangGraph 等相关知识。",
            parameters=[
                ToolParameter(
                    name="query",
                    type="string",
                    description="搜索关键词或问题，例如：ReAct 是什么。",
                    required=True,
                )
            ],
        )

        self.knowledge_base = knowledge_base or DEFAULT_KNOWLEDGE_BASE

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        query = arguments.get("query", "")

        if not query:
            return ToolResult(
                content="Missing required argument: query",
                success=False,
                error="Missing query",
            )

        query_lower = str(query).lower()

        for keyword, content in self.knowledge_base.items():
            if keyword in query_lower:
                return ToolResult(
                    content=content,
                    success=True,
                    metadata={
                        "query": query,
                        "matched_keyword": keyword,
                    },
                )

        return ToolResult(
            content="本地知识库没有找到相关信息。",
            success=True,
            metadata={
                "query": query,
                "matched_keyword": None,
            },
        )