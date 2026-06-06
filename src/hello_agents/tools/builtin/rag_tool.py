"""
RAGTool for HelloAgents.

This tool exposes document retrieval and retrieval-augmented answering
to agents.
"""

import json
from typing import Any, Dict, Optional

from src.hello_agents.core.llm import HelloAgentsLLM
from src.hello_agents.rag import SimpleVectorRetriever, TextSplitter
from src.hello_agents.tools.base import BaseTool, ToolParameter, ToolResult


class RAGTool(BaseTool):
    """
    RAG tool.

    Supported actions:
    - add_document
    - search
    - answer
    - summary
    - stats
    - clear_all

    This is a lightweight in-memory RAG tool.
    """

    def __init__(
        self,
        retriever: Optional[SimpleVectorRetriever] = None,
        llm: Optional[HelloAgentsLLM] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ):
        super().__init__(
            name="rag",
            description=(
                "RAG 文档检索工具，可以添加文档、检索相关片段，"
                "并基于检索上下文回答问题。"
            ),
            parameters=[
                ToolParameter(
                    name="action",
                    type="string",
                    description="操作类型：add_document/search/answer/summary/stats/clear_all。",
                    required=True,
                ),
                ToolParameter(
                    name="content",
                    type="string",
                    description="要添加的文档内容。",
                    required=False,
                ),
                ToolParameter(
                    name="source",
                    type="string",
                    description="文档来源，例如文件名或手动输入。",
                    required=False,
                ),
                ToolParameter(
                    name="query",
                    type="string",
                    description="检索或回答时使用的问题。",
                    required=False,
                ),
                ToolParameter(
                    name="top_k",
                    type="number",
                    description="返回的相关片段数量。",
                    required=False,
                ),
            ],
        )

        self.retriever = retriever or SimpleVectorRetriever(
            splitter=TextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
        self.llm = llm or HelloAgentsLLM()

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        """
        Execute RAG action.
        """
        action = arguments.get("action", "")

        try:
            if action == "add_document":
                return self._add_document(arguments)

            if action == "search":
                return self._search(arguments)

            if action == "answer":
                return self._answer(arguments)

            if action == "summary":
                return self._summary()

            if action == "stats":
                return self._stats()

            if action == "clear_all":
                return self._clear_all()

            return ToolResult(
                content=f"未知 RAG 操作：{action}",
                success=False,
                error=f"Unknown RAG action: {action}",
            )

        except Exception as e:
            return ToolResult(
                content=f"RAG 操作失败：{e}",
                success=False,
                error=str(e),
            )

    def _add_document(self, arguments: Dict[str, Any]) -> ToolResult:
        content = arguments.get("content", "")
        source = arguments.get("source", "manual")

        if not content:
            return ToolResult(
                content="添加文档失败：content 不能为空。",
                success=False,
                error="Missing content",
            )

        chunk_ids = self.retriever.add_text(
            content=content,
            source=source,
        )

        return ToolResult(
            content=f"✅ 文档已添加，source={source}，chunk_count={len(chunk_ids)}",
            success=True,
            metadata={
                "source": source,
                "chunk_ids": chunk_ids,
                "chunk_count": len(chunk_ids),
            },
        )

    def _search(self, arguments: Dict[str, Any]) -> ToolResult:
        query = arguments.get("query", "")
        top_k = int(arguments.get("top_k", 5))

        if not query:
            return ToolResult(
                content="检索失败：query 不能为空。",
                success=False,
                error="Missing query",
            )

        results = self.retriever.search(
            query=query,
            top_k=top_k,
        )

        if not results:
            return ToolResult(
                content="没有检索到相关文档片段。",
                success=True,
                metadata={"count": 0},
            )

        lines = []
        lines.append(f"检索到 {len(results)} 个相关片段：")

        for index, result in enumerate(results, start=1):
            chunk = result.chunk
            lines.append(
                f"\n[{index}] score={result.score:.3f} "
                f"source={chunk.source} chunk={chunk.chunk_index}\n"
                f"{chunk.content}"
            )

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={
                "count": len(results),
                "results": [
                    {
                        "chunk_id": result.chunk.id,
                        "document_id": result.chunk.document_id,
                        "source": result.chunk.source,
                        "chunk_index": result.chunk.chunk_index,
                        "score": result.score,
                        "content": result.chunk.content,
                    }
                    for result in results
                ],
            },
        )

    def _answer(self, arguments: Dict[str, Any]) -> ToolResult:
        query = arguments.get("query", "")
        top_k = int(arguments.get("top_k", 5))

        if not query:
            return ToolResult(
                content="回答失败：query 不能为空。",
                success=False,
                error="Missing query",
            )

        results = self.retriever.search(
            query=query,
            top_k=top_k,
        )

        if not results:
            return ToolResult(
                content="没有检索到相关文档片段，因此无法基于知识库回答。",
                success=True,
                metadata={"count": 0},
            )

        contexts = []
        for index, result in enumerate(results, start=1):
            contexts.append(
                f"[Context {index}] score={result.score:.3f}\n"
                f"{result.chunk.to_context_text()}"
            )

        context_text = "\n\n".join(contexts)

        system_message = """
你是一个严谨的 RAG 问答助手。

你会收到：
1. 用户问题
2. 从知识库检索到的上下文片段

你的任务是只基于上下文回答问题。

要求：
- 用中文回答。
- 如果上下文不足以回答，请明确说明。
- 不要编造上下文中没有的信息。
- 回答中可以引用 source 和 chunk 编号。
"""

        user_message = json.dumps(
            {
                "question": query,
                "contexts": context_text,
            },
            ensure_ascii=False,
            indent=2,
        )

        answer = self.llm.generate(
            user_message=user_message,
            system_message=system_message,
            temperature=0.0,
        )

        return ToolResult(
            content=answer,
            success=True,
            metadata={
                "query": query,
                "count": len(results),
                "contexts": [
                    {
                        "source": result.chunk.source,
                        "chunk_index": result.chunk.chunk_index,
                        "score": result.score,
                    }
                    for result in results
                ],
            },
        )

    def _summary(self) -> ToolResult:
        stats = self.retriever.stats()

        return ToolResult(
            content=(
                f"RAG 知识库共有 {stats['document_count']} 篇文档，"
                f"{stats['chunk_count']} 个 chunk。"
            ),
            success=True,
            metadata=stats,
        )

    def _stats(self) -> ToolResult:
        stats = self.retriever.stats()

        return ToolResult(
            content=str(stats),
            success=True,
            metadata=stats,
        )

    def _clear_all(self) -> ToolResult:
        self.retriever.clear()

        return ToolResult(
            content="✅ RAG 知识库已清空。",
            success=True,
        )