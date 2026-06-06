"""
PaperRAGTool for HelloAgents.

This tool wraps the user's previous Paper RAG project and exposes it
as a standard HelloAgents tool.

It is adapted for:

    src/rag_engineered.py
    class EngineeredRAG
    method answer_question(question, paper_k=None, chunk_k=None, show_debug=True)

The old RAG project remains independent.
HelloAgents only calls it through this adapter tool.
"""

import importlib.util
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from src.hello_agents.tools.base import BaseTool, ToolParameter, ToolResult


@contextmanager
def temporary_working_directory(path: Path):
    """
    Temporarily switch working directory.

    This is useful because the old Paper RAG project may use relative paths
    such as chroma_db, paper_catalog_db, data/papers, etc.
    """
    old_cwd = Path.cwd()

    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(old_cwd)


class PaperRAGTool(BaseTool):
    """
    Tool wrapper around the previous EngineeredRAG project.

    Supported actions:
    - ask
    - answer
    - query
    - search

    In practice, all actions call EngineeredRAG.answer_question().
    """

    def __init__(
        self,
        project_root: Optional[str] = None,
        engine_relative_path: Optional[str] = None,
        engine_class_name: Optional[str] = None,
    ):
        super().__init__(
            name="paper_rag",
            description=(
                "调用用户之前已经完成的 Paper RAG / Engineered RAG 项目，"
                "用于基于论文库、Chroma、BM25、reranker 和工程化 RAG 流程回答问题。"
            ),
            parameters=[
                ToolParameter(
                    name="action",
                    type="string",
                    description="操作类型：ask/answer/query/search。默认使用 ask。",
                    required=False,
                ),
                ToolParameter(
                    name="query",
                    type="string",
                    description="要询问 Paper RAG 系统的问题。",
                    required=True,
                ),
                ToolParameter(
                    name="paper_k",
                    type="number",
                    description="候选论文检索数量，可选。",
                    required=False,
                ),
                ToolParameter(
                    name="chunk_k",
                    type="number",
                    description="最终检索 chunk 数量，可选。",
                    required=False,
                ),
                ToolParameter(
                    name="show_debug",
                    type="boolean",
                    description="是否打印旧 RAG 项目的检索 debug 信息，默认 False。",
                    required=False,
                ),
            ],
        )

        load_dotenv()

        self.project_root = Path(
            project_root or os.getenv("PAPER_RAG_PROJECT_ROOT", "")
        ).expanduser()

        self.engine_relative_path = (
            engine_relative_path
            or os.getenv("PAPER_RAG_ENGINE_RELATIVE_PATH", "src/rag_engineered.py")
        )

        self.engine_class_name = (
            engine_class_name
            or os.getenv("PAPER_RAG_ENGINE_CLASS", "EngineeredRAG")
        )

        if not str(self.project_root):
            raise ValueError(
                "PAPER_RAG_PROJECT_ROOT is missing. "
                "Please set it in your .env file."
            )

        self.engine_file = self.project_root / self.engine_relative_path

        self._module = None
        self._engine = None

    def _load_module(self):
        """
        Dynamically load the old rag_engineered.py module.

        We use dynamic import instead of normal import because both projects
        may have their own src directory.
        """
        if self._module is not None:
            return self._module

        if not self.project_root.exists():
            raise FileNotFoundError(
                f"Paper RAG project root does not exist: {self.project_root}"
            )

        if not self.engine_file.exists():
            raise FileNotFoundError(
                f"Paper RAG engine file does not exist: {self.engine_file}"
            )

        module_name = "external_paper_rag_engine"

        spec = importlib.util.spec_from_file_location(
            module_name,
            str(self.engine_file),
        )

        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module from {self.engine_file}")

        module = importlib.util.module_from_spec(spec)

        with temporary_working_directory(self.project_root):
            spec.loader.exec_module(module)

        self._module = module
        return module

    def _build_engine(self):
        """
        Build the old EngineeredRAG instance.

        Your current rag_engineered.py uses:

            class EngineeredRAG:
                def __init__(self):
                    ...

        so normally this will simply call:

            EngineeredRAG()
        """
        if self._engine is not None:
            return self._engine

        module = self._load_module()

        if not hasattr(module, self.engine_class_name):
            raise AttributeError(
                f"Cannot find class {self.engine_class_name} "
                f"in {self.engine_file}."
            )

        engine_class = getattr(module, self.engine_class_name)

        with temporary_working_directory(self.project_root):
            self._engine = engine_class()

        return self._engine

    @staticmethod
    def _to_optional_int(value: Any) -> Optional[int]:
        """
        Convert optional numeric config to int.
        """
        if value is None or value == "":
            return None

        try:
            return int(value)
        except Exception:
            return None

    @staticmethod
    def _to_bool(value: Any, default: bool = False) -> bool:
        """
        Convert common string / bool values to bool.
        """
        if value is None:
            return default

        if isinstance(value, bool):
            return value

        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "y"}

        return bool(value)

    def run_from_text(self, text: str) -> ToolResult:
        """
        Support ReAct plain text Action Input.

        If the model outputs:

            Action: paper_rag
            Action Input: What methods are discussed in these papers?

        we treat the whole text as query.

        If the model outputs JSON, BaseTool.run_from_text() would also work,
        but this explicit version makes PaperRAGTool more robust.
        """
        import json

        text = text.strip()

        if text.startswith("{") and text.endswith("}"):
            try:
                arguments = json.loads(text)
                if isinstance(arguments, dict):
                    return self.run(arguments)
            except json.JSONDecodeError:
                pass

        return self.run(
            {
                "action": "ask",
                "query": text,
                "show_debug": False,
            }
        )

    def _call_engineered_rag(
        self,
        query: str,
        paper_k: Optional[int] = None,
        chunk_k: Optional[int] = None,
        show_debug: bool = False,
    ):
        """
        Call EngineeredRAG.answer_question().

        Your old method signature is:

            answer_question(
                question,
                paper_k=None,
                chunk_k=None,
                show_debug=True,
            )

        We set show_debug=False by default to avoid printing too much inside Agent.
        """
        engine = self._build_engine()

        if not hasattr(engine, "answer_question"):
            raise AttributeError(
                "EngineeredRAG instance does not have answer_question()."
            )

        with temporary_working_directory(self.project_root):
            answer, docs, retrieval_info = engine.answer_question(
                question=query,
                paper_k=paper_k,
                chunk_k=chunk_k,
                show_debug=show_debug,
            )

        return answer, docs, retrieval_info

    @staticmethod
    def _format_sources(docs) -> str:
        """
        Format retrieved docs into a short source list.
        """
        if not docs:
            return "No retrieved sources."

        lines = []

        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "unknown")
            chunk_id = doc.metadata.get("chunk_id", "unknown")
            chunk_type = doc.metadata.get("chunk_type", "unknown")
            reranker_score = doc.metadata.get("reranker_score", "unknown")

            lines.append(
                f"[Source {i}] "
                f"{source}, page={page}, chunk={chunk_id}, "
                f"type={chunk_type}, reranker_score={reranker_score}"
            )

        return "\n".join(lines)

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        """
        Execute Paper RAG action.
        """
        action = arguments.get("action", "ask")
        query = arguments.get("query", "")

        paper_k = self._to_optional_int(arguments.get("paper_k"))
        chunk_k = self._to_optional_int(arguments.get("chunk_k"))
        show_debug = self._to_bool(arguments.get("show_debug"), default=False)

        if not query:
            return ToolResult(
                content="PaperRAGTool 调用失败：query 不能为空。",
                success=False,
                error="Missing query",
            )

        if action not in {"ask", "answer", "query", "search"}:
            return ToolResult(
                content=f"未知 Paper RAG 操作：{action}",
                success=False,
                error=f"Unknown action: {action}",
            )

        try:
            answer, docs, retrieval_info = self._call_engineered_rag(
                query=query,
                paper_k=paper_k,
                chunk_k=chunk_k,
                show_debug=show_debug,
            )

            sources_text = self._format_sources(docs)

            content = (
                f"{answer}\n\n"
                f"Retrieved Sources:\n"
                f"{sources_text}"
            )

            return ToolResult(
                content=content,
                success=True,
                metadata={
                    "action": action,
                    "query": query,
                    "paper_k": paper_k,
                    "chunk_k": chunk_k,
                    "show_debug": show_debug,
                    "retrieval_info": retrieval_info,
                    "source_count": len(docs) if docs else 0,
                    "project_root": str(self.project_root),
                    "engine_file": str(self.engine_file),
                },
            )

        except Exception as e:
            return ToolResult(
                content=(
                    "PaperRAGTool 调用失败。\n"
                    f"错误信息：{e}\n\n"
                    "请检查：\n"
                    "1. PAPER_RAG_PROJECT_ROOT 是否正确。\n"
                    "2. PAPER_RAG_ENGINE_RELATIVE_PATH 是否为 src/rag_engineered.py。\n"
                    "3. PAPER_RAG_ENGINE_CLASS 是否为 EngineeredRAG。\n"
                    "4. 旧项目的 .env 是否包含 DASHSCOPE_API_KEY、LLM_BASE_URL、LLM_MODEL。\n"
                    "5. 当前 conda 环境是否安装了旧 Paper RAG 项目的 requirements.txt。"
                ),
                success=False,
                error=str(e),
            )