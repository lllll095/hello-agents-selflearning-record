"""
NoteTool for HelloAgents.

A persistent markdown note tool.

This tool stores notes in a workspace directory:

workspace/
└── notes/
    ├── note_id.md
    └── ...

Supported actions:
- create
- read
- update
- append
- delete
- list
- search
"""

from datetime import datetime
import os
from pathlib import Path
from typing import Any, Dict, Optional
import uuid

from src.hello_agents.tools.base import BaseTool, ToolParameter, ToolResult


class NoteTool(BaseTool):
    """
    Persistent markdown note tool.

    It is useful for:
    - recording research progress
    - saving intermediate conclusions
    - storing task notes
    - searching previous notes
    """

    def __init__(
        self,
        workspace_dir: Optional[str] = None,
    ):
        super().__init__(
            name="note",
            description=(
                "持久化 Markdown 笔记工具，可以创建、读取、更新、追加、删除、"
                "列出和搜索笔记。适合记录研究进度、任务摘要和长期项目笔记。"
            ),
            parameters=[
                ToolParameter(
                    name="action",
                    type="string",
                    description="操作类型：create/read/update/append/delete/list/search。",
                    required=True,
                ),
                ToolParameter(
                    name="title",
                    type="string",
                    description="笔记标题，用于 create。",
                    required=False,
                ),
                ToolParameter(
                    name="content",
                    type="string",
                    description="笔记内容，用于 create/update/append。",
                    required=False,
                ),
                ToolParameter(
                    name="note_id",
                    type="string",
                    description="笔记 ID，用于 read/update/append/delete。",
                    required=False,
                ),
                ToolParameter(
                    name="query",
                    type="string",
                    description="搜索关键词，用于 search。",
                    required=False,
                ),
            ],
        )

        env_workspace = os.getenv("HELLO_AGENTS_WORKSPACE", "workspace")
        self.workspace_dir = Path(workspace_dir or env_workspace)
        self.notes_dir = self.workspace_dir / "notes"
        self.notes_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _new_note_id(self) -> str:
        """
        Create a short note id.
        """
        return str(uuid.uuid4())[:8]

    def _note_path(self, note_id: str) -> Path:
        """
        Return note file path.
        """
        safe_id = note_id.replace("/", "_").replace("\\", "_")
        return self.notes_dir / f"{safe_id}.md"

    def _parse_note_file(self, path: Path) -> Dict[str, Any]:
        """
        Parse a note file into metadata and content.
        """
        text = path.read_text(encoding="utf-8")

        title = path.stem
        lines = text.splitlines()

        for line in lines:
            if line.startswith("# "):
                title = line[2:].strip()
                break

        return {
            "note_id": path.stem,
            "title": title,
            "content": text,
            "path": str(path),
            "modified_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
        }

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _create(self, arguments: Dict[str, Any]) -> ToolResult:
        title = arguments.get("title", "").strip()
        content = arguments.get("content", "").strip()

        if not title:
            return ToolResult(
                content="创建笔记失败：title 不能为空。",
                success=False,
                error="Missing title",
            )

        note_id = self._new_note_id()
        path = self._note_path(note_id)

        now = datetime.now().isoformat()

        note_text = (
            f"# {title}\n\n"
            f"- note_id: {note_id}\n"
            f"- created_at: {now}\n"
            f"- updated_at: {now}\n\n"
            f"## Content\n\n"
            f"{content}\n"
        )

        path.write_text(note_text, encoding="utf-8")

        return ToolResult(
            content=f"✅ 笔记已创建：{note_id}，标题：{title}",
            success=True,
            metadata={
                "note_id": note_id,
                "title": title,
                "path": str(path),
            },
        )

    def _read(self, arguments: Dict[str, Any]) -> ToolResult:
        note_id = arguments.get("note_id", "").strip()

        if not note_id:
            return ToolResult(
                content="读取笔记失败：note_id 不能为空。",
                success=False,
                error="Missing note_id",
            )

        path = self._note_path(note_id)

        if not path.exists():
            return ToolResult(
                content=f"笔记不存在：{note_id}",
                success=False,
                error="Note not found",
            )

        data = self._parse_note_file(path)

        return ToolResult(
            content=data["content"],
            success=True,
            metadata=data,
        )

    def _update(self, arguments: Dict[str, Any]) -> ToolResult:
        note_id = arguments.get("note_id", "").strip()
        content = arguments.get("content", "").strip()

        if not note_id:
            return ToolResult(
                content="更新笔记失败：note_id 不能为空。",
                success=False,
                error="Missing note_id",
            )

        if not content:
            return ToolResult(
                content="更新笔记失败：content 不能为空。",
                success=False,
                error="Missing content",
            )

        path = self._note_path(note_id)

        if not path.exists():
            return ToolResult(
                content=f"笔记不存在：{note_id}",
                success=False,
                error="Note not found",
            )

        now = datetime.now().isoformat()

        note_text = (
            f"# {note_id}\n\n"
            f"- note_id: {note_id}\n"
            f"- updated_at: {now}\n\n"
            f"## Content\n\n"
            f"{content}\n"
        )

        path.write_text(note_text, encoding="utf-8")

        return ToolResult(
            content=f"✅ 笔记已更新：{note_id}",
            success=True,
            metadata={
                "note_id": note_id,
                "path": str(path),
            },
        )

    def _append(self, arguments: Dict[str, Any]) -> ToolResult:
        note_id = arguments.get("note_id", "").strip()
        content = arguments.get("content", "").strip()

        if not note_id:
            return ToolResult(
                content="追加笔记失败：note_id 不能为空。",
                success=False,
                error="Missing note_id",
            )

        if not content:
            return ToolResult(
                content="追加笔记失败：content 不能为空。",
                success=False,
                error="Missing content",
            )

        path = self._note_path(note_id)

        if not path.exists():
            return ToolResult(
                content=f"笔记不存在：{note_id}",
                success=False,
                error="Note not found",
            )

        now = datetime.now().isoformat()

        append_text = (
            f"\n\n---\n\n"
            f"## Update at {now}\n\n"
            f"{content}\n"
        )

        with path.open("a", encoding="utf-8") as f:
            f.write(append_text)

        return ToolResult(
            content=f"✅ 内容已追加到笔记：{note_id}",
            success=True,
            metadata={
                "note_id": note_id,
                "path": str(path),
            },
        )

    def _delete(self, arguments: Dict[str, Any]) -> ToolResult:
        note_id = arguments.get("note_id", "").strip()

        if not note_id:
            return ToolResult(
                content="删除笔记失败：note_id 不能为空。",
                success=False,
                error="Missing note_id",
            )

        path = self._note_path(note_id)

        if not path.exists():
            return ToolResult(
                content=f"笔记不存在：{note_id}",
                success=False,
                error="Note not found",
            )

        path.unlink()

        return ToolResult(
            content=f"✅ 笔记已删除：{note_id}",
            success=True,
            metadata={
                "note_id": note_id,
            },
        )

    def _list(self) -> ToolResult:
        note_files = sorted(
            self.notes_dir.glob("*.md"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )

        if not note_files:
            return ToolResult(
                content="暂无笔记。",
                success=True,
                metadata={"count": 0},
            )

        lines = []
        lines.append(f"共有 {len(note_files)} 条笔记：")

        notes = []

        for index, path in enumerate(note_files, start=1):
            data = self._parse_note_file(path)
            notes.append(data)

            lines.append(
                f"{index}. note_id={data['note_id']} "
                f"title={data['title']} "
                f"modified_at={data['modified_at']}"
            )

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={
                "count": len(notes),
                "notes": notes,
            },
        )

    def _search(self, arguments: Dict[str, Any]) -> ToolResult:
        query = arguments.get("query", "").strip().lower()

        if not query:
            return ToolResult(
                content="搜索笔记失败：query 不能为空。",
                success=False,
                error="Missing query",
            )

        note_files = list(self.notes_dir.glob("*.md"))

        matches = []

        for path in note_files:
            text = path.read_text(encoding="utf-8")
            text_lower = text.lower()

            if query in text_lower:
                data = self._parse_note_file(path)
                preview_index = text_lower.find(query)
                start = max(0, preview_index - 120)
                end = min(len(text), preview_index + 240)

                data["preview"] = text[start:end].replace("\n", " ")
                matches.append(data)

        if not matches:
            return ToolResult(
                content="没有找到相关笔记。",
                success=True,
                metadata={"count": 0},
            )

        lines = []
        lines.append(f"找到 {len(matches)} 条相关笔记：")

        for index, item in enumerate(matches, start=1):
            lines.append(
                f"\n[{index}] note_id={item['note_id']} title={item['title']}\n"
                f"{item['preview']}"
            )

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={
                "count": len(matches),
                "notes": matches,
            },
        )

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        """
        Execute note action.
        """
        action = arguments.get("action", "").strip()

        try:
            if action == "create":
                return self._create(arguments)

            if action == "read":
                return self._read(arguments)

            if action == "update":
                return self._update(arguments)

            if action == "append":
                return self._append(arguments)

            if action == "delete":
                return self._delete(arguments)

            if action == "list":
                return self._list()

            if action == "search":
                return self._search(arguments)

            return ToolResult(
                content=f"未知笔记操作：{action}",
                success=False,
                error=f"Unknown note action: {action}",
            )

        except Exception as e:
            return ToolResult(
                content=f"笔记操作失败：{e}",
                success=False,
                error=str(e),
            )