"""
TerminalTool for HelloAgents.

A safe, restricted terminal tool for project inspection.

Supported actions:
- pwd
- list
- tree
- read
- head
- tail
- search
- run_safe

Design principles:
- Prefer read-only operations.
- Restrict access to workspace_dir.
- Block dangerous commands.
- Keep outputs short to avoid context pollution.
"""

import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.hello_agents.tools.base import BaseTool, ToolParameter, ToolResult


class TerminalTool(BaseTool):
    """
    Safe terminal tool.

    This tool is intended for context engineering:
    - inspect project structure
    - read small files
    - search text in files
    - collect evidence before answering

    It is not a general unrestricted shell.
    """

    DANGEROUS_TOKENS = [
        "rm ",
        "del ",
        "rmdir",
        "remove-item",
        "erase",
        "format",
        "shutdown",
        "restart",
        "reboot",
        "kill",
        "taskkill",
        "pip install",
        "conda install",
        "npm install",
        "curl ",
        "wget ",
        ">",
        ">>",
        "|",
        "&&",
        ";",
    ]

    SAFE_COMMAND_PREFIXES = [
        "dir",
        "ls",
        "tree",
        "pwd",
        "cd",
        "type",
        "cat",
        "more",
        "findstr",
        "grep",
        "python --version",
        "pip --version",
    ]

    def __init__(
        self,
        workspace_dir: Optional[str] = None,
        max_output_chars: int = 6000,
    ):
        super().__init__(
            name="terminal",
            description=(
                "安全受限的终端工具，用于查看项目目录、读取文件、搜索文本和执行少量只读命令。"
                "适合即时获取项目上下文，但不允许危险写操作。"
            ),
            parameters=[
                ToolParameter(
                    name="action",
                    type="string",
                    description="操作类型：pwd/list/tree/read/head/tail/search/run_safe。",
                    required=True,
                ),
                ToolParameter(
                    name="path",
                    type="string",
                    description="文件或目录路径，相对 workspace_dir 或绝对路径。",
                    required=False,
                ),
                ToolParameter(
                    name="query",
                    type="string",
                    description="搜索关键词，用于 search。",
                    required=False,
                ),
                ToolParameter(
                    name="command",
                    type="string",
                    description="要执行的安全只读命令，用于 run_safe。",
                    required=False,
                ),
                ToolParameter(
                    name="max_lines",
                    type="number",
                    description="读取 head/tail/search 输出时的最大行数。",
                    required=False,
                ),
                ToolParameter(
                    name="max_depth",
                    type="number",
                    description="tree 操作的最大深度。",
                    required=False,
                ),
            ],
        )

        env_terminal_root = os.getenv("HELLO_AGENTS_TERMINAL_ROOT")

        if workspace_dir:
            self.workspace_dir = Path(workspace_dir).resolve()
        elif env_terminal_root:
            self.workspace_dir = Path(env_terminal_root).resolve()
        else:
            self.workspace_dir = Path.cwd().resolve()

            self.workspace_dir.mkdir(parents=True, exist_ok=True)

        self.max_output_chars = max_output_chars

    # ------------------------------------------------------------------
    # Path safety
    # ------------------------------------------------------------------

    def _resolve_path(self, path_text: Optional[str]) -> Path:
        """
        Resolve a path under workspace_dir unless an absolute path is provided.

        Even for absolute paths, we block access outside allowed roots unless it is
        explicitly the current workspace or PAPER_RAG_PROJECT_ROOT.
        """
        if not path_text:
            return self.workspace_dir

        raw_path = Path(path_text).expanduser()

        if raw_path.is_absolute():
            candidate = raw_path.resolve()
        else:
            candidate = (self.workspace_dir / raw_path).resolve()

        allowed_roots = [self.workspace_dir]

        paper_rag_root = os.getenv("PAPER_RAG_PROJECT_ROOT", "").strip().strip('"')
        if paper_rag_root:
            allowed_roots.append(Path(paper_rag_root).resolve())

        current_project_root = Path.cwd().resolve()
        allowed_roots.append(current_project_root)

        for root in allowed_roots:
            try:
                candidate.relative_to(root)
                return candidate
            except ValueError:
                continue

        raise PermissionError(
            f"Access denied: {candidate}. "
            f"Allowed roots: {[str(root) for root in allowed_roots]}"
        )

    def _truncate(self, text: str) -> str:
        """
        Truncate long output.
        """
        if len(text) <= self.max_output_chars:
            return text

        return (
            text[: self.max_output_chars]
            + "\n\n[Output truncated because it was too long.]"
        )

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _pwd(self) -> ToolResult:
        return ToolResult(
            content=(
                f"workspace_dir: {self.workspace_dir}\n"
                f"current_project_root: {Path.cwd().resolve()}"
            ),
            success=True,
            metadata={
                "workspace_dir": str(self.workspace_dir),
                "current_project_root": str(Path.cwd().resolve()),
            },
        )

    def _list(self, arguments: Dict[str, Any]) -> ToolResult:
        path = self._resolve_path(arguments.get("path"))

        if not path.exists():
            return ToolResult(
                content=f"路径不存在：{path}",
                success=False,
                error="Path not found",
            )

        if not path.is_dir():
            return ToolResult(
                content=f"不是目录：{path}",
                success=False,
                error="Not a directory",
            )

        entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))

        lines = [f"Directory: {path}"]

        for entry in entries:
            kind = "<DIR>" if entry.is_dir() else "     "
            size = "" if entry.is_dir() else f"{entry.stat().st_size} bytes"
            lines.append(f"{kind} {entry.name} {size}")

        return ToolResult(
            content=self._truncate("\n".join(lines)),
            success=True,
            metadata={"path": str(path), "count": len(entries)},
        )

    def _tree(self, arguments: Dict[str, Any]) -> ToolResult:
        path = self._resolve_path(arguments.get("path"))
        max_depth = int(arguments.get("max_depth", 2))

        if not path.exists():
            return ToolResult(
                content=f"路径不存在：{path}",
                success=False,
                error="Path not found",
            )

        if not path.is_dir():
            return ToolResult(
                content=f"不是目录：{path}",
                success=False,
                error="Not a directory",
            )

        lines: List[str] = [str(path)]

        def walk(current: Path, depth: int, prefix: str = "") -> None:
            if depth > max_depth:
                return

            try:
                entries = sorted(
                    current.iterdir(),
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
            except PermissionError:
                lines.append(prefix + "[Permission denied]")
                return

            for index, entry in enumerate(entries):
                connector = "└── " if index == len(entries) - 1 else "├── "
                lines.append(prefix + connector + entry.name)

                if entry.is_dir():
                    extension = "    " if index == len(entries) - 1 else "│   "
                    walk(entry, depth + 1, prefix + extension)

        walk(path, depth=1)

        return ToolResult(
            content=self._truncate("\n".join(lines)),
            success=True,
            metadata={"path": str(path), "max_depth": max_depth},
        )

    def _read(self, arguments: Dict[str, Any]) -> ToolResult:
        path = self._resolve_path(arguments.get("path"))

        if not path.exists():
            return ToolResult(
                content=f"文件不存在：{path}",
                success=False,
                error="File not found",
            )

        if not path.is_file():
            return ToolResult(
                content=f"不是文件：{path}",
                success=False,
                error="Not a file",
            )

        text = path.read_text(encoding="utf-8", errors="replace")

        return ToolResult(
            content=self._truncate(text),
            success=True,
            metadata={"path": str(path), "char_count": len(text)},
        )

    def _head(self, arguments: Dict[str, Any]) -> ToolResult:
        path = self._resolve_path(arguments.get("path"))
        max_lines = int(arguments.get("max_lines", 50))

        if not path.exists() or not path.is_file():
            return ToolResult(
                content=f"文件不存在或不是文件：{path}",
                success=False,
                error="File not found",
            )

        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        output = "\n".join(lines[:max_lines])

        return ToolResult(
            content=self._truncate(output),
            success=True,
            metadata={"path": str(path), "max_lines": max_lines},
        )

    def _tail(self, arguments: Dict[str, Any]) -> ToolResult:
        path = self._resolve_path(arguments.get("path"))
        max_lines = int(arguments.get("max_lines", 50))

        if not path.exists() or not path.is_file():
            return ToolResult(
                content=f"文件不存在或不是文件：{path}",
                success=False,
                error="File not found",
            )

        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        output = "\n".join(lines[-max_lines:])

        return ToolResult(
            content=self._truncate(output),
            success=True,
            metadata={"path": str(path), "max_lines": max_lines},
        )

    def _search(self, arguments: Dict[str, Any]) -> ToolResult:
        path = self._resolve_path(arguments.get("path"))
        query = str(arguments.get("query", "")).strip()
        max_lines = int(arguments.get("max_lines", 50))

        if not query:
            return ToolResult(
                content="搜索失败：query 不能为空。",
                success=False,
                error="Missing query",
            )

        if not path.exists():
            return ToolResult(
                content=f"路径不存在：{path}",
                success=False,
                error="Path not found",
            )

        matches = []

        if path.is_file():
            files = [path]
        else:
            files = [
                file
                for file in path.rglob("*")
                if file.is_file()
                and file.suffix.lower()
                in {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".env"}
            ]

        for file in files:
            try:
                lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
            except Exception:
                continue

            for line_number, line in enumerate(lines, start=1):
                if query.lower() in line.lower():
                    matches.append(f"{file}:{line_number}: {line}")
                    if len(matches) >= max_lines:
                        break

            if len(matches) >= max_lines:
                break

        if not matches:
            return ToolResult(
                content="没有找到匹配内容。",
                success=True,
                metadata={"count": 0, "query": query, "path": str(path)},
            )

        return ToolResult(
            content=self._truncate("\n".join(matches)),
            success=True,
            metadata={"count": len(matches), "query": query, "path": str(path)},
        )

    def _is_safe_command(self, command: str) -> bool:
        command_lower = command.strip().lower()

        for token in self.DANGEROUS_TOKENS:
            if token in command_lower:
                return False

        return any(
            command_lower.startswith(prefix)
            for prefix in self.SAFE_COMMAND_PREFIXES
        )

    def _run_safe(self, arguments: Dict[str, Any]) -> ToolResult:
        command = str(arguments.get("command", "")).strip()

        if not command:
            return ToolResult(
                content="命令不能为空。",
                success=False,
                error="Missing command",
            )

        if not self._is_safe_command(command):
            return ToolResult(
                content=f"命令被安全策略拒绝：{command}",
                success=False,
                error="Unsafe command",
            )

        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=str(self.workspace_dir),
                text=True,
                capture_output=True,
                timeout=20,
            )

            output = completed.stdout
            if completed.stderr:
                output += "\n[stderr]\n" + completed.stderr

            return ToolResult(
                content=self._truncate(output),
                success=completed.returncode == 0,
                error=None if completed.returncode == 0 else f"exit_code={completed.returncode}",
                metadata={
                    "command": command,
                    "returncode": completed.returncode,
                },
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                content="命令执行超时。",
                success=False,
                error="Timeout",
            )

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        """
        Execute terminal action.
        """
        action = str(arguments.get("action", "")).strip()

        try:
            if action == "pwd":
                return self._pwd()

            if action == "list":
                return self._list(arguments)

            if action == "tree":
                return self._tree(arguments)

            if action == "read":
                return self._read(arguments)

            if action == "head":
                return self._head(arguments)

            if action == "tail":
                return self._tail(arguments)

            if action == "search":
                return self._search(arguments)

            if action == "run_safe":
                return self._run_safe(arguments)

            return ToolResult(
                content=f"未知终端操作：{action}",
                success=False,
                error=f"Unknown terminal action: {action}",
            )

        except Exception as e:
            return ToolResult(
                content=f"终端操作失败：{e}",
                success=False,
                error=str(e),
            )