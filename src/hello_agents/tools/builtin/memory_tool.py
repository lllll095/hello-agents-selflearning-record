"""
MemoryTool for HelloAgents.

This tool exposes memory operations to agents.

This version supports lightweight JSON persistence.

Supported actions:
- add
- search
- summary
- stats
- update
- remove
- clear_all
- reload
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.hello_agents.memory import MemoryConfig, MemoryItem, MemoryManager
from src.hello_agents.tools.base import BaseTool, ToolParameter, ToolResult


class MemoryTool(BaseTool):
    """
    Memory tool.

    Supported actions:
    - add
    - search
    - summary
    - stats
    - update
    - remove
    - clear_all
    - reload

    Supported memory types:
    - working
    - semantic

    Persistence:
    - Memories are saved to workspace/memory/memory_store.json by default.
    - On tool initialization, existing memories are loaded automatically.
    """

    def __init__(
        self,
        user_id: str = "default_user",
        memory_config: Optional[MemoryConfig] = None,
        persist_path: Optional[str] = None,
        enable_persistence: bool = True,
    ):
        super().__init__(
            name="memory",
            description=(
                "记忆工具，可以添加、搜索、更新、删除和总结 Agent 记忆。"
                "支持 working 和 semantic 两种记忆，并支持本地 JSON 持久化。"
            ),
            parameters=[
                ToolParameter(
                    name="action",
                    type="string",
                    description="记忆操作类型：add/search/summary/stats/update/remove/clear_all/reload。",
                    required=True,
                ),
                ToolParameter(
                    name="content",
                    type="string",
                    description="要添加或更新的记忆内容。",
                    required=False,
                ),
                ToolParameter(
                    name="query",
                    type="string",
                    description="搜索记忆时使用的查询词。",
                    required=False,
                ),
                ToolParameter(
                    name="memory_type",
                    type="string",
                    description="记忆类型，支持 working 或 semantic。",
                    required=False,
                ),
                ToolParameter(
                    name="importance",
                    type="number",
                    description="记忆重要性，0.0 到 1.0。",
                    required=False,
                ),
                ToolParameter(
                    name="memory_id",
                    type="string",
                    description="要更新或删除的记忆 ID。",
                    required=False,
                ),
                ToolParameter(
                    name="limit",
                    type="number",
                    description="搜索结果数量限制。",
                    required=False,
                ),
            ],
        )

        self.user_id = user_id
        self.memory_config = memory_config or MemoryConfig()
        self.enable_persistence = enable_persistence

        self.memory_manager = MemoryManager(
            config=self.memory_config,
            user_id=user_id,
            enable_working=True,
            enable_semantic=True,
        )

        workspace = os.getenv("HELLO_AGENTS_WORKSPACE", "workspace")

        if persist_path:
            self.persist_path = Path(persist_path)
        else:
            self.persist_path = Path(workspace) / "memory" / "memory_store.json"

        self.persist_path.parent.mkdir(parents=True, exist_ok=True)

        if self.enable_persistence:
            self._load_from_disk()

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_datetime(value: Any) -> datetime:
        """
        Parse datetime from ISO string.

        If parsing fails, use current time.
        """
        if not value:
            return datetime.now()

        try:
            return datetime.fromisoformat(str(value))
        except Exception:
            return datetime.now()

    def _item_from_dict(self, data: Dict[str, Any]) -> MemoryItem:
        """
        Rebuild MemoryItem from a persisted dictionary.
        """
        item = MemoryItem(
            content=data.get("content", ""),
            memory_type=data.get("memory_type", "semantic"),
            importance=float(data.get("importance", 0.5)),
            metadata=data.get("metadata", {}),
            id=data.get("id"),
            created_at=self._parse_datetime(data.get("created_at")),
            updated_at=self._parse_datetime(data.get("updated_at")),
            access_count=int(data.get("access_count", 0)),
            last_accessed_at=(
                self._parse_datetime(data.get("last_accessed_at"))
                if data.get("last_accessed_at")
                else None
            ),
        )

        return item

    def _collect_items(self) -> List[MemoryItem]:
        """
        Collect all memory items from enabled memory modules.
        """
        items: List[MemoryItem] = []

        working_memory = self.memory_manager.memory_types.get("working")
        if working_memory is not None and hasattr(working_memory, "memories"):
            items.extend(working_memory.memories)

        semantic_memory = self.memory_manager.memory_types.get("semantic")
        if (
            semantic_memory is not None
            and hasattr(semantic_memory, "vector_store")
            and hasattr(semantic_memory.vector_store, "records")
        ):
            for record in semantic_memory.vector_store.records.values():
                items.append(record.item)

        return items

    def _save_to_disk(self) -> None:
        """
        Save all memories to JSON file.
        """
        if not self.enable_persistence:
            return

        items = self._collect_items()

        payload = {
            "user_id": self.user_id,
            "saved_at": datetime.now().isoformat(),
            "items": [item.to_dict() for item in items],
        }

        self.persist_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _load_from_disk(self) -> None:
        """
        Load memories from JSON file.

        Loading reconstructs semantic memory vectors by re-adding items to
        SemanticMemory, which re-embeds the text.
        """
        if not self.persist_path.exists():
            return

        try:
            payload = json.loads(
                self.persist_path.read_text(encoding="utf-8")
            )
        except Exception:
            return

        items_data = payload.get("items", [])

        for item_data in items_data:
            try:
                item = self._item_from_dict(item_data)
                memory_type = item.memory_type

                if memory_type not in self.memory_manager.memory_types:
                    continue

                self.memory_manager.memory_types[memory_type].add(item)

            except Exception:
                continue

    def _reload_from_disk(self) -> ToolResult:
        """
        Clear current memories and reload from disk.
        """
        self.memory_manager.clear_all()
        self._load_from_disk()

        return ToolResult(
            content=f"✅ 记忆已从磁盘重新加载：{self.persist_path}",
            success=True,
            metadata={
                "persist_path": str(self.persist_path),
            },
        )

    # ------------------------------------------------------------------
    # Tool actions
    # ------------------------------------------------------------------

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        """
        Execute memory action.
        """
        action = arguments.get("action", "")

        try:
            if action == "add":
                return self._add_memory(arguments)

            if action == "search":
                return self._search_memory(arguments)

            if action == "summary":
                return self._summary()

            if action == "stats":
                return self._stats()

            if action == "update":
                return self._update_memory(arguments)

            if action == "remove":
                return self._remove_memory(arguments)

            if action == "clear_all":
                return self._clear_all()

            if action == "reload":
                return self._reload_from_disk()

            return ToolResult(
                content=f"未知记忆操作：{action}",
                success=False,
                error=f"Unknown memory action: {action}",
            )

        except Exception as e:
            return ToolResult(
                content=f"记忆操作失败：{e}",
                success=False,
                error=str(e),
            )

    def _add_memory(self, arguments: Dict[str, Any]) -> ToolResult:
        content = arguments.get("content", "")
        memory_type = arguments.get("memory_type", "semantic")
        importance = float(arguments.get("importance", 0.5))

        if not content:
            return ToolResult(
                content="添加记忆失败：content 不能为空。",
                success=False,
                error="Missing content",
            )

        metadata = {
            "user_id": self.user_id,
            "source": "memory_tool",
            "timestamp": datetime.now().isoformat(),
        }

        memory_id = self.memory_manager.add_memory(
            content=content,
            memory_type=memory_type,
            importance=importance,
            metadata=metadata,
        )

        self._save_to_disk()

        return ToolResult(
            content=f"✅ 记忆已添加，ID: {memory_id}",
            success=True,
            metadata={
                "memory_id": memory_id,
                "memory_type": memory_type,
                "persist_path": str(self.persist_path),
            },
        )

    def _search_memory(self, arguments: Dict[str, Any]) -> ToolResult:
        query = arguments.get("query", "")
        memory_type = arguments.get("memory_type")
        limit = int(arguments.get("limit", self.memory_config.default_search_limit))

        if not query:
            return ToolResult(
                content="搜索记忆失败：query 不能为空。",
                success=False,
                error="Missing query",
            )

        results = self.memory_manager.search_memory(
            query=query,
            memory_type=memory_type,
            limit=limit,
        )

        # Searching updates access_count, so persist the access metadata.
        self._save_to_disk()

        if not results:
            return ToolResult(
                content="没有找到相关记忆。",
                success=True,
                metadata={
                    "count": 0,
                    "persist_path": str(self.persist_path),
                },
            )

        lines = []
        lines.append(f"找到 {len(results)} 条相关记忆：")

        for index, item in enumerate(results, start=1):
            similarity_score = item.metadata.get("similarity_score")

            score_text = ""
            if similarity_score is not None:
                score_text = f" similarity={similarity_score:.3f}"

            lines.append(
                f"{index}. ID={item.id[:8]} "
                f"type={item.memory_type} "
                f"importance={item.importance:.2f}"
                f"{score_text}\n"
                f"   {item.content}"
            )

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={
                "count": len(results),
                "memory_ids": [item.id for item in results],
                "persist_path": str(self.persist_path),
            },
        )

    def _summary(self) -> ToolResult:
        summary = self.memory_manager.summary()

        content = (
            f"{summary}\n\n"
            f"[Persistence]\n"
            f"enabled={self.enable_persistence}\n"
            f"path={self.persist_path}"
        )

        return ToolResult(
            content=content,
            success=True,
            metadata={
                "persist_path": str(self.persist_path),
                "persistence_enabled": self.enable_persistence,
            },
        )

    def _stats(self) -> ToolResult:
        stats = self.memory_manager.stats()
        stats["_persistence"] = {
            "enabled": self.enable_persistence,
            "path": str(self.persist_path),
            "exists": self.persist_path.exists(),
        }

        return ToolResult(
            content=str(stats),
            success=True,
            metadata=stats,
        )

    def _update_memory(self, arguments: Dict[str, Any]) -> ToolResult:
        memory_id = arguments.get("memory_id", "")
        content = arguments.get("content", "")
        memory_type = arguments.get("memory_type")

        if not memory_id:
            return ToolResult(
                content="更新记忆失败：memory_id 不能为空。",
                success=False,
                error="Missing memory_id",
            )

        if not content:
            return ToolResult(
                content="更新记忆失败：content 不能为空。",
                success=False,
                error="Missing content",
            )

        ok = self.memory_manager.update_memory(
            memory_id=memory_id,
            content=content,
            memory_type=memory_type,
        )

        if not ok:
            return ToolResult(
                content=f"没有找到记忆：{memory_id}",
                success=False,
                error="Memory not found",
            )

        self._save_to_disk()

        return ToolResult(
            content=f"✅ 记忆已更新：{memory_id}",
            success=True,
            metadata={
                "memory_id": memory_id,
                "persist_path": str(self.persist_path),
            },
        )

    def _remove_memory(self, arguments: Dict[str, Any]) -> ToolResult:
        memory_id = arguments.get("memory_id", "")
        memory_type = arguments.get("memory_type")

        if not memory_id:
            return ToolResult(
                content="删除记忆失败：memory_id 不能为空。",
                success=False,
                error="Missing memory_id",
            )

        ok = self.memory_manager.remove_memory(
            memory_id=memory_id,
            memory_type=memory_type,
        )

        if not ok:
            return ToolResult(
                content=f"没有找到记忆：{memory_id}",
                success=False,
                error="Memory not found",
            )

        self._save_to_disk()

        return ToolResult(
            content=f"✅ 记忆已删除：{memory_id}",
            success=True,
            metadata={
                "memory_id": memory_id,
                "persist_path": str(self.persist_path),
            },
        )

    def _clear_all(self) -> ToolResult:
        self.memory_manager.clear_all()
        self._save_to_disk()

        return ToolResult(
            content="✅ 所有记忆已清空。",
            success=True,
            metadata={
                "persist_path": str(self.persist_path),
            },
        )