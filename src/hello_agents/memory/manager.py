"""
MemoryManager for HelloAgents.

MemoryManager is the central coordinator of the memory system.
It routes operations to different memory modules.
"""

from typing import Any, Dict, List, Optional

from src.hello_agents.memory.base import MemoryConfig, MemoryItem, MemoryType
from src.hello_agents.memory.types.semantic import SemanticMemory
from src.hello_agents.memory.types.working import WorkingMemory


class MemoryManager:
    """
    Unified memory manager.

    Current supported memory types:
    - WorkingMemory
    - SemanticMemory

    Later stages may add:
    - EpisodicMemory
    - PerceptualMemory
    - persistent vector storage
    - graph storage
    """

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        user_id: str = "default_user",
        enable_working: bool = True,
        enable_episodic: bool = False,
        enable_semantic: bool = True,
        enable_perceptual: bool = False,
    ):
        self.config = config or MemoryConfig()
        self.user_id = user_id

        self.memory_types: Dict[str, Any] = {}

        if enable_working:
            self.memory_types["working"] = WorkingMemory(config=self.config)

        if enable_semantic:
            self.memory_types["semantic"] = SemanticMemory(config=self.config)

        # These will be implemented in later stages.
        self.enable_episodic = enable_episodic
        self.enable_perceptual = enable_perceptual

    def add_memory(
        self,
        content: str,
        memory_type: MemoryType = "working",
        importance: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Add a memory item to the selected memory type.
        """
        if memory_type not in self.memory_types:
            raise ValueError(
                f"Memory type '{memory_type}' is not enabled. "
                f"Enabled types: {list(self.memory_types.keys())}"
            )

        final_metadata = metadata.copy() if metadata else {}
        final_metadata.setdefault("user_id", self.user_id)

        item = MemoryItem(
            content=content,
            memory_type=memory_type,
            importance=importance,
            metadata=final_metadata,
        )

        return self.memory_types[memory_type].add(item)

    def search_memory(
        self,
        query: str,
        memory_type: Optional[MemoryType] = None,
        limit: Optional[int] = None,
    ) -> List[MemoryItem]:
        """
        Search memories.

        If memory_type is provided, search only that type.
        Otherwise, search all enabled memory types.
        """
        final_limit = limit or self.config.default_search_limit

        if memory_type:
            if memory_type not in self.memory_types:
                return []
            return self.memory_types[memory_type].search(query, final_limit)

        all_results: List[MemoryItem] = []

        for memory in self.memory_types.values():
            all_results.extend(memory.search(query, final_limit))

        all_results.sort(
            key=lambda item: (
                item.importance,
                item.access_count,
                item.updated_at,
            ),
            reverse=True,
        )

        return all_results[:final_limit]

    def update_memory(
        self,
        memory_id: str,
        content: str,
        memory_type: Optional[MemoryType] = None,
    ) -> bool:
        """
        Update a memory item.
        """
        if memory_type:
            if memory_type not in self.memory_types:
                return False
            return self.memory_types[memory_type].update(memory_id, content)

        for memory in self.memory_types.values():
            if memory.update(memory_id, content):
                return True

        return False

    def remove_memory(
        self,
        memory_id: str,
        memory_type: Optional[MemoryType] = None,
    ) -> bool:
        """
        Remove a memory item.
        """
        if memory_type:
            if memory_type not in self.memory_types:
                return False
            return self.memory_types[memory_type].remove(memory_id)

        for memory in self.memory_types.values():
            if memory.remove(memory_id):
                return True

        return False

    def clear_all(self) -> None:
        """
        Clear all enabled memory modules.
        """
        for memory in self.memory_types.values():
            memory.clear()

    def summary(self) -> str:
        """
        Return summary of all enabled memory modules.
        """
        if not self.memory_types:
            return "没有启用任何记忆模块。"

        lines = []

        for memory_type, memory in self.memory_types.items():
            lines.append(f"## {memory_type}")
            lines.append(memory.summary())

        return "\n\n".join(lines)

    def stats(self) -> Dict[str, Any]:
        """
        Return memory statistics.
        """
        return {
            memory_type: memory.stats()
            for memory_type, memory in self.memory_types.items()
        }