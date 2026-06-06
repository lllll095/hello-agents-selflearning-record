"""
Working memory implementation for HelloAgents.

WorkingMemory is short-term memory:
- in-memory only
- limited capacity
- TTL-based cleanup
- simple keyword search
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from src.hello_agents.memory.base import BaseMemory, MemoryConfig, MemoryItem


class WorkingMemory(BaseMemory):
    """
    Short-term working memory.

    Characteristics:
    - Fast access
    - Limited capacity
    - Temporary lifecycle
    - Automatically removes expired or low-priority memories
    """

    def __init__(self, config: Optional[MemoryConfig] = None):
        super().__init__(config=config)
        self.memories: List[MemoryItem] = []

    def _is_expired(self, item: MemoryItem) -> bool:
        """
        Check whether a memory item is expired.
        """
        ttl = timedelta(minutes=self.config.working_memory_ttl_minutes)
        return datetime.now() - item.created_at > ttl

    def _cleanup_expired(self) -> None:
        """
        Remove expired memory items.
        """
        if not self.config.enable_auto_cleanup:
            return

        self.memories = [
            item for item in self.memories
            if not self._is_expired(item)
        ]

    def _enforce_capacity(self) -> None:
        """
        Keep memory size within capacity.

        If capacity is exceeded, remove the least important and least accessed item.
        """
        capacity = self.config.working_memory_capacity

        while len(self.memories) > capacity:
            self.memories.sort(
                key=lambda item: (
                    item.importance,
                    item.access_count,
                    item.created_at,
                )
            )
            self.memories.pop(0)

    def add(self, item: MemoryItem) -> str:
        """
        Add a memory item.
        """
        self._cleanup_expired()

        item.memory_type = "working"
        self.memories.append(item)

        self._enforce_capacity()

        return item.id

    def search(self, query: str, limit: int = 5) -> List[MemoryItem]:
        """
        Search working memory using simple keyword overlap.

        This is a lightweight fallback search.
        Later semantic memory will use embeddings / vector retrieval.
        """
        self._cleanup_expired()

        query_tokens = set(query.lower().split())

        scored_items = []

        for item in self.memories:
            content_tokens = set(item.content.lower().split())
            metadata_text = " ".join(
                str(value).lower()
                for value in item.metadata.values()
            )
            metadata_tokens = set(metadata_text.split())

            overlap = len(query_tokens & (content_tokens | metadata_tokens))
            importance_bonus = item.importance

            score = overlap + importance_bonus

            if query.lower() in item.content.lower():
                score += 2.0

            if score > 0:
                scored_items.append((score, item))

        scored_items.sort(key=lambda pair: pair[0], reverse=True)

        results = [item for _, item in scored_items[:limit]]

        for item in results:
            item.touch()

        return results

    def update(self, memory_id: str, content: str) -> bool:
        """
        Update memory content by id.
        """
        for item in self.memories:
            if item.id == memory_id:
                item.update_content(content)
                return True

        return False

    def remove(self, memory_id: str) -> bool:
        """
        Remove memory by id.
        """
        old_count = len(self.memories)

        self.memories = [
            item for item in self.memories
            if item.id != memory_id
        ]

        return len(self.memories) < old_count

    def clear(self) -> None:
        """
        Clear all working memories.
        """
        self.memories = []

    def summary(self) -> str:
        """
        Return a human-readable summary.
        """
        self._cleanup_expired()

        if not self.memories:
            return "工作记忆为空。"

        lines = []
        lines.append(f"工作记忆共有 {len(self.memories)} 条：")

        for index, item in enumerate(self.memories, start=1):
            lines.append(
                f"{index}. [{item.id[:8]}] "
                f"importance={item.importance:.2f} "
                f"content={item.content}"
            )

        return "\n".join(lines)

    def stats(self) -> Dict[str, Any]:
        """
        Return statistics.
        """
        self._cleanup_expired()

        if not self.memories:
            return {
                "memory_type": "working",
                "count": 0,
                "capacity": self.config.working_memory_capacity,
            }

        avg_importance = sum(item.importance for item in self.memories) / len(self.memories)

        return {
            "memory_type": "working",
            "count": len(self.memories),
            "capacity": self.config.working_memory_capacity,
            "average_importance": avg_importance,
            "max_importance": max(item.importance for item in self.memories),
            "min_importance": min(item.importance for item in self.memories),
        }