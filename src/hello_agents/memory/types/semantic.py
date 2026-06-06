"""
Semantic memory implementation for HelloAgents.

SemanticMemory stores memory items with embeddings and retrieves them
by vector similarity.
"""

from typing import Any, Dict, List, Optional

from src.hello_agents.memory.base import BaseMemory, MemoryConfig, MemoryItem
from src.hello_agents.memory.embedding import BaseEmbeddingService, HashEmbeddingService
from src.hello_agents.memory.vector_store import InMemoryVectorStore


class SemanticMemory(BaseMemory):
    """
    Long-term semantic memory.

    Characteristics:
    - Stores knowledge-like memories.
    - Uses embeddings for similarity search.
    - Uses vector store for retrieval.
    - In this demo, vector store is in-memory only.
    """

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        embedding_service: Optional[BaseEmbeddingService] = None,
        vector_store: Optional[InMemoryVectorStore] = None,
    ):
        super().__init__(config=config)

        self.embedding_service = embedding_service or HashEmbeddingService()
        self.vector_store = vector_store or InMemoryVectorStore()

    def add(self, item: MemoryItem) -> str:
        """
        Add a semantic memory item.
        """
        item.memory_type = "semantic"

        vector = self.embedding_service.embed(item.content)

        return self.vector_store.add(
            item=item,
            vector=vector,
        )

    def search(self, query: str, limit: int = 5) -> List[MemoryItem]:
        """
        Search semantic memory by vector similarity.
        """
        query_vector = self.embedding_service.embed(query)

        search_results = self.vector_store.search(
            query_vector=query_vector,
            limit=limit,
        )

        items = []

        for result in search_results:
            item = result.item

            if item.importance < self.config.min_importance:
                continue

            item.touch()
            item.metadata["similarity_score"] = result.score

            items.append(item)

        return items

    def update(self, memory_id: str, content: str) -> bool:
        """
        Update semantic memory content and its vector.
        """
        item = self.vector_store.get(memory_id)

        if item is None:
            return False

        item.update_content(content)

        new_vector = self.embedding_service.embed(item.content)

        return self.vector_store.update(
            item_id=memory_id,
            item=item,
            vector=new_vector,
        )

    def remove(self, memory_id: str) -> bool:
        """
        Remove semantic memory.
        """
        return self.vector_store.remove(memory_id)

    def clear(self) -> None:
        """
        Clear all semantic memories.
        """
        self.vector_store.clear()

    def summary(self) -> str:
        """
        Return human-readable summary.
        """
        records = list(self.vector_store.records.values())

        if not records:
            return "语义记忆为空。"

        lines = []
        lines.append(f"语义记忆共有 {len(records)} 条：")

        for index, record in enumerate(records, start=1):
            item = record.item
            lines.append(
                f"{index}. [{item.id[:8]}] "
                f"importance={item.importance:.2f} "
                f"content={item.content}"
            )

        return "\n".join(lines)

    def stats(self) -> Dict[str, Any]:
        """
        Return semantic memory statistics.
        """
        records = list(self.vector_store.records.values())

        if not records:
            return {
                "memory_type": "semantic",
                "count": 0,
                "vector_store": self.vector_store.stats(),
            }

        avg_importance = sum(record.item.importance for record in records) / len(records)

        return {
            "memory_type": "semantic",
            "count": len(records),
            "average_importance": avg_importance,
            "max_importance": max(record.item.importance for record in records),
            "min_importance": min(record.item.importance for record in records),
            "vector_store": self.vector_store.stats(),
        }