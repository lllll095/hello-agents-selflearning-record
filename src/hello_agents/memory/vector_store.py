"""
In-memory vector store for HelloAgents.

This module provides a simple vector store used by SemanticMemory.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.hello_agents.memory.base import MemoryItem


@dataclass
class VectorRecord:
    """
    One vector store record.
    """

    id: str
    vector: List[float]
    item: MemoryItem


@dataclass
class VectorSearchResult:
    """
    One vector search result.
    """

    item: MemoryItem
    score: float


class InMemoryVectorStore:
    """
    A simple in-memory vector store.

    It stores:
    - memory id
    - vector
    - MemoryItem

    This is not persistent.
    It is only used for learning and small demos.
    """

    def __init__(self):
        self.records: Dict[str, VectorRecord] = {}

    @staticmethod
    def cosine_similarity(vector_a: List[float], vector_b: List[float]) -> float:
        """
        Compute cosine similarity between two vectors.
        """
        if len(vector_a) != len(vector_b):
            raise ValueError("Vectors must have the same dimension.")

        dot = sum(a * b for a, b in zip(vector_a, vector_b))
        norm_a = math.sqrt(sum(a * a for a in vector_a))
        norm_b = math.sqrt(sum(b * b for b in vector_b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)

    def add(self, item: MemoryItem, vector: List[float]) -> str:
        """
        Add a vector record.
        """
        self.records[item.id] = VectorRecord(
            id=item.id,
            vector=vector,
            item=item,
        )

        return item.id

    def get(self, item_id: str) -> Optional[MemoryItem]:
        """
        Get a memory item by id.
        """
        record = self.records.get(item_id)

        if record is None:
            return None

        return record.item

    def update(self, item_id: str, item: MemoryItem, vector: List[float]) -> bool:
        """
        Update an existing vector record.
        """
        if item_id not in self.records:
            return False

        self.records[item_id] = VectorRecord(
            id=item_id,
            vector=vector,
            item=item,
        )

        return True

    def remove(self, item_id: str) -> bool:
        """
        Remove a vector record.
        """
        if item_id not in self.records:
            return False

        del self.records[item_id]
        return True

    def clear(self) -> None:
        """
        Clear all records.
        """
        self.records = {}

    def search(
        self,
        query_vector: List[float],
        limit: int = 5,
        min_score: float = -1.0,
    ) -> List[VectorSearchResult]:
        """
        Search records by cosine similarity.
        """
        results: List[VectorSearchResult] = []

        for record in self.records.values():
            score = self.cosine_similarity(query_vector, record.vector)

            if score >= min_score:
                results.append(
                    VectorSearchResult(
                        item=record.item,
                        score=score,
                    )
                )

        results.sort(key=lambda result: result.score, reverse=True)

        return results[:limit]

    def stats(self) -> Dict[str, Any]:
        """
        Return vector store statistics.
        """
        dimensions = []

        for record in self.records.values():
            dimensions.append(len(record.vector))

        return {
            "count": len(self.records),
            "dimensions": sorted(list(set(dimensions))),
        }