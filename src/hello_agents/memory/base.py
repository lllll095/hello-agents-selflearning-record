"""
Base memory abstractions for HelloAgents.

This module defines the infrastructure layer of the memory system:
- MemoryItem
- MemoryConfig
- BaseMemory

These classes are shared by all memory types.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
import uuid


MemoryType = Literal["working", "episodic", "semantic", "perceptual"]


@dataclass
class MemoryItem:
    """
    A standard memory item.

    Attributes
    ----------
    id:
        Unique memory id.

    content:
        Main text content of the memory.

    memory_type:
        Type of memory:
        - working
        - episodic
        - semantic
        - perceptual

    importance:
        Importance score from 0.0 to 1.0.

    created_at:
        Creation timestamp.

    updated_at:
        Last update timestamp.

    metadata:
        Extra information such as session_id, source, tags, user_id.

    access_count:
        How many times this memory has been retrieved.

    last_accessed_at:
        Last retrieval timestamp.
    """

    content: str
    memory_type: MemoryType = "working"
    importance: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    access_count: int = 0
    last_accessed_at: Optional[datetime] = None

    def touch(self) -> None:
        """
        Mark this memory as accessed.
        """
        self.access_count += 1
        self.last_accessed_at = datetime.now()

    def update_content(self, content: str) -> None:
        """
        Update memory content and timestamp.
        """
        self.content = content
        self.updated_at = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert memory item to a serializable dictionary.
        """
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type,
            "importance": self.importance,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "access_count": self.access_count,
            "last_accessed_at": (
                self.last_accessed_at.isoformat()
                if self.last_accessed_at
                else None
            ),
        }


@dataclass
class MemoryConfig:
    """
    Configuration for the memory system.

    This config is intentionally lightweight in this stage.
    Later we can add vector store, graph store, embedding, and persistence config.
    """

    working_memory_capacity: int = 50
    working_memory_ttl_minutes: int = 60

    default_search_limit: int = 5
    min_importance: float = 0.0

    enable_auto_cleanup: bool = True


class BaseMemory(ABC):
    """
    Abstract base class for all memory types.

    All memory modules should implement:
    - add
    - search
    - update
    - remove
    - clear
    - summary
    - stats
    """

    def __init__(self, config: Optional[MemoryConfig] = None):
        self.config = config or MemoryConfig()

    @abstractmethod
    def add(self, item: MemoryItem) -> str:
        """
        Add a memory item and return its id.
        """
        raise NotImplementedError

    @abstractmethod
    def search(self, query: str, limit: int = 5) -> List[MemoryItem]:
        """
        Search memory items.
        """
        raise NotImplementedError

    @abstractmethod
    def update(self, memory_id: str, content: str) -> bool:
        """
        Update memory content.
        """
        raise NotImplementedError

    @abstractmethod
    def remove(self, memory_id: str) -> bool:
        """
        Remove a memory item.
        """
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        """
        Clear all memory items.
        """
        raise NotImplementedError

    @abstractmethod
    def summary(self) -> str:
        """
        Return a human-readable memory summary.
        """
        raise NotImplementedError

    @abstractmethod
    def stats(self) -> Dict[str, Any]:
        """
        Return memory statistics.
        """
        raise NotImplementedError