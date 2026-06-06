"""
Context item abstractions for HelloAgents.

A ContextItem is one candidate piece of information that may be inserted
into the final LLM context.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict
import uuid


@dataclass
class ContextItem:
    """
    One context candidate.

    Attributes
    ----------
    content:
        The text content.

    source:
        Where this context comes from, such as:
        - user_input
        - memory
        - note
        - rag
        - system
        - tool_observation

    priority:
        Higher priority means this item is more likely to be selected.

    metadata:
        Extra information.

    id:
        Unique id.

    created_at:
        Creation time.
    """

    content: str
    source: str
    priority: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.now)

    def approximate_tokens(self) -> int:
        """
        Approximate token count.

        This is a lightweight approximation:
        - Chinese characters are roughly token-like.
        - English words are separated by spaces.
        - We use len(content) // 2 as a simple mixed-language heuristic.
        """
        if not self.content:
            return 0

        return max(1, len(self.content) // 2)

    def to_text(self) -> str:
        """
        Render this item as text.
        """
        return (
            f"[source={self.source}, priority={self.priority:.2f}]\n"
            f"{self.content}"
        )