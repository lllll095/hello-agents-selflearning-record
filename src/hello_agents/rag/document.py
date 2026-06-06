"""
Document abstractions for HelloAgents RAG.

This module defines:
- Document
- DocumentChunk

A Document is a full input document.
A DocumentChunk is a smaller text segment used for retrieval.
"""

from dataclasses import dataclass, field
from typing import Any, Dict
import uuid


@dataclass
class Document:
    """
    A full document.

    Attributes
    ----------
    content:
        Full document text.

    source:
        Document source name, such as file name, URL, or manual input.

    metadata:
        Extra structured information.
    """

    content: str
    source: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class DocumentChunk:
    """
    A chunk of a document.

    Attributes
    ----------
    content:
        Chunk text.

    document_id:
        Parent document id.

    chunk_index:
        Index of this chunk in the parent document.

    source:
        Parent document source.

    metadata:
        Extra structured information.
    """

    content: str
    document_id: str
    chunk_index: int
    source: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_context_text(self) -> str:
        """
        Render this chunk as context text for LLM.
        """
        return (
            f"[source={self.source}, chunk={self.chunk_index}]\n"
            f"{self.content}"
        )