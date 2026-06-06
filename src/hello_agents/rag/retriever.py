"""
Simple RAG retriever for HelloAgents.

This module provides an in-memory vector retriever for document chunks.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.hello_agents.memory.embedding import BaseEmbeddingService, HashEmbeddingService
from src.hello_agents.rag.document import Document, DocumentChunk
from src.hello_agents.rag.splitter import TextSplitter


@dataclass
class ChunkRecord:
    """
    One chunk record in the retriever.
    """

    chunk: DocumentChunk
    vector: List[float]


@dataclass
class RetrievalResult:
    """
    One retrieval result.
    """

    chunk: DocumentChunk
    score: float


class SimpleVectorRetriever:
    """
    A simple in-memory vector retriever.

    It stores document chunks and retrieves them by cosine similarity.
    """

    def __init__(
        self,
        embedding_service: Optional[BaseEmbeddingService] = None,
        splitter: Optional[TextSplitter] = None,
    ):
        self.embedding_service = embedding_service or HashEmbeddingService()
        self.splitter = splitter or TextSplitter()

        self.documents: Dict[str, Document] = {}
        self.records: Dict[str, ChunkRecord] = {}

    @staticmethod
    def cosine_similarity(vector_a: List[float], vector_b: List[float]) -> float:
        """
        Compute cosine similarity.
        """
        import math

        if len(vector_a) != len(vector_b):
            raise ValueError("Vectors must have the same dimension.")

        dot = sum(a * b for a, b in zip(vector_a, vector_b))
        norm_a = math.sqrt(sum(a * a for a in vector_a))
        norm_b = math.sqrt(sum(b * b for b in vector_b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)

    def add_document(self, document: Document) -> List[str]:
        """
        Add one document and return chunk ids.
        """
        self.documents[document.id] = document

        chunks = self.splitter.split_document(document)
        chunk_ids = []

        for chunk in chunks:
            vector = self.embedding_service.embed(chunk.content)

            self.records[chunk.id] = ChunkRecord(
                chunk=chunk,
                vector=vector,
            )

            chunk_ids.append(chunk.id)

        return chunk_ids

    def add_text(
        self,
        content: str,
        source: str = "manual",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """
        Add raw text as a document.
        """
        document = Document(
            content=content,
            source=source,
            metadata=metadata or {},
        )

        return self.add_document(document)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = -1.0,
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant chunks for a query.
        """
        query_vector = self.embedding_service.embed(query)

        results: List[RetrievalResult] = []

        for record in self.records.values():
            score = self.cosine_similarity(query_vector, record.vector)

            if score >= min_score:
                results.append(
                    RetrievalResult(
                        chunk=record.chunk,
                        score=score,
                    )
                )

        results.sort(key=lambda item: item.score, reverse=True)

        return results[:top_k]

    def clear(self) -> None:
        """
        Clear all documents and chunks.
        """
        self.documents = {}
        self.records = {}

    def stats(self) -> Dict[str, Any]:
        """
        Return retriever statistics.
        """
        return {
            "document_count": len(self.documents),
            "chunk_count": len(self.records),
        }