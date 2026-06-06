"""
Text splitter for HelloAgents RAG.

This module provides a simple character-based text splitter.
"""

from typing import List

from src.hello_agents.rag.document import Document, DocumentChunk


class TextSplitter:
    """
    A simple text splitter.

    It splits documents into overlapping character chunks.

    This is a lightweight version for learning.
    In production, you may want:
    - recursive splitter
    - markdown-aware splitter
    - sentence-aware splitter
    - code-aware splitter
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_document(self, document: Document) -> List[DocumentChunk]:
        """
        Split one document into chunks.
        """
        text = document.content.strip()

        if not text:
            return []

        chunks: List[DocumentChunk] = []

        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    DocumentChunk(
                        content=chunk_text,
                        document_id=document.id,
                        chunk_index=chunk_index,
                        source=document.source,
                        metadata={
                            **document.metadata,
                            "document_id": document.id,
                            "chunk_index": chunk_index,
                        },
                    )
                )
                chunk_index += 1

            if end >= len(text):
                break

            start = end - self.chunk_overlap

        return chunks

    def split_documents(self, documents: List[Document]) -> List[DocumentChunk]:
        """
        Split multiple documents into chunks.
        """
        all_chunks: List[DocumentChunk] = []

        for document in documents:
            all_chunks.extend(self.split_document(document))

        return all_chunks