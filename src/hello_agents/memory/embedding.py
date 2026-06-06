"""
Embedding services for HelloAgents memory system.

This module provides a lightweight local embedding service for learning.

Important:
- HashEmbeddingService is NOT a high-quality semantic embedding model.
- It is designed to make the memory/vector-store architecture runnable
  without downloading models or calling external APIs.
- Later it can be replaced by real embedding models.
"""

import hashlib
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List


@dataclass
class EmbeddingConfig:
    """
    Configuration for embedding services.
    """

    dimension: int = 128
    normalize: bool = True
    use_char_ngrams: bool = True


class BaseEmbeddingService(ABC):
    """
    Abstract base class for embedding services.
    """

    def __init__(self, config: EmbeddingConfig | None = None):
        self.config = config or EmbeddingConfig()

    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """
        Convert text into a vector.
        """
        raise NotImplementedError

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Convert multiple texts into vectors.
        """
        return [self.embed(text) for text in texts]


class HashEmbeddingService(BaseEmbeddingService):
    """
    A simple hash-based embedding service.

    It turns text tokens into a fixed-size vector using hashing.
    This is useful for demonstrating vector retrieval mechanics.

    It supports:
    - English word tokens
    - Chinese character-level tokens
    - simple character n-grams
    """

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into lightweight tokens.

        For English, we use word-like tokens.
        For Chinese, character and bigram tokens help matching short phrases.
        """
        text = text.lower().strip()

        word_tokens = re.findall(r"[a-zA-Z0-9_\-]+", text)

        chinese_chars = [
            char for char in text
            if "\u4e00" <= char <= "\u9fff"
        ]

        char_ngrams = []

        if self.config.use_char_ngrams:
            # Add character bigrams for Chinese and mixed text.
            for i in range(len(text) - 1):
                gram = text[i:i + 2].strip()
                if gram:
                    char_ngrams.append(gram)

        return word_tokens + chinese_chars + char_ngrams

    def _hash_token(self, token: str) -> tuple[int, float]:
        """
        Hash a token into:
        - vector index
        - signed value
        """
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()

        index = int(digest[:8], 16) % self.config.dimension
        sign = 1.0 if int(digest[8:16], 16) % 2 == 0 else -1.0

        return index, sign

    def embed(self, text: str) -> List[float]:
        """
        Embed text into a fixed-size vector.
        """
        vector = [0.0] * self.config.dimension
        tokens = self._tokenize(text)

        if not tokens:
            return vector

        for token in tokens:
            index, sign = self._hash_token(token)
            vector[index] += sign

        if self.config.normalize:
            norm = math.sqrt(sum(value * value for value in vector))
            if norm > 0:
                vector = [value / norm for value in vector]

        return vector