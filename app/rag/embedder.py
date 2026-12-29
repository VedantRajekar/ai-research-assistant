
"""Local embeddings. No OpenRouter API quota is spent on them."""

import hashlib
import math
import re
from functools import cached_property

STOPWORDS = set(
    "a an and are as at be by can do does for from how i in is it of on or our "
    "the their to was we what when which who with you your".split()
)


def tokens(text: str) -> list[str]:
    """Normalize text into searchable tokens."""

    words = re.findall(r"[a-z0-9]+", text.lower())

    return [
        word[:-1] if len(word) > 3 and word.endswith("s") else word
        for word in words
        if word not in STOPWORDS
    ]


def validate_vector(vector: list[float], dimension: int) -> list[float]:
    """Validate embedding dimensions and numeric values."""

    if len(vector) != dimension:
        raise ValueError(
            f"Invalid embedding dimension: expected {dimension}, "
            f"received {len(vector)}."
        )

    result = [float(value) for value in vector]

    if not all(math.isfinite(value) for value in result):
        raise ValueError("Embedding contains non-finite values.")

    return result


class FastEmbedder:
    """Local semantic embeddings using BAAI BGE Small."""

    name = "BAAI/bge-small-en-v1.5"
    dim = 384

    @cached_property
    def _model(self):
        """Load the embedding model only when first needed."""

        from fastembed import TextEmbedding

        return TextEmbedding(self.name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for document chunks."""

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Document text cannot be empty.")

        vectors = [
            vector.tolist()
            for vector in self._model.embed(texts)
        ]

        if len(vectors) != len(texts):
            raise ValueError(
                f"Embedding count mismatch: expected {len(texts)}, "
                f"received {len(vectors)}."
            )

        return [
            validate_vector(vector, self.dim)
            for vector in vectors
        ]

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a search query."""

        if not text.strip():
            raise ValueError("Search query cannot be empty.")

        vectors = iter(self._model.query_embed(text))

        try:
            vector = next(vectors).tolist()
        except StopIteration:
            raise ValueError("Embedding model returned no query vector.")

        return validate_vector(vector, self.dim)


class HashEmbedder:
    """Deterministic bag-of-words embeddings for offline tests.

    These vectors are lexical, not semantic.
    """

    name = "hash-bow"
    dim = 384

    def embed_query(self, text: str) -> list[float]:
        """Generate a deterministic normalized lexical vector."""

        vector = [0.0] * self.dim

        for token in tokens(text):
            index = (
                int(hashlib.md5(token.encode()).hexdigest(), 16)
                % self.dim
            )
            vector[index] += 1.0

        norm = math.sqrt(sum(value * value for value in vector)) or 1.0

        return [
            value / norm
            for value in vector
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate vectors for multiple document chunks."""

        if any(not text.strip() for text in texts):
            raise ValueError("Document text cannot be empty.")

        return [
            self.embed_query(text)
            for text in texts
        ]


def build_embedder(kind: str):
    """Build the requested embedding implementation."""

    if kind == "hash":
        return HashEmbedder()

    if kind == "fastembed":
        return FastEmbedder()

    raise ValueError(
        f"Unsupported embedder: {kind}. "
        "Choose 'fastembed' or 'hash'."
    )
