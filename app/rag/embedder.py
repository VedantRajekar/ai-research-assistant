"""Local embeddings. No API quota is spent on them."""
import hashlib
import math
import re
from functools import cached_property

STOPWORDS = set("a an and are as at be by can do does for from how i in is it of on or our "
                "the their to was we what when which who with you your".split())


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in words if w not in STOPWORDS]


class FastEmbedder:
    name, dim = "BAAI/bge-small-en-v1.5", 384

    @cached_property
    def _model(self):  # loaded on first use
        from fastembed import TextEmbedding
        return TextEmbedding(self.name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class HashEmbedder:
    """Deterministic bag-of-words vectors for offline tests. Lexical, not semantic."""
    name, dim = "hash-bow", 384

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in tokens(text):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


def build_embedder(kind: str):
    return HashEmbedder() if kind == "hash" else FastEmbedder()
