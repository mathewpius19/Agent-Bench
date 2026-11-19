"""Local embedding adapter. Models are loaded on explicit construction."""

from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
Vectors = NDArray[np.float32]


@dataclass(frozen=True)
class EmbeddingSpec:
    model: str
    revision: str
    dimension: int
    max_tokens: int
    normalized: bool = True
    encoding: str = "sentence-transformer-encode-v1"

    def __post_init__(self) -> None:
        if not self.model or not self.revision:
            raise ValueError("Model and immutable revision are required")
        if type(self.dimension) is not int or self.dimension <= 0:
            raise ValueError("Embedding dimension must be positive")
        if type(self.max_tokens) is not int or self.max_tokens <= 0:
            raise ValueError("Token limit must be positive")
        if self.normalized is not True:
            raise ValueError("This retrieval layer requires normalized embeddings")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Embedder(Protocol):
    @property
    def spec(self) -> EmbeddingSpec: ...

    def encode(self, texts: list[str]) -> Vectors: ...


def normalized_vectors(values: Any, rows: int, dimension: int) -> Vectors:
    """Validate shape and finite, nonzero rows, then copy and normalize."""
    vectors = np.array(values, dtype=np.float32, order="C", copy=True)
    if vectors.shape != (rows, dimension):
        raise ValueError(f"Expected vector shape {(rows, dimension)}, got {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings must be finite")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero embeddings cannot represent cosine similarity")
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


class SentenceTransformerEmbedder:
    """CPU baseline with pinned weights and explicit rejection of truncation.

    Instantiate once and reuse. Local-only mode never downloads model files.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        revision: str = DEFAULT_REVISION,
        batch_size: int = 32,
        local_files_only: bool = False,
    ) -> None:
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Use an immutable 40-character model commit SHA")
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            model,
            revision=revision,
            device="cpu",
            local_files_only=local_files_only,
            trust_remote_code=False,
        )
        self._spec = EmbeddingSpec(
            model=model,
            revision=revision,
            dimension=int(self._model.get_embedding_dimension()),
            max_tokens=int(self._model.max_seq_length),
        )
        self._batch_size = batch_size

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def encode(self, texts: list[str]) -> Vectors:
        if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
            raise TypeError("texts must be a list of strings")
        if not texts:
            return np.empty((0, self.spec.dimension), dtype=np.float32)
        for offset in range(0, len(texts), self._batch_size):
            batch = texts[offset : offset + self._batch_size]
            tokens = self._model.tokenizer(
                batch,
                truncation=False,
                padding=False,
                add_special_tokens=True,
            )["input_ids"]
            for index, ids in enumerate(tokens, offset):
                if len(ids) > self.spec.max_tokens:
                    raise ValueError(
                        f"Text at index {index} has {len(ids)} tokens; model limit is "
                        f"{self.spec.max_tokens}. Reduce chunk size; truncation is disabled."
                    )
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return normalized_vectors(vectors, len(texts), self.spec.dimension)
