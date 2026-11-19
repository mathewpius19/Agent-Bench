"""Exact cosine retrieval with immutable local snapshots. Load trusted artifacts only."""

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import uuid
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from app.rag.embeddings import EmbeddingSpec, normalized_vectors

Chunk = dict[str, str | int]


def validate_chunks(chunks: list[Chunk]) -> list[Chunk]:
    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list")
    seen = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise TypeError("Each chunk must be a dictionary")
        for key in ("chunk_id", "document_id", "source", "content_sha256", "text"):
            if not isinstance(chunk.get(key), str):
                raise ValueError(f"Chunk field {key} must be a string")
        if not chunk["chunk_id"] or chunk["chunk_id"] in seen:
            raise ValueError("Chunk IDs must be nonempty and unique")
        if type(chunk.get("chunk_index")) is not int or int(chunk["chunk_index"]) < 0:
            raise ValueError("chunk_index must be a nonnegative integer")
        seen.add(chunk["chunk_id"])
    return deepcopy(chunks)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _native(action: str, **payload: Any) -> dict[str, Any]:
    """One bounded native operation; never load FAISS into the PyTorch process."""
    request = _json_bytes({"action": action, **payload})
    try:
        completed = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).with_name("faiss_worker.py"))],
            input=request,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("FAISS worker exceeded its 60-second deadline") from exc
    if completed.returncode != 0:
        # Avoid including query/document content from native diagnostics in errors.
        raise RuntimeError(f"FAISS worker failed with exit code {completed.returncode}")
    result: dict[str, Any] = json.loads(completed.stdout)
    return result


def validate_search(top_k: int, min_score: float | None) -> None:
    if type(top_k) is not int or not 1 <= top_k <= 1000:
        raise ValueError("top_k must be an integer between 1 and 1000")
    if min_score is not None and (not np.isfinite(min_score) or not -1 <= min_score <= 1):
        raise ValueError("min_score must be finite and between -1 and 1")


class FaissStore:
    """Immutable after construction: FAISS row i always maps to chunk i.

    Rebuild the whole corpus to update/delete documents; no incremental mutation.
    """

    def __init__(self, chunks: list[Chunk], vectors: Any, spec: EmbeddingSpec) -> None:
        self._chunks = validate_chunks(chunks)
        self.spec = spec
        matrix = normalized_vectors(vectors, len(chunks), spec.dimension)
        result = _native("build", dimension=spec.dimension, vectors=matrix.tolist())
        self._index_bytes = base64.b64decode(result["index"], validate=True)

    @property
    def count(self) -> int:
        return len(self._chunks)

    def search(
        self,
        query_vector: Any,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        validate_search(top_k, min_score)
        query = normalized_vectors(query_vector, 1, self.spec.dimension)
        if not self.count:
            return []
        result = _native(
            "search",
            index=base64.b64encode(self._index_bytes).decode("ascii"),
            query=query.tolist(),
            top_k=min(top_k, self.count),
        )
        results: list[dict[str, Any]] = []
        for raw_score, row in zip(result["scores"], result["rows"], strict=True):
            if row < 0:
                continue
            score = float(np.clip(raw_score, -1, 1))
            if min_score is not None and score < min_score:
                continue
            results.append({**deepcopy(self._chunks[int(row)]), "score": score})
        results.sort(key=lambda item: (-item["score"], item["chunk_id"]))
        return results

    def save(self, directory: Path) -> Path:
        """Write a generation, then atomically publish its manifest filename.

        A crash before pointer replacement leaves the previous snapshot active.
        Concurrent writers use distinct generations; last pointer replacement wins.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        generation = uuid.uuid4().hex
        index_bytes = self._index_bytes
        chunk_bytes = _json_bytes(self._chunks)
        manifest = {
            "schema_version": 1,
            "libraries": {
                name: version(name)
                for name in ("faiss-cpu", "numpy", "sentence-transformers", "torch")
            },
            "metric": "cosine-inner-product",
            "embedding": self.spec.to_dict(),
            "count": self.count,
            "index_sha256": _sha(index_bytes),
            "chunks_sha256": _sha(chunk_bytes),
        }
        artifacts = {
            f"{generation}.faiss": index_bytes,
            f"{generation}.chunks.json": chunk_bytes,
            f"{generation}.manifest.json": _json_bytes(manifest),
        }
        for filename, data in artifacts.items():
            with (directory / filename).open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        pointer = directory / f".{generation}.current"
        with pointer.open("x", encoding="utf-8") as handle:
            handle.write(generation)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pointer, directory / "CURRENT")
        return directory / f"{generation}.manifest.json"

    @classmethod
    def load(cls, directory: Path, expected_spec: EmbeddingSpec) -> "FaissStore":
        directory = Path(directory)
        generation = (directory / "CURRENT").read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[0-9a-f]{32}", generation):
            raise ValueError("Invalid snapshot pointer")
        manifest = json.loads((directory / f"{generation}.manifest.json").read_text("utf-8"))
        if manifest.get("schema_version") != 1 or manifest.get("metric") != "cosine-inner-product":
            raise ValueError("Unsupported index manifest")
        if manifest.get("embedding") != expected_spec.to_dict():
            raise ValueError("Embedding configuration mismatch; rebuild the index")
        index_bytes = (directory / f"{generation}.faiss").read_bytes()
        chunk_bytes = (directory / f"{generation}.chunks.json").read_bytes()
        if _sha(index_bytes) != manifest.get("index_sha256"):
            raise ValueError("FAISS checksum mismatch")
        if _sha(chunk_bytes) != manifest.get("chunks_sha256"):
            raise ValueError("Chunk metadata checksum mismatch")
        chunks = validate_chunks(json.loads(chunk_bytes))
        if len(chunks) != manifest.get("count"):
            raise ValueError("Manifest count mismatch")
        inspection = _native("inspect", index=base64.b64encode(index_bytes).decode("ascii"))
        if inspection["dimension"] != expected_spec.dimension or inspection["count"] != len(chunks):
            raise ValueError("Index dimensions/count do not match metadata")
        if not inspection["normalized"]:
            raise ValueError("Persisted vectors are not normalized")
        instance = cls.__new__(cls)
        instance._chunks = chunks
        instance.spec = expected_spec
        instance._index_bytes = index_bytes
        return instance
