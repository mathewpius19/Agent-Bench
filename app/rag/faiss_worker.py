"""Internal isolated FAISS worker. Do not import into the model process.

Invoked by absolute script path with Python isolated mode, which keeps the native
OpenMP runtimes of FAISS and PyTorch apart without modifying binaries or flags.

  build VECTORS.npy INDEX   write a flat index of the vectors, then exit
  serve                     answer searches until stdin closes

`serve` reads one JSON line {"index_bytes": n}, then the n bytes of the index, and
replies to request 0 with the index's dimension and count. After that, every request
and reply is one JSON line carrying the request's "id".
"""

import json
import sys
from typing import Any

import faiss
import numpy as np


def build(vectors_path: str, index_path: str) -> None:
    vectors = np.load(vectors_path, allow_pickle=False)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, index_path)


def load(stdin: Any) -> tuple[Any, dict[str, Any]]:
    size = json.loads(stdin.readline())["index_bytes"]
    index = faiss.deserialize_index(np.frombuffer(stdin.read(size), dtype=np.uint8).copy())
    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError("Expected an exact inner-product index")
    vectors = index.reconstruct_n(0, index.ntotal)
    normalized = bool(np.isfinite(vectors).all())
    if index.ntotal:
        normalized = normalized and bool(np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5))
    return index, {"dimension": index.d, "count": index.ntotal, "normalized": normalized}


def search(index: Any, request: dict[str, Any]) -> dict[str, Any]:
    query = np.asarray(request["query"], dtype=np.float32)
    scores, rows = index.search(query, request["top_k"])
    return {
        "scores": scores[0].tolist(),
        "rows": rows[0].tolist(),
        # Cosine of passages another search found. They are scored, not ranked.
        "row_scores": [float(index.reconstruct(row) @ query[0]) for row in request["score_rows"]],
    }


def serve() -> None:
    def reply(message: dict[str, Any]) -> None:
        sys.stdout.write(json.dumps(message, allow_nan=False) + "\n")
        sys.stdout.flush()

    index, details = load(sys.stdin.buffer)
    reply({"id": 0, **details})
    for line in sys.stdin.buffer:
        request = json.loads(line)
        try:
            result = search(index, request)
        except Exception as exc:  # one bad request must not stop the others
            result = {"error": type(exc).__name__}
        reply({"id": request["id"], **result})


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    else:
        serve()
