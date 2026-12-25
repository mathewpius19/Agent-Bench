"""Internal isolated FAISS worker. Do not import into the model process.

Invoked by absolute script path with Python isolated mode. One request per process
keeps native OpenMP runtimes separate without modifying library binaries or flags.
"""

import base64
import json
import sys
from typing import Any

import faiss
import numpy as np


def main() -> None:
    payload = json.load(sys.stdin)
    action = payload["action"]
    index: Any
    result: dict[str, Any]
    if action == "build":
        dimension = payload["dimension"]
        vectors = np.asarray(payload["vectors"], dtype=np.float32).reshape(-1, dimension)
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
        result = {"index": base64.b64encode(faiss.serialize_index(index).tobytes()).decode("ascii")}
    else:
        raw = base64.b64decode(payload["index"], validate=True)
        index = faiss.deserialize_index(np.frombuffer(raw, dtype=np.uint8).copy())
        if not isinstance(index, faiss.IndexFlatIP):
            raise ValueError("Expected an exact inner-product index")
        if action == "search":
            query = np.asarray(payload["query"], dtype=np.float32)
            scores, rows = index.search(query, payload["top_k"])
            result = {"scores": scores[0].tolist(), "rows": rows[0].tolist()}
            # Cosine of passages another search found. They are scored, not ranked.
            result["row_scores"] = [
                float(index.reconstruct(row) @ query[0]) for row in payload.get("score_rows", [])
            ]
        elif action == "inspect":
            vectors = index.reconstruct_n(0, index.ntotal)
            valid = bool(np.isfinite(vectors).all())
            if index.ntotal:
                valid = valid and bool(np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5))
            result = {"dimension": index.d, "count": index.ntotal, "normalized": valid}
        else:
            raise ValueError("Unknown worker action")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
