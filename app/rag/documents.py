import hashlib
from pathlib import Path

from app.rag.loader import load_document


def build_document(path: Path) -> dict[str, str]:
    text = load_document(path)
    resolved_path = str(Path.resolve(path))
    metadata = {
        "document_id": hashlib.sha256(resolved_path.encode()).hexdigest(),
        "source": resolved_path,
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "text": text,
    }
    return metadata
