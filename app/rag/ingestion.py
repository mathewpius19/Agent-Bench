from app.rag.chunker import chunk_document


def chunk_with_metadata(
    document: dict[str, str],
    size: int,
    overlap: int,
) -> list[dict[str, str | int]]:
    if (
        "document_id" not in document.keys()
        or "source" not in document
        or "content_sha256" not in document.keys()
        or "text" not in document.keys()
    ):
        raise KeyError(f"document has invalid fields {document.keys()}")
    chunks = chunk_document(document["text"], size=size, overlap=overlap)

    chunkedDocs: list[dict[str, str | int]] = [{} for _ in chunks]
    for i, chunk in enumerate(chunks):
        chunkedDocs[i] = {
            "document_id": document["document_id"],
            "source": document["source"],
            "content_sha256": document["content_sha256"],
            "chunk_id": (
                f"{document['document_id']}:{document['content_sha256']}:"
                f"chars-v1:{size}:{overlap}:{i}"
            ),
            "chunk_index": i,
            "text": chunk,
        }
    return chunkedDocs


# document = {
#     "document_id": "doc123",
#     "source": "/docs/example.txt",
#     "content_sha256": "rev456",
#     "text": "abcdefghij",
# }

# if __name__ == "__main__":
#     print("res",chunk_with_metadata(document, size=4, overlap=1))
