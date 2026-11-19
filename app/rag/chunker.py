"""Deterministic overlapping character chunks."""


def chunk_document(text: str, size: int, overlap: int) -> list[str]:
    """Return ordered overlapping chunks, preserving whitespace and punctuation.

    Size and overlap count characters. Invalid types raise TypeError;
    invalid numeric limits raise ValueError, including for empty text.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if type(size) is not int or type(overlap) is not int:
        raise TypeError("size and overlap must be integers, excluding booleans")
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    if len(text) == 0:
        return []

    length = len(text)
    i = 0
    chunks = []
    while i < length:
        start, end = i, size + i
        chunks.append(text[start:end])
        i += size - overlap

        if end >= length:
            break
    return chunks
