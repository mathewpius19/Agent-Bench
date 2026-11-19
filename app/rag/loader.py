"""Load local UTF-8 Markdown and text documents."""

from pathlib import Path

from app.rag.chunker import chunk_document


def load_document(path: Path) -> str:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"Expected a file, but got a directory: {path}")
    if path.suffix.lower() not in {".txt", ".md"}:
        raise ValueError(f"Invalid file type {path.suffix}")

    with path.open("r", encoding="utf-8") as file:
        return file.read()


if __name__ == "__main__":
    text = load_document(Path("data/corpora/engineering-docs/docs/inventory.md"))
    chunks = chunk_document(text, 4, 0)
    print("chunks", chunks)
