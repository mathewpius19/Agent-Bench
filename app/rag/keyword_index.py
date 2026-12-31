"""BM25 keyword search over the same passages, in the same row order, as the FAISS index."""

import json
import math
import re
from collections import Counter

# Saved in the snapshot manifest. Changing how text is split or scored means changing
# this, and an index saved with other settings is rejected until it is rebuilt.
SETTINGS: dict[str, str | float] = {"tokenizer": "keyword-v1", "k1": 1.5, "b": 0.75}


def tokenize(text: str) -> list[str]:
    """Lowercase words. A code or date is kept whole and also split into its parts:
    "CHK-4471" gives "chk-4471", "chk", "4471". Thousands separators are dropped, so
    "$25,000" and "25000" are the same token."""
    tokens = []
    for raw in re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text.lower()).split():
        whole = re.sub(r"^[\W_]+|[\W_]+$", "", raw)
        parts = re.findall(r"\d+\.\d+|[^\W_]+", whole)
        if whole:
            tokens += [whole] if parts == [whole] else [whole, *parts]
    return tokens


class KeywordIndex:
    """Inverted index: a search reads only the passages that contain a query word."""

    def __init__(self, texts: list[str]) -> None:
        self._lengths: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            self._lengths.append(len(tokens))
            for token, count in Counter(tokens).items():
                self._postings.setdefault(token, []).append((row, count))

    @property
    def count(self) -> int:
        return len(self._lengths)

    def search(self, query: str, top_k: int, chunk_ids: list[str]) -> list[int]:
        """Rows of the best matches, best first. Ties are ordered by chunk ID. A
        repeated query word counts once, and a passage with no query word is left out."""
        k1, b = float(SETTINGS["k1"]), float(SETTINGS["b"])
        average = sum(self._lengths) / max(self.count, 1)
        scores: dict[int, float] = {}
        for token in dict.fromkeys(tokenize(query)):
            postings = self._postings.get(token, [])
            # The 1 + keeps every match above zero, however common the word.
            idf = math.log(1 + (self.count - len(postings) + 0.5) / (len(postings) + 0.5))
            for row, count in postings:
                norm = k1 * (1 - b + b * self._lengths[row] / average)
                scores[row] = scores.get(row, 0.0) + idf * count * (k1 + 1) / (count + norm)
        return sorted(scores, key=lambda row: (-scores[row], chunk_ids[row]))[:top_k]

    def to_bytes(self) -> bytes:
        data = {"lengths": self._lengths, "postings": self._postings}
        return json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> "KeywordIndex":
        """Load bytes already verified against the snapshot's checksum."""
        saved = json.loads(data)
        index = cls([])
        index._lengths = saved["lengths"]
        index._postings = {
            token: [(row, count) for row, count in postings]
            for token, postings in saved["postings"].items()
        }
        return index
