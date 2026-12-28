"""The knowledge base and shared memory: one SQLite file, two collections.

Search is BM25 keyword ranking, which needs no model. If EMBED_MODEL is set, embeddings are
added and the two rankings are merged, so paraphrases match too.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

Embedder = Callable[[list[str]], Awaitable[list[list[float]]]]
TEXT_TYPES = {".md", ".txt", ".rst", ".csv", ".json", ".toml", ".yaml", ".yml", ".py"}
STOP = set("a an and are as at be by do does for from how in is it of on or that the this to was "
           "what when where which who why with".split())


@dataclass
class Hit:
    source: str
    text: str
    score: float


def words(text: str) -> list[str]:
    found = (w for w in re.findall(r"\w+", text.lower()) if w not in STOP)
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in found]


def chunk(text: str, size: int = 900) -> list[str]:
    """Pack whole paragraphs into chunks, splitting a paragraph only if it is too long alone."""
    chunks: list[str] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        pieces = [para[i:i + size] for i in range(0, len(para), size)]
        for piece in pieces:
            if chunks and len(chunks[-1]) + len(piece) + 2 <= size:
                chunks[-1] += "\n\n" + piece
            elif piece.strip():
                chunks.append(piece)
    return chunks


class Store:
    def __init__(self, path: Path | str = ":memory:", embed: Embedder | None = None):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute("CREATE TABLE IF NOT EXISTS items (collection TEXT, source TEXT, text TEXT, "
                         "vector TEXT, UNIQUE (collection, source, text))")
        self._embed = embed

    def close(self) -> None:
        self._db.close()

    def has(self, collection: str) -> bool:
        return self._db.execute("SELECT 1 FROM items WHERE collection=? LIMIT 1", (collection,)).fetchone() is not None

    async def add(self, collection: str, items: Iterable[tuple[str, str]]) -> int:
        items = list(items)
        vectors = await self._embed([t for _, t in items]) if self._embed and items else [None] * len(items)
        with self._db:
            for (source, text), vector in zip(items, vectors, strict=True):
                self._db.execute("INSERT OR REPLACE INTO items VALUES (?, ?, ?, ?)",
                                 (collection, source, text, json.dumps(vector) if vector else None))
        return len(items)

    async def ingest(self, root: Path) -> tuple[int, int]:
        """Index a file or folder. A file that was indexed before is replaced, not duplicated."""
        base = root if root.is_dir() else root.parent
        paths = sorted(root.rglob("*")) if root.is_dir() else [root]
        paths = [p for p in paths if p.is_file() and p.suffix.lower() in TEXT_TYPES]
        total = 0
        for path in paths:
            source = path.relative_to(base).as_posix()
            pieces = chunk(path.read_text(encoding="utf-8", errors="replace"))
            with self._db:
                self._db.execute("DELETE FROM items WHERE collection='knowledge' AND source=?", (source,))
            total += await self.add("knowledge", [(source, piece) for piece in pieces])
        return len(paths), total

    async def search(self, collection: str, query: str, k: int = 4) -> list[Hit]:
        rows = self._db.execute("SELECT source, text, vector FROM items WHERE collection=? ORDER BY rowid",
                                (collection,)).fetchall()
        if not rows:
            return []
        rankings = [_bm25(query, [f"{source} {text}" for source, text, _ in rows])]
        if self._embed and any(v for *_, v in rows):
            target = (await self._embed([query]))[0]
            close = [(i, _cosine(target, json.loads(v))) for i, (*_, v) in enumerate(rows) if v]
            rankings.append(sorted(close, key=lambda x: -x[1])[:k * 3])
        merged: Counter[int] = Counter()
        for ranking in rankings:  # reciprocal rank fusion
            for rank, (i, _) in enumerate(ranking):
                merged[i] += 1 / (60 + rank)
        return [Hit(rows[i][0], rows[i][1], score) for i, score in merged.most_common(k)]


def _bm25(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
    bags = [Counter(words(d)) for d in docs]
    average = sum(sum(bag.values()) for bag in bags) / len(bags) or 1
    scores = [0.0] * len(docs)
    for term in set(words(query)):
        n = sum(term in bag for bag in bags)
        idf = math.log(1 + (len(docs) - n + 0.5) / (n + 0.5))
        for i, bag in enumerate(bags):
            tf = bag[term]
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * sum(bag.values()) / average))
    return sorted(((i, s) for i, s in enumerate(scores) if s > 0), key=lambda x: -x[1])


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / ((math.hypot(*a) * math.hypot(*b)) or 1)
