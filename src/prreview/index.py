"""Build and query the vector index of a repository."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

import chromadb

from .chunker import Chunk, chunk_file
from .embeddings import Embedder

INDEXED_SUFFIXES = {
    ".py", ".js", ".ts", ".tsx", ".java", ".go", ".md",
    ".cs", ".c", ".h", ".cpp", ".hpp", ".rs", ".kt", ".rb",
}
SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", ".prreview_index", "dist", "build",
    "bin", "obj", "Library", "Temp", "Logs",  # .NET and Unity build output
}
MAX_FILE_BYTES = 200_000
COLLECTION = "code"


@dataclass(frozen=True)
class Hit:
    path: str
    start: int
    end: int
    name: str
    text: str
    distance: float


def iter_source_files(repo: Path):
    for p in sorted(repo.rglob("*")):
        if not p.is_file() or p.suffix not in INDEXED_SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(repo).parts):
            continue
        if p.stat().st_size > MAX_FILE_BYTES:
            continue
        yield p


class CodeIndex:
    def __init__(self, embedder: Embedder, persist_dir: str | None = None):
        self.embedder = embedder
        if persist_dir:
            client = chromadb.PersistentClient(path=persist_dir)
            name = COLLECTION
        else:
            # EphemeralClient instances share one in-memory store, so give each
            # index its own collection to keep them isolated.
            client = chromadb.EphemeralClient()
            name = f"{COLLECTION}-{uuid.uuid4().hex[:8]}"
        self._col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def rebuild(self, repo: Path) -> int:
        """Throw away the old index content and index the repo from scratch."""
        existing = self._col.get()["ids"]
        if existing:
            self._col.delete(ids=existing)

        chunks: list[Chunk] = []
        for f in iter_source_files(repo):
            rel = f.relative_to(repo).as_posix()
            try:
                source = f.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            chunks.extend(chunk_file(rel, source))

        # unique ids, in case two chunks collide
        seen: dict[str, Chunk] = {c.id: c for c in chunks}
        chunks = list(seen.values())

        batch = 64
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            self._col.add(
                ids=[c.id for c in part],
                documents=[c.text for c in part],
                embeddings=self.embedder.embed([c.text for c in part]),
                metadatas=[{"path": c.path, "start": c.start, "end": c.end, "name": c.name} for c in part],
            )
        return len(chunks)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        count = self._col.count()
        if count == 0:
            return []
        res = self._col.query(
            query_embeddings=self.embedder.embed([query]),
            n_results=min(k, count),
        )
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append(Hit(meta["path"], meta["start"], meta["end"], meta["name"], doc, dist))
        return hits
