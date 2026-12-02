"""Split source files into chunks that are worth embedding.

Python files are split along function and class boundaries using the ast module,
so a chunk is a complete unit of code. Everything else falls back to fixed
windows of lines.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

WINDOW = 40      # lines per fallback chunk
OVERLAP = 8      # lines shared between neighbouring fallback chunks
MAX_CHARS = 4000 # hard cap so one huge function does not blow up the embedder


@dataclass(frozen=True)
class Chunk:
    path: str
    start: int   # 1-based, inclusive
    end: int     # 1-based, inclusive
    name: str
    text: str

    @property
    def id(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"


def chunk_file(path: str, source: str) -> list[Chunk]:
    if not source.strip():
        return []
    if path.endswith(".py"):
        chunks = _chunk_python(path, source)
        if chunks:
            return chunks
    return _chunk_windows(path, source)


def _chunk_python(path: str, source: str) -> list[Chunk]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []  # caller falls back to windows

    lines = source.splitlines()
    chunks: list[Chunk] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno
            # include decorators
            if node.decorator_list:
                start = min(d.lineno for d in node.decorator_list)
            end = node.end_lineno or node.lineno
            text = "\n".join(lines[start - 1:end])[:MAX_CHARS]
            chunks.append(Chunk(path, start, end, node.name, text))
    return chunks


def _chunk_windows(path: str, source: str) -> list[Chunk]:
    lines = source.splitlines()
    step = WINDOW - OVERLAP
    chunks: list[Chunk] = []
    for i in range(0, len(lines), step):
        window = lines[i:i + WINDOW]
        if not "".join(window).strip():
            continue
        start, end = i + 1, i + len(window)
        chunks.append(Chunk(path, start, end, f"lines {start}-{end}", "\n".join(window)[:MAX_CHARS]))
        if i + WINDOW >= len(lines):
            break
    return chunks
