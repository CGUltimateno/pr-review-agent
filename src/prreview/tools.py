"""Tools the agent can call while reviewing a diff."""
from __future__ import annotations

from pathlib import Path

from .index import CodeIndex

MAX_TOOL_OUTPUT = 3000

TOOL_DEFINITIONS = [
    {
        "name": "search_code",
        "description": (
            "Semantic search over the repository. Use it to find related code: "
            "callers, similar functions, existing tests, conventions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What you are looking for, in plain words or identifiers."},
                "k": {"type": "integer", "description": "Number of results (default 5, max 10)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_file",
        "description": "Read lines of a file in the repository (1-based, inclusive).",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the repo root."},
                "start": {"type": "integer", "description": "First line (default 1)."},
                "end": {"type": "integer", "description": "Last line (default start + 120)."},
            },
            "required": ["path"],
        },
    },
]


class ToolBox:
    def __init__(self, repo: Path, index: CodeIndex):
        self.repo = repo.resolve()
        self.index = index

    @property
    def definitions(self) -> list[dict]:
        """Tool list in the function-calling format that Ollama expects."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in TOOL_DEFINITIONS
        ]

    def run(self, name: str, args: dict) -> str:
        try:
            if name == "search_code":
                return self._search(args["query"], int(args.get("k", 5)))
            if name == "read_file":
                end = args.get("end")
                return self._read(args["path"], int(args.get("start", 1)), int(end) if end not in (None, "") else None)
            return f"Unknown tool: {name}"
        except Exception as exc:  # the model should see errors and recover
            return f"Tool error: {exc}"

    def _search(self, query: str, k: int) -> str:
        hits = self.index.search(query, k=max(1, min(k, 10)))
        if not hits:
            return "No results."
        parts = [f"[{h.path}:{h.start}-{h.end}] {h.name}\n{h.text}" for h in hits]
        return _clip("\n\n---\n\n".join(parts))

    def _read(self, path: str, start: int, end) -> str:
        target = (self.repo / path).resolve()
        if self.repo not in target.parents and target != self.repo:
            return "Refused: path is outside the repository."
        if not target.is_file():
            return f"File not found: {path}"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, start)
        end = end if end is not None else start + 120
        numbered = [f"{i}: {line}" for i, line in enumerate(lines[start - 1:end], start=start)]
        return _clip("\n".join(numbered))


def _clip(text: str) -> str:
    if len(text) <= MAX_TOOL_OUTPUT:
        return text
    return text[:MAX_TOOL_OUTPUT] + "\n...[truncated]"
