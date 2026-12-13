"""Command line entry point: `prreview index` and `prreview review`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import ReviewAgent
from .diff import git_diff
from .embeddings import get_embedder
from .index import CodeIndex
from .llm import DEFAULT_MODEL, DEFAULT_URL, LLMError, OllamaClient
from .tools import ToolBox


def _open_index(repo: Path, embedder_name: str) -> CodeIndex:
    return CodeIndex(get_embedder(embedder_name), persist_dir=str(repo / ".prreview_index"))


def cmd_index(args) -> int:
    repo = Path(args.repo).resolve()
    index = _open_index(repo, args.embedder)
    n = index.rebuild(repo)
    print(f"Indexed {n} chunks from {repo}")
    return 0


def cmd_review(args) -> int:
    repo = Path(args.repo).resolve()
    index = _open_index(repo, args.embedder)
    index.rebuild(repo)

    diff = git_diff(str(repo), args.base)
    agent = ReviewAgent(OllamaClient(args.model, args.ollama_url), ToolBox(repo, index))
    try:
        review = agent.review(diff)
    except LLMError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.out:
        Path(args.out).write_text(review, encoding="utf-8")
        print(f"Review written to {args.out}")
    else:
        print(review)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="prreview", description="Review a git diff with retrieval and an LLM agent.")
    p.add_argument("--repo", default=".", help="Path to the repository (default: current directory)")
    p.add_argument("--embedder", default="sentence-transformers", choices=["sentence-transformers", "hash"])
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="Build the vector index of the repository").set_defaults(func=cmd_index)

    r = sub.add_parser("review", help="Review the current branch against a base branch")
    r.add_argument("--base", default="origin/main", help="Base ref to diff against")
    r.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name (default: %(default)s)")
    r.add_argument("--ollama-url", default=DEFAULT_URL, help="Ollama server URL (default: %(default)s)")
    r.add_argument("--out", help="Write the review to this file instead of stdout")
    r.set_defaults(func=cmd_review)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
