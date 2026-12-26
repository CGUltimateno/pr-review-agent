"""Read a git diff and split it per file."""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field

_FILE_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+)$")


@dataclass
class FileDiff:
    path: str
    text: str
    added_lines: list[int] = field(default_factory=list)  # line numbers in the new file


def git_diff(repo: str, base: str, uncommitted: bool = False) -> str:
    """Diff of the current branch against `base` (merge-base, like a PR).

    With `uncommitted=True`, diff the working tree against HEAD instead
    (staged and unstaged changes to tracked files; new untracked files are not included).
    """
    cmd = ["git", "-C", repo, "diff", "--unified=3"]
    cmd += ["HEAD"] if uncommitted else [f"{base}...HEAD"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, encoding="utf-8", errors="replace")
    return out.stdout


def current_branch(repo: str) -> str:
    out = subprocess.run(
        ["git", "-C", repo, "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def parse_diff(diff_text: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    current: FileDiff | None = None
    new_line = 0
    buf: list[str] = []

    def flush():
        if current is not None:
            current.text = "\n".join(buf)

    for line in diff_text.splitlines():
        m = _FILE_HEADER.match(line)
        if m:
            flush()
            current = FileDiff(path=m.group(2), text="")
            files.append(current)
            buf = [line]
            continue
        if current is None:
            continue
        buf.append(line)
        hunk = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        if hunk:
            new_line = int(hunk.group(1))
        elif line.startswith("+") and not line.startswith("+++"):
            current.added_lines.append(new_line)
            new_line += 1
        elif line.startswith("-") and not line.startswith("---"):
            pass  # removed line, no new-file line number
        elif not line.startswith("\\"):
            new_line += 1
    flush()
    return files


# Files that are generated or not code. Reviewing them only produces noise.
IGNORED_SUFFIXES = (
    ".asset", ".meta", ".unity", ".prefab", ".mat", ".anim", ".controller",   # Unity data
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".ttf", ".otf", ".woff", ".woff2",
    ".fbx", ".wav", ".mp3", ".ogg", ".pdf", ".zip",
    ".lock", ".min.js", ".min.css", ".map", ".sln",
    ".md", ".txt", ".gitignore", ".editorconfig",   # docs and housekeeping
)
IGNORED_DIRS = (".vscode/", ".idea/", ".github/")
IGNORED_NAMES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock"}
MAX_FILE_DIFF_LINES = 600  # a single file with a bigger diff is almost always generated


def split_reviewable(files: list[FileDiff]) -> tuple[list[FileDiff], list[tuple[str, str]]]:
    """Return (files worth reviewing, [(path, reason) for the skipped ones])."""
    kept: list[FileDiff] = []
    skipped: list[tuple[str, str]] = []
    for f in files:
        name = f.path.rsplit("/", 1)[-1]
        if name in IGNORED_NAMES or f.path.lower().endswith(IGNORED_SUFFIXES) or f.path.startswith(IGNORED_DIRS):
            skipped.append((f.path, "generated or non-code file"))
        elif f.text.count("\n") > MAX_FILE_DIFF_LINES:
            skipped.append((f.path, f"diff longer than {MAX_FILE_DIFF_LINES} lines"))
        else:
            kept.append(f)
    return kept, skipped


def render(files: list[FileDiff]) -> str:
    return "\n".join(f.text for f in files)
