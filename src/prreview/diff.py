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


def git_diff(repo: str, base: str) -> str:
    """Diff of the current branch against `base` (merge-base, like a PR)."""
    out = subprocess.run(
        ["git", "-C", repo, "diff", "--unified=3", f"{base}...HEAD"],
        capture_output=True, text=True, check=True,
    )
    return out.stdout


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
