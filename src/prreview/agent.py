"""The review agent: a tool-calling loop around a local LLM."""
from __future__ import annotations

import json

from .tools import ToolBox

MAX_STEPS = 6
MAX_DIFF_CHARS = 12_000  # local models have small context windows

SYSTEM_PROMPT = """You are a careful senior engineer reviewing a pull request.

You get the diff. Use the tools to look at related code before you judge it:
search_code finds similar code, grep_code finds exact text, read_file shows more context.
Do not guess about code you have not seen. Never claim that something is unused or
missing unless grep_code confirms it.

Write your answer in Markdown with exactly these sections:

## Summary
Two or three sentences: what the change does.

## Findings
A list of concrete problems or risks. For each: file and line, the exact changed
line it is about (quoted), what is wrong, and a suggested fix. Do not write findings
like "the change is not clear". If you find no concrete problem, write
"No issues found." and nothing else in this section.

## Suggested tests
Draft tests only if the diff changes executable code. Use the conventional test
framework of that language (pytest for Python, NUnit for C#, Jest for JavaScript).
Only call classes, functions and methods that you have seen in the diff or through
the tools. Never invent an API. Every test must be able to fail: do not assert a value
you just set yourself. If the diff only changes data, configuration or generated files,
write "No tests suggested." in this section.
"""


class ReviewAgent:
    def __init__(self, llm, toolbox: ToolBox, max_steps: int = MAX_STEPS, on_tool=None):
        self.llm = llm
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.on_tool = on_tool  # optional callback(name, args, output) to watch the agent work

    def review(self, diff_text: str) -> str:
        if not diff_text.strip():
            return "No changes to review."

        if len(diff_text) > MAX_DIFF_CHARS:
            diff_text = diff_text[:MAX_DIFF_CHARS] + "\n...[diff truncated]"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Review this diff:\n\n```diff\n{diff_text}\n```"},
        ]

        for _ in range(self.max_steps):
            reply = self.llm.chat(messages, tools=self.toolbox.definitions)
            calls = reply.get("tool_calls") or []
            messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": calls})

            if not calls:
                return (reply.get("content") or "").strip()

            for call in calls:
                function = call.get("function", {})
                name = function.get("name", "")
                args = _parse_arguments(function.get("arguments"))
                output = self.toolbox.run(name, args) if args is not None else "Tool error: arguments were not valid JSON."
                if self.on_tool:
                    self.on_tool(name, args, output)
                messages.append({"role": "tool", "tool_name": name, "content": output})

        # Out of steps: ask for the answer with what it has gathered.
        messages.append({"role": "user", "content": "Stop using tools now and write the final review."})
        return (self.llm.chat(messages).get("content") or "").strip()


def _parse_arguments(raw) -> dict | None:
    """Ollama gives a dict; some servers give a JSON string. Accept both."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None
