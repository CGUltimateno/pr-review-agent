"""Client for a local Ollama server (native /api/chat endpoint).

Only the standard library is used, so there is nothing extra to install.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

DEFAULT_MODEL = os.environ.get("PRREVIEW_MODEL", "llama3.1:8b")
DEFAULT_URL = os.environ.get("PRREVIEW_OLLAMA_URL", "http://localhost:11434")
DEFAULT_NUM_CTX = int(os.environ.get("PRREVIEW_NUM_CTX", "8192"))
TIMEOUT_SECONDS = 600  # local models can be slow, especially on CPU


class LLMError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_URL, num_ctx: int = DEFAULT_NUM_CTX):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Send the conversation and return the assistant message (a dict)."""
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"num_ctx": self.num_ctx, "temperature": 0.2},
        }
        if tools:
            payload["tools"] = tools

        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 404:
                raise LLMError(f"Model '{self.model}' not found. Pull it first: ollama pull {self.model}") from exc
            raise LLMError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(
                f"Could not reach Ollama at {self.base_url}. Is it running? (start it with: ollama serve)"
            ) from exc

        message = body.get("message")
        if not isinstance(message, dict):
            raise LLMError(f"Unexpected response from Ollama: {body}")
        return message
