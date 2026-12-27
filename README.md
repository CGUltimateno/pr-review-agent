# prreview

A small command line tool that reviews your git diff with an LLM running on your own machine. It uses Ollama, so there's no API key and your code doesn't get sent anywhere.

I made this to play around with tool-calling agents on local models. A diff on its own doesn't say much about the rest of the project, so the model can search the repo and open files before it writes the review. You get back a Markdown file with a summary, any problems it found and some draft tests.

## Running it

You need Python 3.10+ and [Ollama](https://ollama.com) with a model that supports tool calling. I used `llama3.1:8b`, which fits on an 8 GB GPU.

```bash
ollama pull llama3.1:8b

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .

prreview --repo /path/to/project review --base main --out review.md
```

It indexes the repo every time you run a review, so big projects take a while. The first run also downloads a small embedding model. If you don't want that, put `--embedder hash` before `review`. Search gets worse, but it's fine for trying it out.

Other flags for `review`:

- `--uncommitted` reviews what you haven't committed yet
- `--verbose` prints every tool call, so you can see what the model looked at
- `--model` picks a different Ollama model
- `--ollama-url` is for when Ollama runs somewhere else

If the model runs out of context, raise `PRREVIEW_NUM_CTX` (it's 8192 by default).

## How it works

The repo gets cut into chunks, by function and class for Python and by blocks of lines for everything else. Those are embedded and stored in Chroma. The model then gets the diff plus three tools: `search_code` for similar code, `grep_code` for exact text and `read_file`. It has six rounds to look around before it's told to stop and write the review.

The loop is in `agent.py` and the tools are in `tools.py`, if you want to start reading somewhere.

## What it's bad at

Small models are lazy. `llama3.1:8b` often ignores the tools and reviews straight from the diff, and if the diff has no real logic in it you'll get vague comments. The tests it suggests never get run, so read them before you use them.

Long diffs are cut off at 12,000 characters. Docs, images, lock files and Unity assets are skipped.

There's also a Dockerfile and a GitHub Actions workflow in here, but I haven't tested either one properly. The workflow would need a self-hosted runner with Ollama on it.
