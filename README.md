# AgentCollab

An agent-collaboration harness for running OpenThoughts-TBLite experiments.
The project supports single-agent and collaborative runs against local vLLM or
an OpenAI-compatible hosted endpoint.

## Prerequisites

- Python 3.12 or newer
- [`uv`](https://docs.astral.sh/uv/)
- Docker, available to the current user
- A local OpenAI-compatible model server, or an OpenRouter API key

## Download OpenThoughts-TBLite

The benchmark tasks are kept separately from this harness. From the repository
root, download them with:

```bash
git clone https://github.com/open-thoughts/OpenThoughts-TBLite.git
```

If the directory already exists, update it instead:

```bash
git -C OpenThoughts-TBLite pull --ff-only
```

The expected layout is `OpenThoughts-TBLite/<task>/task.toml`, with each task
also containing its environment, solution, and tests. The runner defaults to
this directory; use `--repo PATH` to point at another checkout.

## Install and run

```bash
uv sync
uv run python src/benchmarks/tblite_wrapper.py --help
```

For OpenRouter, provide the key through the environment only:

```bash
export OPENROUTER_API_KEY='your-key-from-openrouter'
uv run python src/benchmarks/tblite_wrapper.py \
  --all --model nvidia/nemotron-3-nano-30b-a3b \
  --base-url https://openrouter.ai/api/v1
```

For a local vLLM server, no hosted key is needed:

```bash
uv run python src/benchmarks/tblite_wrapper.py \
  --all --model Qwen/Qwen3-8B \
  --base-url http://127.0.0.1:8000/v1
```

Add `--collaborative` to enable collaboration, or `--force-collab` to require
one review pass. Run artifacts are written under `runs/`, which is intentionally
ignored by Git.

## Credentials

No API keys belong in source files, command history committed to the repo, or
configuration checked into Git. Use environment variables or your provider's
credential store. If a real key was ever committed, revoke and rotate it even
after deleting the file.

