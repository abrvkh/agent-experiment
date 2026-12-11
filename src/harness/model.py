
"""OpenAI-compatible model adapters for local vLLM and OpenRouter."""

import os
import time

import openai
from openai import OpenAI


def _text_content(value) -> str:
    """Extract text from either plain OpenAI content or content blocks."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for block in value:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(getattr(block, "text", None), str):
                parts.append(block.text)
        return "".join(parts)
    return ""


class VLLMModel:
    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:8000/v1",
        timeout: float = 120.0,
        api_key: str | None = None,
    ):
        self.name = model

        if api_key is None:
            api_key = os.environ.get("OPENROUTER_API_KEY") if "openrouter.ai" in base_url else "local"
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouter")
        headers = {}
        if "openrouter.ai" in base_url:
            headers = {"HTTP-Referer": "https://github.com/openai", "X-Title": "AgentCollab"}
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            default_headers=headers or None,
            timeout=timeout,
            # Retries are handled explicitly in ``generate`` so transient
            # provider failures are visible in the run log and retried before
            # the agent is marked as failed.
            max_retries=0,
        )

    def generate(
        self,
        messages: list[dict],
        timeout: float,
    ) -> str:
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                response = self.client.with_options(
                    timeout=max(1.0, timeout)
                ).chat.completions.create(
                    model=self.name,
                    messages=messages,
                    temperature=0,
                    max_tokens=32_000,
                )
                break
            except (openai.APIConnectionError, openai.APITimeoutError,
                    openai.InternalServerError, openai.RateLimitError) as exc:
                if attempt == max_attempts:
                    raise
                wait = min(2 ** (attempt - 1), 4)
                print(
                    f"Transient model API error ({type(exc).__name__}); "
                    f"retrying {attempt}/{max_attempts - 1} in {wait}s",
                    flush=True,
                )
                time.sleep(wait)

        choice = response.choices[0]
        message = choice.message
        content = _text_content(getattr(message, "content", None))

        # Some reasoning-model providers expose the reasoning field separately
        # and occasionally return no final content. Preserve that text so the
        # agent can trigger its normal invalid-response correction instead of
        # aborting the entire benchmark run.
        if not content.strip():
            reasoning = _text_content(
                getattr(message, "reasoning_content", None)
                or getattr(message, "reasoning", None)
            )
            if reasoning.strip():
                return reasoning

        if not content.strip():
            finish_reason = getattr(choice, "finish_reason", None)
            refusal = getattr(message, "refusal", None)
            raise ValueError(
                "Model returned empty content "
                f"(finish_reason={finish_reason!r}, refusal={refusal!r})"
            )

        return content
