"""LLM backends — MockLLM for offline tests, AnthropicLLM for production."""

from typing import Protocol, runtime_checkable

import anthropic

from src.config import ANTHROPIC_API_KEY, MODEL_NAME


@runtime_checkable
class LLMProtocol(Protocol):
    def complete(self, prompt: str) -> str: ...


class MockLLM:
    """Deterministic mock for offline tests. Rewards structured prompts."""

    _QUALITY_KEYWORDS = ["step by step", "expert", "example", "format", "precise", "clear"]

    def complete(self, prompt: str) -> str:
        p = prompt.lower()
        quality = sum(1 for kw in self._QUALITY_KEYWORDS if kw in p)
        if quality >= 3:
            return "The answer is 42, derived step by step with expert precision."
        if quality >= 2:
            return "The answer is 42, calculated precisely."
        if quality >= 1:
            return "The answer is 42."
        return "42"


class AnthropicLLM:
    """Production LLM using Anthropic Claude with prompt caching on system prompt."""

    def __init__(
        self,
        model: str = MODEL_NAME,
        max_tokens: int = 512,
        system: str = "You are a helpful AI assistant. Answer the user's task directly and concisely.",
    ):
        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self.model = model
        self.max_tokens = max_tokens
        self.system = system

    def complete(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[
                {
                    "type": "text",
                    "text": self.system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
