"""Model setup. Any provider LangChain supports works; pick it with LLM_MODEL in .env."""

from __future__ import annotations

from typing import Optional

from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable

from .config import Settings


def make_chat_model(spec: str):
    """spec is "provider:model", e.g. "anthropic:claude-sonnet-5-5" or "openai:gpt-5.1"."""
    # No temperature setting: newer models (e.g. Claude 5, OpenAI reasoning models) reject non-default values.
    # Determinism comes from structured outputs and code-computed numbers instead.
    kwargs = {}
    if spec.startswith("anthropic:"):
        kwargs["max_tokens"] = 8192  # Anthropic needs an explicit output limit; the brief and batches are long
    return init_chat_model(spec, **kwargs)


class LLM:
    """Bundles the main model and an optional fallback model."""

    def __init__(self, main, fallback=None, name: str = ""):
        self.main = main
        self.fallback = fallback
        self.name = name

    @classmethod
    def from_settings(cls, s: Settings) -> "LLM":
        fallback = make_chat_model(s.fallback_llm_model) if s.fallback_llm_model else None
        return cls(make_chat_model(s.llm_model), fallback, name=s.llm_model)

    def structured(self, schema) -> Runnable:
        """A runnable that returns an instance of `schema` (a Pydantic model).

        If the model returns malformed output, Pydantic validation fails and we retry (up to 3 tries);
        if that still fails and a fallback model is configured, the fallback gets the same prompt."""
        # "function_calling" = the model fills the schema as a forced tool call. It works the same on Claude,
        # GPT and Gemini, and tolerates optional fields that strict JSON-schema modes reject.
        chain = self.main.with_structured_output(schema, method="function_calling").with_retry(stop_after_attempt=3)
        if self.fallback is not None:
            chain = chain.with_fallbacks([
                self.fallback.with_structured_output(schema, method="function_calling").with_retry(stop_after_attempt=2)
            ])
        return chain

    def with_tools(self, tools: list) -> Runnable:
        return self.main.bind_tools(tools).with_retry(stop_after_attempt=3)  # rides out transient API errors

    def describe(self) -> str:
        return self.name or type(self.main).__name__


def build_llm(settings: Settings, llm: Optional[LLM] = None) -> LLM:
    return llm or LLM.from_settings(settings)
