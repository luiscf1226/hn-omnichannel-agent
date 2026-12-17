from __future__ import annotations

from ..settings import Settings
from .base import LLMProvider
from .offline import OfflineProvider


def build_llm(settings: Settings) -> LLMProvider:
    provider = settings.llm_provider
    if provider in ("offline", "fake", ""):
        return OfflineProvider()
    if provider == "openai":
        from .hosted import OpenAIProvider

        return OpenAIProvider(settings.openai_model)
    if provider == "anthropic":
        from .hosted import AnthropicProvider

        return AnthropicProvider(settings.anthropic_model)
    raise ValueError(f"unknown LLM_PROVIDER '{provider}' (use offline, openai or anthropic)")
