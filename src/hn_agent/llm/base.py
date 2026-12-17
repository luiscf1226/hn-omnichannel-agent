"""Provider-agnostic LLM interface.

The graph only ever talks to these three task-level methods, so swapping the offline
rules/embeddings provider for a hosted model is a one-line config change — and the safety-critical
decisions (injection guard, escalation policy, tool-arg validation, groundedness check) stay in
deterministic code regardless of the provider.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..models import IntentResult, ToolCall
from ..tenants import TenantConfig


@dataclass
class ClassifyRequest:
    text: str
    canon: str
    tenant: TenantConfig
    previous_intent: str | None = None
    has_slots: bool = False
    history: list[dict] = field(default_factory=list)


@dataclass
class PlanRequest:
    text: str
    canon: str
    intent: str
    entities: dict
    tenant: TenantConfig
    now_iso: str


@dataclass
class ComposeRequest:
    text: str
    language: str
    tenant: TenantConfig
    template_draft: str  # deterministic, fully grounded draft (also the fallback)
    facts: list[str] = field(default_factory=list)  # cited snippets + tool results the reply may use
    history: list[dict] = field(default_factory=list)


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def classify(self, req: ClassifyRequest) -> IntentResult: ...

    @abstractmethod
    def plan_tools(self, req: PlanRequest) -> list[ToolCall]: ...

    @abstractmethod
    def compose(self, req: ComposeRequest) -> str: ...
