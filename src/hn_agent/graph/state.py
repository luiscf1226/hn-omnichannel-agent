"""Graph state. Everything is JSON-friendly so any checkpointer (SQLite, Postgres) can persist it."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    # ---- input for the current turn --------------------------------------------------
    tenant_id: str
    inbound: dict[str, Any]  # InboundMessage
    now: str  # ISO timestamp (injected so evals/tests are deterministic)
    # ---- per-turn working state (reset by `normalize`) -----------------------------------
    normalized: dict[str, Any]
    language: dict[str, Any]
    guard: dict[str, Any]
    intent: str
    confidence: float
    intent_detail: dict[str, Any]
    entities: dict[str, Any]
    sensitive: dict[str, Any]
    smalltalk: str | None
    within_hours: bool
    route: str
    delivery: str  # dm | comment_public | comment_private | none
    retrieved: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    pending_action: dict[str, Any] | None
    draft: str
    draft_meta: dict[str, Any]
    grounding: dict[str, Any]
    review_reasons: list[str]
    review_id: str | None
    decision: dict[str, Any] | None
    final_reply: str | None
    outbound: list[dict[str, Any]]
    status: str
    trace: list[str]
    # ---- conversation memory (persists across turns of the thread) -----------------------
    history: Annotated[list[dict[str, Any]], operator.add]
    previous_intent: str | None
    booking_ctx: dict[str, Any]
    turn_count: int


PER_TURN_DEFAULTS: dict[str, Any] = {
    "language": {},
    "guard": {},
    "intent": "other",
    "confidence": 0.0,
    "intent_detail": {},
    "entities": {},
    "sensitive": {},
    "smalltalk": None,
    "within_hours": True,
    "route": "",
    "delivery": "dm",
    "retrieved": [],
    "citations": [],
    "tool_calls": [],
    "pending_action": None,
    "draft": "",
    "draft_meta": {},
    "grounding": {},
    "review_reasons": [],
    "review_id": None,
    "decision": None,
    "final_reply": None,
    "outbound": [],
    "status": "processing",
}
