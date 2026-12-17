"""Channel-agnostic domain models shared by the webhook, the graph and the simulator."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Channel(StrEnum):
    WHATSAPP = "whatsapp"
    INSTAGRAM_DM = "instagram_dm"
    INSTAGRAM_COMMENT = "instagram_comment"
    MESSENGER = "messenger"
    FACEBOOK_COMMENT = "facebook_comment"

    @property
    def is_comment(self) -> bool:
        return self in (Channel.INSTAGRAM_COMMENT, Channel.FACEBOOK_COMMENT)


class Intent(StrEnum):
    INQUIRY = "inquiry"
    QUOTE = "quote"
    BOOKING = "booking"
    COMPLAINT = "complaint"
    OTHER = "other"


class InboundMessage(BaseModel):
    """One customer message, normalised from any Meta surface (or the simulator)."""

    tenant_id: str
    channel: Channel
    user_id: str
    text: str
    message_id: str
    user_name: str | None = None
    timestamp: int | None = None  # unix seconds, as sent by Meta
    reply_to_id: str | None = None  # comment id (comments) — target of the public reply
    post_id: str | None = None
    message_type: str = "text"  # text | image | audio | ... (non-text is escalated)

    @property
    def thread_id(self) -> str:
        # Comment surfaces share the same person as DMs only by coincidence; keep them separate.
        return f"{self.tenant_id}:{self.channel.value}:{self.user_id}"


class OutboundMessage(BaseModel):
    tenant_id: str
    channel: Channel
    kind: Literal["text", "comment_reply", "private_reply"]
    recipient_id: str  # user id, or comment id for comment_reply / private_reply
    text: str
    purpose: Literal["reply", "holding", "public_nudge"] = "reply"


class Citation(BaseModel):
    source_id: str
    title: str
    quote: str
    score: float = 0.0


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    status: Literal["planned", "ok", "error", "proposed", "executed", "cancelled"] = "planned"
    result: dict[str, Any] | None = None


class IntentResult(BaseModel):
    intent: Intent
    confidence: float
    scores: dict[str, float] = Field(default_factory=dict)
    signals: list[str] = Field(default_factory=list)
    source: str = "rules"


class ReviewDecision(BaseModel):
    action: Literal["approve", "edit", "reject"]
    text: str | None = None
    reviewer: str = "demo-reviewer"
    note: str | None = None


class TurnResult(BaseModel):
    """What the service returns for one processed turn (also what the simulator renders)."""

    thread_id: str
    status: str  # sent | pending_review | rejected | blocked | duplicate
    intent: str | None = None
    confidence: float = 0.0
    language: str = "es"
    slang: list[dict[str, str]] = Field(default_factory=list)
    guard: dict[str, Any] = Field(default_factory=dict)
    route: str = ""
    within_hours: bool = True
    sensitive: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    draft: str = ""
    final_reply: str | None = None
    review_id: str | None = None
    review_reasons: list[str] = Field(default_factory=list)
    grounding: dict[str, Any] = Field(default_factory=dict)
    outbound: list[OutboundMessage] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
