"""Outbound adapters.

`build_graph_api_request` produces the exact Graph API request for each surface.  In demo mode
(`DemoOutbound`) the request is only recorded in the outbox table — nothing ever leaves the machine.
"""

from __future__ import annotations

from typing import Protocol

from ..models import Channel, OutboundMessage
from ..store import AppStore
from ..tenants import TenantConfig


def build_graph_api_request(msg: OutboundMessage, tenant: TenantConfig, graph_version: str = "v23.0") -> dict:
    base = f"https://graph.facebook.com/{graph_version}"
    ids = tenant.channels
    if msg.kind == "comment_reply":
        edge = "comments" if msg.channel == Channel.FACEBOOK_COMMENT else "replies"
        return {"method": "POST", "url": f"{base}/{msg.recipient_id}/{edge}", "json": {"message": msg.text}}
    if msg.kind == "private_reply":  # one private message in response to a public comment
        sender = ids.facebook_page_id if msg.channel == Channel.FACEBOOK_COMMENT else ids.instagram_account_id
        return {
            "method": "POST",
            "url": f"{base}/{sender}/messages",
            "json": {"recipient": {"comment_id": msg.recipient_id}, "message": {"text": msg.text}},
        }
    if msg.channel == Channel.WHATSAPP:
        return {
            "method": "POST",
            "url": f"{base}/{ids.whatsapp_phone_number_id}/messages",
            "json": {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": msg.recipient_id,
                "type": "text",
                "text": {"preview_url": False, "body": msg.text},
            },
        }
    if msg.channel == Channel.MESSENGER:
        return {
            "method": "POST",
            "url": f"{base}/{ids.facebook_page_id}/messages",
            "json": {
                "recipient": {"id": msg.recipient_id},
                "messaging_type": "RESPONSE",
                "message": {"text": msg.text},
            },
        }
    if msg.channel == Channel.INSTAGRAM_DM:
        return {
            "method": "POST",
            "url": f"{base}/{ids.instagram_account_id}/messages",
            "json": {"recipient": {"id": msg.recipient_id}, "message": {"text": msg.text}},
        }
    raise ValueError(f"cannot build a request for kind={msg.kind} channel={msg.channel}")


class OutboundAdapter(Protocol):
    def send(self, msg: OutboundMessage, tenant: TenantConfig, thread_id: str) -> dict: ...


class DemoOutbound:
    """Records what *would* be sent to Meta. Performs no network I/O."""

    def __init__(self, store: AppStore, graph_version: str = "v23.0"):
        self.store, self.graph_version = store, graph_version

    def send(self, msg: OutboundMessage, tenant: TenantConfig, thread_id: str) -> dict:
        request = build_graph_api_request(msg, tenant, self.graph_version)
        outbox_id = self.store.record_outbound(
            tenant.id,
            thread_id,
            msg.channel.value,
            msg.kind,
            msg.purpose,
            msg.recipient_id,
            msg.text,
            request,
        )
        return {"delivered": False, "mode": "demo", "outbox_id": outbox_id}


class MetaLiveOutbound:
    """Placeholder for the production sender (out of scope for this portfolio build).

    A real implementation POSTs `build_graph_api_request(...)` with the tenant's access token, handles
    rate limits/retries and, for WhatsApp, switches to an approved template outside the 24-hour window.
    """

    def send(self, msg: OutboundMessage, tenant: TenantConfig, thread_id: str) -> dict:
        raise NotImplementedError("Live sending to Meta is intentionally not implemented in this demo build")
