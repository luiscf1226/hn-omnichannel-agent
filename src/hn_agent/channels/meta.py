"""Meta webhook helpers: signature verification and payload normalisation.

One endpoint receives every surface.  Payload shapes handled:
  * WhatsApp Cloud API      object=whatsapp_business_account  entry[].changes[].value.messages[]
  * Messenger               object=page                       entry[].messaging[]
  * Facebook page comments  object=page                       entry[].changes[] (field=feed, item=comment)
  * Instagram DMs           object=instagram                  entry[].messaging[]
  * Instagram comments      object=instagram                  entry[].changes[] (field=comments)
"""

from __future__ import annotations

import hashlib
import hmac
import logging

from ..models import Channel, InboundMessage
from ..tenants import TenantRegistry

log = logging.getLogger(__name__)


def sign(body: bytes, app_secret: str) -> str:
    return "sha256=" + hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()


def verify_signature(body: bytes, header: str | None, app_secret: str) -> bool:
    """Constant-time check of X-Hub-Signature-256 against the raw request body."""
    if not header or not header.startswith("sha256="):
        return False
    return hmac.compare_digest(sign(body, app_secret), header.strip())


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_webhook(payload: dict, registry: TenantRegistry) -> tuple[list[InboundMessage], list[str]]:
    """Normalise a Meta webhook payload. Returns (messages, reasons_for_skipped_events)."""
    messages: list[InboundMessage] = []
    skipped: list[str] = []
    obj = payload.get("object")
    for entry in payload.get("entry", []):
        entry_id = str(entry.get("id", ""))
        if obj == "whatsapp_business_account":
            for change in entry.get("changes", []):
                value = change.get("value", {})
                tenant = registry.by_asset_id(value.get("metadata", {}).get("phone_number_id", ""))
                if value.get("statuses") and not value.get("messages"):
                    skipped.append("whatsapp status update")
                    continue
                if tenant is None:
                    skipped.append("unknown whatsapp phone_number_id")
                    continue
                names = {c.get("wa_id"): c.get("profile", {}).get("name") for c in value.get("contacts", [])}
                for msg in value.get("messages", []):
                    kind = msg.get("type", "text")
                    text = msg.get("text", {}).get("body", "") if kind == "text" else f"[{kind}]"
                    messages.append(
                        InboundMessage(
                            tenant_id=tenant.id,
                            channel=Channel.WHATSAPP,
                            user_id=msg["from"],
                            text=text,
                            message_id=msg["id"],
                            user_name=names.get(msg["from"]),
                            timestamp=_int(msg.get("timestamp")),
                            message_type=kind,
                        )
                    )
        elif obj in ("page", "instagram"):
            tenant = registry.by_asset_id(entry_id)
            if tenant is None:
                skipped.append(f"unknown {obj} id")
                continue
            dm = Channel.MESSENGER if obj == "page" else Channel.INSTAGRAM_DM
            for event in entry.get("messaging", []):
                message = event.get("message")
                if not message or message.get("is_echo"):
                    skipped.append("echo or non-message event")
                    continue
                text = message.get("text")
                messages.append(
                    InboundMessage(
                        tenant_id=tenant.id,
                        channel=dm,
                        user_id=str(event["sender"]["id"]),
                        text=text or "[attachment]",
                        message_id=message["mid"],
                        timestamp=_int(event.get("timestamp", 0) // 1000 if event.get("timestamp") else None),
                        message_type="text" if text else "attachment",
                    )
                )
            for change in entry.get("changes", []):
                value, field = change.get("value", {}), change.get("field")
                sender = value.get("from", {})
                if str(sender.get("id")) == entry_id:
                    skipped.append("own comment")
                    continue
                if (
                    obj == "page"
                    and field == "feed"
                    and value.get("item") == "comment"
                    and value.get("verb") == "add"
                ):
                    messages.append(
                        InboundMessage(
                            tenant_id=tenant.id,
                            channel=Channel.FACEBOOK_COMMENT,
                            user_id=str(sender.get("id")),
                            user_name=sender.get("name"),
                            text=value.get("message", ""),
                            message_id=value["comment_id"],
                            reply_to_id=value["comment_id"],
                            post_id=value.get("post_id"),
                            timestamp=_int(value.get("created_time")),
                        )
                    )
                elif obj == "instagram" and field == "comments":
                    messages.append(
                        InboundMessage(
                            tenant_id=tenant.id,
                            channel=Channel.INSTAGRAM_COMMENT,
                            user_id=str(sender.get("id")),
                            user_name=sender.get("username"),
                            text=value.get("text", ""),
                            message_id=value["id"],
                            reply_to_id=value["id"],
                            post_id=value.get("media", {}).get("id"),
                        )
                    )
                else:
                    skipped.append(f"unsupported change field '{field}'")
        else:
            skipped.append(f"unsupported object '{obj}'")
    return messages, skipped
