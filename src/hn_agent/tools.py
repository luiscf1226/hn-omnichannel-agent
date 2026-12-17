"""Tools the agent can call. Each tool has a Pydantic argument schema (validated before execution,
whether the call was planned by rules or by a hosted LLM) and returns a JSON-serialisable dict.

`book_appointment` is the only customer-visible side effect: it is never executed directly from a
plan — the graph turns it into a *proposed action* that runs only after human approval.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .models import InboundMessage, ToolCall
from .nlu import extract_items
from .rag import KnowledgeBase, format_price
from .store import AppStore
from .tenants import TenantConfig
from .text import normalize


@dataclass
class ToolContext:
    tenant: TenantConfig
    kb: KnowledgeBase
    store: AppStore
    inbound: InboundMessage
    now: datetime


class SearchCatalogArgs(BaseModel):
    query: str = Field(description="Product or service the customer mentioned")


class QuoteLine(BaseModel):
    sku: str
    qty: int = Field(default=1, ge=1, le=500)


class CreateQuoteArgs(BaseModel):
    items: list[QuoteLine] = Field(min_length=1)


class CheckAvailabilityArgs(BaseModel):
    date: dt.date | None = Field(
        default=None, description="Requested day (ISO). Omit to get the next open day."
    )
    time: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$", description="Requested start time HH:MM")
    service_sku: str | None = None


class BookAppointmentArgs(BaseModel):
    service_sku: str
    start: datetime
    notes: str = ""


class CreateTicketArgs(BaseModel):
    summary: str = Field(min_length=3, max_length=500)
    severity: str = Field(default="normal", pattern="^(low|normal|high)$")


def search_catalog(ctx: ToolContext, args: SearchCatalogArgs) -> dict:
    norm = normalize(args.query)
    exact = extract_items(norm.tokens, ctx.tenant)
    skus = [e["sku"] for e in exact]
    if not skus:
        hits = [
            h
            for h in ctx.kb.search(norm.canon, k=8, min_score=0.12)
            if h.chunk.source_id.startswith("catalog:")
        ]
        skus = [h.chunk.source_id.split(":", 1)[1] for h in hits[:3]]
    items = [ctx.tenant.item(s) for s in skus]
    return {
        "matches": [
            {
                "sku": i.sku,
                "name": i.name,
                "price_hnl": i.price_hnl,
                "unit": i.unit,
                "description": i.description,
            }
            for i in items
            if i
        ]
    }


def create_quote(ctx: ToolContext, args: CreateQuoteArgs) -> dict:
    lines, unknown = [], []
    for line in args.items:
        item = ctx.tenant.item(line.sku)
        if not item:
            unknown.append(line.sku)
            continue
        lines.append(
            {
                "sku": item.sku,
                "name": item.name,
                "qty": line.qty,
                "unit": item.unit,
                "unit_price_hnl": item.price_hnl,
                "subtotal_hnl": round(item.price_hnl * line.qty, 2),
            }
        )
    total = round(sum(line["subtotal_hnl"] for line in lines), 2)
    return {
        "lines": lines,
        "total_hnl": total,
        "total_display": format_price(total),
        "currency": "HNL",
        "unknown_skus": unknown,
        "over_threshold": total > ctx.tenant.escalation.quote_approval_threshold_hnl,
    }


def day_slots(tenant: TenantConfig, store: AppStore, day: dt.date, now: datetime) -> list[str]:
    """Free slot start times ('HH:MM') for a day: opening hours minus bookings minus the past."""
    booked = store.booked_starts(tenant.id, day.isoformat())
    step = timedelta(minutes=tenant.booking.slot_minutes)
    local_now = now.astimezone(tenant.tz)
    slots = []
    for start, end in tenant.ranges_for(day):
        cursor = datetime.combine(day, start, tzinfo=tenant.tz)
        close = datetime.combine(day, end, tzinfo=tenant.tz)
        while cursor + step <= close:
            if cursor > local_now and cursor.isoformat() not in booked:
                slots.append(cursor.strftime("%H:%M"))
            cursor += step
    return slots


def check_availability(ctx: ToolContext, args: CheckAvailabilityArgs) -> dict:
    tenant = ctx.tenant
    if not tenant.booking.enabled:
        return {"booking_enabled": False}
    service = tenant.item(args.service_sku or tenant.booking.default_service or "")
    if service is None or not service.bookable:
        service = next(i for i in tenant.catalog if i.bookable)
    today = ctx.now.astimezone(tenant.tz).date()
    requested = args.date
    day = requested or today
    slots = day_slots(tenant, ctx.store, day, ctx.now) if day >= today else []
    result: dict[str, Any] = {
        "booking_enabled": True,
        "service": {"sku": service.sku, "name": service.name},
        "requested_date": requested.isoformat() if requested else None,
        "requested_time": args.time,
        "date": day.isoformat(),
        "open_that_day": bool(tenant.ranges_for(day)) and day >= today,
        "slots": slots,
        "requested_available": bool(requested and args.time and args.time in slots),
    }
    if not slots:  # offer the next day that still has room
        for offset in range(1, 15):
            nxt = max(day, today) + timedelta(days=offset)
            nxt_slots = day_slots(tenant, ctx.store, nxt, ctx.now)
            if nxt_slots:
                result["next_date"], result["next_slots"] = nxt.isoformat(), nxt_slots
                break
    return result


def book_appointment(ctx: ToolContext, args: BookAppointmentArgs) -> dict:
    tenant = ctx.tenant
    start = args.start if args.start.tzinfo else args.start.replace(tzinfo=tenant.tz)
    start = start.astimezone(tenant.tz)
    if start.strftime("%H:%M") not in day_slots(tenant, ctx.store, start.date(), ctx.now):
        return {"booked": False, "reason": "slot_unavailable"}
    appointment_id = ctx.store.book(
        tenant.id,
        args.service_sku,
        start.isoformat(),
        ctx.inbound.user_id,
        ctx.inbound.user_name,
        ctx.inbound.channel.value,
        args.notes,
    )
    if appointment_id is None:
        return {"booked": False, "reason": "slot_unavailable"}
    return {
        "booked": True,
        "appointment_id": appointment_id,
        "start": start.isoformat(),
        "service_sku": args.service_sku,
    }


def create_ticket(ctx: ToolContext, args: CreateTicketArgs) -> dict:
    ticket_id = ctx.store.create_ticket(
        ctx.tenant.id, ctx.inbound.user_id, ctx.inbound.channel.value, args.summary, args.severity
    )
    return {"ticket_id": ticket_id, "severity": args.severity}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[ToolContext, Any], dict]
    requires_approval: bool = False


TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in [
        ToolSpec(
            "search_catalog",
            "Find products/services in the tenant catalog by name.",
            SearchCatalogArgs,
            search_catalog,
        ),
        ToolSpec(
            "create_quote",
            "Price a list of catalog items (sku + qty) and return totals in HNL.",
            CreateQuoteArgs,
            create_quote,
        ),
        ToolSpec(
            "check_availability",
            "List free calendar slots for a day and whether a requested time is free.",
            CheckAvailabilityArgs,
            check_availability,
        ),
        ToolSpec(
            "book_appointment",
            "Book a calendar slot. Requires human approval before it executes.",
            BookAppointmentArgs,
            book_appointment,
            requires_approval=True,
        ),
        ToolSpec(
            "create_ticket",
            "Open an internal support ticket for a complaint or support request.",
            CreateTicketArgs,
            create_ticket,
        ),
    ]
}


def tool_schemas() -> list[dict]:
    """JSON-schema descriptions, used when a hosted LLM plans the tool calls."""
    return [
        {"name": s.name, "description": s.description, "input_schema": s.args_model.model_json_schema()}
        for s in TOOLS.values()
    ]


def execute_tool(ctx: ToolContext, call: ToolCall) -> ToolCall:
    """Validate args against the schema and run the tool. Never raises: errors land in the ToolCall."""
    spec = TOOLS.get(call.name)
    if spec is None:
        return call.model_copy(update={"status": "error", "result": {"error": f"unknown tool '{call.name}'"}})
    try:
        args = spec.args_model.model_validate(call.args)
    except ValidationError as exc:
        return call.model_copy(
            update={
                "status": "error",
                "result": {
                    "error": "invalid arguments",
                    "detail": exc.errors(include_url=False, include_input=False, include_context=False),
                },
            }
        )
    result = spec.fn(ctx, args)
    return call.model_copy(update={"status": "ok", "result": result, "args": args.model_dump(mode="json")})


def slot_start(tenant: TenantConfig, day_iso: str, hhmm: str) -> datetime:
    return datetime.combine(dt.date.fromisoformat(day_iso), time.fromisoformat(hhmm), tzinfo=tenant.tz)
