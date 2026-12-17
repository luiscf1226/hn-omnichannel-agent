"""Tenant configuration: one YAML file per business, validated with Pydantic.

Onboarding a new customer == writing one YAML file (plus optional markdown knowledge docs).
"""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
_RANGE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d-([01]\d|2[0-3]):[0-5]\d$")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChannelIds(Strict):
    """Meta asset ids used to resolve which tenant an incoming webhook belongs to."""

    whatsapp_phone_number_id: str | None = None
    facebook_page_id: str | None = None
    instagram_account_id: str | None = None


class Tone(Strict):
    persona: str
    formality: Literal["usted", "vos", "tu"] = "usted"
    emoji: bool = True
    style_notes: str = ""  # free text passed to hosted LLMs


class CatalogItem(Strict):
    sku: str
    name: str
    price_hnl: float = Field(ge=0)
    unit: str = "unidad"
    category: str = "general"
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    bookable: bool = False
    duration_min: int | None = Field(default=None, gt=0)


class Booking(Strict):
    enabled: bool = True
    resource_es: str = "cita"
    resource_en: str = "appointment"
    slot_minutes: int = Field(default=30, gt=0)
    default_service: str | None = None


class FAQ(Strict):
    id: str
    q: str
    a: str
    a_en: str | None = None  # optional English answer; otherwise the Spanish one is quoted
    alt: list[str] = Field(default_factory=list)  # paraphrases / keywords that should also match


class SensitiveTopic(Strict):
    name: str
    keywords: list[str]
    safe_reply_es: str
    safe_reply_en: str | None = None


class Escalation(Strict):
    low_confidence_threshold: float = Field(default=0.6, ge=0, le=1)
    quote_approval_threshold_hnl: float = Field(default=5000, ge=0)
    review_bookings: bool = True
    always_review_intents: list[str] = Field(default_factory=lambda: ["complaint"])
    sensitive_topics: list[SensitiveTopic] = Field(default_factory=list)
    emergency_keywords: list[str] = Field(default_factory=list)
    emergency_message_es: str = ""
    emergency_message_en: str = ""


class TenantConfig(Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,40}$")
    name: str
    vertical: str
    fictional: bool = True
    city: str
    address: str
    phone: str = ""
    timezone: str = "America/Tegucigalpa"
    currency: str = "HNL"
    channels: ChannelIds = Field(default_factory=ChannelIds)
    tone: Tone
    hours: dict[str, list[str]]
    catalog: list[CatalogItem]
    booking: Booking = Field(default_factory=Booking)
    faqs: list[FAQ] = Field(default_factory=list)
    knowledge_docs: list[str] = Field(default_factory=list)
    escalation: Escalation = Field(default_factory=Escalation)
    base_dir: Path = Field(default=Path("."), exclude=True)

    @field_validator("hours")
    @classmethod
    def _check_hours(cls, hours: dict[str, list[str]]) -> dict[str, list[str]]:
        unknown = set(hours) - set(WEEKDAYS)
        if unknown:
            raise ValueError(f"unknown weekday keys {sorted(unknown)}; use {WEEKDAYS}")
        for day, ranges in hours.items():
            for rng in ranges:
                if not _RANGE.match(rng):
                    raise ValueError(f"hours.{day}: '{rng}' must look like '08:00-17:00'")
                start, end = rng.split("-")
                if start >= end:
                    raise ValueError(f"hours.{day}: '{rng}' ends before it starts")
        return {day: hours.get(day, []) for day in WEEKDAYS}

    @field_validator("timezone")
    @classmethod
    def _check_tz(cls, tz: str) -> str:
        ZoneInfo(tz)
        return tz

    @model_validator(mode="after")
    def _cross_checks(self) -> TenantConfig:
        skus = [item.sku for item in self.catalog]
        if len(skus) != len(set(skus)):
            raise ValueError("catalog skus must be unique")
        faq_ids = [f.id for f in self.faqs]
        if len(faq_ids) != len(set(faq_ids)):
            raise ValueError("faq ids must be unique")
        if self.booking.enabled:
            bookable = [i.sku for i in self.catalog if i.bookable]
            if not bookable:
                raise ValueError("booking.enabled requires at least one catalog item with bookable: true")
            if self.booking.default_service and self.booking.default_service not in bookable:
                raise ValueError("booking.default_service must be the sku of a bookable catalog item")
        for doc in self.knowledge_docs:
            if not (self.base_dir / doc).is_file():
                raise ValueError(f"knowledge doc not found: {doc}")
        return self

    # ---- helpers -------------------------------------------------------------------
    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    def item(self, sku: str) -> CatalogItem | None:
        return next((i for i in self.catalog if i.sku == sku), None)

    def ranges_for(self, day: date) -> list[tuple[time, time]]:
        out = []
        for rng in self.hours[WEEKDAYS[day.weekday()]]:
            start, end = rng.split("-")
            out.append((time.fromisoformat(start), time.fromisoformat(end)))
        return out

    def is_open(self, now: datetime) -> bool:
        local = now.astimezone(self.tz)
        return any(start <= local.time() < end for start, end in self.ranges_for(local.date()))

    def next_opening(self, now: datetime) -> datetime | None:
        local = now.astimezone(self.tz)
        for offset in range(0, 8):
            day = local.date() + timedelta(days=offset)
            for start, _end in self.ranges_for(day):
                candidate = datetime.combine(day, start, tzinfo=self.tz)
                if candidate > local:
                    return candidate
        return None

    def hours_summary(self, lang: str = "es") -> str:
        names = {
            "es": ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"],
            "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        }[lang]
        closed = "cerrado" if lang == "es" else "closed"
        groups: list[tuple[int, int, str]] = []
        for idx, day in enumerate(WEEKDAYS):
            value = ", ".join(r.replace("-", "–") for r in self.hours[day]) or closed
            if groups and groups[-1][2] == value:
                groups[-1] = (groups[-1][0], idx, value)
            else:
                groups.append((idx, idx, value))
        sep = " a " if lang == "es" else " to "
        parts = [f"{names[a]}{sep + names[b] if b != a else ''}: {v}" for a, b, v in groups]
        return "; ".join(parts)


def load_tenant(path: str | Path) -> TenantConfig:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return TenantConfig(**data, base_dir=path.parent)


class TenantRegistry:
    def __init__(self, tenants: list[TenantConfig]):
        self._tenants = {t.id: t for t in tenants}
        if len(self._tenants) != len(tenants):
            raise ValueError("duplicate tenant ids")
        self._by_asset: dict[str, str] = {}
        for tenant in tenants:
            for asset_id in tenant.channels.model_dump().values():
                if asset_id is None:
                    continue
                if asset_id in self._by_asset:
                    raise ValueError(f"Meta asset id {asset_id} is claimed by two tenants")
                self._by_asset[asset_id] = tenant.id

    @classmethod
    def from_dir(cls, directory: str | Path) -> TenantRegistry:
        files = sorted(p for p in Path(directory).glob("*.yaml") if not p.name.startswith("_"))
        if not files:
            raise ValueError(f"no tenant YAML files found in {directory}")
        return cls([load_tenant(p) for p in files])

    def get(self, tenant_id: str) -> TenantConfig:
        try:
            return self._tenants[tenant_id]
        except KeyError:
            raise KeyError(f"unknown tenant '{tenant_id}'") from None

    def by_asset_id(self, asset_id: str) -> TenantConfig | None:
        tenant_id = self._by_asset.get(str(asset_id))
        return self._tenants[tenant_id] if tenant_id else None

    def all(self) -> list[TenantConfig]:
        return list(self._tenants.values())
