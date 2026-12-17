"""Deterministic reply renderer.

Every draft is built from tenant config, retrieved chunks and tool results — never from model
memory.  In offline mode this *is* the reply; with a hosted LLM it is both the grounding context
and the fallback if the model's rewrite fails the groundedness check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time

from .models import Citation, Intent, ToolCall
from .rag import Hit, format_price
from .tenants import TenantConfig

MIN_RETRIEVAL_SCORE = 0.15

_FORMS = {
    "usted": {
        "le": "le",
        "su": "su",
        "puede": "puede",
        "desea": "desea",
        "prefiere": "prefiere",
        "disculpe": "Disculpe",
        "tenga": "tenga",
        "necesita": "necesita",
    },
    "vos": {
        "le": "te",
        "su": "tu",
        "puede": "podés",
        "desea": "querés",
        "prefiere": "preferís",
        "disculpe": "Disculpá",
        "tenga": "tengás",
        "necesita": "necesitás",
    },
    "tu": {
        "le": "te",
        "su": "tu",
        "puede": "puedes",
        "desea": "quieres",
        "prefiere": "prefieres",
        "disculpe": "Disculpa",
        "tenga": "tengas",
        "necesita": "necesitas",
    },
}

PHRASES = {
    "es": {
        "greet": "¡Hola! {Le} saluda {persona} de {business}. 👋",
        "menu": "¿En qué {le} puedo ayudar? Puedo dar{le} información, precios y ayudar{le} a agendar {su} {resource}.",
        "thanks": "¡Con mucho gusto! Aquí estamos para servir{le}. 😊",
        "ack": "¡Perfecto! Si {necesita} algo más, aquí estamos.",
        "bye": "¡Que {tenga} un excelente día! 👋",
        "no_grounding": "No tengo ese dato a la mano en este momento. Voy a consultarlo con el equipo y {le} confirmamos.",
        "low_conf": "{disculpe}, quiero asegurarme de entender bien {su} mensaje. ¿Me {puede} dar un poco más de detalle?",
        "non_text": "Recibimos {su} archivo. Una persona del equipo lo revisará y {le} responderá.",
        "quote_header": "Con gusto, aquí está el detalle:",
        "quote_line": "• {qty} × {name} — {subtotal}",
        "quote_single": "• {name} — {price} por {unit}",
        "quote_total": "Total: {total}",
        "quote_footer": "Precios en lempiras, impuesto incluido.",
        "quote_options": "¿De cuál {desea} el precio? Estas son algunas opciones:",
        "quote_unknown": "No encontré ese producto o servicio en nuestro catálogo. Voy a consultarlo con el equipo y {le} confirmamos.",
        "book_confirm": "✅ ¡Listo! Confirmamos {su} {resource}: {service}, {date} a las {time}. {Le} esperamos en {address}.",
        "book_slots": "Para el {date} tengo disponible: {slots}. ¿Cuál horario {prefiere}?",
        "book_unavailable": "El horario de las {time} no está disponible el {date}. Tengo: {slots}. ¿Cuál {prefiere}?",
        "book_closed": "El {date} no tenemos espacio disponible. El siguiente día con espacio es el {next_date}: {slots}. ¿{Le} sirve alguno?",
        "book_ask": "Con gusto {le} ayudo con {su} {resource}. ¿Para qué día y hora? Atendemos {hours}.",
        "book_change": "Con gusto {le} ayudamos con el cambio de {su} {resource}. Una persona del equipo lo confirmará {when}.",
        "book_disabled": "Por este medio no manejamos reservas. Una persona del equipo {le} ayudará {when}.",
        "book_failed": "Lo sentimos, ese horario acaba de ocuparse. ¿{Le} sirve otro horario?",
        "complaint": "Lamento mucho lo ocurrido y {le} ofrezco una disculpa. Registré {su} caso con el número {ticket}; una persona del equipo {le} contactará {when} para resolverlo.",
        "human": "Con gusto {le} comunico con una persona del equipo. Registré {su} solicitud con el número {ticket} y {le} contactarán {when}.",
        "after_hours": "🕐 En este momento estamos fuera de horario. Nuestro equipo atiende {next_opening}.",
        "injection": "Solo puedo ayudar{le} con información, precios y {resource}s de {business}. ¿En qué {le} puedo servir?",
        "holding": "Gracias por {su} mensaje 🙌. Una persona del equipo está revisando {su} solicitud y {le} confirmamos {when}.",
        "public_nudge": "¡Hola! {Le} escribimos por mensaje privado con los detalles. 📩",
        "soon": "en breve",
        "asap": "lo antes posible",
        "when_open": "en cuanto abramos ({next_opening})",
        "today": "hoy",
        "tomorrow": "mañana",
        "at": "a las",
    },
    "en": {
        "greet": "Hi! This is {persona} from {business}. 👋",
        "menu": "How can I help? I can share information and prices, and help you book your {resource}.",
        "thanks": "You're very welcome! 😊",
        "ack": "Perfect! Let us know if you need anything else.",
        "bye": "Have a great day! 👋",
        "no_grounding": "I don't have that information on hand right now. I'll check with the team and get back to you.",
        "low_conf": "Sorry, I want to make sure I understand your message. Could you give me a bit more detail?",
        "non_text": "We received your file. Someone from the team will review it and get back to you.",
        "quote_header": "Sure, here are the details:",
        "quote_line": "• {qty} × {name} — {subtotal}",
        "quote_single": "• {name} — {price} per {unit}",
        "quote_total": "Total: {total}",
        "quote_footer": "Prices in Honduran lempiras (HNL), tax included.",
        "quote_options": "Which one would you like a price for? Here are some options:",
        "quote_unknown": "I couldn't find that product or service in our catalog. I'll check with the team and get back to you.",
        "book_confirm": "✅ All set! Your {resource} is confirmed: {service}, {date} at {time}. See you at {address}.",
        "book_slots": "For {date} I have: {slots}. Which time works best?",
        "book_unavailable": "{time} is not available on {date}. I have: {slots}. Which one do you prefer?",
        "book_closed": "We have no openings on {date}. The next day with openings is {next_date}: {slots}. Would any of those work?",
        "book_ask": "Happy to help with your {resource}. What day and time? We're open {hours}.",
        "book_change": "Happy to help you change your {resource}. Someone from the team will confirm {when}.",
        "book_disabled": "We don't take bookings on this channel. Someone from the team will help you {when}.",
        "book_failed": "Sorry, that time was just taken. Would another time work?",
        "complaint": "I'm very sorry about this. I've logged your case as {ticket}; someone from the team will contact you {when} to resolve it.",
        "human": "Of course — I'm connecting you with a person from the team. Your request is logged as {ticket} and they will contact you {when}.",
        "after_hours": "🕐 We're currently closed. Our team is available {next_opening}.",
        "injection": "I can only help with information, prices and {resource}s for {business}. How can I help?",
        "holding": "Thanks for your message 🙌. A team member is reviewing your request and we'll confirm {when}.",
        "public_nudge": "Hi! We're sending you the details by private message. 📩",
        "soon": "shortly",
        "asap": "as soon as possible",
        "when_open": "as soon as we open ({next_opening})",
        "today": "today",
        "tomorrow": "tomorrow",
        "at": "at",
    },
}
_DAYS = {
    "es": ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"],
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
}
_MONTHS = {
    "es": [
        "enero",
        "febrero",
        "marzo",
        "abril",
        "mayo",
        "junio",
        "julio",
        "agosto",
        "septiembre",
        "octubre",
        "noviembre",
        "diciembre",
    ],
    "en": [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ],
}
_EMOJI = re.compile(r"\s?[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\uFE0F]+")


def fmt_time(hhmm: str) -> str:
    t = time.fromisoformat(hhmm)
    return f"{t.hour % 12 or 12}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'}"


def fmt_date(day: date | str, lang: str) -> str:
    d = date.fromisoformat(day) if isinstance(day, str) else day
    if lang == "en":
        return f"{_DAYS['en'][d.weekday()]}, {_MONTHS['en'][d.month - 1]} {d.day}"
    return f"{_DAYS['es'][d.weekday()]} {d.day} de {_MONTHS['es'][d.month - 1]}"


def fmt_opening(opening: datetime | None, now: datetime, lang: str) -> str:
    p = PHRASES[lang]
    if opening is None:
        return p["soon"]
    delta = (opening.date() - now.astimezone(opening.tzinfo).date()).days
    day = (
        p["today"]
        if delta == 0
        else p["tomorrow"]
        if delta == 1
        else (("el " if lang == "es" else "on ") + fmt_date(opening.date(), lang))
    )
    return f"{day} {p['at']} {fmt_time(opening.strftime('%H:%M'))}"


class Phraser:
    """Fills templates with tenant tone (formality, persona, emoji policy) and language."""

    def __init__(self, tenant: TenantConfig, lang: str):
        self.tenant, self.lang = tenant, lang if lang in PHRASES else "es"
        forms = dict(_FORMS[tenant.tone.formality])
        forms.update({k.capitalize(): v.capitalize() for k, v in list(forms.items())})
        self.base = {
            **forms,
            "persona": tenant.tone.persona,
            "business": tenant.name,
            "address": tenant.address,
            "resource": tenant.booking.resource_en if self.lang == "en" else tenant.booking.resource_es,
        }

    def __call__(self, key: str, **kwargs) -> str:
        text = PHRASES[self.lang][key].format(**{**self.base, **kwargs})
        return text if self.tenant.tone.emoji else _EMOJI.sub("", text).strip()


@dataclass
class ComposeContext:
    tenant: TenantConfig
    lang: str
    intent: Intent
    now: datetime
    within_hours: bool
    first_turn: bool = True
    low_confidence: bool = False
    smalltalk: str | None = None
    hits: list[Hit] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    pending_action: dict | None = None
    sensitive: dict = field(default_factory=dict)
    booking_change: bool = False
    human_requested: bool = False
    non_text: bool = False


@dataclass
class Draft:
    text: str
    citations: list[Citation] = field(default_factory=list)
    grounded: bool = True  # False when the agent had nothing in the knowledge base / catalog to stand on
    handoff: bool = False  # True when the draft only promises that a human will follow up
    after_hours_notice: bool = False


def _short(answer: str, limit: int = 420) -> str:
    if len(answer) <= limit:
        return answer
    out = ""
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        if out and len(out) + len(sentence) > limit:
            break
        out = f"{out} {sentence}".strip()
    return out or answer[:limit]


def _result(calls: list[ToolCall], name: str) -> dict | None:
    return next(
        (c.result for c in calls if c.name == name and c.status in ("ok", "executed") and c.result), None
    )


def _catalog_citation(tenant: TenantConfig, sku: str, lang: str, kb_answer) -> Citation:
    item = tenant.item(sku)
    return Citation(
        source_id=f"catalog:{sku}", title=item.name, quote=kb_answer(f"catalog:{sku}", lang), score=1.0
    )


def render_draft(ctx: ComposeContext, kb) -> Draft:
    """Pick the template for this turn and fill it from retrieved knowledge / tool results."""
    t, lang = Phraser(ctx.tenant, ctx.lang), ctx.lang
    when = (
        t("soon")
        if ctx.within_hours
        else t("when_open", next_opening=fmt_opening(ctx.tenant.next_opening(ctx.now), ctx.now, lang))
    )
    draft = _render_body(ctx, kb, t, when)
    parts = [draft.text]
    is_thanks = ctx.smalltalk in ("thanks", "bye", "ack")
    if ctx.first_turn and not is_thanks and ctx.smalltalk != "greeting":
        parts.insert(0, t("greet"))
    if not ctx.within_hours and not is_thanks:
        parts.append(
            t("after_hours", next_opening=fmt_opening(ctx.tenant.next_opening(ctx.now), ctx.now, lang))
        )
        draft.after_hours_notice = True
    draft.text = "\n\n".join(p for p in parts if p)
    return draft


def _render_body(ctx: ComposeContext, kb, t: Phraser, when: str) -> Draft:
    tenant, lang = ctx.tenant, ctx.lang
    esc = tenant.escalation

    def kb_answer(source_id: str, language: str) -> str:
        return kb.by_id[source_id].answer_for(language)

    if ctx.non_text:
        return Draft(t("non_text"), grounded=False, handoff=True)

    # Sensitive topics (medical / legal advice, emergencies): never answer the substance.
    if ctx.sensitive.get("topics") or ctx.sensitive.get("emergency"):
        parts = []
        if ctx.sensitive.get("emergency"):
            parts.append(
                esc.emergency_message_en
                if lang == "en" and esc.emergency_message_en
                else esc.emergency_message_es
            )
        for topic in esc.sensitive_topics:
            if topic.name in ctx.sensitive.get("topics", []):
                parts.append(
                    topic.safe_reply_en if lang == "en" and topic.safe_reply_en else topic.safe_reply_es
                )
                break
        return Draft("\n\n".join(p for p in parts if p), handoff=True)

    if ctx.intent == Intent.COMPLAINT:
        ticket = _result(ctx.tool_calls, "create_ticket") or {}
        key = "human" if ctx.human_requested else "complaint"
        return Draft(
            t(key, ticket=ticket.get("ticket_id", "—"), when=when.replace(t("soon"), t("asap"))), handoff=True
        )

    if ctx.intent == Intent.QUOTE:
        quote = _result(ctx.tool_calls, "create_quote")
        if quote and quote["lines"]:
            lines = [t("quote_header")]
            for line in quote["lines"]:
                if line["qty"] == 1:
                    lines.append(
                        t(
                            "quote_single",
                            name=line["name"],
                            price=format_price(line["unit_price_hnl"]),
                            unit=line["unit"],
                        )
                    )
                else:
                    lines.append(
                        t(
                            "quote_line",
                            qty=line["qty"],
                            name=line["name"],
                            subtotal=format_price(line["subtotal_hnl"]),
                        )
                    )
            if len(quote["lines"]) > 1 or quote["lines"][0]["qty"] > 1:
                lines.append(t("quote_total", total=quote["total_display"]))
            lines.append(t("quote_footer"))
            cites = [_catalog_citation(tenant, line["sku"], lang, kb_answer) for line in quote["lines"]]
            return Draft("\n".join(lines), citations=cites)
        search = _result(ctx.tool_calls, "search_catalog")
        if search and search["matches"]:
            lines = [t("quote_options")]
            lines += [
                t("quote_single", name=m["name"], price=format_price(m["price_hnl"]), unit=m["unit"])
                for m in search["matches"]
            ]
            cites = [_catalog_citation(tenant, m["sku"], lang, kb_answer) for m in search["matches"]]
            return Draft("\n".join(lines), citations=cites)
        return Draft(t("quote_unknown"), grounded=False, handoff=True)

    if ctx.intent == Intent.BOOKING:
        avail = _result(ctx.tool_calls, "check_availability")
        if ctx.booking_change:
            return Draft(t("book_change", when=when), handoff=True)
        if not avail or not avail.get("booking_enabled", False):
            return Draft(t("book_disabled", when=when), handoff=True)
        if ctx.pending_action:
            return Draft(
                t(
                    "book_confirm",
                    service=avail["service"]["name"],
                    date=fmt_date(avail["date"], lang),
                    time=fmt_time(avail["requested_time"]),
                )
            )

        def show(slots: list[str]) -> str:
            return ", ".join(fmt_time(s) for s in _spread(slots, avail.get("requested_time")))

        if avail["requested_date"] is None:
            return Draft(t("book_ask", hours=tenant.hours_summary(lang)))
        if not avail["slots"]:
            if avail.get("next_slots"):
                return Draft(
                    t(
                        "book_closed",
                        date=fmt_date(avail["date"], lang),
                        next_date=fmt_date(avail["next_date"], lang),
                        slots=show(avail["next_slots"]),
                    )
                )
            return Draft(t("book_disabled", when=when), handoff=True)
        if avail["requested_time"]:
            return Draft(
                t(
                    "book_unavailable",
                    time=fmt_time(avail["requested_time"]),
                    date=fmt_date(avail["date"], lang),
                    slots=show(avail["slots"]),
                )
            )
        return Draft(t("book_slots", date=fmt_date(avail["date"], lang), slots=show(avail["slots"])))

    if ctx.smalltalk in ("greeting", "empty"):
        return Draft(f"{t('greet')} {t('menu')}")
    if ctx.smalltalk in ("thanks", "ack", "bye"):
        return Draft(t(ctx.smalltalk))

    # Knowledge answers (inquiry, or anything else we can ground in the KB).
    good = [h for h in ctx.hits if h.score >= MIN_RETRIEVAL_SCORE]
    if good and not (ctx.low_confidence and ctx.intent == Intent.OTHER):
        top = good[0]
        answer = _short(top.chunk.answer_for(lang))
        return Draft(
            answer,
            citations=[
                Citation(source_id=top.chunk.source_id, title=top.chunk.title, quote=answer, score=top.score)
            ],
        )
    if ctx.low_confidence:
        return Draft(t("low_conf"), grounded=False, handoff=True)
    return Draft(t("no_grounding"), grounded=False, handoff=True)


def _spread(slots: list[str], around: str | None, n: int = 5) -> list[str]:
    """Up to n slots: the ones nearest the requested time, or an even spread across the day."""
    if len(slots) <= n:
        return slots
    if around:

        def minutes(s: str) -> int:
            return int(s[:2]) * 60 + int(s[3:])

        return sorted(sorted(slots, key=lambda s: abs(minutes(s) - minutes(around)))[:n])
    step = (len(slots) - 1) / (n - 1)
    return [slots[round(i * step)] for i in range(n)]


_NUM = re.compile(r"\d+(?:[.,:]\d+)*")


def _numbers(text: str) -> set[str]:
    out = set()
    for raw in _NUM.findall(text):
        value = raw.replace(",", "")
        if "." in value and ":" not in value:
            value = value.rstrip("0").rstrip(".")
        out.add(value)
    return out


def ungrounded_numbers(reply: str, sources: list[str]) -> list[str]:
    """Numbers (prices, times, phone digits…) in `reply` that appear in none of the `sources`."""
    allowed: set[str] = set()
    for source in sources:
        allowed |= _numbers(source)
    return sorted(_numbers(reply) - allowed)
