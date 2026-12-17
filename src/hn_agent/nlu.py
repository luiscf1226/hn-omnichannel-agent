"""Offline NLU: intent classification (weighted lexicon + local-embedding prototypes), entity
extraction (catalog items, quantities, dates, times, party size) and sensitive-topic detection.

Input is always the canonical text produced by `text.normalize` (slang expanded, typos repaired).
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from functools import lru_cache

from .models import Intent, IntentResult
from .rag import LocalTfidfEmbedder, cosine
from .tenants import TenantConfig
from .text import find_phrase, light_normalize, stem, strip_accents, tokenize

_LEXICON: dict[Intent, list[tuple[str, float]]] = {
    Intent.BOOKING: [
        (
            r"\b(citas?|agendar\w*|agenda(me|rme|r)?|reserv\w+|turno|appointments?|book(ing)?|schedule|reprogram\w+|reagend\w+|cupo|cupos)\b",
            2.0,
        ),
        (r"\bmesa para\b", 2.0),
        (r"\b(tienen|tiene|hay|tendran) (espacio|disponibilidad|campo|lugar|chance)\b", 1.5),
        (r"\b(me|nos|lo|la) (puede[ns]?|podria[ns]?) (atender|recibir|ver)\b", 1.5),
        (r"\b(pueden|puede|podrian) (atender|recibir)(me|nos|lo|la)?\b", 1.5),
        (r"\b(available|availability|disponib\w+)\b", 1.0),
        (
            r"\b(cancelar|cancel|cambiar|mover) (mi|la|el|my|the) (cita|reserva\w*|appointment|booking|turno)\b",
            1.5,
        ),
    ],
    Intent.QUOTE: [
        (r"\b(cotiza\w*|presupuesto|quote|estimate|proforma)\b", 2.5),
        (
            r"\b(precios?|prices?|pricing|costos?|cost|cuestan?|valen?|cobran?|tarifas?|honorarios|fees?)\b",
            2.0,
        ),
        (r"\b(cuanto (me |nos )?(sale|saldria|seria|es|son|cobran|sale[ns]?)|how much)\b", 2.0),
        (r"\bcuanto (dinero|lempiras)\b", 2.0),
        (r"\b(cuanto(?! (tiempo|tarda|dura|demora|falta))|cuantos lempiras)\b", 1.0),
        (r"\b(promocion\w*|descuento\w*|oferta\w*|combo\w*)\b", 1.0),
    ],
    Intent.COMPLAINT: [
        (r"\b(reclamo|reclamar|reclamos|queja|quejas|quejarme|denuncia\w*|complaint|complain)\b", 2.5),
        (
            r"\b(pesim\w+|horrible|terrible|malisim\w+|decepcion\w*|molest\w+|enojad\w+|indignad\w+|inaceptable|"
            r"estafa\w*|ladrones|mentir\w+|mentiras?|incumpli\w+|irresponsab\w+|groser\w+|malcriad\w+|asco|"
            r"awful|unacceptable|scam|rude|disappointed|angry)\b",
            2.0,
        ),
        (r"\b(mal|mala|pesimo|pesima|bad|poor) (servicio|atencion|experiencia|trato|service)\b", 2.0),
        (
            r"\b(devolucion|devolver|devuelvan|devuelvanme|reembols\w+|refund|broken|wrong order|never arrived)\b",
            2.0,
        ),
        (
            r"\b(no|nunca|jamas|todavia no|aun no) (me |nos |se )?(ha |han )?(llego|llega|llegado|llegaron|funciona|sirve|sirvio|"
            r"contestan|contestaron|responden|respondieron|atendieron|atienden|entregaron|entregan|vino|aparece|presento)\b",
            2.0,
        ),
        (
            r"\b(llego|llegaron|vino|venia|estaba|salio|me dieron|trajeron|mandaron) (\w+ ){0,2}(frio|fria|tarde|danad\w+|rot[oa]s?|"
            r"incomplet\w+|mal|vencid\w+|crud[oa]s?|equivocad\w+|defectuos\w+|quebrad\w+|suci[oa]s?)\b",
            2.0,
        ),
        (
            r"\b(me cobraron|cobro doble|cobraron de mas|doble cobro|cobro indebido|cobraron dos veces|overcharged|charged twice)\b",
            2.5,
        ),
        (r"\b(defectuos\w+|danad\w+|quebrad\w+|vencid\w+|equivocad\w+|incomplet\w+)\b", 1.5),
        (
            r"\b(hablar|comunicarme|pasame|paseme|speak|talk) (con |to |with )?(el |la |un |una |a |the )?(gerente|encargad\w+|dueno|duena|"
            r"supervisor\w*|humano|persona( real)?|alguien|asesor\w*|manager|human|person|agent)\b",
            2.5,
        ),
        (r"\b(esperando|espere|waiting)\b", 1.5),
        (r"\b(problemas?|inconveniente\w*|falla\w*|error|issue|problem)\b", 1.5),
        (r"\b(ayuda|help) (con|with) (mi|my) (pedido|orden|order|compra|caso|tramite|factura)\b", 1.5),
    ],
    Intent.INQUIRY: [
        (
            r"\b(horarios?|abren|abre|abierto\w*|cierran|cierra|atienden|atencion|open|close|closed|hours)\b",
            2.0,
        ),
        (
            r"\b(donde|ubicacion|ubicad\w+|direccion|quedan|queda|located|location|address|como llego|sucursal\w*)\b",
            2.0,
        ),
        (
            r"\b(aceptan|acepta|tarjetas?|transferencias?|efectivo|pagos?|pagar|payment|cards?|cash|accept)\b",
            1.5,
        ),
        (r"\b(envios?|envian|delivery|domicilio|entregas?|shipping|deliver)\b", 1.5),
        (
            r"\b(parqueo|estacionamiento|parking|wifi|requisitos?|documentos?|garantia|politicas?|seguros?|aseguradora\w*|"
            r"requirements|policy|insurance|warranty|ayunas?|ayuno|fasting)\b",
            1.5,
        ),
        (
            r"\b(tienen|tienes|tiene|hay|venden|ofrecen|hacen|manejan|trabajan|realizan|do you (have|offer|do)|is there)\b",
            1.0,
        ),
        (
            r"\b(informacion|servicios|menu|catalogo|que es|como funciona|cuanto (tiempo|tarda\w*|dura|demora\w*)|"
            r"demoran?|tardan?|how long|what is|what are)\b",
            1.5,
        ),
        (
            r"\b(sabe[ns]? si|quisiera saber|queria saber|me puede[ns]? decir|una pregunta|una consulta)\b",
            1.0,
        ),
        (r"\b(necesito|necesita|hay que|se necesita|debo|tengo que|do i need)\b", 0.5),
    ],
}
_COMPILED = {intent: [(re.compile(p), w) for p, w in rules] for intent, rules in _LEXICON.items()}

_SMALLTALK = {
    "greeting": r"\b(hola|buenas|buenos dias|buenas tardes|buenas noches|buen dia|saludos|hi|hello|hey|good (morning|afternoon|evening))\b",
    "thanks": r"\b(gracias|muchas gracias|mil gracias|muy amable|thanks|thank you|agradecid\w+)\b",
    "ack": r"\b(de acuerdo|ok|okay|okey|listo|perfecto|entendido|excelente|dale|esta bien|vale|sale|great|perfect|got it)\b",
    "bye": r"\b(adios|hasta luego|nos vemos|bye|goodbye|feliz (dia|tarde|noche))\b",
}
_FILLER = set(
    [
        "hola",
        "buenas",
        "buenos",
        "dias",
        "tardes",
        "noches",
        "buen",
        "dia",
        "saludos",
        "hi",
        "hello",
        "hey",
        "good",
        "morning",
        "afternoon",
        "evening",
        "gracias",
        "muchas",
        "mil",
        "muy",
        "amable",
        "thanks",
        "thank",
        "you",
        "de",
        "acuerdo",
        "ok",
        "okay",
        "okey",
        "listo",
        "perfecto",
        "entendido",
        "excelente",
        "dale",
        "esta",
        "bien",
        "vale",
        "sale",
        "great",
        "perfect",
        "got",
        "it",
        "adios",
        "hasta",
        "luego",
        "nos",
        "vemos",
        "bye",
        "goodbye",
        "feliz",
        "noche",
        "tarde",
        "pues",
        "si",
        "no",
        "jaja",
        "jeje",
        "por",
        "favor",
        "usted",
        "ustedes",
        "a",
        "y",
        "que",
        "tal",
        "como",
        "estan",
        "esta",
        "todo",
        "lot",
        "so",
        "much",
        "very",
    ]
)

_PROTOTYPES: dict[Intent, list[str]] = {
    Intent.INQUIRY: [
        "a que hora abren y cierran",
        "donde estan ubicados",
        "aceptan pago con tarjeta",
        "hacen envios a domicilio",
        "que servicios ofrecen",
        "que necesito llevar",
        "trabajan los fines de semana",
        "what are your opening hours",
        "do you take credit cards",
        "tienen parqueo",
        "atienden niños",
        "que incluye el servicio",
    ],
    Intent.QUOTE: [
        "cuanto cuesta",
        "que precio tiene",
        "me puede cotizar",
        "cuanto me sale todo",
        "how much does it cost",
        "necesito un presupuesto",
        "cuanto dinero es",
        "en cuanto me dejan",
        "cuanto vale",
    ],
    Intent.BOOKING: [
        "quiero agendar una cita",
        "necesito reservar para mañana",
        "tienen espacio el viernes",
        "quiero una mesa para cuatro",
        "can i book an appointment",
        "me pueden atender hoy",
        "quiero sacar cita",
        "apartar un turno",
    ],
    Intent.COMPLAINT: [
        "quiero poner un reclamo",
        "mi pedido llego mal",
        "pesimo servicio",
        "me cobraron de mas quiero mi dinero",
        "nadie me responde llevo horas esperando",
        "i want a refund",
        "quiero hablar con el gerente",
        "esto es una estafa",
    ],
}


@lru_cache(maxsize=1)
def _prototype_index():
    embedder = LocalTfidfEmbedder()
    texts = [t for group in _PROTOTYPES.values() for t in group]
    embedder.fit(texts)
    vectors = [(intent, embedder.embed(t)) for intent, group in _PROTOTYPES.items() for t in group]
    return embedder, vectors


def smalltalk_kind(canon: str) -> str | None:
    tokens = tokenize(canon)
    if not tokens:
        return "empty"
    if any(t not in _FILLER for t in tokens):
        return None
    for kind in ("thanks", "bye", "ack", "greeting"):
        if re.search(_SMALLTALK[kind], canon):
            return kind
    return "ack"


def classify_intent(canon: str, previous_intent: str | None = None, has_slots: bool = False) -> IntentResult:
    """Score every intent; confidence reflects both evidence strength and the margin to the runner-up."""
    kind = smalltalk_kind(canon)
    if kind:
        if kind in ("ack", "empty") and previous_intent == Intent.BOOKING and has_slots:
            return IntentResult(
                intent=Intent.BOOKING, confidence=0.7, signals=["follow-up:booking"], source="context"
            )
        return IntentResult(
            intent=Intent.OTHER, confidence=0.3 if kind == "empty" else 0.92, signals=[f"smalltalk:{kind}"]
        )

    scores: dict[Intent, float] = dict.fromkeys(_COMPILED, 0.0)
    signals: list[str] = []
    for intent, rules in _COMPILED.items():
        for pattern, weight in rules:
            match = pattern.search(canon)
            if match:
                scores[intent] += weight
                signals.append(f"{intent.value}:{match.group(0)}")
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (top, top_score), (_second, second_score) = ranked[0], ranked[1]
    public_scores = {k.value: round(v, 2) for k, v in scores.items()}

    if top_score > 0:
        confidence = (top_score + 0.5) / (top_score + second_score + 1.0)
        return IntentResult(
            intent=top, confidence=round(min(confidence, 0.97), 2), scores=public_scores, signals=signals
        )

    # Follow-up turn that only carries slot values ("mañana a las 10") inherits the booking intent.
    if has_slots and previous_intent == Intent.BOOKING:
        return IntentResult(
            intent=Intent.BOOKING, confidence=0.75, signals=["follow-up:booking"], source="context"
        )

    embedder, vectors = _prototype_index()
    qv = embedder.embed(canon)
    best_intent, best_sim = Intent.OTHER, 0.0
    for intent, vec in vectors:
        sim = cosine(qv, vec)
        if sim > best_sim:
            best_intent, best_sim = intent, sim
    if best_sim >= 0.3:
        return IntentResult(
            intent=best_intent,
            confidence=round(min(0.3 + 0.6 * best_sim, 0.7), 2),
            scores=public_scores,
            signals=[f"prototype:{best_sim:.2f}"],
            source="embeddings",
        )
    return IntentResult(intent=Intent.OTHER, confidence=0.3, scores=public_scores, signals=["no-evidence"])


# --------------------------------------------------------------------------------------
# Entities
# --------------------------------------------------------------------------------------
_NUM_WORDS = {
    "un": 1,
    "una": 1,
    "uno": 1,
    "dos": 2,
    "tres": 3,
    "cuatro": 4,
    "cinco": 5,
    "seis": 6,
    "siete": 7,
    "ocho": 8,
    "nueve": 9,
    "diez": 10,
    "once": 11,
    "doce": 12,
    "quince": 15,
    "veinte": 20,
    "docena": 12,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "ten": 10,
    "dozen": 12,
}
_WEEKDAYS = {
    "lunes": 0,
    "martes": 1,
    "miercoles": 2,
    "jueves": 3,
    "viernes": 4,
    "sabado": 5,
    "domingo": 6,
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}
_MONTHS = {
    m: i + 1
    for i, m in enumerate(
        [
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
        ]
    )
}
_PHRASE_STOP = {
    "de",
    "del",
    "la",
    "el",
    "con",
    "para",
    "por",
    "en",
    "a",
    "mi",
    "mis",
    "su",
    "tu",
    "los",
    "las",
    "the",
    "my",
    "un",
    "una",
    "an",
}


def _phrase_tokens(text: str) -> list[str]:
    return [t for t in tokenize(light_normalize(text)) if t not in _PHRASE_STOP]


def extract_items(tokens: list[str], tenant: TenantConfig) -> list[dict]:
    """Longest-match catalog lookup with fuzzy tokens; returns [{sku, name, qty}]."""
    toks = [t for t in tokens if t not in _PHRASE_STOP]
    candidates: list[tuple[int, int, str]] = []  # (length, start, sku)
    for item in tenant.catalog:
        for phrase in [item.name, *item.aliases]:
            p = _phrase_tokens(phrase)
            start = find_phrase(toks, p)
            if start >= 0:
                candidates.append((len(p), start, item.sku))
    taken: set[int] = set()
    found: list[tuple[int, str]] = []
    for length, start, sku in sorted(candidates, key=lambda c: (-c[0], c[1])):
        span = set(range(start, start + length))
        if span & taken or any(s == sku for _, s in found):
            continue
        taken |= span
        found.append((start, sku))

    def number_at(idx: int) -> int | None:
        tok = toks[idx]
        if idx in taken or idx in used:
            return None
        if tok.isdigit():
            return int(tok) if 0 < int(tok) <= 500 else None
        if tok in ("docena", "dozen"):
            if idx > 0 and toks[idx - 1] == "media":
                return 6
            if idx > 0 and toks[idx - 1] in _NUM_WORDS:
                return 12 * _NUM_WORDS[toks[idx - 1]]
        return _NUM_WORDS.get(tok)

    used: set[int] = set()
    quantities: dict[str, int | None] = {}
    ordered = sorted(found)
    for start, sku in ordered:  # quantity right before the item: "dos baleadas"
        quantities[sku] = None
        for idx in range(start - 1, max(-1, start - 4), -1):
            if idx in taken:
                break
            value = number_at(idx)
            if value is not None:
                quantities[sku] = value
                used.add(idx)
                break
    for pos, (start, sku) in enumerate(ordered):  # ...or right after it: "baleadas con todo, quiero 3"
        if quantities[sku] is not None:
            continue
        end = start + max(length for length, s, k in candidates if s == start and k == sku)
        limit = ordered[pos + 1][0] if pos + 1 < len(ordered) else len(toks)
        for idx in range(end, min(limit, end + 4)):
            value = number_at(idx)
            nxt = toks[idx + 1] if idx + 1 < len(toks) else ""
            if value is not None and nxt not in ("am", "pm", "personas", "people", "lempiras"):
                quantities[sku] = value
                used.add(idx)
                break
    return [{"sku": sku, "name": tenant.item(sku).name, "qty": quantities[sku] or 1} for _, sku in ordered]


def extract_datetime(light: str, now: datetime) -> dict:
    """Parse relative/absolute dates and times from Spanish/English text. Returns {'date', 'time'} (ISO strings)."""
    text = light
    period = None
    m = re.search(r"\b(en|por|de) la (manana|tarde|noche)\b|\bin the (morning|afternoon|evening)\b", text)
    if m:
        word = m.group(2) or m.group(3)
        period = {"manana": "am", "morning": "am"}.get(word, "pm")
        text = text.replace(m.group(0), " ")
    today = now.date()
    day: date | None = None
    if re.search(r"\bpasado manana\b", text):
        day = today + timedelta(days=2)
    elif re.search(r"\b(manana|tomorrow)\b", text):
        day = today + timedelta(days=1)
    elif re.search(r"\b(hoy|today|ahorita|ahora mismo|tonight|esta noche|esta tarde)\b", text):
        day = today
    else:
        m = re.search(r"\b(\d{1,2}) de (" + "|".join(_MONTHS) + r")\b", text)
        m2 = re.search(r"\b(\d{1,2})/(\d{1,2})\b", text)
        try:
            if m:
                day = date(today.year, _MONTHS[m.group(2)], int(m.group(1)))
            elif m2:
                day = date(today.year, int(m2.group(2)), int(m2.group(1)))
            if day and day < today:
                day = day.replace(year=today.year + 1)
        except ValueError:
            day = None
        if day is None:
            for name, idx in _WEEKDAYS.items():
                if re.search(rf"\b{name}\b", text):
                    day = today + timedelta(days=(idx - today.weekday()) % 7 or 7)
                    break

    hour = minute = None
    m = (
        re.search(r"\b(\d{1,2})[:.](\d{2}) ?(am|pm|a\.m\.|p\.m\.)?", text)
        or re.search(r"\b(\d{1,2})() ?(am|pm|a\.m\.|p\.m\.)(?![a-z])", text)
        or re.search(r"\b(?:a las?|at|tipo|como a las?) (\d{1,2})()()\b", text)
    )
    if m:
        hour, minute = int(m.group(1)), int(m.group(2) or 0)
        suffix = (m.group(3) or "").replace(".", "")
        if re.search(r"\by media\b|\bhalf past\b", text):
            minute = 30
        if suffix == "pm" or (not suffix and period == "pm"):
            hour = hour + 12 if hour < 12 else hour
        elif suffix == "am" or period == "am":
            hour = 0 if hour == 12 else hour
        elif 1 <= hour <= 6:  # "a las 3" without am/pm means the afternoon in practice
            hour += 12
        if hour > 23 or minute > 59:
            hour = minute = None
    elif re.search(r"\b(mediodia|medio dia|noon)\b", text):
        hour, minute = 12, 0
    return {
        "date": day.isoformat() if day else None,
        "time": f"{hour:02d}:{minute:02d}" if hour is not None else None,
        "period": period,
    }


def extract_party_size(light: str) -> int | None:
    m = re.search(
        r"\b(?:para|for|somos|we are) (\d{1,2}|" + "|".join(_NUM_WORDS) + r")\b(?! ?(:|de la|am|pm|\d))",
        light,
    )
    if not m:
        return None
    value = m.group(1)
    return int(value) if value.isdigit() else _NUM_WORDS[value]


def detect_sensitive(tokens: list[str], tenant: TenantConfig) -> dict:
    """Match tenant-defined sensitive topics + emergency keywords (fuzzy, phrase-aware)."""
    toks = list(tokens)
    topics = []
    for topic in tenant.escalation.sensitive_topics:
        for keyword in topic.keywords:
            if find_phrase(toks, tokenize(light_normalize(keyword))) >= 0:
                topics.append(topic.name)
                break
    emergency = any(
        find_phrase(toks, tokenize(light_normalize(k))) >= 0 for k in tenant.escalation.emergency_keywords
    )
    return {"topics": topics, "emergency": emergency}


def is_booking_change(canon: str) -> bool:
    return bool(
        re.search(r"\b(cancel\w*|reprogram\w+|reagend\w+|cambiar|mover|posponer|reschedule)\b", canon)
    )


__all__ = [
    "classify_intent",
    "extract_items",
    "extract_datetime",
    "extract_party_size",
    "detect_sensitive",
    "is_booking_change",
    "smalltalk_kind",
    "stem",
    "strip_accents",
]
