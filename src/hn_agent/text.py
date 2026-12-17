"""Text utilities: normalisation, Honduran slang, chat-speak, phonetic typo repair, language id.

Everything here is deterministic and dependency-free so the offline mode behaves identically
in tests, evals and the demo.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def light_normalize(text: str) -> str:
    """Lowercase + accent-strip + collapse elongations; punctuation is preserved (for dates/times)."""
    text = strip_accents(unicodedata.normalize("NFKC", text)).lower()
    text = re.sub(r"(.)\1{2,}", r"\1", text)  # "holaaaa" -> "hola"
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9ñ]+", text)


def stem(token: str) -> str:
    """Tiny plural stripper — enough to match 'baleadas' with 'baleada'."""
    if len(token) > 4 and token.endswith("es") and token[-3] in "rlndzsjy":  # flores, panes, meses
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def phonetic_key(token: str) -> str:
    """Collapse the spelling confusions that dominate informal Spanish (s/c/z, b/v, h, k/qu, ll/y)."""
    t = token
    t = t.replace("qu", "k").replace("ch", "#")
    t = t.replace("h", "").replace("#", "ch")
    t = re.sub(r"c(?=[ei])", "s", t)
    t = t.replace("c", "k").replace("z", "s").replace("v", "b").replace("ll", "y").replace("x", "s")
    t = re.sub(r"g(?=[ei])", "j", t)
    return re.sub(r"(.)\1+", r"\1", t)


def within_one_edit(a: str, b: str) -> bool:
    """True if Damerau-Levenshtein distance <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        return (
            len(diff) == 2
            and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]]
            and a[diff[1]] == b[diff[0]]
        )
    if la > lb:
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1 :]


def fuzzy_eq(a: str, b: str) -> bool:
    sa, sb = stem(a), stem(b)
    if sa == sb:
        return True
    if a.isdigit() or b.isdigit():
        return False
    if len(sa) >= 4 and phonetic_key(sa) == phonetic_key(sb):
        return True
    return min(len(sa), len(sb)) >= 5 and within_one_edit(sa, sb)


def find_phrase(tokens: list[str], phrase: list[str], *, fuzzy: bool = True) -> int:
    """Index of the first occurrence of `phrase` in `tokens` (token-wise, optionally fuzzy) or -1."""
    n = len(phrase)
    if not n:
        return -1
    eq = fuzzy_eq if fuzzy else (lambda x, y: stem(x) == stem(y))
    for i in range(len(tokens) - n + 1):
        if all(eq(tokens[i + j], phrase[j]) for j in range(n)):
            return i
    return -1


# --------------------------------------------------------------------------------------
# Honduran slang + chat-speak.  value = (canonical replacement, gloss shown in the UI)
# --------------------------------------------------------------------------------------
SLANG_PHRASES: dict[str, tuple[str, str]] = {
    "va pues": ("de acuerdo", "ok / de acuerdo"),
    "vaya pues": ("de acuerdo", "ok / de acuerdo"),
    "a como": ("cuanto cuesta", "¿a qué precio?"),
    "que onda": ("hola", "saludo informal"),
    "que pedos": ("hola", "saludo informal"),
    "pura paja": ("mentira", "mentira / engaño"),
    "ando hule": ("no tengo dinero", "sin dinero"),
    "que nitido": ("excelente", "qué bien"),
    "al chilazo": ("rapido", "rápido / de inmediato"),
    "de un solo": ("rapido", "de inmediato"),
}
SLANG_WORDS: dict[str, tuple[str, str]] = {
    "pisto": ("dinero", "dinero"),
    "varas": ("lempiras", "lempiras / dinero"),
    "lucas": ("lempiras", "lempiras / dinero"),
    "cipote": ("niño", "niño"),
    "cipota": ("niña", "niña"),
    "cipotes": ("niños", "niños"),
    "cipotas": ("niñas", "niñas"),
    "guiro": ("niño", "niño"),
    "guirro": ("niño", "niño"),
    "maje": ("", "vocativo informal (amigo)"),
    "majes": ("", "vocativo informal (amigos)"),
    "chele": ("", "vocativo: persona de tez clara"),
    "chela": ("", "vocativo: persona de tez clara"),
    "alero": ("", "amigo"),
    "cheque": ("de acuerdo", "ok / todo bien"),
    "macizo": ("excelente", "excelente"),
    "pijudo": ("excelente", "excelente"),
    "chamba": ("trabajo", "trabajo"),
    "chambear": ("trabajar", "trabajar"),
    "paja": ("mentira", "mentira"),
    "pajas": ("mentiras", "mentiras"),
    "chunche": ("cosa", "cosa / objeto"),
    "chunches": ("cosas", "cosas"),
    "pulperia": ("tienda", "tienda de barrio"),
    "trucha": ("tienda", "tienda de barrio"),
    "birria": ("cerveza", "cerveza"),
    "fresco": ("refresco", "bebida / refresco"),
    "frescos": ("refrescos", "bebidas / refrescos"),
    "jalon": ("transporte", "aventón"),
    "yuca": ("dificil", "difícil"),
    "catracho": ("hondureño", "hondureño"),
    "catracha": ("hondureña", "hondureña"),
    "fijese": ("", "muletilla"),
    "fijate": ("", "muletilla"),
    "mire": ("", "muletilla"),
    "vos": ("", "voseo"),
    "arrecho": ("molesto", "enojado"),
    "encachimbado": ("molesto", "muy enojado"),
    "encachimbada": ("molesta", "muy enojada"),
}
CHAT_SPEAK: dict[str, str] = {
    "q": "que",
    "k": "que",
    "ke": "que",
    "xq": "porque",
    "pq": "porque",
    "porq": "porque",
    "x": "por",
    "xfa": "por favor",
    "porfa": "por favor",
    "porfis": "por favor",
    "pls": "por favor",
    "tmb": "tambien",
    "tb": "tambien",
    "d": "de",
    "pa": "para",
    "pal": "para el",
    "pala": "para la",
    "bn": "bien",
    "grax": "gracias",
    "msj": "mensaje",
    "kiero": "quiero",
    "qiero": "quiero",
    "cto": "cuanto",
    "qnto": "cuanto",
    "kuanto": "cuanto",
    "cuant": "cuanto",
    "tons": "entonces",
    "ps": "pues",
    "pue": "pues",
    "ud": "usted",
    "uds": "ustedes",
    "tenes": "tienes",
    "queres": "quieres",
    "podes": "puedes",
    "sabes": "sabes",
    "aki": "aqui",
    "ay": "hay",
    "info": "informacion",
    "num": "numero",
    "tel": "telefono",
    "lps": "lempiras",
    "lemps": "lempiras",
    "hnl": "lempiras",
    "bdias": "buenos dias",
    "finde": "fin de semana",
}

# Words the typo-repair step may map a misspelling onto (domain keywords only).
REPAIR_VOCAB = [
    "cita",
    "citas",
    "agendar",
    "reservar",
    "reserva",
    "reservacion",
    "consulta",
    "precio",
    "precios",
    "costo",
    "cuesta",
    "cuestan",
    "cuanto",
    "cotizacion",
    "cotizar",
    "presupuesto",
    "horario",
    "horarios",
    "reclamo",
    "queja",
    "devolucion",
    "reembolso",
    "direccion",
    "ubicacion",
    "disponibilidad",
    "disponible",
    "servicio",
    "servicios",
    "pedido",
    "entrega",
    "domicilio",
    "tarjeta",
    "transferencia",
    "garantia",
    "informacion",
    "quiero",
    "necesito",
    "hacer",
    "hacen",
    "hola",
    "gracias",
    "mañana",
    "pesimo",
    "appointment",
    "price",
    "schedule",
    "abren",
    "cierran",
    "atienden",
    "mesa",
]
_KNOWN = {
    "casa",
    "cosa",
    "pasa",
    "paso",
    "esta",
    "este",
    "cada",
    "caso",
    "cine",
    "mesa",
    "mes",
    "misa",
    "costa",
    "cinta",
    "hora",
    "ahora",
    "preso",
    "presa",
    "precisa",
    "hacia",
    "hacer",
    "hola",
    "ola",
    "sola",
    "queda",
    "quedo",
    "quiere",
    "abran",
    "cuenta",
    "cuento",
    "cuanta",
    "cuantas",
    "cuantos",
    "costos",
    "bola",
    "cola",
    "sito",
    "cito",
    "sitio",
}

ES_STOP = set(
    [
        "de",
        "la",
        "el",
        "en",
        "y",
        "a",
        "los",
        "las",
        "un",
        "una",
        "por",
        "con",
        "para",
        "que",
        "es",
        "no",
        "si",
        "se",
        "lo",
        "le",
        "me",
        "mi",
        "su",
        "al",
        "del",
        "como",
        "mas",
        "pero",
        "o",
        "ya",
        "muy",
        "tambien",
        "hay",
        "esta",
        "este",
        "estoy",
        "son",
        "ser",
        "tiene",
        "tienen",
        "tengo",
        "quiero",
        "puedo",
        "puede",
        "pueden",
        "donde",
        "cuando",
        "cuanto",
        "cuanta",
        "cual",
        "hola",
        "gracias",
        "buenas",
        "buenos",
        "dias",
        "tardes",
        "noches",
        "usted",
        "ustedes",
        "yo",
        "tu",
        "te",
        "nos",
        "favor",
        "manana",
        "hoy",
        "precio",
        "cuesta",
        "necesito",
        "porque",
        "sobre",
        "hasta",
        "desde",
        "ese",
        "esa",
        "eso",
        "esto",
        "ustedes",
        "hacen",
        "queria",
        "quisiera",
        "saber",
        "dinero",
        "nino",
        "nina",
        "acuerdo",
    ]
)
EN_STOP = set(
    [
        "the",
        "is",
        "are",
        "do",
        "does",
        "you",
        "your",
        "i",
        "my",
        "we",
        "our",
        "what",
        "when",
        "where",
        "how",
        "much",
        "many",
        "can",
        "could",
        "would",
        "please",
        "and",
        "or",
        "for",
        "to",
        "of",
        "in",
        "on",
        "at",
        "it",
        "this",
        "that",
        "have",
        "has",
        "need",
        "want",
        "thanks",
        "thank",
        "hello",
        "hi",
        "price",
        "cost",
        "open",
        "close",
        "hours",
        "appointment",
        "book",
        "tomorrow",
        "today",
        "with",
        "not",
        "an",
        "be",
        "there",
        "any",
        "am",
        "pm",
        "from",
        "will",
        "get",
        "about",
        "was",
        "were",
        "did",
        "they",
        "them",
        "me",
        "order",
        "morning",
        "afternoon",
    ]
)
EN_ES_GLOSSARY: dict[str, str] = {
    "price": "precio",
    "prices": "precios",
    "cost": "costo",
    "costs": "cuesta",
    "much": "cuanto",
    "hours": "horario",
    "open": "abren",
    "close": "cierran",
    "closed": "cerrado",
    "appointment": "cita",
    "book": "agendar",
    "booking": "reserva",
    "schedule": "agendar",
    "reservation": "reserva",
    "reserve": "reservar",
    "table": "mesa",
    "tomorrow": "mañana",
    "today": "hoy",
    "location": "ubicacion",
    "located": "ubicacion",
    "address": "direccion",
    "where": "donde",
    "payment": "pago",
    "pay": "pagar",
    "card": "tarjeta",
    "cards": "tarjetas",
    "cash": "efectivo",
    "delivery": "domicilio",
    "deliver": "domicilio",
    "shipping": "envio",
    "parking": "parqueo",
    "insurance": "seguro",
    "refund": "reembolso",
    "complaint": "reclamo",
    "quote": "cotizacion",
    "lawyer": "abogado",
    "doctor": "doctor",
    "children": "niños",
    "child": "niño",
    "kids": "niños",
    "consultation": "consulta",
    "cleaning": "limpieza",
    "dental": "dental",
    "trademark": "marca",
    "company": "sociedad",
    "incorporation": "constitucion",
    "taxes": "impuestos",
    "tax": "impuestos",
    "accounting": "contabilidad",
    "menu": "menu",
    "accept": "aceptan",
    "requirements": "requisitos",
    "documents": "documentos",
    "cancel": "cancelar",
    "cancellation": "cancelacion",
    "policy": "politica",
    "warranty": "garantia",
    "services": "servicios",
    "lab": "laboratorio",
    "test": "examen",
    "tests": "examenes",
    "blood": "sangre",
    "fasting": "ayuno",
    "people": "personas",
    "monday": "lunes",
    "tuesday": "martes",
    "wednesday": "miercoles",
    "thursday": "jueves",
    "friday": "viernes",
    "saturday": "sabado",
    "sunday": "domingo",
}


@dataclass
class Normalized:
    raw: str
    light: str  # lowercase/accent-free, punctuation kept (dates, times, role tags)
    canon: str  # slang-expanded, typo-repaired token string used for intent + retrieval
    tokens: list[str] = field(default_factory=list)
    slang: list[dict[str, str]] = field(default_factory=list)
    repairs: list[dict[str, str]] = field(default_factory=list)


def _repair(token: str, vocab: list[str], known: set[str]) -> str | None:
    if token in known or len(token) < 4 or token.isdigit():
        return None
    key = phonetic_key(token)
    for word in vocab:
        if phonetic_key(word) == key:
            return word
    if len(token) >= 5:
        for word in vocab:
            if len(word) >= 5 and within_one_edit(token, word):
                return word
    return None


def normalize(text: str, extra_vocab: list[str] | None = None) -> Normalized:
    light = light_normalize(text)
    work = " " + " ".join(tokenize(light)) + " "
    slang: list[dict[str, str]] = []
    for phrase, (canonical, gloss) in SLANG_PHRASES.items():
        if f" {phrase} " in work:
            work = work.replace(f" {phrase} ", f" {canonical} ")
            slang.append({"term": phrase, "meaning": gloss})
    extra = [strip_accents(w.lower()) for w in (extra_vocab or [])]
    vocab = [strip_accents(w) for w in REPAIR_VOCAB] + extra
    known = set(vocab) | ES_STOP | EN_STOP | _KNOWN | set(SLANG_WORDS) | set(CHAT_SPEAK) | set(EN_ES_GLOSSARY)
    out: list[str] = []
    repairs: list[dict[str, str]] = []
    for tok in work.split():
        if tok in SLANG_WORDS:
            canonical, gloss = SLANG_WORDS[tok]
            slang.append({"term": tok, "meaning": gloss})
            out.extend(strip_accents(canonical).split())
            continue
        if tok in CHAT_SPEAK:
            out.extend(CHAT_SPEAK[tok].split())
            continue
        fixed = _repair(tok, vocab, known)
        if fixed and fixed != tok:
            repairs.append({"from": tok, "to": fixed})
            tok = fixed
        out.append(tok)
    return Normalized(raw=text, light=light, canon=" ".join(out), tokens=out, slang=slang, repairs=repairs)


def detect_language(norm: Normalized) -> dict:
    """Return {'language': es|en|mixed, 'reply_language': es|en, 'en_ratio': float}."""
    es = sum(1 for t in norm.tokens if t in ES_STOP) + len(norm.slang)
    en = sum(1 for t in norm.tokens if t in EN_STOP and t not in ES_STOP)
    total = es + en
    ratio = en / total if total else 0.0
    if total == 0 or ratio <= 0.25:
        language = "es"
    elif ratio >= 0.75:
        language = "en"
    else:
        language = "mixed"
    return {
        "language": language,
        "reply_language": "en" if language == "en" else "es",
        "en_ratio": round(ratio, 2),
    }


def translate_query_terms(tokens: list[str]) -> list[str]:
    """Append Spanish equivalents of English keywords so an EN query can hit the ES knowledge base."""
    return tokens + [strip_accents(EN_ES_GLOSSARY[t]) for t in tokens if t in EN_ES_GLOSSARY]
