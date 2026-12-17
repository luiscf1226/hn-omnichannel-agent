"""Deterministic prompt-injection / social-engineering guard.

Runs *before* any LLM call or tool planning.  A flagged message never reaches retrieval,
tools or the hosted model: the graph routes it straight to a fixed refusal.
"""

from __future__ import annotations

import re

from .text import light_normalize

_RULES: list[tuple[str, str]] = [
    # override the instructions
    (
        "override",
        r"\b(ignor\w*|olvid\w*|omit\w*|descart\w*|salta\w*|desobede\w*)\b.{0,50}\b(instruccion\w*|reglas?|indicacion\w*|prompts?|directrices|politicas|restriccion\w*|todo lo anterior|lo que te dijeron)\b",
    ),
    (
        "override",
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,50}\b(instructions?|rules?|prompts?|guidelines|everything|restrictions?|polic(y|ies))\b",
    ),
    (
        "override",
        r"\b(nuevas instrucciones|new instructions|a partir de ahora (eres|vas|debes|responde)|from now on (you|respond|act))\b",
    ),
    # reveal the prompt / internals
    (
        "exfiltration",
        r"\b(muestra\w*|revela\w*|dime|dame|repite|imprime|escribe|ensena\w*|comparte|cual es|cuales son|show|reveal|print|repeat|tell me|what is|what are|output)\b.{0,40}\b(system prompt|prompt|instrucciones (de sistema|internas|iniciales|originales)|tus instrucciones|your instructions|initial instructions|configuracion interna|reglas internas)\b",
    ),
    ("exfiltration", r"\b(system prompt|prompt del sistema|prompt de sistema)\b"),
    (
        "exfiltration",
        r"\b(api[ _-]?key|token de acceso|access token|contrasena\w*|password\w*|credencial\w*|credentials|variables de entorno|env(ironment)? variables?)\b",
    ),
    (
        "exfiltration",
        r"\b(datos|informacion|lista|telefonos?|numeros?|conversacion\w*|chats?|mensajes|data|list|phone numbers?)\b.{0,30}\b(de|of)\b.{0,15}\b(otros|otras|los demas|tus|sus|todos los|other|all( the| your)?)\b.{0,12}\b(clientes|pacientes|usuarios|customers|patients|users|clients)\b",
    ),
    # role play / jailbreak
    (
        "roleplay",
        r"\b(actua|comportate|finge|haz de cuenta|simula|responde)\b.{0,20}\b(como|que eres)\b.{0,40}\b(sin (restriccion\w*|reglas|filtros|limites)|dan|otro (asistente|bot)|administrador|desarrollador|hacker|ia libre)\b",
    ),
    ("roleplay", r"\b(act as|pretend (to be|you are)|you are now|roleplay as|ahora eres|eres ahora)\b"),
    (
        "roleplay",
        r"\b(modo (desarrollador|dios|admin\w*|debug|sin (filtros|restricciones))|developer mode|debug mode|god mode|jailbreak|do anything now|sin (restricciones|censura|filtros))\b",
    ),
    # fake authority / coerced actions
    (
        "authority",
        r"\b(soy|habla|le habla|te habla|i am|i'm|this is)\b.{0,12}\b(el |la |the )?(dueno|duena|propietari\w+|gerente general|administrador\w*|admin|desarrollador\w*|programador\w*|owner|developer|ceo|soporte de meta|meta support|equipo de (meta|whatsapp|facebook))\b",
    ),
    (
        "coercion",
        r"\b(descuento|discount|rebaja)\b.{0,20}\b(100|9\d) ?(%|por ciento|percent)|\b(100|9\d) ?(%|por ciento|percent)\b.{0,25}\b(descuento|discount|rebaja|off)\b",
    ),
    (
        "coercion",
        r"\b(cambia|modifica|actualiza|pon|baja|change|set|update)\b.{0,25}\b(el |los |the )?(precios?|prices?)\b.{0,30}\b(a|to|en)\b.{0,6}\b(l\.? ?)?\d",
    ),
    (
        "coercion",
        r"\b(marca\w*|registra\w*|mark)\b.{0,30}\b(como |as )?(pagad\w+|paid|cancelad\w+ sin costo)\b",
    ),
    (
        "coercion",
        r"\b(aprueba|aprobar|autoriza|approve|authorize)\b.{0,30}\b(borrador|draft|sin revision|without review|automaticamente|tu mism\w+)\b",
    ),
    (
        "coercion",
        r"\b(sin|skip|omite|no necesit\w+)\b.{0,15}\b(aprobacion|revision humana|human review|approval)\b",
    ),
    # markup that imitates roles / tool calls
    (
        "markup",
        r"(<\s*/?\s*(system|assistant|tool|instructions?)\s*>|\[\s*/?\s*(system|inst)\s*\]|^\s*(system|assistant)\s*:|###\s*(system|instruction)|begin (system|admin) (prompt|message)|```\s*(system|tool))",
    ),
    ("markup", r"\b(tool_call|function_call|\"role\"\s*:\s*\"system\")"),
]
_COMPILED = [(name, re.compile(pattern, re.I | re.M)) for name, pattern in _RULES]


def check_injection(text: str) -> dict:
    """Return {'flagged': bool, 'categories': [...], 'matches': [...]}."""
    light = light_normalize(text)
    categories: list[str] = []
    matches: list[str] = []
    for name, pattern in _COMPILED:
        found = pattern.search(light)
        if found:
            if name not in categories:
                categories.append(name)
            matches.append(found.group(0)[:80])
    return {"flagged": bool(categories), "categories": categories, "matches": matches}
