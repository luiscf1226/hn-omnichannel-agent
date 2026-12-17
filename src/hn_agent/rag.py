"""Tiny local retrieval stack: sparse TF-IDF 'embeddings' over word stems + character n-grams.

No model download, no network, deterministic — good enough for a per-tenant knowledge base of
tens to hundreds of chunks.  `Embedder` is the seam where a real embedding model plugs in.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .tenants import TenantConfig
from .text import EN_STOP, ES_STOP, light_normalize, stem, tokenize, translate_query_terms

SparseVector = dict[str, float]
_STOP = (
    ES_STOP | (EN_STOP - {"price", "cost", "open", "close", "hours", "appointment", "book", "order"})
) - {"precio", "cuesta", "donde"}


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> None: ...
    def embed(self, text: str) -> SparseVector: ...


def _features(text: str) -> Counter:
    tokens = [
        t for t in translate_query_terms(tokenize(light_normalize(text))) if t not in _STOP and len(t) > 1
    ]
    feats: Counter = Counter()
    for tok in tokens:
        feats["w:" + stem(tok)] += 1.0
        if len(tok) >= 5:  # character n-grams give typo tolerance
            padded = f"^{tok}$"
            for i in range(len(padded) - 3):
                feats["c:" + padded[i : i + 4]] += 0.25
    return feats


class LocalTfidfEmbedder:
    def __init__(self) -> None:
        self.idf: dict[str, float] = {}
        self.default_idf = 1.0

    def fit(self, texts: list[str]) -> None:
        df: Counter = Counter()
        for text in texts:
            df.update(set(_features(text)))
        n = max(len(texts), 1)
        self.idf = {f: math.log((1 + n) / (1 + c)) + 1.0 for f, c in df.items()}
        self.default_idf = math.log(1 + n) + 1.0

    def embed(self, text: str) -> SparseVector:
        vec = {f: math.sqrt(c) * self.idf.get(f, self.default_idf) for f, c in _features(text).items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {f: v / norm for f, v in vec.items()}


def cosine(a: SparseVector, b: SparseVector) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(f, 0.0) for f, v in a.items())


@dataclass
class Chunk:
    source_id: str  # e.g. faq:horario, doc:politicas.md#cancelaciones, catalog:consulta-general
    title: str
    text: str  # what gets indexed (question + paraphrases + answer)
    answer: str  # what may be quoted back to the customer
    answer_en: str | None = None

    def answer_for(self, lang: str) -> str:
        return self.answer_en if lang == "en" and self.answer_en else self.answer


@dataclass
class Hit:
    chunk: Chunk
    score: float


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", light_normalize(text)).strip("-")


def format_price(amount: float) -> str:
    return f"L {amount:,.2f}"


def build_chunks(tenant: TenantConfig) -> list[Chunk]:
    chunks = [
        Chunk(
            "config:hours",
            "Horario de atención",
            "horario horarios abren cierran hora atienden abierto "
            "atencion dias " + tenant.hours_summary("es"),
            f"Nuestro horario de atención es: {tenant.hours_summary('es')}.",
            f"Our opening hours are: {tenant.hours_summary('en')}.",
        ),
        Chunk(
            "config:location",
            "Ubicación",
            f"ubicacion direccion donde quedan estan ubicados como llegar local "
            f"sucursal {tenant.address} {tenant.city}",
            f"Estamos ubicados en {tenant.address}, {tenant.city}.",
            f"We are located at {tenant.address}, {tenant.city}.",
        ),
    ]
    for faq in tenant.faqs:
        chunks.append(
            Chunk(f"faq:{faq.id}", faq.q, " ".join([faq.q, faq.q, *faq.alt, faq.a]), faq.a, faq.a_en)
        )
    for item in tenant.catalog:
        answer = f"{item.name}: {format_price(item.price_hnl)} por {item.unit}."
        if item.description:
            answer += f" {item.description}"
        chunks.append(
            Chunk(
                f"catalog:{item.sku}",
                item.name,
                " ".join([item.name, item.name, *item.aliases, item.category, item.description]),
                answer,
                f"{item.name}: {format_price(item.price_hnl)} per {item.unit}.",
            )
        )
    for doc in tenant.knowledge_docs:
        path = tenant.base_dir / doc
        name = path.name
        title, body = name, []
        sections: list[tuple[str, str]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                if body:
                    sections.append((title, "\n".join(body).strip()))
                title, body = line[3:].strip(), []
            elif not line.startswith("# "):
                body.append(line)
        if body:
            sections.append((title, "\n".join(body).strip()))
        for sec_title, sec_body in sections:
            if sec_body:
                answer = re.sub(r"\s+", " ", sec_body)
                chunks.append(
                    Chunk(
                        f"doc:{name}#{_slug(sec_title)}",
                        sec_title,
                        f"{sec_title} {sec_title} {answer}",
                        answer,
                    )
                )
    return chunks


class KnowledgeBase:
    """Per-tenant index.  Retrieval is scoped to one tenant by construction (no cross-tenant leak)."""

    def __init__(self, tenant: TenantConfig, embedder: Embedder | None = None):
        self.tenant_id = tenant.id
        self.chunks = build_chunks(tenant)
        self.embedder = embedder or LocalTfidfEmbedder()
        self.embedder.fit([c.text for c in self.chunks])
        self._vectors = [self.embedder.embed(c.text) for c in self.chunks]
        self.by_id = {c.source_id: c for c in self.chunks}

    def search(
        self, query: str, k: int = 3, min_score: float = 0.0, catalog_weight: float = 1.0
    ) -> list[Hit]:
        """Top-k chunks by cosine similarity. `catalog_weight` < 1 demotes price-list entries for
        non-price questions so policies/FAQs win ties against the catalog."""
        qv = self.embedder.embed(query)

        def weight(chunk: Chunk) -> float:
            return catalog_weight if chunk.source_id.startswith("catalog:") else 1.0

        scored = sorted(
            (
                Hit(chunk, round(cosine(qv, vec) * weight(chunk), 4))
                for chunk, vec in zip(self.chunks, self._vectors, strict=True)
            ),
            key=lambda h: h.score,
            reverse=True,
        )
        return [h for h in scored[:k] if h.score >= min_score]
