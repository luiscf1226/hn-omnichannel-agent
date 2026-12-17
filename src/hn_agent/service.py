"""AgentService: the single entry point used by the webhook, the simulator, the evals and the tests."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from datetime import datetime

from langgraph.types import Command

from .channels.outbound import DemoOutbound, MetaLiveOutbound, OutboundAdapter
from .graph import Deps, build_graph
from .llm import LLMProvider, build_llm
from .models import InboundMessage, ReviewDecision, TurnResult
from .persistence import build_checkpointer
from .rag import KnowledgeBase
from .settings import Settings
from .store import AppStore
from .tenants import TenantRegistry


class ReviewNotPending(Exception):
    pass


class AgentService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm: LLMProvider | None = None,
        outbound: OutboundAdapter | None = None,
    ):
        self.settings = settings or Settings.from_env()
        self.registry = TenantRegistry.from_dir(self.settings.tenants_dir)
        in_memory = self.settings.checkpointer == "memory"
        self.store = AppStore(":memory:" if in_memory else self.settings.data_dir / "app.sqlite")
        self.checkpointer, self._close_checkpointer = build_checkpointer(self.settings)
        self.llm = llm or build_llm(self.settings)
        if outbound is None:
            outbound = (
                DemoOutbound(self.store, self.settings.meta_graph_version)
                if self.settings.is_demo
                else MetaLiveOutbound()
            )
        self.kbs = {t.id: KnowledgeBase(t) for t in self.registry.all()}
        self.graph = build_graph(
            Deps(self.registry, self.kbs, self.store, self.llm, outbound), self.checkpointer
        )
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    def close(self) -> None:
        self._close_checkpointer()
        self.store.close()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _result(self, thread_id: str, started: float) -> TurnResult:
        snapshot = self.graph.get_state(self._config(thread_id))
        v = snapshot.values
        pending = bool(snapshot.next)
        return TurnResult(
            thread_id=thread_id,
            status="pending_review" if pending else v.get("status", "sent"),
            intent=v.get("intent"),
            confidence=v.get("confidence", 0.0),
            language=v.get("language", {}).get("language", "es"),
            slang=v.get("normalized", {}).get("slang", []),
            guard=v.get("guard", {}),
            route=v.get("route", ""),
            within_hours=v.get("within_hours", True),
            sensitive=[
                *v.get("sensitive", {}).get("topics", []),
                *(["emergency"] if v.get("sensitive", {}).get("emergency") else []),
            ],
            citations=v.get("citations", []),
            tool_calls=v.get("tool_calls", []),
            draft=v.get("draft", ""),
            final_reply=None if pending else v.get("final_reply"),
            review_id=v.get("review_id"),
            review_reasons=v.get("review_reasons", []),
            grounding={**v.get("grounding", {}), **v.get("draft_meta", {})},
            outbound=v.get("outbound", []),
            trace=v.get("trace", []),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    def is_pending(self, thread_id: str) -> bool:
        return bool(self.graph.get_state(self._config(thread_id)).next)

    # ------------------------------------------------------------------ API
    def handle(self, inbound: InboundMessage, now: datetime | None = None) -> TurnResult:
        """Run one customer message through the graph (until it finishes or pauses at interrupt())."""
        started = time.perf_counter()
        tenant = self.registry.get(inbound.tenant_id)
        thread_id = inbound.thread_id
        if not self.store.mark_processed(f"{inbound.tenant_id}:{inbound.message_id}"):
            return TurnResult(thread_id=thread_id, status="duplicate")
        now = now or datetime.now(tenant.tz)
        now = now if now.tzinfo else now.replace(tzinfo=tenant.tz)
        config = self._config(thread_id)
        with self._locks[thread_id]:
            snapshot = self.graph.get_state(config)
            if snapshot.next:  # a newer message supersedes a draft that is still waiting for a human
                review_id = snapshot.values.get("review_id")
                self.graph.invoke(
                    Command(resume={"action": "reject", "reviewer": "system", "note": "superseded"}), config
                )
                if review_id:
                    self.store.close_review(review_id, "superseded", None, "system")
            self.graph.invoke(
                {"tenant_id": tenant.id, "inbound": inbound.model_dump(mode="json"), "now": now.isoformat()},
                config,
            )
            return self._result(thread_id, started)

    def decide(self, review_id: str, decision: ReviewDecision) -> TurnResult:
        """Resume a paused thread with the human's decision (approve / edit / reject)."""
        started = time.perf_counter()
        review = self.store.get_review(review_id)
        if review is None:
            raise KeyError(review_id)
        thread_id = review["thread_id"]
        config = self._config(thread_id)
        with self._locks[thread_id]:
            snapshot = self.graph.get_state(config)
            if (
                review["status"] != "pending"
                or not snapshot.next
                or snapshot.values.get("review_id") != review_id
            ):
                raise ReviewNotPending(review_id)
            if decision.action == "edit" and not (decision.text or "").strip():
                raise ValueError("edit requires a non-empty text")
            self.graph.invoke(Command(resume=decision.model_dump()), config)
            result = self._result(thread_id, started)
            status = {"approve": "approved", "edit": "edited", "reject": "rejected"}[decision.action]
            self.store.close_review(review_id, status, result.final_reply, decision.reviewer)
            return result

    def pending_reviews(self, tenant_id: str | None = None) -> list[dict]:
        return self.store.reviews("pending", tenant_id)

    def thread_history(self, thread_id: str) -> list[dict]:
        return self.graph.get_state(self._config(thread_id)).values.get("history", [])
