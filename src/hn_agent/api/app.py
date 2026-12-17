"""FastAPI app: unified Meta webhook + local simulator API + static demo UI."""

from __future__ import annotations

import hmac
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from ..channels.meta import parse_webhook, verify_signature
from ..models import Channel, InboundMessage, ReviewDecision, TurnResult
from ..service import AgentService, ReviewNotPending
from ..settings import Settings

log = logging.getLogger("hn_agent.api")
STATIC = Path(__file__).parent / "static"


class SimulateRequest(BaseModel):
    tenant_id: str
    channel: Channel = Channel.WHATSAPP
    user_id: str = Field(default="demo-user", min_length=1, max_length=64)
    text: str = Field(max_length=4000)
    now: datetime | None = Field(
        default=None, description="Simulated local time (to demo after-hours behaviour)"
    )


def create_app(settings: Settings | None = None, service: AgentService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or AgentService(settings)
        yield
        if service is None:
            app.state.service.close()

    app = FastAPI(title="hn-omnichannel-agent", version="0.1.0", lifespan=lifespan)

    def svc() -> AgentService:
        return app.state.service

    # ------------------------------------------------------------------ Meta webhook
    @app.get("/webhook", response_class=PlainTextResponse)
    def verify_webhook(
        mode: str = Query(default="", alias="hub.mode"),
        token: str = Query(default="", alias="hub.verify_token"),
        challenge: str = Query(default="", alias="hub.challenge"),
    ) -> str:
        expected = svc().settings.meta_verify_token
        if mode == "subscribe" and hmac.compare_digest(token.encode(), expected.encode()):
            return challenge
        raise HTTPException(status_code=403, detail="verification failed")

    @app.post("/webhook")
    async def receive_webhook(request: Request, background: BackgroundTasks) -> dict:
        body = await request.body()
        if not verify_signature(
            body, request.headers.get("X-Hub-Signature-256"), svc().settings.meta_app_secret
        ):
            raise HTTPException(status_code=401, detail="invalid signature")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="invalid JSON") from None
        messages, skipped = parse_webhook(payload, svc().registry)
        # Meta expects a fast 200; the graph runs after the response is sent.
        for message in messages:
            background.add_task(_process, svc(), message)
        return {"status": "accepted", "received": len(messages), "skipped": skipped}

    # ------------------------------------------------------------------ simulator API
    @app.get("/healthz")
    def healthz() -> dict:
        s = svc().settings
        return {"ok": True, "llm": svc().llm.name, "checkpointer": s.checkpointer, "env": s.app_env}

    @app.get("/api/tenants")
    def tenants() -> list[dict]:
        return [
            {
                "id": t.id,
                "name": t.name,
                "vertical": t.vertical,
                "city": t.city,
                "persona": t.tone.persona,
                "hours": t.hours_summary("es"),
                "catalog": [{"name": i.name, "price_hnl": i.price_hnl} for i in t.catalog],
            }
            for t in svc().registry.all()
        ]

    @app.post("/api/simulate")
    def simulate(req: SimulateRequest) -> TurnResult:
        try:
            svc().registry.get(req.tenant_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="unknown tenant") from None
        message_id = f"sim-{uuid.uuid4().hex[:12]}"
        inbound = InboundMessage(
            tenant_id=req.tenant_id,
            channel=req.channel,
            user_id=req.user_id,
            text=req.text,
            message_id=message_id,
            reply_to_id=message_id if req.channel.is_comment else None,
            user_name="Cliente Demo",
        )
        return svc().handle(inbound, now=req.now)

    @app.get("/api/reviews")
    def reviews(status: str | None = "pending", tenant_id: str | None = None) -> list[dict]:
        return svc().store.reviews(status or None, tenant_id)

    @app.post("/api/reviews/{review_id}/decision")
    def decide(review_id: str, decision: ReviewDecision) -> TurnResult:
        try:
            return svc().decide(review_id, decision)
        except KeyError:
            raise HTTPException(status_code=404, detail="unknown review") from None
        except ReviewNotPending:
            raise HTTPException(status_code=409, detail="review is no longer pending") from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.get("/api/outbox")
    def outbox(limit: int = Query(default=30, le=200), thread_id: str | None = None) -> list[dict]:
        return svc().store.outbox(limit, thread_id)

    @app.get("/api/threads/{thread_id}/history")
    def history(thread_id: str) -> list[dict]:
        return svc().thread_history(thread_id)

    @app.get("/api/appointments")
    def appointments(tenant_id: str | None = None) -> list[dict]:
        return svc().store.appointments(tenant_id)

    @app.get("/api/tickets")
    def tickets(tenant_id: str | None = None) -> list[dict]:
        return svc().store.tickets(tenant_id)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


def _process(service: AgentService, message: InboundMessage) -> None:
    try:
        result = service.handle(message)
        log.info("processed %s → %s (%s)", message.message_id, result.status, result.intent)
    except Exception:  # never let one bad message poison the worker
        log.exception("failed to process %s", message.message_id)


app = create_app()
