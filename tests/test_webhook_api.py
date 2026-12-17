"""HTTP tests: Meta webhook (verification, signatures, all five payload shapes) and the simulator API."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from hn_agent.api.app import create_app
from hn_agent.channels.meta import parse_webhook, sign, verify_signature
from hn_agent.channels.outbound import MetaLiveOutbound, build_graph_api_request
from hn_agent.models import OutboundMessage
from hn_agent.settings import DEMO_APP_SECRET, DEMO_VERIFY_TOKEN, REPO_ROOT, Settings
from hn_agent.tenants import TenantRegistry

FIXTURES = REPO_ROOT / "fixtures" / "meta"
REGISTRY = TenantRegistry.from_dir(REPO_ROOT / "tenants")


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings.from_env(data_dir=tmp_path / "data"))) as test_client:
        yield test_client


def _post(client, body: bytes, secret: str = DEMO_APP_SECRET, signature: str | None = None):
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": signature or sign(body, secret)}
    return client.post("/webhook", content=body, headers=headers)


def test_webhook_verification_handshake(client):
    ok = client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": DEMO_VERIFY_TOKEN,
            "hub.challenge": "1158201444",
        },
    )
    assert ok.status_code == 200 and ok.text == "1158201444"
    bad = client.get(
        "/webhook", params={"hub.mode": "subscribe", "hub.verify_token": "wrong", "hub.challenge": "x"}
    )
    assert bad.status_code == 403
    assert client.get("/webhook").status_code == 403


def test_webhook_rejects_missing_invalid_and_tampered_signatures(client):
    body = (FIXTURES / "whatsapp_text.json").read_bytes()
    assert client.post("/webhook", content=body).status_code == 401
    assert _post(client, body, signature="sha256=" + "0" * 64).status_code == 401
    assert _post(client, body, secret="some-other-secret").status_code == 401
    assert (
        _post(client, body, signature=sign(body, DEMO_APP_SECRET).replace("sha256=", "sha1=")).status_code
        == 401
    )
    assert _post(client, body + b" ", signature=sign(body, DEMO_APP_SECRET)).status_code == 401
    assert client.get("/api/outbox").json() == []  # nothing was processed


def test_signature_helper_is_strict():
    body = b'{"a":1}'
    assert verify_signature(body, sign(body, "s3cret"), "s3cret")
    assert not verify_signature(body, None, "s3cret") and not verify_signature(body, "", "s3cret")
    assert not verify_signature(body, sign(body, "s3cret").upper(), "s3cret")


@pytest.mark.parametrize(
    "fixture, tenant, channel, outbound_kinds",
    [
        ("whatsapp_text.json", "clinica-santa-lucia", "whatsapp", ["text"]),
        ("messenger_text.json", "baleadas-dona-tencha", "messenger", ["text"]),
        (
            "facebook_comment.json",
            "baleadas-dona-tencha",
            "facebook_comment",
            ["comment_reply", "private_reply"],
        ),
        ("instagram_dm.json", "bufete-mejia-paz", "instagram_dm", ["text"]),
        ("instagram_comment.json", "clinica-santa-lucia", "instagram_comment", ["comment_reply"]),
    ],
)
def test_webhook_accepts_and_processes_each_meta_surface(client, fixture, tenant, channel, outbound_kinds):
    response = _post(client, (FIXTURES / fixture).read_bytes())
    assert response.status_code == 200 and response.json()["received"] == 1
    outbox = sorted(client.get("/api/outbox").json(), key=lambda row: row["id"])
    assert [row["kind"] for row in outbox] == outbound_kinds
    assert {row["tenant"] for row in outbox} == {tenant} and {row["channel"] for row in outbox} == {channel}
    assert all(row["request"]["url"].startswith("https://graph.facebook.com/") for row in outbox)


def test_webhook_redelivery_is_idempotent(client):
    body = (FIXTURES / "whatsapp_text.json").read_bytes()
    assert _post(client, body).status_code == 200
    assert _post(client, body).status_code == 200  # Meta retries: must be accepted but not answered twice
    assert len(client.get("/api/outbox").json()) == 1


def test_webhook_ignores_statuses_unknown_assets_and_bad_json(client):
    status = _post(client, (FIXTURES / "whatsapp_status.json").read_bytes())
    assert status.status_code == 200 and status.json()["received"] == 0
    unknown = json.dumps({"object": "page", "entry": [{"id": "424242", "messaging": []}]}).encode()
    assert _post(client, unknown).json() == {
        "status": "accepted",
        "received": 0,
        "skipped": ["unknown page id"],
    }
    assert _post(client, b"not json").status_code == 400


def test_parse_webhook_normalises_every_fixture():
    expected = {
        "whatsapp_text.json": ("whatsapp", "50499990001", "Buenas, a q hora abren mañana?"),
        "messenger_text.json": ("messenger", "7000000000000001", "que onda, hacen delivery?"),
        "facebook_comment.json": ("facebook_comment", "7000000000000002", "a como la bandeja de baleadas?"),
        "instagram_dm.json": (
            "instagram_dm",
            "8000000000000001",
            "Buenas tardes, cuánto cuesta registrar una marca?",
        ),
        "instagram_comment.json": ("instagram_comment", "8000000000000002", "tienen parqueo?"),
    }
    for name, (channel, user, text) in expected.items():
        messages, skipped = parse_webhook(json.loads((FIXTURES / name).read_text(encoding="utf-8")), REGISTRY)
        assert len(messages) == 1 and not skipped, name
        assert (messages[0].channel.value, messages[0].user_id, messages[0].text) == (channel, user, text)
    echo = {
        "object": "page",
        "entry": [
            {
                "id": "200000000000002",
                "messaging": [
                    {
                        "sender": {"id": "200000000000002"},
                        "recipient": {"id": "1"},
                        "message": {"mid": "m", "text": "hi", "is_echo": True},
                    }
                ],
            }
        ],
    }
    assert parse_webhook(echo, REGISTRY)[0] == []


def test_graph_api_requests_match_each_surface():
    clinic = REGISTRY.get("clinica-santa-lucia")

    def request(channel, kind, recipient="123"):
        return build_graph_api_request(
            OutboundMessage(
                tenant_id=clinic.id, channel=channel, kind=kind, recipient_id=recipient, text="hola"
            ),
            clinic,
        )

    whatsapp = request("whatsapp", "text", "50499990001")
    assert whatsapp["url"].endswith("/100000000000001/messages")
    assert whatsapp["json"]["messaging_product"] == "whatsapp" and whatsapp["json"]["text"]["body"] == "hola"
    assert request("messenger", "text")["json"]["messaging_type"] == "RESPONSE"
    assert request("instagram_dm", "text")["url"].endswith("/300000000000001/messages")
    assert request("facebook_comment", "comment_reply", "c1")["url"].endswith("/c1/comments")
    assert request("instagram_comment", "comment_reply", "c1")["url"].endswith("/c1/replies")
    assert request("instagram_comment", "private_reply", "c1")["json"]["recipient"] == {"comment_id": "c1"}
    with pytest.raises(NotImplementedError):
        MetaLiveOutbound().send(None, clinic, "t")


def test_production_mode_requires_real_secrets(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(RuntimeError, match="META_APP_SECRET"):
        Settings.from_env()


# ------------------------------------------------------------------ simulator API + UI
def test_simulator_flow_chat_then_approve_pending_draft(client):
    assert client.get("/healthz").json()["llm"] == "offline"
    tenants = client.get("/api/tenants").json()
    assert len(tenants) == 3

    for tenant in tenants:  # chat with all three businesses
        reply = client.post(
            "/api/simulate",
            json={"tenant_id": tenant["id"], "text": "hola, a que hora abren?", "now": "2026-03-02T10:00"},
        ).json()
        assert reply["status"] == "sent" and reply["citations"][0]["source_id"] == "config:hours"

    paused = client.post(
        "/api/simulate",
        json={
            "tenant_id": "clinica-santa-lucia",
            "user_id": "ana",
            "text": "quiero cita mañana a las 9",
            "now": "2026-03-02T10:00",
        },
    ).json()
    assert paused["status"] == "pending_review" and paused["final_reply"] is None
    queue = client.get("/api/reviews").json()
    assert [r["id"] for r in queue] == [paused["review_id"]] and queue[0]["reasons"] == ["booking_action"]

    done = client.post(f"/api/reviews/{paused['review_id']}/decision", json={"action": "approve"}).json()
    assert done["status"] == "sent" and "9:00 AM" in done["final_reply"]
    assert client.get("/api/reviews").json() == []
    assert len(client.get("/api/appointments").json()) == 1
    assert (
        client.post(f"/api/reviews/{paused['review_id']}/decision", json={"action": "approve"}).status_code
        == 409
    )
    assert client.post("/api/reviews/nope/decision", json={"action": "approve"}).status_code == 404
    history = client.get(f"/api/threads/{paused['thread_id']}/history").json()
    assert [turn["role"] for turn in history] == ["user", "assistant"]


def test_simulator_validates_input_and_serves_the_ui(client):
    assert client.post("/api/simulate", json={"tenant_id": "ghost", "text": "hola"}).status_code == 404
    assert (
        client.post(
            "/api/simulate", json={"tenant_id": "clinica-santa-lucia", "channel": "telegram", "text": "hola"}
        ).status_code
        == 422
    )
    page = client.get("/")
    assert page.status_code == 200 and "Cola de borradores pendientes" in page.text
