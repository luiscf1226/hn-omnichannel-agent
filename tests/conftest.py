from __future__ import annotations

from datetime import datetime
from itertools import count

import pytest

from hn_agent.models import InboundMessage
from hn_agent.service import AgentService
from hn_agent.settings import Settings

MONDAY_10AM = datetime.fromisoformat("2026-03-02T10:00")
CLINIC, RESTAURANT, LAW = "clinica-santa-lucia", "baleadas-dona-tencha", "bufete-mejia-paz"
_ids = count(1)


@pytest.fixture(autouse=True)
def _no_ambient_config(monkeypatch):
    """Tests must pass with no API keys and no ambient configuration."""
    for name in (
        "LLM_PROVIDER",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "CHECKPOINTER",
        "POSTGRES_URL",
        "APP_ENV",
        "META_APP_SECRET",
        "META_VERIFY_TOKEN",
        "DATA_DIR",
        "TENANTS_DIR",
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def sqlite_settings(tmp_path) -> Settings:
    return Settings.from_env(data_dir=tmp_path / "data")


@pytest.fixture
def service():
    svc = AgentService(Settings.from_env(checkpointer="memory"))
    yield svc
    svc.close()


def msg(
    text: str, tenant: str = CLINIC, channel: str = "whatsapp", user: str = "u1", **extra
) -> InboundMessage:
    message_id = f"test-{next(_ids)}"
    extra.setdefault("reply_to_id", message_id if "comment" in channel else None)
    return InboundMessage(
        tenant_id=tenant, channel=channel, user_id=user, text=text, message_id=message_id, **extra
    )
