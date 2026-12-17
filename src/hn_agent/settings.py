"""Runtime settings, read from environment variables only (no secrets in code)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Clearly-labelled placeholders used ONLY when APP_ENV=demo so the local demo and the
# test-suite can exercise signature verification without real credentials.
DEMO_APP_SECRET = "demo-app-secret-not-for-production"
DEMO_VERIFY_TOKEN = "demo-verify-token"

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    app_env: str = "demo"
    llm_provider: str = "offline"
    openai_model: str = "gpt-4o-mini"
    anthropic_model: str = "claude-opus-5-5"
    checkpointer: str = "sqlite"
    data_dir: Path = REPO_ROOT / "data"
    postgres_url: str | None = None
    tenants_dir: Path = REPO_ROOT / "tenants"
    meta_verify_token: str = DEMO_VERIFY_TOKEN
    meta_app_secret: str = DEMO_APP_SECRET
    meta_graph_version: str = "v23.0"

    @property
    def is_demo(self) -> bool:
        return self.app_env != "production"

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        env = os.environ

        def get(name: str) -> str | None:
            value = env.get(name, "").strip()
            return value or None

        app_env = (get("APP_ENV") or "demo").lower()
        secret, token = get("META_APP_SECRET"), get("META_VERIFY_TOKEN")
        if app_env == "production" and not (secret and token):
            raise RuntimeError("APP_ENV=production requires META_APP_SECRET and META_VERIFY_TOKEN to be set")
        values = {
            "app_env": app_env,
            "llm_provider": (get("LLM_PROVIDER") or "offline").lower(),
            "openai_model": get("OPENAI_MODEL") or cls.openai_model,
            "anthropic_model": get("ANTHROPIC_MODEL") or cls.anthropic_model,
            "checkpointer": (get("CHECKPOINTER") or "sqlite").lower(),
            "data_dir": Path(get("DATA_DIR") or cls.data_dir),
            "postgres_url": get("POSTGRES_URL"),
            "tenants_dir": Path(get("TENANTS_DIR") or cls.tenants_dir),
            "meta_verify_token": token or DEMO_VERIFY_TOKEN,
            "meta_app_secret": secret or DEMO_APP_SECRET,
            "meta_graph_version": get("META_GRAPH_VERSION") or cls.meta_graph_version,
        }
        values.update(overrides)
        return cls(**values)
