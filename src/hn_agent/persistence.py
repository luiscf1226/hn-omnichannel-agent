"""Checkpointer factory: SQLite by default, Postgres or in-memory via CHECKPOINTER."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable

from .settings import Settings


def build_checkpointer(settings: Settings) -> tuple[object, Callable[[], None]]:
    """Return (checkpointer, close_fn)."""
    kind = settings.checkpointer
    if kind == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver(), lambda: None
    if kind == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        settings.data_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(settings.data_dir / "checkpoints.sqlite"), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver, conn.close
    if kind == "postgres":
        if not settings.postgres_url:
            raise RuntimeError("CHECKPOINTER=postgres requires POSTGRES_URL")
        from langgraph.checkpoint.postgres import PostgresSaver  # pip install -e ".[postgres]"
        from psycopg import Connection
        from psycopg.rows import dict_row

        conn = Connection.connect(
            settings.postgres_url, autocommit=True, prepare_threshold=0, row_factory=dict_row
        )
        saver = PostgresSaver(conn)
        saver.setup()
        return saver, conn.close
    raise ValueError(f"unknown CHECKPOINTER '{kind}' (use sqlite, postgres or memory)")
