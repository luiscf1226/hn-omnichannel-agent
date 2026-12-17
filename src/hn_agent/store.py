"""App-level operational store (SQLite): simulated calendar, tickets, outbox, review queue, dedupe.

These tables stand in for the customer's real systems (Google Calendar, a CRM/helpdesk, Meta's
send API).  LangGraph conversation state lives in the checkpointer, not here.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, service_sku TEXT NOT NULL,
    start_iso TEXT NOT NULL, customer_id TEXT NOT NULL, customer_name TEXT, channel TEXT, notes TEXT,
    created_at TEXT NOT NULL, UNIQUE (tenant, start_iso));
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, customer_id TEXT NOT NULL, channel TEXT,
    summary TEXT NOT NULL, severity TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, thread_id TEXT, channel TEXT NOT NULL,
    kind TEXT NOT NULL, purpose TEXT NOT NULL, recipient_id TEXT NOT NULL, text TEXT NOT NULL,
    request_json TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reviews (
    id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, tenant TEXT NOT NULL, channel TEXT NOT NULL,
    user_id TEXT NOT NULL, customer_text TEXT NOT NULL, draft TEXT NOT NULL, reasons_json TEXT NOT NULL,
    action_json TEXT, status TEXT NOT NULL DEFAULT 'pending', final_text TEXT, reviewer TEXT,
    created_at TEXT NOT NULL, decided_at TEXT);
CREATE TABLE IF NOT EXISTS processed_events (event_id TEXT PRIMARY KEY, created_at TEXT NOT NULL);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class AppStore:
    def __init__(self, path: str | Path = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def _rows(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    # ---- dedupe (Meta retries webhooks; processing must be idempotent) -----------------
    def mark_processed(self, event_id: str) -> bool:
        """Return True the first time an event id is seen, False for a redelivery."""
        try:
            self._exec("INSERT INTO processed_events VALUES (?, ?)", (event_id, _now()))
            return True
        except sqlite3.IntegrityError:
            return False

    # ---- calendar ----------------------------------------------------------------------
    def booked_starts(self, tenant: str, day_iso: str) -> set[str]:
        rows = self._rows(
            "SELECT start_iso FROM appointments WHERE tenant=? AND start_iso LIKE ?", (tenant, f"{day_iso}%")
        )
        return {r["start_iso"] for r in rows}

    def book(
        self,
        tenant: str,
        service_sku: str,
        start_iso: str,
        customer_id: str,
        customer_name: str | None,
        channel: str,
        notes: str = "",
    ) -> int | None:
        """Insert an appointment; returns None if the slot was taken in the meantime."""
        try:
            cur = self._exec(
                "INSERT INTO appointments (tenant, service_sku, start_iso, customer_id, customer_name, channel, notes, created_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (tenant, service_sku, start_iso, customer_id, customer_name, channel, notes, _now()),
            )
            return cur.lastrowid
        except sqlite3.IntegrityError:
            return None

    def appointments(self, tenant: str | None = None) -> list[dict]:
        if tenant:
            return self._rows("SELECT * FROM appointments WHERE tenant=? ORDER BY start_iso", (tenant,))
        return self._rows("SELECT * FROM appointments ORDER BY start_iso")

    # ---- tickets -----------------------------------------------------------------------
    def create_ticket(self, tenant: str, customer_id: str, channel: str, summary: str, severity: str) -> str:
        cur = self._exec(
            "INSERT INTO tickets (tenant, customer_id, channel, summary, severity, created_at) VALUES (?,?,?,?,?,?)",
            (tenant, customer_id, channel, summary, severity, _now()),
        )
        return f"TCK-{cur.lastrowid:05d}"

    def tickets(self, tenant: str | None = None) -> list[dict]:
        rows = self._rows("SELECT * FROM tickets ORDER BY id DESC")
        for row in rows:
            row["ticket_id"] = f"TCK-{row['id']:05d}"
        return [r for r in rows if not tenant or r["tenant"] == tenant]

    # ---- outbox ------------------------------------------------------------------------
    def record_outbound(
        self,
        tenant: str,
        thread_id: str,
        channel: str,
        kind: str,
        purpose: str,
        recipient_id: str,
        text: str,
        request: dict,
    ) -> int:
        cur = self._exec(
            "INSERT INTO outbox (tenant, thread_id, channel, kind, purpose, recipient_id, text, request_json, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (
                tenant,
                thread_id,
                channel,
                kind,
                purpose,
                recipient_id,
                text,
                json.dumps(request, ensure_ascii=False),
                _now(),
            ),
        )
        return cur.lastrowid

    def outbox(self, limit: int = 50, thread_id: str | None = None) -> list[dict]:
        if thread_id:
            rows = self._rows(
                "SELECT * FROM outbox WHERE thread_id=? ORDER BY id DESC LIMIT ?", (thread_id, limit)
            )
        else:
            rows = self._rows("SELECT * FROM outbox ORDER BY id DESC LIMIT ?", (limit,))
        for row in rows:
            row["request"] = json.loads(row.pop("request_json"))
        return rows

    # ---- human review queue --------------------------------------------------------------
    def create_review(
        self,
        thread_id: str,
        tenant: str,
        channel: str,
        user_id: str,
        customer_text: str,
        draft: str,
        reasons: list[str],
        action: dict | None,
    ) -> str:
        review_id = uuid.uuid4().hex[:12]
        self._exec(
            "INSERT INTO reviews (id, thread_id, tenant, channel, user_id, customer_text, draft, reasons_json, action_json, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                review_id,
                thread_id,
                tenant,
                channel,
                user_id,
                customer_text,
                draft,
                json.dumps(reasons),
                json.dumps(action, ensure_ascii=False) if action else None,
                _now(),
            ),
        )
        return review_id

    def close_review(self, review_id: str, status: str, final_text: str | None, reviewer: str) -> None:
        self._exec(
            "UPDATE reviews SET status=?, final_text=?, reviewer=?, decided_at=? WHERE id=?",
            (status, final_text, reviewer, _now(), review_id),
        )

    @staticmethod
    def _review(row: dict) -> dict:
        row["reasons"] = json.loads(row.pop("reasons_json"))
        action = row.pop("action_json")
        row["action"] = json.loads(action) if action else None
        return row

    def get_review(self, review_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM reviews WHERE id=?", (review_id,))
        return self._review(rows[0]) if rows else None

    def reviews(self, status: str | None = "pending", tenant: str | None = None) -> list[dict]:
        sql, params = "SELECT * FROM reviews WHERE 1=1", []
        if status:
            sql += " AND status=?"
            params.append(status)
        if tenant:
            sql += " AND tenant=?"
            params.append(tenant)
        return [
            self._review(r) for r in self._rows(sql + " ORDER BY created_at DESC, rowid DESC", tuple(params))
        ]
